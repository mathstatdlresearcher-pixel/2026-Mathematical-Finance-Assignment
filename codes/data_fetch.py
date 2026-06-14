"""股票与指数数据下载、缓存与收益率矩阵构建。"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from codes.config import (
    DATA_DIR,
    END_DATE,
    FORCE_REFRESH,
    INDEX_NAME,
    RAW_DIR,
    REQUEST_DELAY,
    RETRY_BACKOFF,
    RETURNS_CSV,
    START_DATE,
    STOCKS,
    MAX_RETRIES,
)


def _sleep_between_requests() -> None:
    time.sleep(REQUEST_DELAY)


def _retry_call(fn, *args, label: str = "", **kwargs):
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as err:
            last_err = err
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    [{label}] 第 {attempt} 次失败，{wait:.0f}s 后重试: {err}")
                time.sleep(wait)
    raise last_err


def _normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {
        "日期": "date",
        "date": "date",
        "开盘": "open",
        "open": "open",
        "收盘": "close",
        "close": "close",
    }
    out = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    out["date"] = pd.to_datetime(out["date"])
    out["open"] = pd.to_numeric(out["open"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["open", "close"])
    return out[["date", "open", "close"]].sort_values("date").drop_duplicates("date")


def _coerce_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    if "open" in df.columns:
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
    if "close" in df.columns:
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna(subset=["open", "close"])


def _cache_path(kind: str, key: str) -> Path:
    return RAW_DIR / f"{kind}_{key.replace('.', '_')}.csv"


def _load_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return _coerce_ohlc(pd.read_csv(path, encoding="utf-8-sig"))


def _save_cache(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _to_tx_symbol(code: str) -> str:
    num, market = code.split(".")
    return f"{'sh' if market.upper() == 'SH' else 'sz'}{num}"


def _to_bs_symbol(code: str) -> str:
    num, market = code.split(".")
    return f"{market.lower()}.{num}"


def _fetch_stock_akshare_em(symbol: str, start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    return _normalize_ohlc(
        ak.stock_zh_a_hist(
            symbol=symbol, period="daily", start_date=start, end_date=end, adjust="qfq"
        )
    )


def _fetch_stock_akshare_tx(code: str, start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    return _normalize_ohlc(
        ak.stock_zh_a_hist_tx(
            symbol=_to_tx_symbol(code), start_date=start, end_date=end, adjust="qfq"
        )
    )


def _fetch_stock_tushare(code: str, start: str, end: str) -> pd.DataFrame:
    token = os.environ.get("TUSHARE_TOKEN", "")
    if not token:
        raise RuntimeError("未设置 TUSHARE_TOKEN")
    import tushare as ts

    ts.set_token(token)
    pro = ts.pro_api()
    try:
        df = ts.pro_bar(ts_code=code, adj="qfq", start_date=start, end_date=end)
    except Exception:
        df = pro.daily(ts_code=code, start_date=start, end_date=end)
    if df is None or df.empty:
        raise RuntimeError("tushare 返回空数据")
    if "trade_date" in df.columns:
        df["date"] = pd.to_datetime(df["trade_date"])
    return _normalize_ohlc(df)


def _fetch_stock_baostock(code: str, start: str, end: str) -> pd.DataFrame:
    import baostock as bs

    bs_start = f"{start[:4]}-{start[4:6]}-{start[6:8]}"
    bs_end = f"{end[:4]}-{end[4:6]}-{end[6:8]}"
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock 登录失败: {lg.error_msg}")
    try:
        rs = bs.query_history_k_data_plus(
            _to_bs_symbol(code),
            "date,open,close",
            start_date=bs_start,
            end_date=bs_end,
            frequency="d",
            adjustflag="2",
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if rs.error_code != "0":
            raise RuntimeError(rs.error_msg)
        if not rows:
            raise RuntimeError("baostock 返回空数据")
        return _normalize_ohlc(pd.DataFrame(rows, columns=rs.fields))
    finally:
        bs.logout()


def fetch_stock_daily(code: str, start: str, end: str) -> pd.DataFrame:
    symbol = code.split(".")[0]
    cache = _cache_path("stock", code)
    if not FORCE_REFRESH:
        cached = _load_cache(cache)
        if cached is not None and len(cached) > 0:
            print(f"    使用本地缓存: {cache.name}")
            return cached

    sources: list[tuple[str, object]] = [
        ("baostock", lambda: _fetch_stock_baostock(code, start, end)),
        ("akshare-腾讯", lambda: _fetch_stock_akshare_tx(code, start, end)),
        ("akshare-东财", lambda: _fetch_stock_akshare_em(symbol, start, end)),
    ]
    if os.environ.get("TUSHARE_TOKEN"):
        sources.append(("tushare", lambda: _fetch_stock_tushare(code, start, end)))

    errors: list[str] = []
    for name, fetcher in sources:
        try:
            df = _retry_call(fetcher, label=name)
            _save_cache(cache, df)
            print(f"    数据来源: {name}")
            return df
        except Exception as err:
            errors.append(f"{name}: {err}")
            _sleep_between_requests()
    raise RuntimeError(f"获取 {code} 失败:\n" + "\n".join(errors))


def _fetch_index_akshare_em(start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    return _normalize_ohlc(
        ak.index_zh_a_hist(symbol="000001", period="daily", start_date=start, end_date=end)
    )


def _fetch_index_akshare_tx(start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.stock_zh_index_daily_tx(symbol="sh000001")
    df["date"] = pd.to_datetime(df["date"])
    mask = (df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))
    return df.loc[mask, ["date", "open", "close"]].sort_values("date")


def fetch_sh_index(start: str, end: str) -> pd.Series:
    cache = _cache_path("index", "sh000001")
    df = None
    if not FORCE_REFRESH:
        cached = _load_cache(cache)
        if cached is not None and len(cached) > 0:
            print(f"    使用本地缓存: {cache.name}")
            df = cached

    if df is None:
        sources = [
            ("baostock", lambda: _fetch_stock_baostock("000001.SH", start, end)),
            ("akshare-腾讯", lambda: _fetch_index_akshare_tx(start, end)),
            ("akshare-东财", lambda: _fetch_index_akshare_em(start, end)),
        ]
        errors: list[str] = []
        for name, fetcher in sources:
            try:
                df = _retry_call(fetcher, label=name)
                _save_cache(cache, df)
                print(f"    数据来源: {name}")
                break
            except Exception as err:
                errors.append(f"{name}: {err}")
                _sleep_between_requests()
        if df is None:
            raise RuntimeError("获取上证综合指数失败:\n" + "\n".join(errors))

    ret = (df["close"] - df["open"]) / df["open"]
    return pd.Series(ret.values, index=df["date"], name=INDEX_NAME)


def daily_return(open_: pd.Series, close: pd.Series) -> pd.Series:
    return (close - open_) / open_


def build_return_matrix() -> tuple[pd.DataFrame, list[str]]:
    names = list(STOCKS.values())
    codes = list(STOCKS.keys())
    frames: dict[str, pd.Series] = {}

    for code, name in zip(codes, names):
        print(f"  下载 {name} ({code}) ...")
        raw = fetch_stock_daily(code, START_DATE, END_DATE)
        frames[name] = daily_return(raw["open"], raw["close"]).set_axis(raw["date"])
        _sleep_between_requests()

    print("  下载上证综合指数 ...")
    frames[INDEX_NAME] = fetch_sh_index(START_DATE, END_DATE)

    df = pd.DataFrame(frames)
    df = df.dropna(how="any")
    df.insert(0, "日期", df.index.strftime("%Y-%m-%d"))
    df = df.reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RETURNS_CSV, index=False, encoding="utf-8-sig")
    print(f"  数据已保存: {RETURNS_CSV}")
    return df, names
