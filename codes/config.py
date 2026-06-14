"""全局配置与输入/输出路径（相对项目根目录）。"""

from __future__ import annotations

import os
from pathlib import Path

# 项目根目录 = codes 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------- 输入 / 输出路径 ----------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = PROJECT_ROOT / "output"
RETURNS_CSV = DATA_DIR / "股票和上证综合指数数据.csv"

# ---------- 股票与参数 ----------
STOCKS = {
    "600519.SH": "贵州茅台",
    "601318.SH": "中国平安",
    "600036.SH": "招商银行",
    "000858.SZ": "五粮液",
    "300750.SZ": "宁德时代",
}

INDEX_NAME = "上证综合指数"
START_DATE = "20240101"
END_DATE = "20251231"
RF = 0.00015
TARGET_RETURN = 0.001
TAU = 1.0
FRONTIER_PAIR = (0, 1)

# ---------- 网络请求 ----------
REQUEST_DELAY = 1.5
MAX_RETRIES = 3
RETRY_BACKOFF = 1.5
FORCE_REFRESH = os.environ.get("FORCE_REFRESH", "").lower() in ("1", "true", "yes")
