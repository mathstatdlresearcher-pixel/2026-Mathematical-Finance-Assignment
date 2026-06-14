"""程序入口：完成数据获取、六题计算与可视化。"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from codes.config import (
    DATA_DIR,
    FRONTIER_PAIR,
    INDEX_NAME,
    OUTPUT_DIR,
    RF,
    RETURNS_CSV,
    TARGET_RETURN,
    TAU,
)
from codes.data_fetch import build_return_matrix
from codes.portfolio_math import (
    classify_beta,
    mvp_constants,
    omega_no_rf,
    omega_with_rf,
    print_section,
)
from codes.visualize import generate_visualizations, setup_plot_font


def main() -> None:
    setup_plot_font()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print_section("数据获取与收益率")
    data, stock_names = build_return_matrix()
    stock = data[stock_names]
    index_col = INDEX_NAME

    e = stock.mean().values
    variances = stock.var().values
    v = stock.cov().values

    print("\n平均收益率 e 与方差 var:")
    stats = pd.DataFrame({"e": np.round(e, 4), "var": variances}, index=stock_names)
    print(stats.to_string())

    const = mvp_constants(e, v)
    a, b, c_coef, d, g, h_vec = (
        const["A"], const["B"], const["C"], const["D"], const["g"], const["h"]
    )
    v_inv, ones = const["V_inv"], const["ones"]
    h_rf = b - 2 * a * RF + c_coef * RF ** 2

    print_section("第(1)问 — 给定期望收益率，最优组合")
    w_no_rf = omega_no_rf(TARGET_RETURN, g, h_vec)
    w_with_rf = omega_with_rf(TARGET_RETURN, v_inv, e, ones, RF, h_rf)
    rf_weight = 1 - w_with_rf.sum()

    print(f"目标期望收益率 c = {TARGET_RETURN}")
    print("【无无风险资产】omega(c):")
    for name, w in zip(stock_names, w_no_rf):
        print(f"  {name}: {w:+.4f}")
    print(f"  权重之和: {w_no_rf.sum():.4f}")

    print("【有无风险资产】风险资产 omega_p:")
    for name, w in zip(stock_names, w_with_rf):
        print(f"  {name}: {w:+.4f}")
    print(f"  无风险资产权重: {rf_weight:+.4f}")

    print_section("第(2)问 — 两只股票的有效前沿")
    i, j = FRONTIER_PAIR
    pair_names = [stock_names[i], stock_names[j]]
    e2 = e[[i, j]]
    v2 = stock.iloc[:, [i, j]].cov().values
    const2 = mvp_constants(e2, v2)
    a2, b2, c2, d2 = const2["A"], const2["B"], const2["C"], const2["D"]
    h2_rf = b2 - 2 * a2 * RF + c2 * RF ** 2

    print(f"选取: {pair_names[0]}、{pair_names[1]}")
    print(f"无无风险资产 — 顶点 (sigma^2_min, mu): (1/C={1/c2:.6f}, A/C={a2/c2:.6f})")
    print(f"有无风险资产 — H = {h2_rf:.6f}, sigma_p = |mu-rf|/sqrt(H)")
    print("  (两股票前沿图见 output/05、06)")

    print_section("第(3)问 — 最小方差组合 MVP")
    c_mvp = a / c_coef
    w_mvp = omega_no_rf(c_mvp, g, h_vec)
    print("【无无风险资产】c_mvp = A/C =", round(c_mvp, 6))
    for name, w in zip(stock_names, w_mvp):
        print(f"  {name}: {w:+.4f}")
    print("【有无风险资产】最小方差组合为全部投资无风险资产 (0, rf)")

    print_section("第(4)问 — V(mu,sigma)=mu-sigma^2/tau，拉格朗日法")
    w_best_no_rf = (
        TAU / 2 * v_inv @ e - TAU * a / (2 * c_coef) * v_inv @ ones + 1 / c_coef * v_inv @ ones
    )
    w_best_with_rf = TAU / 2 * v_inv @ (e - RF * ones)
    rf_best = 1 - w_best_with_rf.sum()

    print(f"tau = {TAU}")
    print("【无无风险资产】omega:")
    for name, w in zip(stock_names, w_best_no_rf):
        print(f"  {name}: {w:+.4f}")
    print("【有无风险资产】风险资产 omega:")
    for name, w in zip(stock_names, w_best_with_rf):
        print(f"  {name}: {w:+.4f}")
    print(f"  无风险资产: {rf_best:+.4f}")

    print_section("第(5)问 — 自定义 U(mu,sigma)=2mu-sigma^2")
    w_u_no_rf = v_inv @ e - a / c_coef * v_inv @ ones + 1 / c_coef * v_inv @ ones
    w_u_with_rf = v_inv @ (e - RF * ones)
    rf_u = 1 - w_u_with_rf.sum()

    print("【无无风险资产】omega:")
    for name, w in zip(stock_names, w_u_no_rf):
        print(f"  {name}: {w:+.4f}")
    print("【有无风险资产】风险资产 omega:")
    for name, w in zip(stock_names, w_u_with_rf):
        print(f"  {name}: {w:+.4f}")
    print(f"  无风险资产: {rf_u:+.4f}")

    print_section("第(6)问 — beta 系数与股票类型")
    m_index = data[index_col].mean()
    c4 = a / c_coef - (d / c_coef ** 2) / (m_index - a / c_coef)
    w_zc = omega_no_rf(c4, g, h_vec)
    rzc = stock.values @ w_zc

    print("【无无风险资产】beta (相对上证综合指数，零协方差回归):")
    for name in stock_names:
        y = stock[name].values - rzc
        beta = np.polyfit(data[index_col].values - rzc, y, 1)[0]
        print(f"  {name}: beta={beta:.4f}  {classify_beta(beta)}")

    print("\n【有无风险资产】beta (相对上证综合指数):")
    for name in stock_names:
        y = stock[name].values - RF
        beta = np.polyfit(data[index_col].values - RF, y, 1)[0]
        print(f"  {name}: beta={beta:.4f}  {classify_beta(beta)}")

    print_section("可视化分析")
    plot_paths = generate_visualizations(
        stock=stock,
        stock_names=stock_names,
        data=data,
        index_col=index_col,
        e=e,
        v=v,
        a=a,
        b=b,
        c_coef=c_coef,
        d=d,
        g=g,
        h_vec=h_vec,
        v_inv=v_inv,
        ones=ones,
        h_rf=h_rf,
        pair_indices=FRONTIER_PAIR,
        w_target_no_rf=w_no_rf,
        w_target_rf=w_with_rf,
        rf_target=rf_weight,
        w_mvp=w_mvp,
        c_mvp=c_mvp,
        w_best_no_rf=w_best_no_rf,
        w_best_rf=w_best_with_rf,
        rf_best=rf_best,
        w_u_no_rf=w_u_no_rf,
        w_u_rf=w_u_with_rf,
        rf_u=rf_u,
        rzc=rzc,
    )
    print(f"共生成 {len(plot_paths)} 张图表，目录: {OUTPUT_DIR}")
    for p in plot_paths:
        print(f"  - {p.name}")

    print_section("完成")
    print(f"项目根目录: {_ROOT}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"数据文件: {RETURNS_CSV}")


if __name__ == "__main__":
    main()
