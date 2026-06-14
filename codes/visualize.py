"""投资组合分析可视化。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from codes.config import OUTPUT_DIR, RF, TARGET_RETURN, TAU
from codes.portfolio_math import mvp_constants


def setup_plot_font():
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _port_mu_sigma(w: np.ndarray, e: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    mu = float(w @ e)
    sigma = float(np.sqrt(w @ v @ w))
    return mu, sigma


def _port_mu_sigma_rf(
    w_risky: np.ndarray, rf_w: float, e: np.ndarray, v: np.ndarray, rf: float
) -> tuple[float, float]:
    mu = float(w_risky @ e + rf_w * rf)
    sigma = float(np.sqrt(w_risky @ v @ w_risky))
    return mu, sigma


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_visualizations(
    stock: pd.DataFrame,
    stock_names: list[str],
    data: pd.DataFrame,
    index_col: str,
    e: np.ndarray,
    v: np.ndarray,
    a: float,
    b: float,
    c_coef: float,
    d: float,
    g: np.ndarray,
    h_vec: np.ndarray,
    v_inv: np.ndarray,
    ones: np.ndarray,
    h_rf: float,
    pair_indices: tuple[int, int],
    w_target_no_rf: np.ndarray,
    w_target_rf: np.ndarray,
    rf_target: float,
    w_mvp: np.ndarray,
    c_mvp: float,
    w_best_no_rf: np.ndarray,
    w_best_rf: np.ndarray,
    rf_best: float,
    w_u_no_rf: np.ndarray,
    w_u_rf: np.ndarray,
    rf_u: float,
    rzc: np.ndarray,
) -> list[Path]:
    """生成全部分析图表，返回保存路径列表。"""
    saved: list[Path] = []
    n = len(stock_names)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 3)))

    # 1. 收益率相关性热力图
    corr = stock.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(stock_names, rotation=45, ha="right")
    ax.set_yticklabels(stock_names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("日收益率相关系数矩阵")
    saved.append(_save_fig(fig, "01_收益率相关性热力图.png"))

    # 2. 风险-收益散点图（单只股票）
    fig, ax = plt.subplots(figsize=(8, 6))
    sigmas = stock.std().values
    for i, name in enumerate(stock_names):
        ax.scatter(sigmas[i], e[i], s=120, color=colors[i], edgecolors="k", linewidths=0.6, zorder=3)
        ax.annotate(name, (sigmas[i], e[i]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.axhline(RF, color="gray", linestyle="--", linewidth=1, label=f"无风险利率 rf={RF}")
    ax.set_xlabel("日标准差 sigma")
    ax.set_ylabel("日均收益率 mu")
    ax.set_title("个股风险-收益分布")
    ax.grid(True, alpha=0.3)
    ax.legend()
    saved.append(_save_fig(fig, "02_风险收益散点图.png"))

    # 3. 五只股票有效前沿（无无风险资产）
    c_min = max(e.min() - 0.003, c_mvp - 0.004)
    c_max = e.max() + 0.003
    c_line = np.linspace(c_min, c_max, 300)
    sigma2_line = (c_coef * c_line ** 2 - 2 * a * c_line + b) / d
    sigma_line = np.sqrt(np.maximum(sigma2_line, 0))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(sigma2_line, c_line, "b-", linewidth=2, label="有效前沿")
    axes[1].plot(sigma_line, c_line, "b-", linewidth=2, label="有效前沿")

    marker_specs = [
        ("MVP", w_mvp, "D"),
        (f"目标收益 c={TARGET_RETURN}", w_target_no_rf, "s"),
        (f"拉格朗日 tau={TAU}", w_best_no_rf, "^"),
        ("U=2mu-sigma^2", w_u_no_rf, "v"),
    ]

    for i in range(n):
        wi = np.zeros(n)
        wi[i] = 1.0
        var_i = float(wi @ v @ wi)
        axes[0].scatter(var_i, e[i], color=colors[i], s=70, zorder=4)
        axes[1].scatter(np.sqrt(var_i), e[i], color=colors[i], s=70, zorder=4)

    for label, w, mk in marker_specs:
        mu_p, sig_p = _port_mu_sigma(w, e, v)
        var_p = sig_p ** 2
        axes[0].scatter(var_p, mu_p, marker=mk, s=90, color="crimson", edgecolors="k", zorder=5)
        axes[1].scatter(sig_p, mu_p, marker=mk, s=90, color="crimson", edgecolors="k", zorder=5, label=label)

    axes[0].set_xlabel("方差 sigma^2")
    axes[0].set_ylabel("期望收益率 mu")
    axes[0].set_title("五只股票：方差-期望收益有效前沿")
    axes[1].set_xlabel("标准差 sigma")
    axes[1].set_ylabel("期望收益率 mu")
    axes[1].set_title("五只股票：标准差-期望收益有效前沿")
    axes[1].legend(fontsize=8, loc="best")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    saved.append(_save_fig(fig, "03_五只股票有效前沿_无无风险.png"))

    # 4. 五只股票 + 无风险资产（资本市场线）
    sigma_rf = np.linspace(0, sigma_line.max() * 1.1, 200)
    cal_up = RF + np.sqrt(h_rf) * sigma_rf
    cal_down = RF - np.sqrt(h_rf) * sigma_rf

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(sigma_rf, cal_up, "b-", linewidth=2, label="有效前沿上半支")
    ax.plot(sigma_rf, cal_down, "b--", linewidth=1, alpha=0.6, label="有效前沿下半支")
    ax.axhline(RF, color="gray", linestyle=":", linewidth=1)

    rf_points = [
        (f"目标 c={TARGET_RETURN}", w_target_rf, rf_target),
        (f"拉格朗日 tau={TAU}", w_best_rf, rf_best),
        ("U=2mu-sigma^2", w_u_rf, rf_u),
    ]
    for label, w_r, rf_w in rf_points:
        mu_p, sig_p = _port_mu_sigma_rf(w_r, rf_w, e, v, RF)
        ax.scatter(sig_p, mu_p, s=100, zorder=5, label=label)
    ax.scatter(0, RF, marker="*", s=200, color="gold", edgecolors="k", zorder=5, label="MVP(全无风险)")

    for i in range(n):
        wi = np.zeros(n)
        wi[i] = 1.0
        mu_i, sig_i = _port_mu_sigma(wi, e, v)
        ax.scatter(sig_i, mu_i, color=colors[i], s=60, alpha=0.8)

    ax.set_xlabel("标准差 sigma")
    ax.set_ylabel("期望收益率 mu")
    ax.set_title("五只股票 + 无风险资产：资本市场线")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    saved.append(_save_fig(fig, "04_资本市场线_有无风险.png"))

    # 5. 两只股票前沿（保留作业第(2)问）
    i, j = pair_indices
    pair_names = [stock_names[i], stock_names[j]]
    e2 = e[[i, j]]
    v2 = stock.iloc[:, [i, j]].cov().values
    const2 = mvp_constants(e2, v2)
    a2, b2, c2, d2 = const2["A"], const2["B"], const2["C"], const2["D"]
    h2_rf = b2 - 2 * a2 * RF + c2 * RF ** 2
    c_grid = np.linspace(e2.min() - 0.002, e2.max() + 0.002, 200)
    sigma2_2 = (c2 * c_grid ** 2 - 2 * a2 * c_grid + b2) / d2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(sigma2_2, c_grid, "b-")
    axes[0].set_xlabel("方差 sigma^2")
    axes[0].set_ylabel("期望收益率 mu")
    axes[0].set_title(f"两股票前沿：{pair_names[0]}+{pair_names[1]}（无无风险）")
    axes[0].grid(True, alpha=0.3)
    sigma2_grid = np.sqrt(np.maximum(sigma2_2, 0))
    axes[1].plot(sigma2_grid, c_grid, "b-")
    axes[1].set_xlabel("标准差 sigma")
    axes[1].set_ylabel("期望收益率 mu")
    axes[1].set_title(f"两股票前沿：{pair_names[0]}+{pair_names[1]}（无无风险）")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    saved.append(_save_fig(fig, "05_前沿边界_无无风险_两股票.png"))

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sigma_s = np.linspace(0, 0.02, 100)
    ax2.plot(sigma_s, RF - np.sqrt(h2_rf) * sigma_s, "b-")
    ax2.plot(sigma_s, RF + np.sqrt(h2_rf) * sigma_s, "b-")
    ax2.set_xlabel("标准差 sigma")
    ax2.set_ylabel("期望收益率 mu")
    ax2.set_title(f"两股票+无风险：{pair_names[0]}+{pair_names[1]}")
    ax2.grid(True, alpha=0.3)
    saved.append(_save_fig(fig2, "06_前沿边界_有无风险_两股票.png"))

    # 6. 组合权重对比
    weight_labels = ["目标收益", "MVP", "拉格朗日", "U=2mu-s2"]
    weight_matrix = np.column_stack([w_target_no_rf, w_mvp, w_best_no_rf, w_u_no_rf])
    x_pos = np.arange(n)
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, label in enumerate(weight_labels):
        ax.bar(x_pos + k * width, weight_matrix[:, k], width, label=label)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(x_pos + width * 1.5)
    ax.set_xticklabels(stock_names, rotation=30, ha="right")
    ax.set_ylabel("权重 omega")
    ax.set_title("无无风险资产：不同优化目标下的组合权重")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    saved.append(_save_fig(fig, "07_组合权重对比_无无风险.png"))

    fig, ax = plt.subplots(figsize=(10, 6))
    rf_vals = [w_target_rf, w_best_rf, w_u_rf]
    rf_w_vals = [rf_target, rf_best, rf_u]
    for k, (label, w_r, rf_w) in enumerate(
        zip(["目标收益", "拉格朗日", "U=2mu-s2"], rf_vals, rf_w_vals)
    ):
        vals = list(w_r) + [rf_w]
        ax.bar(np.arange(n + 1) + k * 0.22, vals, 0.2, label=label)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(np.arange(n + 1) + 0.22)
    ax.set_xticklabels(stock_names + ["无风险"], rotation=30, ha="right")
    ax.set_ylabel("权重")
    ax.set_title("有无风险资产：风险资产与无风险资产权重")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    saved.append(_save_fig(fig, "08_组合权重对比_有无风险.png"))

    # 7. MVP 权重饼图
    fig, ax = plt.subplots(figsize=(7, 6))
    w_pos = np.clip(w_mvp, 0, None)
    if w_pos.sum() > 0:
        ax.pie(
            w_pos,
            labels=stock_names,
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
        )
    ax.set_title(f"MVP 组合权重 (mu={c_mvp:.4f})")
    saved.append(_save_fig(fig, "09_MVP权重饼图.png"))

    # 8. Beta 系数对比
    x_rf = data[index_col].values - RF
    betas_rf = [np.polyfit(x_rf, stock[name].values - RF, 1)[0] for name in stock_names]
    x_no_rf = data[index_col].values - rzc
    betas_no_rf = [
        np.polyfit(x_no_rf, stock[name].values - rzc, 1)[0] for name in stock_names
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    x_idx = np.arange(n)
    w_bar = 0.35
    ax.bar(x_idx - w_bar / 2, betas_no_rf, w_bar, label="无无风险资产(零协方差)")
    ax.bar(x_idx + w_bar / 2, betas_rf, w_bar, label="有无风险资产")
    ax.axhline(1.0, color="crimson", linestyle="--", linewidth=1, label="beta=1")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(stock_names, rotation=30, ha="right")
    ax.set_ylabel("beta 系数")
    ax.set_title("各股票 beta 系数对比")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    saved.append(_save_fig(fig, "10_beta系数对比.png"))

    # 9. 收益率分布箱线图
    fig, ax = plt.subplots(figsize=(9, 6))
    bp = ax.boxplot(
        [stock[name].values for name in stock_names],
        tick_labels=stock_names,
        patch_artist=True,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("日收益率")
    ax.set_title("日收益率分布（箱线图）")
    ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    saved.append(_save_fig(fig, "11_收益率分布箱线图.png"))

    # 10. 累计收益率曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, name in enumerate(stock_names):
        cum = (1 + stock[name]).cumprod()
        ax.plot(cum.values, label=name, color=colors[i], linewidth=1.2)
    cum_idx = (1 + data[index_col]).cumprod()
    ax.plot(cum_idx.values, label=index_col, color="black", linewidth=1.5, linestyle="--")
    ax.set_xlabel("交易日序号")
    ax.set_ylabel("累计收益 (1+r 连乘)")
    ax.set_title("累计收益率走势")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    saved.append(_save_fig(fig, "12_累计收益率曲线.png"))

    # 11. Beta 回归散点图（有无风险资产情形）
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes_flat = axes.flatten()
    for k, name in enumerate(stock_names):
        ax = axes_flat[k]
        y = stock[name].values - RF
        ax.scatter(x_rf, y, alpha=0.35, s=12, color=colors[k])
        coef = np.polyfit(x_rf, y, 1)
        x_fit = np.linspace(x_rf.min(), x_rf.max(), 50)
        ax.plot(x_fit, coef[0] * x_fit + coef[1], "r-", linewidth=1.5)
        ax.set_title(f"{name}  beta={coef[0]:.3f}")
        ax.set_xlabel("Rm - rf")
        ax.set_ylabel("Ri - rf")
        ax.grid(True, alpha=0.3)
    for ax in axes_flat[n:]:
        ax.set_visible(False)
    fig.suptitle("CAPM 回归：个股超额收益 vs 指数超额收益", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, "13_beta回归散点图.png"))

    # 12. 均值-方差柱状图
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].bar(stock_names, e, color=colors, edgecolor="k", linewidth=0.5)
    axes[0].set_title("日均收益率 mu")
    axes[0].set_ylabel("mu")
    axes[0].grid(True, axis="y", alpha=0.3)
    plt.setp(axes[0].get_xticklabels(), rotation=30, ha="right")
    axes[1].bar(stock_names, stock.var().values, color=colors, edgecolor="k", linewidth=0.5)
    axes[1].set_title("日收益方差 sigma^2")
    axes[1].set_ylabel("sigma^2")
    axes[1].grid(True, axis="y", alpha=0.3)
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    saved.append(_save_fig(fig, "14_均值与方差柱状图.png"))

    return saved
