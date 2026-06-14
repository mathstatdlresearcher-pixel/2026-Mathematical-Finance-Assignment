"""投资组合均值–方差模型核心计算。"""

from __future__ import annotations

import numpy as np


def mvp_constants(e: np.ndarray, v: np.ndarray) -> dict[str, float | np.ndarray]:
    ones = np.ones(len(e))
    v_inv = np.linalg.inv(v)
    a = ones @ v_inv @ e
    b = e @ v_inv @ e
    c = ones @ v_inv @ ones
    d = b * c - a ** 2
    g = (b * v_inv @ ones - a * v_inv @ e) / d
    h = (c * v_inv @ e - a * v_inv @ ones) / d
    return {"A": a, "B": b, "C": c, "D": d, "g": g, "h": h, "V_inv": v_inv, "ones": ones}


def omega_no_rf(c: float, g: np.ndarray, h: np.ndarray) -> np.ndarray:
    return g + h * c


def omega_with_rf(
    c: float, v_inv: np.ndarray, e: np.ndarray, ones: np.ndarray, rf: float, h_val: float
) -> np.ndarray:
    return v_inv @ (e - rf * ones) * (c - rf) / h_val


def classify_beta(beta: float) -> str:
    if beta > 1:
        return "进攻性 (beta>1)"
    if beta < 1:
        return "防御性 (beta<1)"
    return "中性 (beta=1)"


def print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
