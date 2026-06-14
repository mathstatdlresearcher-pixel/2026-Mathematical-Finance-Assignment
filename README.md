# 数理金融作业 — 投资组合均值–方差分析

基于五只 A 股股票与上证综合指数，完成均值–方差模型下的六道作业题，并输出 14 张分析图表。

---

## 项目目录结构

```
数理金融作业/                    ← 项目根目录 (PROJECT_ROOT)
├── README.md                    ← 本文件（使用说明）
├── 数理金融作业报告.md          ← 详细结果分析报告（含图片）
├── portfolio_analysis.py        ← 快捷入口（等价于 codes/main.py）
├── requirements.txt             ← 指向 codes/requirements.txt
│
├── codes/                       ← Python 源码
│   ├── config.py                ← 配置与路径常量
│   ├── data_fetch.py            ← 数据下载与收益率矩阵
│   ├── portfolio_math.py        ← 组合理论公式
│   ├── visualize.py             ← 14 张可视化图
│   ├── main.py                  ← 主程序入口
│   └── requirements.txt         ← 依赖列表（安装用这个）
│
├── data/                        ← 输入/中间数据（运行后生成）
│   ├── raw/                     ← 单股 OHLC 缓存
│   │   ├── stock_600519_SH.csv
│   │   ├── ...
│   │   └── index_sh000001.csv
│   └── 股票和上证综合指数数据.csv  ← 对齐后的日收益率主表
│
└── output/                      ← 输出图表（运行后生成）
    ├── 01_收益率相关性热力图.png
    ├── ...
    └── 14_均值与方差柱状图.png
```

---

## 快速开始

### 1. 安装依赖

在项目根目录执行：

```bash
pip install -r codes/requirements.txt
```

或：

```bash
pip install -r requirements.txt
```

### 2. 运行分析

任选一种方式（均在**项目根目录**下执行）：

```bash
python -m codes.main
```

```bash
python portfolio_analysis.py
```

### 3. 查看结果

| 类型 | 路径 |
|------|------|
| 收益率数据 | `data/股票和上证综合指数数据.csv` |
| 单股缓存 | `data/raw/*.csv` |
| 分析图表 | `output/*.png` |
| 文字报告 | `数理金融作业报告.md` |

---

## 配置说明

所有可调参数在 `codes/config.py`：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `STOCKS` | 5 只股票 | 代码与中文名映射 |
| `START_DATE` | `20240101` | 数据起始日 |
| `END_DATE` | `20251231` | 数据结束日 |
| `RF` | `0.00015` | 无风险日收益率 |
| `TARGET_RETURN` | `0.001` | 第(1)问目标期望收益 c |
| `TAU` | `1.0` | 第(4)问风险容忍度 |
| `FRONTIER_PAIR` | `(0, 1)` | 第(2)问两股票索引 |

路径常量（自动相对项目根目录）：

| 变量 | 路径 |
|------|------|
| `PROJECT_ROOT` | 项目根目录 |
| `DATA_DIR` | `data/` |
| `RAW_DIR` | `data/raw/` |
| `OUTPUT_DIR` | `output/` |
| `RETURNS_CSV` | `data/股票和上证综合指数数据.csv` |

---

## 环境变量（可选）

| 变量 | 作用 |
|------|------|
| `TUSHARE_TOKEN` | 启用 Tushare 作为备用数据源 |
| `FORCE_REFRESH=1` | 忽略 `data/raw/` 缓存，强制重新下载 |

示例（PowerShell）：

```powershell
$env:FORCE_REFRESH="1"
python -m codes.main
```

---

## 代码模块职责

| 文件 | 职责 |
|------|------|
| `codes/config.py` | 股票列表、日期、rf、输入输出路径 |
| `codes/data_fetch.py` | baostock / akshare / tushare 多源下载、缓存、构建收益率矩阵 |
| `codes/portfolio_math.py` | A/B/C/D、g/h、omega(c)、beta 分类 |
| `codes/visualize.py` | 生成 14 张 PNG 到 `output/` |
| `codes/main.py` | 串联：数据 → 六题计算 → 打印 → 画图 |

### 日收益率定义

与课程 PDF 一致：

```
r_t = (收盘价_t - 开盘价_t) / 开盘价_t
```

### 数据源优先级

股票与指数下载顺序：

1. baostock  
2. akshare（腾讯）  
3. akshare（东财）  
4. tushare（需 token）

---

## 作业六题对应关系

| 题号 | 内容 | 代码位置 |
|------|------|----------|
| (1) | 给定期望收益的最优权重 | `main.py` + `portfolio_math.omega_*` |
| (2) | 两股票有效前沿 | `visualize.py` 图 05、06 |
| (3) | MVP 最小方差组合 | `main.py` + 图 09 |
| (4) | 拉格朗日法 V=mu-sigma²/tau | `main.py` |
| (5) | U=2mu-sigma² | `main.py` |
| (6) | beta 系数与类型 | `main.py` + 图 10、13 |

---

## 依赖包

见 `codes/requirements.txt`：

- numpy, pandas, matplotlib, scipy  
- akshare, baostock  

---

## 常见问题

**Q: 下载失败 / 连接断开？**  
A: 已缓存的数据在 `data/raw/`，重跑会自动跳过。可换网络或设置 `TUSHARE_TOKEN`。

**Q: 图片中文乱码？**  
A: 脚本使用 SimHei / 微软雅黑，Windows 一般无问题。

**Q: 修改股票列表？**  
A: 编辑 `codes/config.py` 中的 `STOCKS`，必要时清空 `data/raw/` 或设 `FORCE_REFRESH=1`。

---

## 相关文档

- 详细数值结果与图表解读：[`数理金融作业报告.md`](数理金融作业报告.md)
