# Cross-Border Delivery ETA — Asymmetric Biased ETA & Stochastic Drift KKT Calibration (V4.1)

[![Python 3.9 / 3.11](https://img.shields.io/badge/Python-3.9%20%7C%203.11-blue.svg)](#quick-start)
[![LightGBM 4.6](https://img.shields.io/badge/LightGBM-4.6.0-brightgreen.svg)](#architecture)
[![DuckDB 1.4](https://img.shields.io/badge/DuckDB-1.4.5-yellow.svg)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

2026 SHEIN AI Innovation Challenge (Track B · Global Smart Fulfillment · F4) engineering codebase by **Team 包到的牢弟**.

> **Compliance Notice / 数据合规声明**  
> 本开源仓库**仅包含团队自研源码、配置、单元测试与脱敏聚合验证摘要**，严格遵守赛事数据保密协议，**不包含**任何赛题原始数据集、官方资料包文件、基于赛题数据训练所得的模型权重或测试集预测结果。

---

## Highlights / 核心亮点

- **Two-Layer Decoupled Architecture（两层解耦架构）**：底层专注无偏估计单包裹剩余耗时的条件分布 $\hat{F}_i(t)$，上层结合非对称违约罚分与服务商单量杠杆求解最优承诺 $T_i^*$。
- **Strict Anti-Leakage & Dual-Track Validation（双轨防泄漏体系）**：
  - **Track S（严格在线回放）**：严格限制截点前已签收标签，引入因果 Kaplan-Meier 生存纠偏与 IPCW 权重治理右删失幸存者偏差。
  - **Track F（全真值提交镜像）**：2-Block 向前冻结 OOF 快照、剔除 ETL 月末截断坏日（`2026-08-31`），1:1 模拟最终推理形态。
- **Decoupled Heterogeneous Quantile Trees（分线异构分位数树）**：按 3P 商家线与平台仓线物理分训；原始时间 63 叶深树 + 对数时间 31 叶 ExtraTrees 强正则浅树零额外开销融合；叠加 30 天指数半衰期衰减与服务商逆占比加权。
- **Stochastic Drift Quadrature & Scaled Lagrangian KKT（对称漂移求积与无量纲 KKT 校准）**：基于相位不变 5 天滞后滑窗估计不可预知残差波动率 $\hat{\sigma}_g$，采用 9 点零均值对称求积（`sym0`）与按 $500 / w_g$ 无量纲缩放的拉格朗日乘子校准，应对高达 116.7x 的服务商边际罚分杠杆与跨周漂移。

---

## Architecture / 端到端链路

```text
[1. 因果特征层 (DuckDB)] ──► [2. 底层分布预测 (LightGBM)] ──► [3. 漂移波动估计] ──► [4. 上层决策校准]
   • 剔除 08-31 月末坏日        • 3P / 平台仓物理分训            • 向前 2-Block OOF      • 500/w_g 无量纲 KKT
   • 8 段物理路况拆解           • 30d 半衰期 + 逆占比加权        • 相位不变 5 天滑窗     • 剔除未学习左外推点
   • 四级分层 EB 平滑           • 63 叶线性深树 + 31 叶对数浅树   • 9 点 sym0 对称求积    • 强制下限 max(·, e_i+ε)
   • 城市级末端尾程与自提率      • 输出 6 分位条件分布 F_hat_i      • 残差漂移波动 σ_hat_g  • 输出最优承诺 T_i*
```

---

## Benchmark Summary / 核心实测结果

在 100% 全量三折（1,996,252 单，`sample_mod=1`）同口径验证上的核心指标（详见 `reports/v2/v4/v4_1_full_mod1_results.json` 与 `docs/v3/15_V4_1改动与mod4证伪验证记录.md`）：

| Method | P1 Strict `A` | P2 Strict `A` | P3 Strict `A` | **Mean `A` (↓)** | Mean `ME` | On-Time Penalty (24 groups) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V4.1 Raw (Uncalibrated) | 164.76 | 74.42 | 125.73 | 121.64 | — | Multi-provider penalty |
| V4.1 Exact (Deterministic) | 107.32 | 74.92 | 118.19 | 100.14 | — | Multi-provider penalty |
| V4.1 Stoch (`sym0` Offset Only) | 76.90 | 83.29 | 88.07 | 82.75 | — | — |
| V4.0 Lagrangian (Full Baseline) | 74.41 | 79.29 | 85.68 | 79.79 | — | 0.00 (24/24) |
| **V4.1 Final (`v4.1-phase1-city-hetero-hl30`)** | **70.86** | **77.64** | **85.66** | **78.05** | **72.04h** | **0.00 (24/24)** |

---

## Repository Layout / 目录结构

```text
.
├── config/                  # 各阶段实验与锁定配置（最终锁定：config/v4.json）
├── f4/                      # 核心源码包
│   ├── data.py              # DuckDB 数据底库构建与防泄漏字段隔离
│   ├── splits.py            # 严格时间边界切分与 F3 保护守卫
│   ├── scoring.py           # 指标校验与计分（支持自动回退纯 Python 实现）
│   └── v2/
│       ├── cleaning.py      # 43 节点清洗、3P 伪时间与异常重量治理
│       ├── features.py      # DuckDB 向量化因果快照、四级平滑与城市末端特征
│       ├── models.py        # 双主线分训与 63/31 异构分位数树融合
│       └── calibration.py   # 因果 KM 生存校准、5 天滑窗漂移估计、sym0 与 KKT 优化
├── scripts/
│   ├── run_v4_pipeline.py   # V4.1 端到端评测（eval）与推理生成（submit）主入口
│   ├── restore_handoff.py   # 本地 DuckDB 数据底库构建脚本
│   └── submission_freeze.py # 提交 CSV 独立完整性与安全余量校验器
├── tests/                   # 102 项防泄漏、时间边界与数学契约单元测试（零外部数据依赖）
├── reports/v2/v4/           # V4.1 mod=4 消融与 mod=1 全量三折聚合评估 JSON
├── docs/v3/                 # V4.1 改动与单变量证伪记录
└── requirements.lock.txt    # 锁定依赖版本
```

---

## Quick Start / 快速验证与复现

### 1. 安装依赖
```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
```

### 2. 运行全库单元测试（无需官方数据集，开箱即跑）
```bash
# 运行 V4.1 核心防泄漏与数学契约单测
python -m unittest discover -s tests -p "test_v4*.py" -v

# 运行全库回归单元测试
python -m unittest discover -v
```

### 3. 本地复现全量评测（需自行持有赛题授权原始 CSV）
如拥有合法授权的赛题原始数据，将其放置于 `F4_包裹何时到_资料包/data/`（`train_202608_0920.csv` 与 `test_202609.csv`），按如下顺序执行：

```bash
# 1) 构建本地 DuckDB 底库
python scripts/restore_handoff.py build-cache

# 2) 运行 V4.1 全量三折（mod=1）评测
python -u scripts/run_v4_pipeline.py eval \
  --folds P1 P2 P3 --sample-mod 1 --model-threads 8 \
  --out-tag v4/v4_1_full_mod1

# 3) 生成并独立核验测试集预测
python -u scripts/run_v4_pipeline.py submit \
  --run-id f4-v4_1-submission-repro-v1
```

---

## License

This project is released under the [MIT License](LICENSE).
