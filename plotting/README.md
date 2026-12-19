# Plotting：四模型 RyR 论文图版

本目录按 `paper/cls_qual/figures` 的独立图版方式组织：共享样式、保存、数据读取和统计辅助集中在 `publication_figure_common.py`，每个图版由一个独立脚本负责，`generate_publication_figures.py` 负责批量发现、调用并写出 `manifest.json`。

绘图脚本只读取已经冻结的派生数据，不运行 MCMC，不在已保存后验状态上重跑粒子滤波。

## 目录结构

```text
plotting/
├── README.md
├── publication_figure_common.py
├── generate_publication_figures.py
└── plates/
    ├── model_diagnostics_01_posterior.py
    ├── model_diagnostics_02_traces.py
    ├── model_diagnostics_03_autocorrelation.py
    ├── model_diagnostics_04_correlation.py
    ├── model_diagnostics_05_joint.py
    ├── model_predictive_01_paths.py   # merged 2×2 trajectory plate per model
    ├── comparison_01_evidence.py
    ├── comparison_02_prediction_error.py
    ├── comparison_03_rmse_by_generation.py
    └── diagnostics_summary_01_convergence.py
```

## 新数据冻结包

四模型最终分析使用：

- `Simple`、`Bdom`：每条链总长 32,000 步，2,000 burn-in + 30,000 retained；
- `G0-separate`、`G0+Bdom`：每条链总长 64,000 步，4,000 burn-in + 60,000 retained。

四模型均按新门槛 `R-hat < 1.01`、`ESS_bulk ≥ 1000`、`ESS_tail ≥ 1000` 验收。

先准备绘图数据束：

```bash
MPLCONFIGDIR=/tmp/mpl-ryr-fresh \
PYTHONPATH=. .venv/bin/python scripts/prepare_fresh_results.py \
  --chains-root /tmp/final_analysis \
  --evidence-root /tmp/new_evidence \
  --out fresh_derived
```

`fresh_derived/` 是本地生成的数据束（已加入 `.gitignore` 和发布 manifest 排除列表），每个模型包含：

- `summary.json`：参数中位数、95% 等尾区间、R-hat、bulk/tail ESS、burn-in 敏感性和模型元数据；
- `correlation.json`：后验相关矩阵；
- `posterior_chains.npz`：物理尺度保留链，供 trace、ACF、后验与联合分布图使用；
- `evidence.json`：新链主半径边际似然记录；
- `predictive.npz`：20 次固定中位数前向预测模拟（只保留 20 次）；
- `prediction_errors.csv`、`pointwise_residuals.csv`：预测误差和逐点残差。

## 批量出图

默认数据根优先使用 `fresh_derived/`（存在时），否则回退到 `derived/`：

```bash
MPLCONFIGDIR=/tmp/mpl-ryr-fresh \
PYTHONPATH=. .venv/bin/python plotting/generate_publication_figures.py \
  --data-root fresh_derived \
  --output figures
```

每个图版同时写：

- 矢量 PDF：`figures/<category>/<name>.pdf`
- 300 dpi PNG：`figures/<category>/<name>.png`

输出根目录还会写入 `manifest.json`，记录数据根目录、图版数量、阈值以及每个图版的类别、文件名、数据源和生成方式。

当前 catalogue 共 28 幅图：每个模型 6 幅（`posterior`、`traces`、`acf`、
`correlation`、`joint`、`predictive_trajectories`），加 3 幅模型比较图和
1 幅诊断汇总图。

## 2026-12-14 稿件图版导出

新修订版将原 Figure S3–S14 合并为 6 幅：Simple 与 Bdom 各一幅合并后的
四面板预测轨迹图，以及四个模型各一幅后验分布图。生成全部图版后可导出
对应的稿件文件：

```bash
MPLCONFIGDIR=/tmp/mpl-ryr-fresh \
PYTHONPATH=. .venv/bin/python \
  plotting/export_manuscript_supplement_20261214.py
```

导出目录为 `figures/supplementary_20261214/`，对应关系：

| 新稿件图号 | 新图版源文件 |
|---|---|
| Figure S3 | `figures/Simple/predictive_trajectories.pdf` |
| Figure S4 | `figures/Simple/posterior.pdf` |
| Figure S5 | `figures/G0-separate/posterior.pdf` |
| Figure S6 | `figures/Bdom/posterior.pdf` |
| Figure S7 | `figures/G0+Bdom/posterior.pdf` |
| Figure S8 | `figures/Bdom/predictive_trajectories.pdf` |

Figure S1 与 Figure S2 是实验测定图，不属于本绘图管线。

## 单图生成

例如只重画 G0-separate 诊断图版：

```bash
MPLCONFIGDIR=/tmp/mpl-ryr-fresh \
PYTHONPATH=. .venv/bin/python \
  plotting/plates/model_diagnostics_01_posterior.py \
  --data-root fresh_derived \
  --output /tmp/ryr-figure-check
```

## 图版约定

- 图中文字统一为英文；
- 使用 Arial / DejaVu Sans、300 dpi PNG、嵌入字体的矢量 PDF；
- 统一色盲友好色板：Simple 紫、G0-separate 蓝、Bdom 橙、G0+Bdom 绿；
- 中文注释只用于图外说明和文档，不进入图内文字；
- 后验图只用一个坐标轴系列色，不靠颜色单独区分链：三链同时使用线型区分；
- 预测轨迹按 2026-12-14 版式合并为 2×2 四面板（Cas9、gRNA、
  RyR^I4755、RyR^Resistance），每个面板叠加 6 个笼的观测线和 20 条模拟线；
- 所有图版从独立脚本入口 `generate(data_root, output)` 运行，返回 `FigureRecord` 或列表；
- 旧的 `scripts/analyze_model.py` 和 `scripts/assemble.py` 已改为写入 `posterior_chains.npz` 并调用本目录图版，不再包含内联绘图实现。
