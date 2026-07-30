# Robust GOF 网格提取改进与 Scan24 验证

## 范围与结论

本分支实现了改进说明中两项可在现有 GOF 推理链路内落地的工作：K1（可见性门控的低分位跨视角聚合）与 K6（多根情况下的局部括根和受保护二分），并补齐了对任意提取网格运行 DTU 官方评估的入口。

当前没有实现 SDF/MILo 式可微网格训练闭环、基础模型先验或动态/4D 重建。这些方向需要重构训练目标、表示或数据管线，不能由本次推理期补丁等价替代。

Scan24 单场景结果表明参数敏感：`q=0.20, sub=4` 比 legacy GOF 退化；调到 `q=0.05, sub=4` 后，overall 从 `0.5553217383` 降至 `0.5216895243`，绝对改善 `0.0336322140`，相对改善 `6.0563%`。该结果只证明当前 checkpoint 和场景上的可行性，不构成跨场景或 SOTA 声明。

## 关键节点

| 节点 | 提交 | 内容 |
| --- | --- | --- |
| 本地运行兼容性检查点 | `151c5bd` | 保存改造前已有的运行兼容性修复，便于审计与回退 |
| K1 | `bac5c7c` | 流式精确低分位聚合、相机视锥门控、有限值与少视角回退、单元测试及 runner 参数 |
| K6 | `6e6e63f` | 边预采样、确定性括根选择、受保护二分、无效根/面剔除及诊断统计 |
| 独立评估 | `bd0e6e2` | `evaluate_dtu_mesh.py` 支持任意网格、独立输出目录和显式 scan id |

## K1：可见性门控低分位聚合

对每个点，只把有限且通过相机视锥门控的观测纳入分位统计。若有效观测数为 `n`，升序后的精确秩为 `floor(q * (n - 1))`。实现按视角流式更新，只保留 `K = 1 + floor(q * (max_views - 1))` 个最小候选，避免构造完整的 `[num_views, num_points]` 张量；纹理颜色始终与被选中的候选值对齐。

若某点少于 `--min-valid-views` 个有效观测，则回退到该点所有有限观测（包括门控外观测）的 hard minimum。NaN/Inf 不会进入等值面提取。`--visibility-gate none` 可关闭视锥门控。

## K6：局部括根与受保护二分

当 `--root-subdivisions S` 大于 1 时，每条活动四面体边先被等分为 `S` 段。有限值严格异号的相邻采样对和精确零点都是候选根；连续零值只计一次。多候选时，选择中心最接近原始端点割线根估计的候选；边采用字典序规范方向，避免结果依赖任意端点顺序。

仅有限且异号的括区间进入二分。无括区间保留中点并记录 `unbracketed`；二分中点为非有限值时保留当前割线估计并记录 `nonfinite_midpoint`。这些无效根及其关联面会在导出前剔除。运行时会报告多根、fallback、精确根、无括根和非有限中点计数。

## 默认兼容性

`extract_mesh.py` 的默认值仍是 `--opacity-aggregation hard_min --root-subdivisions 1 --binary-steps 8`。hard-min 分支保留原有更新顺序、严格颜色选择比较和输出名；`root_subdivisions=1` 继续走原有原地二分路径及其内存行为。默认输出仍为 `mesh_binary_search_7.ply`，后缀沿用原实现的 `binary_steps - 1` 约定。

量化模式采用独立文件名，例如 `mesh_quantile_q0p05_sub4_7.ply`，不会覆盖 legacy 网格。`evaluate_dtu_mesh.py` 在不传新增参数时仍解析旧的 TSDF 输入/输出路径；新增参数只用于显式评估任意网格。

## 复现命令

以下假设工作目录为仓库根目录，模型为 `exp_dtu/release/scan24`，DTU 官方数据位于 `dtu_eval/Offical_DTU_Dataset`。

```bash
PYTHON=../miniconda3/envs/GOF/bin/python
MODEL=exp_dtu/release/scan24
DTU=dtu_eval/Offical_DTU_Dataset

# Legacy GOF：显式写出兼容参数
"$PYTHON" extract_mesh.py -m "$MODEL" --iteration 30000 \
  --near 0.2 --far 3 --filter_mesh \
  --opacity-aggregation hard_min \
  --root-subdivisions 1 --binary-steps 8

# K1 + K6：本次 Scan24 上效果较好的参数
"$PYTHON" extract_mesh.py -m "$MODEL" --iteration 30000 \
  --near 0.2 --far 3 --filter_mesh \
  --opacity-aggregation quantile --opacity-quantile 0.05 \
  --min-valid-views 2 --visibility-gate frustum \
  --root-subdivisions 4 --binary-steps 8

# 初始建议 q=0.20 的消融，其余条件相同
"$PYTHON" extract_mesh.py -m "$MODEL" --iteration 30000 \
  --near 0.2 --far 3 --filter_mesh \
  --opacity-aggregation quantile --opacity-quantile 0.20 \
  --min-valid-views 2 --visibility-gate frustum \
  --root-subdivisions 4 --binary-steps 8
```

公平评估必须让各网格经过相同的裁剪、对齐和官方 evaluator，并把输出写到独立目录：

```bash
"$PYTHON" evaluate_dtu_mesh.py -m "$MODEL" --iteration 30000 \
  --mesh-path "$MODEL/test/ours_30000/fusion/mesh_binary_search_7.ply" \
  --eval-out-dir "$MODEL/test/ours_30000/evaluation/baseline_mesh_binary_search_7" \
  --scan-id 24 --DTU "$DTU"

"$PYTHON" evaluate_dtu_mesh.py -m "$MODEL" --iteration 30000 \
  --mesh-path "$MODEL/test/ours_30000/fusion/mesh_quantile_q0p05_sub4_7.ply" \
  --eval-out-dir "$MODEL/test/ours_30000/evaluation/mesh_quantile_q0p05_sub4_7" \
  --scan-id 24 --DTU "$DTU"
```

## Scan24 公平比较

使用同一 30k checkpoint、49 个训练视角、`near=0.2`、`far=3`、`--filter_mesh` 和 8 次二分，并经过同一评估脚本的裁剪、对齐和 DTU 官方 evaluator。三项均为距离，越低越好。

| 方法 | Accuracy / `mean_d2s` | Completeness / `mean_s2d` | Overall | 相对 legacy |
| --- | ---: | ---: | ---: | ---: |
| Legacy GOF（`hard_min`, `sub=1`） | 0.7271552045 | 0.3834882721 | 0.5553217383 | — |
| Quantile（`q=0.20`, `sub=4`） | 0.7425132150 | 0.4261022663 | 0.5843077407 | 退化 5.22% |
| Quantile（`q=0.05`, `sub=4`） | 0.6540781348 | 0.3893009139 | 0.5216895243 | 改善 6.0563% |

`q=0.05` 的 accuracy 改善，但 completeness 从 `0.3834882721` 轻微退化到 `0.3893009139`；overall 的净改善来自两者平均后的结果。由于 K1 与 K6 在该行同时启用，当前实验不能把收益单独归因于其中一项。

网格规模分别为：legacy `3,502,080` 顶点 / `7,005,344` 面，`q=0.20` 为 `3,307,446` / `6,614,550`，`q=0.05` 为 `3,413,007` / `6,826,560`。`q=0.05` 提取耗时 `9:08.07`，最大 CPU RSS `2,774,656 KB`；括根诊断为 `multiple=12,532/3,413,988`、`exact=71`，且 `fallback=unbracketed=nonfinite_midpoint=0`。`q=0.20` 提取耗时 `9:21.97`，括根诊断为 `multiple=5,679/3,308,426`、`exact=84`，同样没有 fallback、unbracketed 或 nonfinite midpoint。

本次产物 SHA-256：

| 网格 | SHA-256 |
| --- | --- |
| Legacy GOF | `5a08c6e69cc32c4b140b8d968936d77b28729b45be243dad0c80ed8a0e89352a` |
| `q=0.20, sub=4` | `1d44071c2b79de9e28eaa256b7a408f7818c2ce1a5912f5a9aff9b55e76ae126` |
| `q=0.05, sub=4` | `091fa9b8037108ae91d544f19798292250514d4a4fef3b33b48fdfeef476f19e` |

## 验证与已知限制

- 最终 CPU 测试为 29 项全部通过；全部改动 Python 文件通过 Python 3.7 grammar 检查，两个 CLI 的帮助入口正常。
- 实验仅覆盖 DTU Scan24；`q=0.20` 的退化说明分位参数不能直接泛化，至少需要多场景验证集选择。
- 提取期间上游 rasterizer 多次报告 `Maximal contributors are met. This should be fixed! 1024`。进程成功结束，但贡献者上限在高重叠区域仍是潜在误差源，本补丁没有修改 CUDA rasterizer 的该上限。
- K6 只改进推理期活动边的根定位，不会把 GOF 训练变成有符号距离场训练，也不会学习拓扑。
- SDF/MILo 式可微网格闭环需要架构级训练重构与独立实验，尚未实现。
- 基础模型几何/语义先验未接入；动态物体、时序一致性、运动分解和 4D 表示也未实现。
- 因此本分支应理解为现有 GOF 推理链路的稳健性与可评估性增强，而不是改进说明全部路线的完成版。

## 本地日志与产物

所有终端操作均保留在 tmux 会话 `gof-improvement`。仓库内 `.codex-logs/` 保存主操作、实验、评估和最终验证日志，并通过 `.gitignore` 排除。实验网格和 evaluator 结果位于 `exp_dtu/robust_q20_sub4/` 与 `exp_dtu/robust_q05_sub4/`，同样不进入 Git。
