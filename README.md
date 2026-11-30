# Bi-GRU 未知吸收体定位与距离专属时间步选择

复现论文 *Unknown Absorber Localization Based on Bi-GRU with Distance-Specific Time-Step Selection in Molecular Communication*。

- 仅实现 Bi-GRU，不含 DNN 与 Transformer 基线。
- 仿真与训练均走 GPU，所有 seed 为 `None`（`configs/default.yaml`）。
- 待确认项均取建议值：Adam、lr 1e-3、batch 256、40 epoch、dropout 0.2、1 层 GRU、训练集标准化。

```
pip install torch numpy pyyaml
python scripts/train.py --d 10 --dt 5.0
python scripts/search_step.py --distances 10
```
