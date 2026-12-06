# Cortex-Sama 训练与标签生成使用指南

本文档说明 5 分类（新增 `drag`）标签生成、三阶段训练（预训练 / 全量训练 / 后训练）、早停、断点续训、抖动增强以及导出评测的完整用法。

> 架构与张量协议见 [INTERFACE.md](INTERFACE.md)；核心超参数见 [config.py](config.py)。

---

## 1. 动作分类与标签准备（5 分类）

### 1.1 动作类别定义（`config.Action_type`）

| 枚举名 | ID | JSONL `phase` | 默认 `class_weight` | 说明 |
| :--- | :---: | :--- | :---: | :--- |
| `TYPE_IDLE` | `0` | *(不输出)* | `0.1` | 空置槽位 |
| `TYPE_DOWN` | `1` | `"down"` | `1.0` | Click 音符 / Hold 起始帧 |
| `TYPE_HOLD` | `2` | `"hold"` | `1.0` | Hold 持续按住帧 |
| `TYPE_FLICK` | `3` | `"flick"` | `4.0` | Flick 划动音符 |
| `TYPE_DRAG` | `4` | `"drag"` | `1.5` | Drag 接龙音符（独立拆出，避免误发点击抢判） |

### 1.2 生成 / 重建标签（`prepare_labels.py`）

脚本位置：`../map-set-labels/prepare_labels.py`。脚本会读取每个谱面目录中的 `events-*.json` 区分 `hold / drag / flick / click`，结合 `fingers-*.jsonl` 生成逐帧事件流。

```bash
# 推荐：按已有 manifest.json 精确配对原始 AUTOPLAY 录制，避免被后期实机测试覆盖
python ../map-set-labels/prepare_labels.py \
  --from-manifest ../map-set-labels/manifest.json \
  --data-dir ../map-set \
  --out-dir ../map-set-labels

# 从全新的原始目录全量扫描生成（每个谱面目录默认取最早一套录制）
python ../map-set-labels/prepare_labels.py \
  --data-dir ../map-set \
  --out-dir ../map-set-labels \
  --n-slots 4
```

常用参数：
- `--from-manifest`：复用已有 `manifest.json` 里的谱面清单与原始 `fingers-*.jsonl` / `events-*.json` 文件名。
- `--resume`：跳过输出目录中已生成的 `.jsonl`。
- `--overflow keep|drop`：默认 `keep`（超出基础槽位数放进扩展槽位，不丢音符）。

---

## 2. 三阶段训练流程（`train.py`）

模型拆分为两个部分：
- **视觉定位分支**：`backbone + fpn + tcn + heatmap_head`（38 个参数张量，负责坐标与热力图）
- **动作分类分支**：`head` / `TypeHead`（31 个参数张量，负责 5 分类动作 logits）

`train.py` 通过 `--stage` 控制训练阶段：

| 阶段 (`--stage`) | 可训练模块 | 损失函数 | 验证监控指标 (`best.pt` & 早停) | 默认 `epochs` | 默认 `lr` | 默认 `patience` | 默认抖动增强 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`pretrain`** | 仅视觉定位分支（冻结并跳过 `TypeHead`） | `coord_w * coord + heat_w * heat` | `val_loc_loss` | `15` | `1e-3` | `5` | 关 |
| **`full`** | 全量联合训练（全部 69 张量） | `type + coord_w * coord + heat_w * heat` | `val_loss` | `20` | `1e-3` | `5` | 关 |
| **`finetune`** | 仅 `TypeHead`（冻结视觉与热力图） | `type_loss` | `val_type_loss` | `10` | `3e-4` | `3` | **开** |
| **`all`** | 自动按 `pretrain -> full -> finetune` 顺序执行 | 各阶段对应 | 各阶段对应 | 15 / 20 / 10 | 1e-3 / 1e-3 / 3e-4 | 5 / 5 / 3 | 仅 `finetune` 开 |

> **安全约束**：`pretrain` 阶段不允许加载已经训练过 `TypeHead` 的权重（如 `full` / `finetune` 或未标记为 `pretrain` 的裸权重），程序会直接报错拦截，防止单独改动视觉主干破坏已有 `TypeHead` 的特征对齐。

---

## 3. 常用训练命令

### 3.1 一键三阶段串联（推荐上卡/挂机使用）

自动在 `<save-dir>/` 下创建 `pretrain/`、`full/`、`finetune/` 三个子目录，每阶段各自早停并把 `best.pt` 传给下一阶段：

```bash
python train.py \
  --stage all \
  --save-dir checkpoints/v2_drag \
  --batch-size 96 \
  --resume auto
```

可单独微调某阶段轮数或学习率：

```bash
python train.py \
  --stage all \
  --save-dir checkpoints/v2_drag \
  --batch-size 96 \
  --pretrain-epochs 12 \
  --full-epochs 25 \
  --finetune-epochs 10 \
  --finetune-lr 3e-4 \
  --patience 5 \
  --resume auto
```

> 中途断电或中断后，用**完全相同的命令（带 `--resume auto`）**重启即可：已跑完或已早停的阶段会自动跳过，未跑完的阶段从 `last_state.pt` 无缝续训。

### 3.2 分阶段手动运行

```bash
# 1) 预训练：只训视觉主干与热力图定位（跳过 TypeHead，显存更省、更快）
python train.py \
  --stage pretrain \
  --save-dir checkpoints/v2/pretrain \
  --epochs 15 \
  --lr 1e-3 \
  --patience 5 \
  --batch-size 96

# 2) 全量联合训练：从 pretrain/best.pt 衔接（跨阶段自动重置优化器与轮数）
python train.py \
  --stage full \
  --resume checkpoints/v2/pretrain/best.pt \
  --save-dir checkpoints/v2/full \
  --epochs 20 \
  --lr 1e-3 \
  --patience 5 \
  --batch-size 96

# 3) 后训练：冻结视觉+热力图，仅微调 TypeHead（默认开启实机抖动增强）
python train.py \
  --stage finetune \
  --resume checkpoints/v2/full/best.pt \
  --save-dir checkpoints/v2/finetune \
  --epochs 10 \
  --lr 3e-4 \
  --patience 3 \
  --batch-size 96
```

### 3.3 从旧版 4 分类权重直接后训练到 5 分类（快速实验）

如果已有 4 分类 `best.pt`，可以直接切进 `finetune`（或 `full`）训练 5 分类：加载时会自动把 `head.type_head` 扩展为 5 类，并用原 `TYPE_DOWN` 权重热启动 `TYPE_DRAG`。

```bash
python train.py \
  --stage finetune \
  --resume checkpoints/checkpoints1201/best.pt \
  --save-dir checkpoints/v2_ft_from_4cls \
  --epochs 10 \
  --lr 5e-4 \
  --patience 3 \
  --batch-size 96
```

*(兼容旧参数：`--finetune-type-head` 仍保留，效果等价于 `--stage finetune`。)*

---

## 4. 早停（Early Stopping）与断点续训

### 4.1 早停规则

- `--patience N`：验证监控指标连续 `N` 轮没有达到至少 `--min-delta`（默认 `1e-4`）的下降，则触发早停并退出当前阶段。
- 设为 **`--patience 0`** 可彻底关闭早停，跑满 `--epochs`。
- `best.pt` 只要验证监控指标严格创新低就会保存；早停计数仅在下降幅度 `> min_delta` 时清零，防止微小抖动无限拖延早停。

### 4.2 续训行为

- **`--resume auto`**：自动查找 `<save-dir>/last_state.pt`（若不存在则回退 `last.pt`，都没有则从 Epoch 1 开训）。
- `last_state.pt` 完整保存了 `state_dict`、`optimizer`、`scheduler`、`scaler`、`epoch`、`global_step`、`stage`、`n_types` 以及早停计数（`no_improve_epochs`、`early_stop_best`、`early_stopped`）。
- 若要基于某次 `best.pt` 重新开一轮不同超参的微调，可加 `--reset-optim`（跨阶段切换时会自动重置，无需手动加）。
- 若某阶段已早停但想放宽耐心继续训，只需把 `--patience` 调大后配合 `--resume auto` 重跑即可。

---

## 5. 实机画面抖动增强（Jitter）

用于弥补离线 MP4 训练集与实机 KWin 异步截屏之间的帧抖动、色偏与缩放噪声差异（仅作用于训练输入帧，不修改标签）：

- **`finetune` 阶段默认开启**预设：`frame_dup=0.10, color=0.08, noise=0.01`。
- **`pretrain` / `full` 阶段默认关闭**，可通过 `--jitter` 一键开启。
- 可使用 `--no-jitter` 在 `finetune` 中强制关闭，或用以下参数精细调节：
  - `--jitter-frame-dup <float>`：单帧随机重复上一帧概率（禁止连续双重复，模拟截屏卡顿 1 帧）。
  - `--jitter-color <float>`：单样本一致的亮度与 RGB 通道增益抖动幅度。
  - `--jitter-noise <float>`：像素高斯噪声标准差。

---

## 6. 训练日志与验证输出

每轮训练会在 `<save-dir>/` 下产出：
- `epoch_XXX.pt` / `last.pt` / `best.pt`：纯 `state_dict` 权重（直接兼容推理与 ONNX 导出）。
- `last_state.pt`：完整可续训状态包。
- `train_log.csv`：逐轮训练/验证指标记录。

`full` 与 `finetune` 阶段的验证日志会额外打印四类活跃音符的召回率，便于直接观察 `DOWN` 与 `DRAG` 是否区分干净：

```text
evaluate: val_loss=... (total=... type=... coord=... heat=...) acc=... coord_mae=... | recall(D=...,H=...,F=...,Dr=...)
```

---

## 7. 导出 ONNX 与离线评测

`export_onnx.py` 和 `infer_testing.py` 会根据 `.pt` 中 `head.type_head.weight` 的行数自动适配 4 分类或 5 分类模型。

```bash
# 导出流式推理 ONNX（输出 logits 形状为 (B, T, 6, 5)）
python export_onnx.py \
  --ckpt checkpoints/v2_drag/finetune/best.pt \
  --out best_5cls.onnx

# 离线视频推理与 Phira 规则打分
python infer_testing.py \
  --ckpt checkpoints/v2_drag/finetune/best.pt \
  --video "../map-set-video2/雪月舞华-Snow dance [HD Lv.11] [8225].mp4" \
  --label "../map-set-labels/雪月舞华-Snow_dance_[HD_Lv.11]_[8225]-bdb2a750.jsonl"
```
