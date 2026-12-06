# Cortex-Sama 接口约定文档

本文档基于项目当前源码整理，描述各模块之间的数据格式、张量维度、坐标系定义、模型前向/流式状态协议、训练数据接口与推理输出规范。

相关源码：
- 常量与枚举：[config.py](config.py)
- 模型定义：[model.py](model.py)
- 数据集与标签解析：[dataset.py](dataset.py)
- 训练与损失计算：[train.py](train.py)
- 推理与评估打分：[infer_testing.py](infer_testing.py)、[phira_score.py](phira_score.py)

---

## 1. 核心常量与语义定义

### 1.1 槽位与动作类别（[config.py](config.py)）

- **`n_slot = 6`**：单帧最多支持的并发动作槽位数（下标 `0 ~ 5`）。
- **`Action_type(IntEnum)`**（共 `n_types = 5` 类）：

| 枚举名 | 整数值 | 推理 JSONL `phase` | 语义 |
| :--- | :---: | :--- | :--- |
| `TYPE_IDLE` | `0` | *(不输出)* | 空置槽位 |
| `TYPE_DOWN` | `1` | `"down"` | 新按下（Click / Hold 起始帧） |
| `TYPE_HOLD` | `2` | `"hold"` | 持续按住或移动（Hold 后续帧） |
| `TYPE_FLICK` | `3` | `"flick"` | 划动音符起始帧（Flick） |
| `TYPE_DRAG` | `4` | `"drag"` | 接龙音符（Drag，实机以无 `Started` 的滑触注入） |

### 1.2 图像与坐标空间

- **视频帧规格**：
  - 推理侧固定分辨率为 **`320 × 180`**（`WIDTH = 320`, `HEIGHT = 180`），张量形状为 `CHW`（即 `(3, H, W)`）。
  - **通道顺序为标准 `RGB`（非 `BGR`）**：第 `0 / 1 / 2` 通道依次对应 `R / G / B`（训练侧由 PyAV `rgb24` 解码、推理侧由 ffmpeg `-pix_fmt rgb24` 解码，随后 `.permute(0, 3, 1, 2)`）。若外部使用 OpenCV（默认 `BGR`），送入模型前必须先转成 `RGB`（如 `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`）。
  - 模型输入数值约定为 `float32`，仅做线性缩放到 **`[0, 1]`**（即 `uint8 / 255.0`），不做 ImageNet 减均值/除标准差。
- **归一化坐标 `(x, y)`**：
  - 范围为 `[-1, 1]`，以网格像素中心对齐：
    $$\text{x} = \frac{\text{col} + 0.5}{W} \times 2 - 1, \quad \text{y} = \frac{\text{row} + 0.5}{H} \times 2 - 1$$
  - 反算到 `320 × 180` 像素坐标：
    $$\text{px} = \frac{x + 1}{2} \times 320, \quad \text{py} = \frac{y + 1}{2} \times 180$$
- **槽位规范排序（无固定手指 ID 绑定）**：
  - 模型与标签中的槽位索引 `0..5` **不对应物理手指 ID**。
  - 标签解析时，单帧内的活跃事件按 `(x, y, type.value)` 升序排列后填入前几个槽位，剩余槽位补 `TYPE_IDLE`（坐标填 `(0.0, 0.0)`）。

---

## 2. 模型输入/输出接口（`model.Model`）

### 2.1 `Model.forward` 签名

```python
def forward(
    self,
    x: torch.Tensor,
    warmup: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    tcn_cache: torch.Tensor | None = None,
    return_heat: bool = False,
) -> tuple[torch.Tensor, ...]:
```

### 2.2 输入参数约定

| 参数 | 类型 | 维度与形状 | 说明 |
| :--- | :--- | :--- | :--- |
| `x` | `torch.Tensor` (`float32`) | **5 维** `(B, T, 3, H, W)` 或 **4 维** `(B, 3, H, W)` | 当前待预测视频帧序列（`RGB` 顺序，`[0, 1]`）；若为 4 维，内部自动 `unsqueeze(1)` 视为 `T = 1`；标准分辨率 `H=180, W=320` |
| `warmup` | `torch.Tensor \| None` (`float32`) | **5 维** `(B, T_w, 3, H, W)` 或 **4 维** `(B, 3, H, W)` | 训练/Chunk 模式的前置预热帧（`RGB` 顺序，`[0, 1]`）；在 `torch.no_grad()` 下前向计算初始 `(h, tcn_cache)` |
| `h` | `torch.Tensor \| None` (`float32`) | **3 维** `(1, B, 256)` | GRU 隐状态 `(num_layers=1, batch_size, gru_hidden=256)`；首块传 `None` |
| `tcn_cache` | `torch.Tensor \| None` (`float32`) | **5 维** `(B, T_cache, 256, H_f4, W_f4)` | `CausalTCN` 历史特征缓存；对 `320×180` 输入，`H_f4=12, W_f4=20`；最多保留最近 `14` 帧（`T_cache <= 14`） |
| `return_heat` | `bool` | 标量 | 是否额外返回热力图 `heat_out`（默认 `False`） |

> **模式切换优先级（关键约定）**：
> - **流式状态模式**：只要 `h is not None` **或** `tcn_cache is not None`，就会直接执行 `_forward(x, h, tcn_cache)`，**忽略 `warmup`**。
> - **Warmup 模式**：当 `h is None` 且 `tcn_cache is None`，同时 `warmup` 非空（`warmup.size(1) > 0`）时，先无梯度跑完 `warmup` 得到状态 `(h, cache)`，再对 `x` 做有梯度前向。
> - **冷启动模式**：全部为 `None` 时直接以零初始状态运行 `_forward(x)`。

### 2.3 输出返回值约定

- `return_heat = False`（默认）：返回 **4 元组** `(logits, coords, h, tcn_cache)`
- `return_heat = True`：返回 **5 元组** `(logits, coords, h, tcn_cache, heat_out)`

| 返回值 | 维度 | 形状（以 `320×180` 输入为例） | 数值/语义说明 |
| :--- | :---: | :--- | :--- |
| `logits` | **4 维** | `(B, T, 6, 5)` | 各帧各槽位的动作分类原始 logits（未做 `softmax`） |
| `coords` | **4 维** | `(B, T, 6, 2)` | 由热力图经空间 `softmax` + soft-argmax 得到的归一化坐标 `(x, y) ∈ [-1, 1]` |
| `h` | **3 维** | `(1, B, 256)` | 更新后的 GRU 隐状态 |
| `tcn_cache` | **5 维** | `(B, min(T_all, 14), 256, 12, 20)` | 更新后的 `CausalTCN` 特征缓存（`T_all` 为历史缓存帧数与本次 `T` 之和，最多截取最后 `14` 帧） |
| `heat_out` | **5 维** | `(B, T, 6, 24, 40)` | *(仅 `return_heat=True` 时返回)* 各槽位空间热力图 logits（`HeatmapHead` 固定输出分辨率 `24×40`） |

### 2.4 内部空间尺寸与梯度流约束

- **下采样倍率**：`CNNBackbone` 含 5 层 `stride=2` 卷积：
  - `f4` 尺寸为 `(B*T, 128, ceil(H/16), ceil(W/16))`，即 `180×320 -> 12×20`。
  - `f5` 尺寸为 `(B*T, 256, ceil(H/32), ceil(W/32))`，即 `180×320 -> 6×10`。
- **TCN 感受野缓存长度**：`CausalTCN` 使用 `kernel_size=3`、`dilations=(1, 2, 4)`，因此历史缓存长度固定为 `cache_len = 2*1 + 2*2 + 2*4 = 14` 帧。
- **梯度隔离**：`TypeHead` 内部对输入的 `prob` 和 `coords` 执行了 `.detach()`，分类损失（`type_loss`）不向热力图/坐标输出回传梯度。

### 2.5 标准调用模式

```python
# 1. 训练 / 滑窗验证模式
logits, coords, h, _, heat = model(x, warmup, return_heat=True)

# 2. 流式连续推理模式（按时间顺序分块传入，seq >= 1）
h, tcn_cache = None, None
for chunk in video_chunks:  # chunk: (1, seq, 3, 180, 320), float32 ∈ [0, 1]
    logits, coords, h, tcn_cache = model(chunk, h=h, tcn_cache=tcn_cache)
```

---

## 3. 数据集与训练接口（`dataset.py`, `train.py`）

### 3.1 原始数据目录与文件匹配约定（`train.find_maps`）

- 标签目录 `C.label_path` 下需包含 `manifest.json` 及若干 `*.jsonl` 标签文件；视频目录 `C.video_path` 下包含 `*.mp4` 视频文件。
- **ID 匹配规则**：
  - 标签文件名：提取最后一个 `_[` 与后续 `]-` 之间的整数作为谱面 ID（如 `A_Lasting_Promise_[AT_Lv.18]_[7039]-e569d0fd.jsonl` -> `7039`）。
  - 视频文件名：提取最后一个 `[` 与 `]` 之间的整数作为谱面 ID（如 `A Lasting Promise [AT Lv.18] [7039].mp4` -> `7039`）。
  - `manifest.json`：数组项通过 `obj["folder"] == Path(video_name).stem` 关联 `num_frames`（`int`）和 `max_slots`（`int`）。缺少任意一方的谱面将被跳过。

### 3.2 输入标签 JSONL 格式（`dataset.parse_finger_jsonl`）

每行是一个 JSON 对象，仅记录有事件的帧即可（解析时会根据 `total_frames` 补齐全 `TYPE_IDLE` 帧）：

```json
{"frame": 120, "events": [{"phase": "down", "x": -0.25, "y": 0.40}]}
```

- `frame`: 帧号（`int`，从 `0` 开始）。
- `events`: 事件列表，每项至少包含 `phase`（`"down"` / `"hold"` / `"flick"` / `"drag"`，其余值映射为 `TYPE_IDLE`）、`x`、`y`（`float`，非有限数 `NaN`/`Inf` 会被跳过）。
- **过滤规则**：在 `build_chunks` 滑窗采样 `[frame, frame + seq_len)` 时，若窗内任一帧活跃槽位数 `> n_slot (6)`，或存在 `abs(x) > 0.85` / `abs(y) > 0.85` 的越界标签（`Frame_teacher.isDad()`），则丢弃该样本。

### 3.3 `VideoChunkDataset` 输出样本格式

`__getitem__(idx)` 返回 4 元组 `(warmup, x, type_label, coord_label)`：

| 字段 | 形状 | Dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `warmup` | `(warmup, 3, H, W)` | `float32 ∈ [0, 1]` 或 `uint8` | `[start - warmup, start)` 帧；`normalize=False` 时返回 `uint8`，由训练循环移至 GPU 后执行 `.float().div_(255.0)` |
| `x` | `(T, 3, H, W)` | `float32 ∈ [0, 1]` 或 `uint8` | `[start, start + T)` 目标帧 |
| `type_label` | `(T, 6)` | `torch.int64` | 动作类型真值 `0 ~ 4`，空余槽位填 `0` |
| `coord_label` | `(T, 6, 2)` | `torch.float32` | 归一化坐标真值，空余槽位填 `(0.0, 0.0)` |

### 3.4 损失函数接口（`train.compute_loss`）

- **`type_loss`**：对全部 `(B * T * 6)` 个槽位计算加权交叉熵，默认权重 `class_weight = [0.1, 1.0, 1.0, 4.0, 1.5]`。
- **`coord_loss`**：仅在活跃掩码 `active_mask = (type_label > 0)` 上计算：
  $$\text{coord\_loss} = \frac{\sum_{\text{active}} \|\hat{c} - c\|^2_2}{2 \cdot \max(N_{\text{active}}, 1)}$$
- **`heat_loss`**：由 `coord_label` 按 `heat_sigma = 1.2` 生成 `24×40` 归一化高斯分布目标，与 `log_softmax(heat)` 计算 KL 散度，并仅对活跃槽位求平均。
- **总损失**：`loss = type_loss + coord_w * coord_loss + heat_w * heat_loss`（默认 `coord_w = 2.0, heat_w = 0.5`）。

### 3.5 模型权重文件（Checkpoint）约定

- `train.py` 保存的是 `model.state_dict()`（`epoch_XXX.pt`、`last.pt`、`best.pt`）。
- `infer_testing.load_model` 兼容裸 `state_dict` 以及 `{"state_dict": ...}` 包装格式，并使用 `weights_only=True` 加载。

---

## 4. 推理输出与计分接口（`infer_testing.py`, `phira_score.py`）

### 4.1 推理输出 JSONL 格式（如 `pred.jsonl`）

逐帧写入视频的全部帧（包括无动作的空帧 `"events": []`）：

```json
{"frame": 0, "events": [{"slot": 0, "phase": "down", "x": -0.8108, "y": -0.5998, "px": 30.3, "py": 36.0, "score": 0.4926}, {"slot": 1, "phase": "down", "x": -0.7384, "y": -0.6134, "px": 41.9, "py": 34.8, "score": 0.4665}]}
{"frame": 1, "events": []}
```

- 仅保留预测类别 `argmax(logits, dim=-1) != TYPE_IDLE` 的槽位，并按 `(x, y, phase)` 排序输出。
- `events` 字段定义：
  - `slot` (`int`)：原始槽位编号 `0 ~ 5`（保留排序前模型槽位下标）。
  - `phase` (`str`)：`"down"` / `"hold"` / `"flick"`。
  - `x`, `y` (`float`)：归一化坐标，保留 4 位小数。
  - `px`, `py` (`float`)：`320×180` 像素坐标，保留 1 位小数。
  - `score` (`float`)：`softmax(logits)` 中对应预测类别的概率，保留 4 位小数。

### 4.2 逐帧转音符起点（`predict_notes`）

对每个槽位分别维护上一帧预测动作 `old`（初始为 `TYPE_IDLE`），按状态转移识别音符起点：

- `TYPE_DOWN`：只要 `old != TYPE_DOWN`，触发一次 `tap` 起点（包括 `TYPE_HOLD -> TYPE_DOWN`）。
- `TYPE_HOLD`：仅当 `old not in (TYPE_HOLD, TYPE_DOWN)` 时，触发一次 `hold` 起点（正常 `down -> hold` 不重复计为新音符）。
- `TYPE_FLICK`：只要 `old != TYPE_FLICK`，触发一次 `flick` 起点。
- `TYPE_IDLE`：不触发。

### 4.3 音符匹配与 Phira 计分约定（`match_notes`, `score_matches`, `phira_score.py`）

- **匹配条件**：
  - 时间差 `|pred.frame - gt.frame| / fps <= 0.22s`（`MATCH_WINDOW`）。
  - 横坐标差 `|pred.x - gt.x| <= 0.25`（`MATCH_X`）。
  - 类别约束：`flick` 仅与 `flick` 匹配；`tap`/`hold` 不与 `flick` 匹配。
  - 代价函数最小优先：`dt + 0.05 * dx`。多出的未匹配预测音符不扣分。
- **判定窗口**（`offset = (pred.frame - gt.frame) / fps`，`dt = -offset / speed`；仅打晚 `offset > 0` 即 `dt < 0` 时应用 `dt = min(dt + 0.07, 0.0)` 补偿，再以 `abs(dt)` 比较）：
  - `Perfect`: `<= 0.08s`
  - `Good`: `<= 0.16s`
  - `Bad`: `<= 0.22s`
  - `Miss`: `> 0.22s` 或无匹配预测
- **音符类型裁定差异**：
  - `tap`：支持 `Perfect / Good / Bad / Miss`。
  - `hold` 头部：仅给 `Perfect / Good / Miss`（原 `Bad` 计为 `Miss`）。
  - `flick`：仅给 `Perfect / Miss`（原 `Perfect / Good` 均计为 `Perfect`，其余计为 `Miss`）。
- **总分计算**：
  - `accuracy = (Perfect + Good * 0.65) / num_notes`
  - `score = floor((0.9 * accuracy + 0.1 * max_combo / num_notes) * 1_000_000 + 0.5)`（全 `Perfect` 直接给 `1_000_000`）。
