#  常量
from enum import IntEnum

# 路径
label_path = "../map-set-labels"
video_path = "../map-set-video2"

n_slot: int = 6
# 槽位动作类别定义 (n_types = 5)
class Action_type(IntEnum):
    TYPE_IDLE = 0   # 空置
    TYPE_DOWN = 1   # 新按下 (click / hold 起始帧)
    TYPE_HOLD = 2   # 持续按住或移动 (hold 后续帧)
    TYPE_FLICK = 3  # 划动音符起始帧 (flick)
    TYPE_DRAG = 4   # 接龙音符 (drag)

n_types: int = len(Action_type)

coord_w: float = 2.0                                      # coord_loss 相对 type_loss 的权重
heat_w: float = 0.5                                       # 高斯热力图 KL 损失权重
heat_sigma: float = 1.2                                   # 高斯热力图标准差（按热图网格单元计）
class_weight: list[float] = [0.1, 1.0, 1.0, 4.0, 1.5]     # 五种动作的权重: IDLE / DOWN / HOLD / FLICK / DRAG
lr = 1e-3
pretrain_lr: float = 1e-3       # 预训练阶段默认学习率
finetune_lr: float = 3e-4       # 后训练（微调 TypeHead）默认学习率
grad_clip: float = 1.0          # 梯度裁剪上限，防止开局梯度尖峰
warmup_steps: int = 300         # 前 N 步线性 LR 预热 (0.1*lr -> lr)
finetune_warmup_steps: int = 100  # 后训练默认 LR 预热步数

num_threads: int = 14
batch_size: int = 48     # cpu视频解码
shuffle_buffer: int = 64 # 每个 worker 内的随机打乱缓冲池大小（chunk 数，yuv420p 每 chunk 约 4.15MB）
open_videos: int = 6     # 每个 worker 同时交错顺序解码的视频流数（保证跨谱面混洗多样性）
device = "cuda"
pin_memory: bool = True
use_amp: bool = True            # 混合精度训练（仅 CUDA 生效）
amp_dtype: str = "auto"         # "auto"(支持 bf16 优先 bf16，否则 fp16) / "bf16" / "fp16"

save_dir: str = "checkpoints/lead2"
resume: str = ""                # 续训路径："" 从头训 / "auto" 自动从 save_dir/last_state.pt(或 last.pt) 续训 / 具体 .pt 路径
train_stage: str = "full"       # 训练阶段："pretrain"(预训练视觉+热力图) / "full"(全量联合) / "finetune"(后训练 TypeHead) / "all"(三阶段串联)
finetune_type_head: bool = False  # 兼容旧开关，等价于 train_stage = "finetune"

# 早停配置（patience <= 0 表示关闭早停）
early_stop_patience: int = 5    # pretrain / full 阶段验证集无提升最大容忍轮数
finetune_patience: int = 3      # finetune 后训练阶段验证集无提升最大容忍轮数
early_stop_min_delta: float = 1e-4  # 认定为“有提升”的最小验证损失下降幅度

# 实机数据抖动增强（仅训练阶段生效，模拟 KWin 异步截屏帧抖动与色彩/压缩差异；0 表示关闭）
jitter_frame_dup: float = 0.0   # 单帧重复上一帧概率（如 0.10）
jitter_color: float = 0.0       # 亮度/通道增益抖动幅度（如 0.08）
jitter_noise: float = 0.0       # 像素高斯噪声标准差（如 0.01）

seq_len: int = 32
warmup_len: int = 16
lead_frames: int = 2     # 标签前移帧数：用第 t 帧画面预测第 t + lead_frames 帧标签，避免 AUTOPLAY 打击特效泄漏

p_empty_chunk = 0.1 # 训练保留空chunk的概率

n_train = 800
n_val = 160
log_interval=20
pretrain_epochs: int = 15       # 预训练阶段默认最大轮数
epochs = 20                     # 全量训练阶段默认最大轮数
finetune_epochs: int = 10       # 后训练阶段默认最大轮数

seed = 20261118