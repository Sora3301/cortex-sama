"""
train.py —— 损失函数、训练/验证循环与程序入口

本文件需要实现的内容：
1. compute_loss(logits, coords, type_label, coord_label, coord_w=2.0, class_weights=None) —— 计算混合损失：
    - 动作分类损失 type_loss:
        使用 F.cross_entropy(logits.reshape(-1, n_types), type_label.reshape(-1), weight=class_weights)
    - 坐标回归损失 coord_loss:
        构造活跃掩码 active_mask = (type_label > 0)，仅对非空置槽位计算 masked MSE；
        若没有活跃槽位，则 coord_loss 置为 0
    - 返回总损失 loss = type_loss + coord_w * coord_loss（以及分项 loss 便于打印日志）

2. evaluate(model, val_loader, coord_w=2.0, class_weights=None, device="cpu") —— 验证集评估（可选但推荐）：
    - model.eval() + @torch.no_grad()
    - 遍历 val_loader，统计验证集平均 loss、分类准确率 (logits.argmax(-1) == type_label) 和活跃槽位坐标误差
    - 返回验证指标字典

3. train_chunks(model, train_loader, val_loader=None, ...) —— 核心训练循环：
    - 将 model 和 class_weights 移至 device，初始化 AdamW 优化器（及可选的学习率调度器 / GradScaler）
    - 外层循环遍历 range(1, epochs + 1)：
        a) model.train()
        b) 内层循环遍历 train_loader 取出 (warmup, x, type_label, coord_label) 并移至 device
        c) 前向传播: logits, coords, _ = model(x, warmup=warmup)
        d) 计算损失: loss = compute_loss(...)
        e) 反向传播与参数更新: opt.zero_grad() -> loss.backward() -> opt.step()
        f) 在 GPU 上累加 total_type_loss / total_coord_loss，每隔 log_interval 步再转 Python 打印进度
        g) 每轮结束后（可选跑 evaluate 验证）保存模型权重 torch.save(..., "last.pt" / "best.pt")

4. main() —— 组装与启动入口：
    - 调用 dataset.py 中的 discover_recordings 和 build_dataset_index 准备训练/验证数据
    - 实例化 VideoChunkDataset 并用 DataLoader 包装成 train_loader 和 val_loader
    - 实例化 model.py 中的 Model()，调用 train_chunks 开始训练
"""

import torch
import torch.nn.functional as F
import torch.optim, torch.cuda
from torch.utils.data import DataLoader

import argparse
import csv
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config as C
import model as M
import dataset as D

from config import Action_type as Action_type

def make_gaussian_heatmap(
    coord_label: torch.Tensor,
    out_size: tuple[int, int],
    sigma: float = C.heat_sigma,
) -> torch.Tensor:
    """把归一化坐标 (..., 2) 转成 (..., H, W) 归一化高斯概率分布。"""
    H, W = out_size
    device = coord_label.device
    dtype = coord_label.dtype

    xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) / W * 2 - 1
    ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H * 2 - 1
    prefix = (1,) * (coord_label.dim() - 1)
    dx = (xs.view(*prefix, 1, W) - coord_label[..., 0:1].unsqueeze(-1)) * (W * 0.5)
    dy = (ys.view(*prefix, H, 1) - coord_label[..., 1:2].unsqueeze(-1)) * (H * 0.5)
    dist2 = dx.pow(2) + dy.pow(2)
    log_target = F.log_softmax(-dist2.flatten(-2) / (2.0 * sigma * sigma), dim=-1)
    return log_target.exp().view(*coord_label.shape[:-1], H, W)


def resolve_amp(
    device: str,
    use_amp: bool = C.use_amp,
    amp_dtype: str = C.amp_dtype,
) -> tuple[bool, torch.dtype]:
    """解析混合精度配置，返回 (是否启用 AMP, autocast dtype)。"""
    if not use_amp or not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False, torch.float32
    mode = amp_dtype.lower().strip()
    if mode in ("fp32", "float32", "off", "none"):
        return False, torch.float32
    if mode == "auto":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        return True, torch.float16
    if mode in ("bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        print("warning: 当前 GPU 不支持 bf16，自动回退到 fp16")
        return True, torch.float16
    if mode in ("fp16", "float16"):
        return True, torch.float16
    raise ValueError(f"不支持的 amp_dtype: {amp_dtype}")


# 损失函数
# 如果id持续绑定槽位，可能需要匹配手指的编号（未实现）
def compute_loss(
    logits: torch.Tensor,
    coords: torch.Tensor,
    type_label: torch.Tensor,
    coord_label: torch.Tensor,
    coord_w: float = C.coord_w,
    class_weights: torch.Tensor | None = None,
    heat: torch.Tensor | None = None,
    heat_w: float = C.heat_w,
    heat_sigma: float = C.heat_sigma,
    type_w: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # 损失项统一在 fp32 下计算，避免混合精度下交叉熵与 KL 散度精度损失/溢出
    coords = coords.float()
    if type_w > 0.0:
        logits = logits.float()
        n_types = logits.size(-1)
        type_loss = F.cross_entropy(
            logits.reshape(-1, n_types),
            type_label.reshape(-1),
            weight=class_weights,
        )
    else:
        type_loss = coords.new_zeros(())

    active_mask = type_label > Action_type.TYPE_IDLE.value
    mask = active_mask.unsqueeze(-1)
    diff = torch.where(mask, coords - coord_label, torch.zeros_like(coords))
    coord_num = active_mask.sum()
    coord_loss = diff.pow(2).sum() / (2 * coord_num).clamp(min=1)

    if heat is not None and heat_w > 0:
        heat = heat.float()
        target_prob = make_gaussian_heatmap(
            coord_label, heat.shape[-2:], sigma=heat_sigma
        )
        log_pred = F.log_softmax(heat.flatten(-2), dim=-1)
        kl = F.kl_div(
            log_pred, target_prob.flatten(-2), reduction="none"
        ).sum(dim=-1)
        heat_loss = (kl * active_mask).sum() / coord_num.clamp(min=1)
    else:
        heat_loss = coords.new_zeros(())

    loss = type_w * type_loss + coord_w * coord_loss + heat_w * heat_loss
    return loss, type_loss, coord_loss, heat_loss, coord_num

def _prepare_video_tensor(
    t: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """将 GPU 上的视频批张量统一转成 (B, T, 3, H, W) ∈ [0, 1]。

    兼容两种输入格式：
      - 4 维 (B, T, H*3//2, W) uint8：raw YUV420p，直接在 GPU 上转 RGB+CHW；
      - 5 维 (B, T, 3, H, W) uint8/float32：标准 RGB CHW。
    """
    if t.dim() == 4:
        return D.yuv420p_to_rgb_chw(t, out_dtype=out_dtype)
    if t.dtype == torch.uint8:
        return t.to(dtype=out_dtype).div_(255.0)
    return t


@torch.no_grad()
def _apply_video_jitter(
    warmup: torch.Tensor,
    x: torch.Tensor,
    frame_dup_prob: float = 0.0,
    color_jitter: float = 0.0,
    noise_std: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """训练期 GPU 端实机画面抖动增强（仅作用于输入视频帧，不修改标签）。

    - frame_dup_prob: 按帧随机重复上一帧（禁止连续双重复，模拟 KWin 异步截屏卡顿 1 帧后追上）
    - color_jitter:   每样本一致的亮度/通道增益与微偏移（模拟全范围 sRGB 与 H.264 压缩色差）
    - noise_std:      轻量像素高斯噪声（模拟盒式缩放与编码伪影）
    """
    if frame_dup_prob <= 0.0 and color_jitter <= 0.0 and noise_std <= 0.0:
        return warmup, x

    B = x.size(0)
    W = warmup.size(1)
    T = x.size(1)
    device = x.device
    dtype = x.dtype

    if frame_dup_prob > 0.0 and (W + T) > 1:
        frames = torch.cat([warmup, x], dim=1) if W > 0 else x
        L = W + T
        dup = torch.rand((B, L), device=device) < frame_dup_prob
        dup[:, 0] = False
        # 禁止连续两帧都重复，确保最多卡住 1 帧、不漂移时间轴
        prev_dup = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=device), dup[:, :-1]], dim=1
        )
        dup = dup & ~prev_dup
        base_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        src_idx = base_idx - dup.long()
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, L)
        frames = frames[batch_idx, src_idx]
        if W > 0:
            warmup = frames[:, :W]
            x = frames[:, W:]
        else:
            x = frames

    if color_jitter > 0.0:
        s = float(color_jitter)
        bright = torch.empty((B, 1, 1, 1, 1), device=device, dtype=torch.float32).uniform_(
            1.0 - s, 1.0 + s
        )
        ch_gain = torch.empty((B, 1, 3, 1, 1), device=device, dtype=torch.float32).uniform_(
            1.0 - 0.5 * s, 1.0 + 0.5 * s
        )
        gain = (bright * ch_gain).to(dtype)
        bias_lim = min(0.05, s * 0.35)
        bias = (
            torch.empty((B, 1, 1, 1, 1), device=device, dtype=torch.float32)
            .uniform_(-bias_lim, bias_lim)
            .to(dtype)
        )
        if W > 0:
            warmup = warmup.mul(gain).add_(bias).clamp_(0.0, 1.0)
        x = x.mul(gain).add_(bias).clamp_(0.0, 1.0)

    if noise_std > 0.0:
        if W > 0:
            noise_w = torch.empty_like(warmup).normal_(0.0, noise_std)
            warmup = warmup.add(noise_w).clamp_(0.0, 1.0)
            del noise_w
        noise_x = torch.empty_like(x).normal_(0.0, noise_std)
        x = x.add(noise_x).clamp_(0.0, 1.0)
        del noise_x

    return warmup, x


@torch.no_grad()
def evaluate(
    model: M.Model,
    val_loader: DataLoader[Any],
    coord_w: float = 2.0,
    device: str = C.device,
    class_weights: torch.Tensor | None = None,
    heat_w: float = C.heat_w,
    heat_sigma: float = C.heat_sigma,
    use_amp: bool = C.use_amp,
    amp_dtype: str = C.amp_dtype,
    stage: str = "full",
) -> dict[str, Any]:
    if class_weights is None:
        class_weights = torch.tensor(
            C.class_weight, dtype=torch.float32, device=device
        )
    amp_on, autocast_dtype = resolve_amp(device, use_amp, amp_dtype)
    is_pretrain = stage == "pretrain"
    eval_type_w = 0.0 if is_pretrain else 1.0
    n_types = model.head.n_types

    model.eval()
    total_type_loss = torch.zeros((), device=device)
    total_coord_loss = torch.zeros((), device=device)
    total_heat_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_slots = 0
    cls_tp = torch.zeros(n_types, dtype=torch.long, device=device)
    cls_gt = torch.zeros(n_types, dtype=torch.long, device=device)
    total_coord_err = torch.zeros((), device=device)
    total_active_coords = torch.zeros((), dtype=torch.long, device=device)
    epoch_size = 0
    total_coord_num = torch.zeros((), dtype=torch.long, device=device)
    for warmup, x, type_label, coord_label in val_loader:
        in_dtype = autocast_dtype if amp_on else torch.float32
        warmup = _prepare_video_tensor(warmup.to(device, non_blocking=True), out_dtype=in_dtype)
        x = _prepare_video_tensor(x.to(device, non_blocking=True), out_dtype=in_dtype)
        type_label = type_label.to(device, non_blocking=True)
        coord_label = coord_label.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=amp_on):
            logits, coords, h, _, heat = model(x, warmup, return_heat=True)
        loss, type_loss, coord_loss, heat_loss, coord_num = compute_loss(
            logits, coords, type_label, coord_label, coord_w, class_weights,
            heat=heat, heat_w=heat_w, heat_sigma=heat_sigma, type_w=eval_type_w,
        )

        bs = x.size(0) # batch_size可能不同，每个样本帧数必定相同
        total_type_loss += type_loss.detach() * bs
        total_coord_loss += coord_loss.detach() * coord_num
        total_heat_loss += heat_loss.detach() * coord_num
        epoch_size += bs
        total_coord_num += coord_num

        if not is_pretrain:
            preds = logits.argmax(-1)
            total_correct += (preds == type_label).sum()
            total_slots += type_label.numel()
            flat_y = type_label.reshape(-1)
            flat_p = preds.reshape(-1)
            cls_gt += torch.bincount(flat_y, minlength=n_types)[:n_types]
            cls_tp += torch.bincount(flat_y[flat_p == flat_y], minlength=n_types)[:n_types]

        active_mask = type_label > Action_type.TYPE_IDLE.value
        mask = active_mask.unsqueeze(-1)
        coord_err = torch.where(
            mask, (coords.float() - coord_label).abs(), torch.zeros_like(coords, dtype=torch.float32)
        )
        total_coord_err += coord_err.sum()
        total_active_coords += coord_num * coords.size(-1)

    type_loss_t = total_type_loss / max(1, epoch_size)
    coord_loss_t = total_coord_loss / total_coord_num.clamp(min=1)
    heat_loss_t = total_heat_loss / total_coord_num.clamp(min=1)
    loc_loss_t = coord_w * coord_loss_t + heat_w * heat_loss_t
    loss_t = eval_type_w * type_loss_t + loc_loss_t
    acc_t = total_correct / total_slots if total_slots else total_correct * 0.0
    coord_mae_t = total_coord_err / total_active_coords.clamp(min=1)
    loss, type_loss, coord_loss, heat_loss, loc_loss, acc, coord_mae = torch.stack(
        [loss_t, type_loss_t, coord_loss_t, heat_loss_t, loc_loss_t, acc_t, coord_mae_t]
    ).tolist()

    if is_pretrain:
        monitor_name = "val_loc_loss"
        monitor_loss = loc_loss
    elif stage == "finetune":
        monitor_name = "val_type_loss"
        monitor_loss = type_loss
    else:
        monitor_name = "val_loss"
        monitor_loss = loss

    recall_str = ""
    if not is_pretrain:
        tp_list = cls_tp.tolist()
        gt_list = cls_gt.tolist()
        parts = []
        labels_short = {
            Action_type.TYPE_DOWN.value: "D",
            Action_type.TYPE_HOLD.value: "H",
            Action_type.TYPE_FLICK.value: "F",
            Action_type.TYPE_DRAG.value: "Dr",
        }
        for c_id, tag in labels_short.items():
            if c_id < n_types:
                rec = tp_list[c_id] / gt_list[c_id] if gt_list[c_id] > 0 else 0.0
                parts.append(f"{tag}={rec:.3f}")
        recall_str = f" | recall({','.join(parts)})"

    metrics: dict[str, Any] = {
        "loss": loss,
        "type_loss": type_loss,
        "coord_loss": coord_loss,
        "heat_loss": heat_loss,
        "loc_loss": loc_loss,
        "monitor_loss": monitor_loss,
        "monitor_name": monitor_name,
        "acc": acc,
        "coord_mae": coord_mae,
    }
    print(
        f" evaluate:"
        f" {monitor_name}={monitor_loss:.4f}"
        f" (total={loss:.4f} type={type_loss:.4f} coord={coord_loss:.4f} heat={heat_loss:.4f})"
        f" acc={acc:.4f} coord_mae={coord_mae:.4f}{recall_str}"
    )
    return metrics


def _atomic_save(obj: Any, path: Path) -> None:
    """原子写盘，避免保存过程中断导致 checkpoint 损坏。"""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _resolve_resume_path(resume: str | Path | None, save_path: Path) -> Path | None:
    if resume is None:
        return None
    raw = str(resume).strip()
    if not raw:
        return None
    if raw.lower() == "auto":
        for name in ("last_state.pt", "last.pt"):
            cand = save_path / name
            if cand.is_file():
                return cand
        return None
    p = Path(raw)
    if not p.is_file():
        raise FileNotFoundError(f"未找到续训 checkpoint: {p}")
    return p


def _infer_epoch_from_name(path: Path) -> int | None:
    m = re.fullmatch(r"epoch_(\d+)", path.stem)
    return int(m.group(1)) if m else None


def _read_log_progress(log_file: Path, stage: str = "full") -> tuple[int, float]:
    """从已有 train_log.csv 读取最后已完成 epoch 与历史最优监控指标。"""
    last_epoch = 0
    best_val = float("inf")
    if not log_file.is_file() or log_file.stat().st_size == 0:
        return last_epoch, best_val
    monitor_col = "val_type_loss" if stage == "finetune" else "val_loss"
    with log_file.open("r", encoding="utf-8", newline="") as rf:
        reader = csv.DictReader(rf)
        for row in reader:
            try:
                ep = int(row.get("epoch") or 0)
                last_epoch = max(last_epoch, ep)
            except ValueError:
                pass
            val_str = row.get(monitor_col) or row.get("val_loss")
            if val_str:
                try:
                    best_val = min(best_val, float(val_str))
                except ValueError:
                    pass
    return last_epoch, best_val


def _load_checkpoint_file(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _infer_ckpt_stage(ckpt: Any, ckpt_path: Path) -> str | None:
    """推断 checkpoint 所属阶段（'pretrain' / 'full' / 'finetune' / None）。"""
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        if ckpt.get("stage") in M.Model.VALID_STAGES:
            return str(ckpt["stage"])
        if "finetune_type_head" in ckpt:
            return "finetune" if ckpt["finetune_type_head"] else "full"
        return "full"
    # 裸 state_dict：尝试读取同目录 last_state.pt 的 stage 元数据
    sibling = ckpt_path.parent / "last_state.pt"
    if sibling.is_file() and sibling.resolve() != ckpt_path.resolve():
        try:
            sib = _load_checkpoint_file(sibling)
            if isinstance(sib, dict):
                if sib.get("stage") in M.Model.VALID_STAGES:
                    return str(sib["stage"])
                if "finetune_type_head" in sib:
                    return "finetune" if sib["finetune_type_head"] else "full"
        except Exception:
            pass
    return None


def _load_model_state_compat(
    model: M.Model,
    model_state: dict[str, torch.Tensor],
) -> bool:
    """加载模型权重；支持从旧版 4 分类权重平滑扩展到 5 分类（新增 TYPE_DRAG）。

    若发生分类头维度扩展（4 -> 5），返回 True（调用方应重置优化器）。
    """
    w_key = "head.type_head.weight"
    b_key = "head.type_head.bias"
    cur_n = model.head.n_types
    old_w = model_state.get(w_key)
    old_b = model_state.get(b_key)

    if (
        old_w is not None
        and old_b is not None
        and old_w.shape[0] == 4
        and cur_n == 5
        and old_w.shape[1] == model.head.type_head.weight.shape[1]
    ):
        adapted = dict(model_state)
        new_w = torch.empty((5, old_w.shape[1]), dtype=old_w.dtype)
        new_b = torch.empty((5,), dtype=old_b.dtype)
        new_w[:4] = old_w
        new_b[:4] = old_b
        # 旧 4 分类中 drag 归类在 TYPE_DOWN，用 TYPE_DOWN 权重热启动 TYPE_DRAG
        new_w[Action_type.TYPE_DRAG.value] = old_w[Action_type.TYPE_DOWN.value]
        new_b[Action_type.TYPE_DRAG.value] = old_b[Action_type.TYPE_DOWN.value]
        adapted[w_key] = new_w
        adapted[b_key] = new_b
        model.load_state_dict(adapted, strict=True)
        print(
            "  note: 检测到旧版 4 分类权重，已自动将 head.type_head 扩展为 5 分类"
            "（TYPE_DRAG 使用 TYPE_DOWN 权重热启动）。"
        )
        return True

    model.load_state_dict(model_state, strict=True)
    return False


def train_chunks(
    model: M.Model,
    train_loader: DataLoader[Any],       # 训练集数据加载器
    val_loader: DataLoader[Any] | None = None,  # 验证集数据加载器（可选）
    epochs: int = 20,
    lr: float = 1e-3,
    lr_min_ratio: float = 0.05,   # 余弦退火终点 lr = lr * lr_min_ratio
    coord_w: float = C.coord_w,
    heat_w: float = C.heat_w,
    heat_sigma: float = C.heat_sigma,
    device: str = C.device,
    save_dir: str = C.save_dir,
    log_interval: int = 20,
    use_amp: bool = C.use_amp,
    amp_dtype: str = C.amp_dtype,
    grad_clip: float = C.grad_clip,
    warmup_steps: int = C.warmup_steps,
    resume: str | Path | None = C.resume,
    start_epoch_override: int | None = None,
    reset_optim: bool = False,
    stage: str = C.train_stage,
    finetune_type_head: bool = C.finetune_type_head,
    jitter_frame_dup: float = C.jitter_frame_dup,
    jitter_color: float = C.jitter_color,
    jitter_noise: float = C.jitter_noise,
    patience: int = C.early_stop_patience,
    min_delta: float = C.early_stop_min_delta,
) -> Path:
    if finetune_type_head and stage == "full":
        stage = "finetune"
    if stage not in M.Model.VALID_STAGES:
        raise ValueError(f"train_chunks 不支持的 stage: {stage!r}，可选: {M.Model.VALID_STAGES}")
    is_pretrain = stage == "pretrain"
    is_finetune = stage == "finetune"

    model.to(device)
    model.set_train_stage(stage)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable_tensors = len(trainable_params)
    n_trainable_elems = sum(p.numel() for p in trainable_params)
    n_total_elems = sum(p.numel() for p in model.parameters())

    amp_on, autocast_dtype = resolve_amp(device, use_amp, amp_dtype)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(amp_on and autocast_dtype == torch.float16)
    )
    stage_desc = {
        "pretrain": "pretrain (仅视觉+热力图定位分支，冻结并跳过 TypeHead)",
        "full": "full (全量联合训练)",
        "finetune": "finetune (后训练：冻结视觉+热力图，仅微调 TypeHead)",
    }[stage]
    print(
        f"  AMP: {'enabled' if amp_on else 'disabled'} "
        f"(dtype={autocast_dtype}, grad_scaler={scaler.is_enabled()}, "
        f"grad_clip={grad_clip}, warmup_steps={warmup_steps})"
    )
    print(
        f"  stage: {stage_desc} | n_types={model.head.n_types} "
        f"| trainable={n_trainable_tensors} tensors ({n_trainable_elems:,}/{n_total_elems:,} params)"
    )
    if patience > 0:
        if val_loader is None:
            print("  warning: 未提供 val_loader，早停将不会触发")
        else:
            print(f"  early_stop: patience={patience}, min_delta={min_delta:g}")
    else:
        print("  early_stop: disabled")
    if jitter_frame_dup > 0.0 or jitter_color > 0.0 or jitter_noise > 0.0:
        print(
            f"  jitter: frame_dup={jitter_frame_dup:.3f}, "
            f"color={jitter_color:.3f}, noise={jitter_noise:.4f}"
        )

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    # 余弦退火：lr 随 epoch 从 lr 平滑衰减到 lr * lr_min_ratio
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs), eta_min=lr * lr_min_ratio
    )
    if len(C.class_weight) != model.head.n_types:
        raise ValueError(
            f"config.class_weight 长度 ({len(C.class_weight)}) 与模型类别数 ({model.head.n_types}) 不一致"
        )
    class_weights = torch.tensor(
        C.class_weight, dtype=torch.float32, device=device
    )
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    log_file = save_path / "train_log.csv"
    log_header = [
        "epoch", "train_loss", "train_type_loss", "train_coord_loss", "train_heat_loss",
        "val_loss", "val_type_loss", "val_coord_loss", "val_heat_loss", "val_acc", "val_coord_mae",
        "is_best", "lr",
    ]

    start_epoch = 1
    best_val_loss = float("inf")
    early_stop_best = float("inf")
    best_epoch = 0
    no_improve_epochs = 0
    global_step = 0

    ckpt_path = _resolve_resume_path(resume, save_path)
    if is_finetune and ckpt_path is None:
        raise ValueError(
            "后训练 (--stage finetune / --finetune-type-head) 必须通过 --resume 指定已有权重（如 best.pt），不能冻结随机初始化的视觉主干。"
        )
    if ckpt_path is not None:
        ckpt = _load_checkpoint_file(ckpt_path)
        is_full_state = (
            isinstance(ckpt, dict)
            and "state_dict" in ckpt
            and ("optimizer" in ckpt or "epoch" in ckpt)
        )
        ckpt_stage = _infer_ckpt_stage(ckpt, ckpt_path)
        if is_pretrain and ckpt_stage != "pretrain":
            raise ValueError(
                f"禁止对已有训练好的 TypeHead（或未标记为 pretrain）的权重执行 --stage pretrain: "
                f"{ckpt_path} (detected_stage={ckpt_stage!r})。"
                "heatmap/视觉主干仅允许在预训练阶段单独训练，已有 TypeHead 后不可再单独修改视觉特征。"
            )

        model_state = (
            ckpt["state_dict"]
            if isinstance(ckpt, dict) and "state_dict" in ckpt
            else ckpt
        )
        head_expanded = _load_model_state_compat(model, model_state)

        # 跨阶段切换（如 pretrain -> full / full -> finetune）或分类头维度扩展时，自动重置优化器与轮数
        stage_changed = ckpt_stage is not None and ckpt_stage != stage
        eff_reset_optim = reset_optim or stage_changed or head_expanded
        if is_full_state and not reset_optim and stage_changed:
            print(
                f"  note: checkpoint 阶段 ({ckpt_stage}) 与当前阶段 ({stage}) 不同，已自动重置优化器、早停计数与轮数。"
            )

        log_last_epoch, log_best_val = _read_log_progress(log_file, stage=stage)
        if is_full_state and not eff_reset_optim:
            if "optimizer" in ckpt and ckpt["optimizer"] is not None:
                opt.load_state_dict(ckpt["optimizer"])
            if scaler.is_enabled() and ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            resumed_epoch = int(ckpt.get("epoch", 0))
            start_epoch = (
                start_epoch_override
                if start_epoch_override is not None
                else resumed_epoch + 1
            )
            global_step = int(ckpt.get("global_step", 0))
            best_val_loss = min(
                float(ckpt.get("best_val_loss", float("inf"))),
                log_best_val,
            )
            early_stop_best = float(ckpt.get("early_stop_best", best_val_loss))
            best_epoch = int(ckpt.get("best_epoch", 0))
            no_improve_epochs = int(ckpt.get("no_improve_epochs", 0))
            if "scheduler" in ckpt and ckpt["scheduler"] is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
                if epochs > scheduler.T_max:
                    scheduler.T_max = epochs
                    scheduler.eta_min = lr * lr_min_ratio
            print(
                f"  resumed full state: {ckpt_path} "
                f"(stage={stage}, done_epoch={resumed_epoch} -> next={start_epoch}/{epochs}, "
                f"global_step={global_step}, best_monitor={best_val_loss:.4f}, "
                f"no_improve={no_improve_epochs}/{patience}, lr={opt.param_groups[0]['lr']:.2e})"
            )
            if patience > 0 and ckpt.get("early_stopped", False) and no_improve_epochs >= patience:
                print(
                    f"  该阶段已于 epoch {resumed_epoch} 触发早停 "
                    f"(no_improve={no_improve_epochs} >= patience={patience})，跳过重复训练。"
                )
                best_p = save_path / "best.pt"
                return best_p if best_p.is_file() else (save_path / "last.pt")
        else:
            if eff_reset_optim:
                start_epoch = (
                    start_epoch_override if start_epoch_override is not None else 1
                )
                global_step = 0
                best_val_loss = log_best_val if start_epoch > 1 else float("inf")
                early_stop_best = best_val_loss
                best_epoch = 0
                no_improve_epochs = 0
            else:
                inferred = _infer_epoch_from_name(ckpt_path)
                if inferred is None and ckpt_path.name == "last.pt" and log_last_epoch > 0:
                    inferred = log_last_epoch
                start_epoch = (
                    start_epoch_override
                    if start_epoch_override is not None
                    else (inferred + 1 if inferred is not None else 1)
                )
                best_val_loss = log_best_val
                early_stop_best = best_val_loss
                if start_epoch > 1:
                    done_ep = start_epoch - 1
                    eta_min = lr * lr_min_ratio
                    progress = min(1.0, done_ep / max(1, epochs))
                    cur_lr = eta_min + (lr - eta_min) * 0.5 * (1.0 + math.cos(math.pi * progress))
                    scheduler.last_epoch = done_ep
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    global_step = max(warmup_steps, done_ep * len(train_loader))
            print(
                f"  resumed weights-only: {ckpt_path} "
                f"(ckpt_stage={ckpt_stage} -> stage={stage}, reset_optim={eff_reset_optim}, "
                f"start_epoch={start_epoch}/{epochs}, best_monitor={best_val_loss:.4f}, "
                f"lr={opt.param_groups[0]['lr']:.2e})"
            )
    elif resume and str(resume).strip().lower() == "auto":
        print(f"  resume=auto: {save_path} 中无已有 checkpoint，将从 Epoch 1 开始训练 ({stage})")

    if start_epoch > epochs:
        print(
            f"  已完成目标轮数 (start_epoch={start_epoch} > epochs={epochs})，"
            "如需继续请调大 --epochs。"
        )
        best_p = save_path / "best.pt"
        return best_p if best_p.is_file() else (save_path / "last.pt")

    if isinstance(train_loader.dataset, D.StreamingVideoChunkDataset) and start_epoch > 1:
        train_loader.dataset.set_epoch(start_epoch - 1)

    log_is_new = not log_file.exists() or log_file.stat().st_size == 0
    has_heat_cols = True
    if not log_is_new:
        with log_file.open("r", encoding="utf-8") as rf:
            first_line = rf.readline()
            has_heat_cols = "train_heat_loss" in first_line
    log_f = log_file.open("a", encoding="utf-8", newline="")
    writer = csv.writer(log_f)
    if log_is_new:
        writer.writerow(log_header)
    print(f"  training log: {log_file}")

    train_type_w = 0.0 if is_pretrain else 1.0
    train_coord_w = 0.0 if is_finetune else coord_w
    train_heat_w = 0.0 if is_finetune else heat_w
    checked_grads = False
    for i in range(start_epoch, epochs + 1):
        model.train()
        lr_now = opt.param_groups[0]["lr"]   # 本轮实际使用的学习率
        step_idx = 0
        total_type_loss = torch.zeros((), device=device)
        total_coord_loss = torch.zeros((), device=device)
        total_heat_loss = torch.zeros((), device=device)
        epoch_size = 0
        total_coord_num = torch.zeros((), dtype=torch.long, device=device)
        opt_stepped = False
        for warmup, x, type_label, coord_label in train_loader:
            step_idx += 1
            global_step += 1
            if warmup_steps > 0 and global_step <= warmup_steps:
                warm_lr = lr * (0.1 + 0.9 * (global_step / warmup_steps))
                for pg in opt.param_groups:
                    pg["lr"] = warm_lr
                lr_now = warm_lr

            in_dtype = autocast_dtype if amp_on else torch.float32
            warmup = _prepare_video_tensor(warmup.to(device, non_blocking=True), out_dtype=in_dtype)
            x = _prepare_video_tensor(x.to(device, non_blocking=True), out_dtype=in_dtype)
            warmup, x = _apply_video_jitter(
                warmup,
                x,
                frame_dup_prob=jitter_frame_dup,
                color_jitter=jitter_color,
                noise_std=jitter_noise,
            )
            type_label = type_label.to(device, non_blocking=True)
            coord_label = coord_label.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            # cache_enabled=False 防止旧版 PyTorch 在 warmup(no_grad) 与正式前向间复用无梯度权重缓存
            with torch.amp.autocast(
                "cuda", dtype=autocast_dtype, enabled=amp_on, cache_enabled=False
            ):
                logits, coords, h, _, heat = model(x, warmup, return_heat=True)
            loss, type_loss, coord_loss, heat_loss, coord_num = compute_loss(
                logits, coords, type_label, coord_label, train_coord_w, class_weights,
                heat=(None if is_finetune else heat),
                heat_w=train_heat_w,
                heat_sigma=heat_sigma,
                type_w=train_type_w,
            )

            scale_before = scaler.get_scale() if scaler.is_enabled() else 0.0
            scaler.scale(loss).backward()
            if not checked_grads and (is_finetune or coord_num.item() > 0):
                trainable = [
                    (name, p) for name, p in model.named_parameters() if p.requires_grad
                ]
                missing = [name for name, p in trainable if p.grad is None]
                if missing:
                    raise RuntimeError(
                        f"检测到 {len(missing)}/{len(trainable)} 个可训练参数无梯度"
                        f"（疑似 autocast 缓存或计算图断开）: {missing[:8]}"
                    )
                print(f"  grad check passed: {len(trainable)}/{len(trainable)} trainable params have gradients")
                checked_grads = True
            if grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
            scaler.step(opt)
            scaler.update()
            if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                opt_stepped = True

            bs = x.size(0) # batch_size可能不同，每个样本帧数必定相同
            total_type_loss += type_loss.detach() * bs
            total_coord_loss += coord_loss.detach() * coord_num
            total_heat_loss += heat_loss.detach() * coord_num
            total_coord_num += coord_num
            epoch_size += bs

            if log_interval > 0 and step_idx % log_interval == 0:
                avg_type_loss, avg_coord_loss, avg_heat_loss = torch.stack([
                    total_type_loss / max(1, epoch_size),
                    total_coord_loss / total_coord_num.clamp(min=1),
                    total_heat_loss / total_coord_num.clamp(min=1),
                ]).tolist()
                avg_loss = train_type_w * avg_type_loss + train_coord_w * avg_coord_loss + train_heat_w * avg_heat_loss
                print(
                    f"  [Epoch {i:03d} | Step {step_idx:04d}/{len(train_loader):04d}] "
                    f"  loss={avg_loss:.4f} type_loss={avg_type_loss:.4f} "
                    f"coord_loss={avg_coord_loss:.4f} heat_loss={avg_heat_loss:.4f}"
                )
        avg_type_loss, avg_coord_loss, avg_heat_loss = torch.stack([
            total_type_loss / max(1, epoch_size),
            total_coord_loss / total_coord_num.clamp(min=1),
            total_heat_loss / total_coord_num.clamp(min=1),
        ]).tolist()
        avg_loss = train_type_w * avg_type_loss + train_coord_w * avg_coord_loss + train_heat_w * avg_heat_loss
        print(
            f" [{stage} | Epoch {i:03d} / {epochs:03d}]"
            f" average_loss = {avg_loss:.4f} type_loss={avg_type_loss:.4f}"
            f" coord_loss={avg_coord_loss:.4f} heat_loss={avg_heat_loss:.4f}"
            f" lr={lr_now:.2e}"
        )
        if opt_stepped and global_step >= warmup_steps:
            scheduler.step()   # 本轮 opt.step 全部完成后更新学习率

        # 每轮保存权重快照（按 epoch 命名），last.pt 指向最新一轮；有验证集时另存 best.pt
        _atomic_save(model.state_dict(), save_path / f"epoch_{i:03d}.pt")
        _atomic_save(model.state_dict(), save_path / "last.pt")
        print(f"  saved epoch_{i:03d}.pt")
        metrics: dict[str, Any] | None = None
        is_best = False
        early_stopped = False
        if val_loader is not None:
            metrics = evaluate(
                model, val_loader, coord_w, device, class_weights,
                heat_w=heat_w, heat_sigma=heat_sigma,
                use_amp=use_amp, amp_dtype=amp_dtype,
                stage=stage,
            )
            monitor_loss = float(metrics["monitor_loss"])
            monitor_name = str(metrics["monitor_name"])
            if monitor_loss < best_val_loss:
                best_val_loss = monitor_loss
                best_epoch = i
                is_best = True
                _atomic_save(model.state_dict(), save_path / "best.pt")
                print(
                    f"  saved best: {save_path / 'best.pt'}"
                    f" ({monitor_name}={best_val_loss:.4f})"
                )
            if monitor_loss < early_stop_best - min_delta:
                early_stop_best = monitor_loss
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
                if patience > 0:
                    print(
                        f"  early_stop: 未达到 min_delta={min_delta:g} 提升 "
                        f"({no_improve_epochs}/{patience}, {monitor_name}={monitor_loss:.4f}, "
                        f"ref={early_stop_best:.4f}, best={best_val_loss:.4f} @ epoch {best_epoch})"
                    )
                    if no_improve_epochs >= patience:
                        early_stopped = True
            model.train()   # evaluate 内部切到了 eval，这里切回训练模式

        # 保存完整可续训状态（含优化器、调度器、Scaler、epoch、global_step、阶段、早停计数）
        _atomic_save(
            {
                "epoch": i,
                "total_epochs": epochs,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "early_stop_best": early_stop_best,
                "best_epoch": best_epoch,
                "no_improve_epochs": no_improve_epochs,
                "early_stopped": early_stopped,
                "state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "lead_frames": C.lead_frames,
                "n_types": model.head.n_types,
                "stage": stage,
                "finetune_type_head": is_finetune,
            },
            save_path / "last_state.pt",
        )

        # 每轮结束把 train/val 指标写入 CSV 日志
        row: list[object] = [i, avg_loss, avg_type_loss, avg_coord_loss]
        if has_heat_cols:
            row.append(avg_heat_loss)
        if metrics is not None:
            row += [metrics["loss"], metrics["type_loss"], metrics["coord_loss"]]
            if has_heat_cols:
                row.append(metrics["heat_loss"])
            row += [metrics["acc"], metrics["coord_mae"]]
        else:
            row += ["", "", "", "", "", ""] if has_heat_cols else ["", "", "", "", ""]
        row.append(int(is_best))
        row.append(lr_now)
        writer.writerow(row)
        log_f.flush()   # 每轮落盘，中断也不丢历史

        if early_stopped:
            print(
                f"  >>> Early stopping triggered at epoch {i}: "
                f"{metrics['monitor_name'] if metrics else 'val_loss'} 连续 {no_improve_epochs} 轮无提升 "
                f"(best={best_val_loss:.4f} @ epoch {best_epoch})。"
            )
            break

    log_f.close()
    best_p = save_path / "best.pt"
    return best_p if (val_loader is not None and best_p.is_file()) else (save_path / "last.pt")

@dataclass
class DataPair:
    label_name: str | None = None
    video_name: str | None = None
    num_frames: int | None = None
    max_slots: int | None = None


ChunkSet = tuple[list[str], list[int], list[list[D.Frame_teacher]]]


def find_maps() -> dict[int, DataPair]:
    dataPairList: dict[int, DataPair] = {}

    with (Path(C.label_path) / "manifest.json").open(encoding="utf-8") as F:
        manifest = json.load(F)
        info = {}
        for obj in manifest:
            info[obj["folder"]] = obj

    label_root = Path(C.label_path)
    for p in label_root.rglob("*.jsonl"):
        # 跳过 JupyterLab 自动生成的 .ipynb_checkpoints 等隐藏目录备份文件
        if any(part.startswith(".") for part in p.relative_to(label_root).parts):
            continue
        name = p.name
        if name.endswith("-checkpoint.jsonl"):
            continue
        i = name.rindex("_[") + len("_[")
        j = name.index("]-", i)
        pair = dataPairList.setdefault(int(name[i:j]), DataPair())
        pair.label_name = name

    video_root = Path(C.video_path)
    for p in video_root.rglob("*.mp4"):
        if any(part.startswith(".") for part in p.relative_to(video_root).parts):
            continue
        name = p.name
        i = name.rfind("[") + 1
        j = name.rfind("]")
        pair = dataPairList.setdefault(int(name[i:j]), DataPair())
        pair.video_name = name
        meta = info.get(Path(name).stem)
        if meta is not None:
            pair.num_frames = int(meta["num_frames"])
            pair.max_slots = int(meta["max_slots"])
    # 检查
    result = {
        key: pair
        for key, pair in dataPairList.items()
        if pair.label_name and 
        pair.video_name and pair.num_frames
    }
    print(f"找到 {len(result)} 个谱面")
    print(f"跳过 {len(dataPairList) - len(result)} 个缺少 label/video/manifest 的谱面")
    return result


def build_chunks(
    dataPairs: dict[int, DataPair],
    seed: int,
    m_train: int,
    n_val: int,
    lead_frames: int = C.lead_frames,
) -> tuple[ChunkSet, ChunkSet]:
    """遍历所有谱面：前 m_train 个进训练集，最后 n_val 个进验证集，其余跳过。"""
    items = sorted(dataPairs.items())
    total = len(items)

    train: ChunkSet = ([], [], [])
    val: ChunkSet = ([], [], [])
    rng_train = random.Random(seed)

    for idx, (_, item) in enumerate(items):
        is_train = idx < m_train
        if is_train:
            names, starts, labels = train
        elif idx >= total - n_val:
            names, starts, labels = val
        else:
            continue

        if item.video_name is None or item.label_name is None:
            continue
        frame_num = item.num_frames
        if frame_num is None or frame_num <= 0:
            print(f"跳过 {item.video_name}: manifest 缺少 num_frames")
            continue

        frame_label: list[D.Frame_teacher] = D.parse_finger_jsonl(
            str(Path(C.label_path) / item.label_name),
            frame_num,
        )

        last_start = frame_num - C.seq_len - lead_frames
        for frame in range(C.warmup_len, last_start + 1, C.seq_len):
            chunk_max_slot = D.count_max_slot(frame_label, frame + lead_frames)
            if chunk_max_slot > C.n_slot:
                continue
            if is_train and chunk_max_slot == 0 and rng_train.random() >= C.p_empty_chunk:
                continue
            names.append(item.video_name)
            starts.append(frame)
            labels.append(frame_label)
    return train, val

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cortex-Sama 模型训练（支持预训练 / 全量训练 / 后训练、早停与断点续训）"
    )
    p.add_argument(
        "--stage",
        choices=["pretrain", "full", "finetune", "all"],
        default=None,
        help=(
            "训练阶段："
            "pretrain=仅预训练视觉与热力图定位分支（冻结并跳过 TypeHead）；"
            "full=全量联合训练（可从 pretrain/best.pt 衔接）；"
            "finetune=后训练（冻结视觉与热力图，仅微调 TypeHead，默认开启抖动增强）；"
            "all=按 pretrain -> full -> finetune 顺序一键跑完三阶段"
        ),
    )
    p.add_argument(
        "--resume",
        default=C.resume,
        help="续训 checkpoint 路径；填 'auto' 自动从 <save-dir>/last_state.pt（或 last.pt）续训；留空从头训练",
    )
    p.add_argument("--epochs", type=int, default=None, help="最大训练轮数（留空按阶段取 config 默认值）")
    p.add_argument("--pretrain-epochs", type=int, default=C.pretrain_epochs, help="--stage all 时预训练最大轮数")
    p.add_argument("--full-epochs", type=int, default=C.epochs, help="--stage all 时全量训练最大轮数")
    p.add_argument("--finetune-epochs", type=int, default=C.finetune_epochs, help="--stage all 时后训练最大轮数")
    p.add_argument("--lr", type=float, default=None, help="初始学习率（留空按阶段取 config 默认值）")
    p.add_argument("--finetune-lr", type=float, default=C.finetune_lr, help="--stage all 时后训练学习率")
    p.add_argument("--warmup-steps", type=int, default=None, help="线性 LR 预热步数（留空按阶段取默认值）")
    p.add_argument("--batch-size", type=int, default=C.batch_size, help="批大小")
    p.add_argument("--save-dir", default=C.save_dir, help="checkpoint 保存目录")
    p.add_argument(
        "--patience",
        type=int,
        default=None,
        help="早停容忍轮数（<=0 表示关闭早停；留空按阶段取默认值：pretrain/full=5，finetune=3）",
    )
    p.add_argument(
        "--min-delta",
        type=float,
        default=C.early_stop_min_delta,
        help="早停判定“有提升”的最小验证损失降幅",
    )
    p.add_argument(
        "--start-epoch",
        type=int,
        default=None,
        help="手动指定续训起始 epoch（仅在从裸权重文件续训且需覆盖自动推断时使用）",
    )
    p.add_argument(
        "--reset-optim",
        action="store_true",
        help="仅加载模型权重，重置优化器/学习率调度器/轮数（适合从 best.pt 微调）",
    )
    p.add_argument(
        "--finetune-type-head",
        action="store_true",
        default=C.finetune_type_head,
        help="兼容旧参数，等价于 --stage finetune（冻结视觉与热力图，仅微调 TypeHead）",
    )
    jitter_grp = p.add_mutually_exclusive_group()
    jitter_grp.add_argument(
        "--jitter",
        action="store_true",
        help="开启实机画面抖动增强预设（frame_dup=0.10, color=0.08, noise=0.01）",
    )
    jitter_grp.add_argument(
        "--no-jitter",
        action="store_true",
        help="强制关闭实机画面抖动增强（finetune 阶段默认开启，可用此参数关闭）",
    )
    p.add_argument(
        "--jitter-frame-dup",
        type=float,
        default=None,
        help="单帧重复上一帧的概率（模拟 KWin 异步截屏抖动，如 0.10）",
    )
    p.add_argument(
        "--jitter-color",
        type=float,
        default=None,
        help="亮度与通道增益抖动幅度（如 0.08）",
    )
    p.add_argument(
        "--jitter-noise",
        type=float,
        default=None,
        help="输入帧高斯像素噪声标准差（如 0.01）",
    )
    return p.parse_args()


def _resolve_stage_jitter(
    args: argparse.Namespace,
    stage: str,
) -> tuple[float, float, float]:
    enable_preset = args.jitter or (stage == "finetune" and not args.no_jitter)
    if args.no_jitter:
        default_dup, default_col, default_noi = 0.0, 0.0, 0.0
    elif enable_preset:
        default_dup, default_col, default_noi = 0.10, 0.08, 0.01
    else:
        default_dup, default_col, default_noi = (
            C.jitter_frame_dup,
            C.jitter_color,
            C.jitter_noise,
        )
    return (
        default_dup if args.jitter_frame_dup is None else args.jitter_frame_dup,
        default_col if args.jitter_color is None else args.jitter_color,
        default_noi if args.jitter_noise is None else args.jitter_noise,
    )


def main() -> None:
    args = parse_args()
    if args.stage is not None:
        stage = args.stage
    elif args.finetune_type_head:
        stage = "finetune"
    else:
        stage = C.train_stage

    set_seed(C.seed)
    dataPairs: dict[int, DataPair] = find_maps()

    (train_names,
     train_starts,
     train_labels,
     ), (val_names,
         val_starts,
         val_labels,
         ) = build_chunks(
        dataPairs,
        seed=C.seed,
        m_train=C.n_train,
        n_val=C.n_val,
        lead_frames=C.lead_frames,
    )
    print(
        f"训练谱面/样本: {len(set(train_names))}/{len(train_starts)} | "
        f"验证谱面/样本: {len(set(val_names))}/{len(val_starts)} | "
        f"n_types={C.n_types} | lead_frames={C.lead_frames} | "
        f"stage={stage} | save_dir={args.save_dir} | resume={args.resume or 'none'}"
    )

    train_dataset = D.StreamingVideoChunkDataset(
        train_names,
        train_labels,
        train_starts,
        C.seq_len,
        C.warmup_len,
        lead_frames=C.lead_frames,
        shuffle=True,
        shuffle_buffer=C.shuffle_buffer,
        open_videos=C.open_videos,
        seed=C.seed,
    )
    val_dataset = D.StreamingVideoChunkDataset(
        val_names,
        val_labels,
        val_starts,
        C.seq_len,
        C.warmup_len,
        lead_frames=C.lead_frames,
        shuffle=False,
        shuffle_buffer=0,
        open_videos=1,
        seed=C.seed,
    )

    train_loader: DataLoader[Any] = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=C.num_threads,
        pin_memory=C.pin_memory,
        persistent_workers=C.num_threads > 0,
        prefetch_factor=2 if C.num_threads > 0 else None,
    )
    val_loader: DataLoader[Any] = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=C.num_threads,
        pin_memory=C.pin_memory,
        persistent_workers=C.num_threads > 0,
        prefetch_factor=2 if C.num_threads > 0 else None,
    )

    def _run_one(
        cur_stage: str,
        cur_save_dir: str | Path,
        cur_resume: str | Path | None,
        cur_epochs: int,
        cur_lr: float,
        cur_warmup: int,
        cur_patience: int,
        cur_reset_optim: bool,
    ) -> Path:
        j_dup, j_col, j_noi = _resolve_stage_jitter(args, cur_stage)
        print(
            f"\n========== Stage: {cur_stage} | save_dir={cur_save_dir} | "
            f"epochs={cur_epochs} | lr={cur_lr:.2e} | patience={cur_patience} | "
            f"jitter=({j_dup:.2f},{j_col:.2f},{j_noi:.3f}) =========="
        )
        model = M.Model(n_types=C.n_types)
        return train_chunks(
            model,
            train_loader,
            val_loader,
            epochs=cur_epochs,
            lr=cur_lr,
            coord_w=C.coord_w,
            heat_w=C.heat_w,
            heat_sigma=C.heat_sigma,
            device=C.device,
            save_dir=str(cur_save_dir),
            log_interval=C.log_interval,
            use_amp=C.use_amp,
            amp_dtype=C.amp_dtype,
            grad_clip=C.grad_clip,
            warmup_steps=cur_warmup,
            resume=cur_resume,
            start_epoch_override=args.start_epoch,
            reset_optim=cur_reset_optim,
            stage=cur_stage,
            jitter_frame_dup=j_dup,
            jitter_color=j_col,
            jitter_noise=j_noi,
            patience=cur_patience,
            min_delta=args.min_delta,
        )

    if stage == "all":
        root = Path(args.save_dir)
        auto_resume = str(args.resume).strip().lower() == "auto"

        # 1. Pretrain: 视觉主干 + 热力图定位
        pre_dir = root / "pretrain"
        pre_resume: str | Path | None = "auto" if auto_resume else (args.resume or None)
        pre_best = _run_one(
            "pretrain",
            pre_dir,
            pre_resume,
            cur_epochs=args.pretrain_epochs,
            cur_lr=args.lr if args.lr is not None else C.pretrain_lr,
            cur_warmup=args.warmup_steps if args.warmup_steps is not None else C.warmup_steps,
            cur_patience=args.patience if args.patience is not None else C.early_stop_patience,
            cur_reset_optim=args.reset_optim,
        )

        # 2. Full: 从 pretrain 最优权重衔接全量联合训练
        full_dir = root / "full"
        full_has_state = (full_dir / "last_state.pt").is_file() or (full_dir / "last.pt").is_file()
        full_resume: str | Path = "auto" if (auto_resume and full_has_state) else pre_best
        full_best = _run_one(
            "full",
            full_dir,
            full_resume,
            cur_epochs=args.full_epochs,
            cur_lr=args.lr if args.lr is not None else C.lr,
            cur_warmup=args.warmup_steps if args.warmup_steps is not None else C.warmup_steps,
            cur_patience=args.patience if args.patience is not None else C.early_stop_patience,
            cur_reset_optim=not (auto_resume and full_has_state),
        )

        # 3. Finetune: 冻结视觉与热力图，开启抖动增强后训练 TypeHead
        ft_dir = root / "finetune"
        ft_has_state = (ft_dir / "last_state.pt").is_file() or (ft_dir / "last.pt").is_file()
        ft_resume: str | Path = "auto" if (auto_resume and ft_has_state) else full_best
        ft_best = _run_one(
            "finetune",
            ft_dir,
            ft_resume,
            cur_epochs=args.finetune_epochs,
            cur_lr=args.finetune_lr,
            cur_warmup=(
                args.warmup_steps if args.warmup_steps is not None else C.finetune_warmup_steps
            ),
            cur_patience=args.patience if args.patience is not None else C.finetune_patience,
            cur_reset_optim=not (auto_resume and ft_has_state),
        )
        print(f"\n三阶段训练全部完成！最终模型权重: {ft_best}")
        return

    default_epochs = {
        "pretrain": C.pretrain_epochs,
        "full": C.epochs,
        "finetune": C.finetune_epochs,
    }[stage]
    default_lr = {
        "pretrain": C.pretrain_lr,
        "full": C.lr,
        "finetune": C.finetune_lr,
    }[stage]
    default_warmup = C.finetune_warmup_steps if stage == "finetune" else C.warmup_steps
    default_patience = C.finetune_patience if stage == "finetune" else C.early_stop_patience

    final_ckpt = _run_one(
        stage,
        args.save_dir,
        args.resume,
        cur_epochs=args.epochs if args.epochs is not None else default_epochs,
        cur_lr=args.lr if args.lr is not None else default_lr,
        cur_warmup=args.warmup_steps if args.warmup_steps is not None else default_warmup,
        cur_patience=args.patience if args.patience is not None else default_patience,
        cur_reset_optim=args.reset_optim,
    )
    print(f"\n训练完成 ({stage})！最优权重: {final_ckpt}")
    return

if __name__ == "__main__":
    main()
