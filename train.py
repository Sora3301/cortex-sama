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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # 损失项统一在 fp32 下计算，避免混合精度下交叉熵与 KL 散度精度损失/溢出
    logits = logits.float()
    coords = coords.float()
    n_types = logits.size(-1)
    type_loss = F.cross_entropy(
        logits.reshape(-1, n_types),
        type_label.reshape(-1),
        weight = class_weights
    )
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

    loss = type_loss + coord_w * coord_loss + heat_w * heat_loss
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
) -> dict[str, float]:
    if class_weights is None:
        class_weights = torch.tensor(
            C.class_weight, dtype=torch.float32, device=device
        )
    amp_on, autocast_dtype = resolve_amp(device, use_amp, amp_dtype)
    model.eval()
    total_type_loss = torch.zeros((), device=device)
    total_coord_loss = torch.zeros((), device=device)
    total_heat_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_slots = 0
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
            heat=heat, heat_w=heat_w, heat_sigma=heat_sigma,
        )

        bs = x.size(0) # batch_size可能不同，每个样本帧数必定相同
        total_type_loss += type_loss.detach() * bs
        total_coord_loss += coord_loss.detach() * coord_num
        total_heat_loss += heat_loss.detach() * coord_num
        epoch_size += bs
        total_coord_num += coord_num

        total_correct += (logits.argmax(-1) == type_label).sum()
        total_slots += type_label.numel()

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
    loss_t = type_loss_t + coord_w * coord_loss_t + heat_w * heat_loss_t
    acc_t = total_correct / total_slots if total_slots else total_correct * 0.0
    coord_mae_t = total_coord_err / total_active_coords.clamp(min=1)
    loss, type_loss, coord_loss, heat_loss, acc, coord_mae = torch.stack(
        [loss_t, type_loss_t, coord_loss_t, heat_loss_t, acc_t, coord_mae_t]
    ).tolist()
    metrics = {
        "loss": loss,
        "type_loss": type_loss,
        "coord_loss": coord_loss,
        "heat_loss": heat_loss,
        "acc": acc,
        "coord_mae": coord_mae,
    }
    print(
        f" evaluate:"
        f" average_loss = {metrics['loss']:.4f}"
        f" type_loss={metrics['type_loss']:.4f}"
        f" coord_loss={metrics['coord_loss']:.4f}"
        f" heat_loss={metrics['heat_loss']:.4f}"
        f" acc={metrics['acc']:.4f}"
        f" coord_mae={metrics['coord_mae']:.4f}"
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


def _read_log_progress(log_file: Path) -> tuple[int, float]:
    """从已有 train_log.csv 读取最后已完成 epoch 与历史最优 val_loss。"""
    last_epoch = 0
    best_val = float("inf")
    if not log_file.is_file() or log_file.stat().st_size == 0:
        return last_epoch, best_val
    with log_file.open("r", encoding="utf-8", newline="") as rf:
        reader = csv.DictReader(rf)
        for row in reader:
            try:
                ep = int(row.get("epoch") or 0)
                last_epoch = max(last_epoch, ep)
            except ValueError:
                pass
            val_str = row.get("val_loss")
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
) -> None:
    model.to(device)
    amp_on, autocast_dtype = resolve_amp(device, use_amp, amp_dtype)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(amp_on and autocast_dtype == torch.float16)
    )
    print(
        f"  AMP: {'enabled' if amp_on else 'disabled'} "
        f"(dtype={autocast_dtype}, grad_scaler={scaler.is_enabled()}, "
        f"grad_clip={grad_clip}, warmup_steps={warmup_steps})"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # 余弦退火：lr 随 epoch 从 lr 平滑衰减到 lr * lr_min_ratio
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=lr * lr_min_ratio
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
    global_step = 0

    ckpt_path = _resolve_resume_path(resume, save_path)
    if ckpt_path is not None:
        ckpt = _load_checkpoint_file(ckpt_path)
        is_full_state = (
            isinstance(ckpt, dict)
            and "state_dict" in ckpt
            and ("optimizer" in ckpt or "epoch" in ckpt)
        )
        model_state = (
            ckpt["state_dict"]
            if isinstance(ckpt, dict) and "state_dict" in ckpt
            else ckpt
        )
        model.load_state_dict(model_state)

        log_last_epoch, log_best_val = _read_log_progress(log_file)
        if is_full_state and not reset_optim:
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
            if "scheduler" in ckpt and ckpt["scheduler"] is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
                if epochs > scheduler.T_max:
                    scheduler.T_max = epochs
                    scheduler.eta_min = lr * lr_min_ratio
            print(
                f"  resumed full state: {ckpt_path} "
                f"(done_epoch={resumed_epoch} -> next={start_epoch}/{epochs}, "
                f"global_step={global_step}, best_val_loss={best_val_loss:.4f}, "
                f"lr={opt.param_groups[0]['lr']:.2e})"
            )
        else:
            if reset_optim:
                start_epoch = (
                    start_epoch_override if start_epoch_override is not None else 1
                )
                global_step = 0
                best_val_loss = log_best_val if start_epoch > 1 else float("inf")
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
                f"(reset_optim={reset_optim}, start_epoch={start_epoch}/{epochs}, "
                f"best_val_loss={best_val_loss:.4f}, lr={opt.param_groups[0]['lr']:.2e})"
            )
    elif resume and str(resume).strip().lower() == "auto":
        print(f"  resume=auto: {save_path} 中无已有 checkpoint，将从 Epoch 1 开始训练")

    if start_epoch > epochs:
        print(
            f"  已完成目标轮数 (start_epoch={start_epoch} > epochs={epochs})，"
            "如需继续请调大 --epochs。"
        )
        return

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
            type_label = type_label.to(device, non_blocking=True)
            coord_label = coord_label.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            # cache_enabled=False 防止旧版 PyTorch 在 warmup(no_grad) 与正式前向间复用无梯度权重缓存
            with torch.amp.autocast(
                "cuda", dtype=autocast_dtype, enabled=amp_on, cache_enabled=False
            ):
                logits, coords, h, _, heat = model(x, warmup, return_heat=True)
            loss, type_loss, coord_loss, heat_loss, coord_num = compute_loss(
                logits, coords, type_label, coord_label, coord_w, class_weights,
                heat=heat, heat_w=heat_w, heat_sigma=heat_sigma,
            )

            scale_before = scaler.get_scale() if scaler.is_enabled() else 0.0
            scaler.scale(loss).backward()
            if not checked_grads and coord_num.item() > 0:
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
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
                avg_loss = avg_type_loss + coord_w * avg_coord_loss + heat_w * avg_heat_loss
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
        avg_loss = avg_type_loss + coord_w * avg_coord_loss + heat_w * avg_heat_loss
        print(
            f" [Epoch {i:03d} / {epochs:03d}]"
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
        metrics: dict[str, float] | None = None
        is_best = False
        if val_loader is not None:
            metrics = evaluate(
                model, val_loader, coord_w, device, class_weights,
                heat_w=heat_w, heat_sigma=heat_sigma,
                use_amp=use_amp, amp_dtype=amp_dtype,
            )
            if metrics["loss"] < best_val_loss:
                best_val_loss = metrics["loss"]
                is_best = True
                _atomic_save(model.state_dict(), save_path / "best.pt")
                print(
                    f"  saved best: {save_path / 'best.pt'}"
                    f" (val_loss={best_val_loss:.4f})"
                )
            model.train()   # evaluate 内部切到了 eval，这里切回训练模式

        # 保存完整可续训状态（含优化器、调度器、Scaler、epoch、global_step、best_val_loss）
        _atomic_save(
            {
                "epoch": i,
                "total_epochs": epochs,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "lead_frames": C.lead_frames,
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

    log_f.close()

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

    for p in Path(C.label_path).rglob("*.jsonl"):
        name = p.name
        i = name.rindex("_[") + len("_[")   
        j = name.index("]-", i)              
        pair = dataPairList.setdefault(int(name[i:j]), DataPair())
        pair.label_name = name

    for p in Path(C.video_path).rglob("*.mp4"):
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
    p = argparse.ArgumentParser(description="Cortex-Sama 模型训练（支持从 checkpoint 续训）")
    p.add_argument(
        "--resume",
        default=C.resume,
        help="续训 checkpoint 路径；填 'auto' 自动从 <save-dir>/last_state.pt（或 last.pt）续训；留空从头训练",
    )
    p.add_argument("--epochs", type=int, default=C.epochs, help="总训练轮数")
    p.add_argument("--lr", type=float, default=C.lr, help="初始学习率")
    p.add_argument("--batch-size", type=int, default=C.batch_size, help="批大小")
    p.add_argument("--save-dir", default=C.save_dir, help="checkpoint 保存目录")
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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(C.seed)
    dataPairs: dict[int, DataPair] = find_maps()

    (train_names, 
    train_starts, 
    train_labels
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
        f"lead_frames={C.lead_frames} | save_dir={args.save_dir} | resume={args.resume or 'none'}"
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
    # val 只用于训练期选择 best.pt；最终测试直接用真实场景的连续视频推理，
    # 不复用这里的 val 结果作为最终指标。
    model = M.Model()
    train_chunks(
        model,
        train_loader,
        val_loader,
        epochs = args.epochs,
        lr = args.lr,
        coord_w = C.coord_w,
        heat_w = C.heat_w,
        heat_sigma = C.heat_sigma,
        device = C.device,
        save_dir=args.save_dir,
        log_interval=C.log_interval,
        use_amp=C.use_amp,
        amp_dtype=C.amp_dtype,
        grad_clip=C.grad_clip,
        warmup_steps=C.warmup_steps,
        resume=args.resume,
        start_epoch_override=args.start_epoch,
        reset_optim=args.reset_optim,
    )
    return

if __name__ == "__main__":
    main()
