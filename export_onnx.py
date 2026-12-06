"""export_onnx.py —— 将 Cortex-Sama PyTorch 模型导出为流式推理 ONNX 模型。

特点与接口约定：
    1. 输入视频帧分辨率固定为 320x180（RGB 顺序，float32，归一化到 [0, 1]）。
    2. 针对 CausalTCN 在冷启动（前 14 帧）时 `tcn_cache=None` 与全零缓存存在 bias 差异的问题，
       封装层引入固定形状的 `tcn_mask`（形状 (B, 14)，初始全 0.0，内部随推理步自动填 1.0），
       使所有状态张量在 C++ 中均可使用固定缓冲区，且从第 0 帧起与 PyTorch 原生流式输出完全等价。
    3. 输入张量：
       - x         : (B, T, 3, 180, 320) float32，RGB ∈ [0, 1]
       - h         : (1, B, 256)         float32，GRU 隐状态（首帧传全 0）
       - tcn_cache : (B, 14, 256, 12, 20) float32，TCN 历史特征缓存（首帧传全 0）
       - tcn_mask  : (B, 14)             float32，TCN 有效帧掩码（首帧传全 0）
    4. 输出张量：
       - logits        : (B, T, 6, 5)          float32（按权重自动适配 4/5 分类）
       - coords        : (B, T, 6, 2)          float32，归一化坐标 ∈ [-1, 1]
       - h_out         : (1, B, 256)           float32
       - tcn_cache_out : (B, 14, 256, 12, 20)  float32
       - tcn_mask_out  : (B, 14)               float32
       - heat（可选，开启 --with-heat 时）: (B, T, 6, 24, 40) float32

用法示例：
    python export_onnx.py
    python export_onnx.py --ckpt checkpoints/checkpoints/best.pt --out model.onnx
    python export_onnx.py --dynamic-batch --seq 1
    python export_onnx.py --dynamic-batch --dynamic-seq --exporter legacy
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Model, heatmap_to_coords_and_prob

INPUT_HEIGHT = 180
INPUT_WIDTH = 320
DEFAULT_CKPT = "checkpoints/lead2/best.pt"
DEFAULT_OUT = "model.onnx"


class OnnxStreamModel(nn.Module):
    """为 C++ 流式推理封装的等价模型（无 None 状态输入与 0 长度张量）。"""

    def __init__(self, model: Model, return_heat: bool = False) -> None:
        super().__init__()
        self.model = model
        self.return_heat = return_heat
        self.cache_len = model.tcn.cache_len
        self.gru_hidden = model.head.gru.hidden_size
        self.n_slots = model.head.n_slots

    def _run_masked_tcn(
        self,
        fused: torch.Tensor,
        tcn_cache: torch.Tensor,
        tcn_mask: torch.Tensor,
        batch_size: int,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tcn = self.model.tcn
        cache_len = self.cache_len

        if cache_len > 0:
            x_all = torch.cat([tcn_cache, fused], dim=1)
            ones = torch.ones((batch_size, seq_len), device=fused.device, dtype=fused.dtype)
            mask_all = torch.cat([tcn_mask, ones], dim=1)
        else:
            x_all = fused
            mask_all = torch.ones((batch_size, seq_len), device=fused.device, dtype=fused.dtype)

        t_all = x_all.shape[1]
        _, _, ch, feat_h, feat_w = x_all.shape
        mask_1d = (
            mask_all.unsqueeze(1)
            .unsqueeze(1)
            .expand(batch_size, feat_h, feat_w, t_all)
            .reshape(batch_size * feat_h * feat_w, 1, t_all)
        )

        # 用 mask_1d 将无效前缀置零，保证每层 CausalBlock 读取到的左侧上下文与 F.pad(..., 0) 一致
        u = x_all.permute(0, 3, 4, 2, 1).reshape(batch_size * feat_h * feat_w, ch, t_all)
        u = tcn.in_proj(u) * mask_1d
        for block in tcn.blocks:
            u = block(u) * mask_1d
        u = tcn.out_proj(u)

        local = u.reshape(batch_size, feat_h, feat_w, ch, t_all).permute(0, 4, 3, 1, 2).contiguous()
        out = local[:, cache_len:] if cache_len > 0 else local

        if cache_len > 0:
            new_cache = x_all[:, -cache_len:]
            new_mask = mask_all[:, -cache_len:]
        else:
            new_cache = tcn_cache
            new_mask = tcn_mask
        return out, new_cache, new_mask

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        tcn_cache: torch.Tensor,
        tcn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        f5, fused, batch_size, seq_len = self.model._extract_features(x)
        local, tcn_cache_out, tcn_mask_out = self._run_masked_tcn(
            fused, tcn_cache, tcn_mask, batch_size, seq_len
        )
        local_flat = local.reshape(batch_size * seq_len, *local.shape[2:])

        heat = self.model.heatmap_head(local_flat)
        coords_flat, prob = heatmap_to_coords_and_prob(heat)

        logits, h_out = self.model.head(f5, local_flat, prob, coords_flat, batch_size, seq_len, h)
        coords = coords_flat.view(batch_size, seq_len, self.n_slots, 2)

        if self.return_heat:
            heat_out = heat.view(batch_size, seq_len, self.n_slots, *heat.shape[2:])
            return logits, coords, h_out, tcn_cache_out, tcn_mask_out, heat_out
        return logits, coords, h_out, tcn_cache_out, tcn_mask_out


@contextmanager
def _onnx_adaptive_pool_patch(enabled: bool) -> Iterator[None]:
    """ONNX 导出期间将 adaptive_max_pool2d(1) 与整数倍 adaptive_avg_pool2d 替换为标准算子。

    说明：
      - PyTorch 2.x dynamo ONNX 后端未注册 `aten.adaptive_max_pool2d`，
        而 `output_size=(1, 1)` 完全等价于 `amax(dim=(-2, -1), keepdim=True)`。
      - `TypeHead` 中的 `adaptive_avg_pool2d((24, 40) -> (12, 20))` 为整数倍下采样，
        等价替换为 `F.avg_pool2d(kernel_size=(2, 2), stride=(2, 2))`，兼容 dynamo 与 legacy 导出。
    """
    if not enabled:
        yield
        return

    orig_avg = F.adaptive_avg_pool2d
    orig_max = F.adaptive_max_pool2d

    def _patched_avg(
        inp: torch.Tensor,
        output_size: int | tuple[int | None, int | None],
    ) -> torch.Tensor:
        if isinstance(output_size, int):
            out_h, out_w = output_size, output_size
        else:
            out_h = int(output_size[0]) if output_size[0] is not None else int(inp.shape[-2])
            out_w = int(output_size[1]) if output_size[1] is not None else int(inp.shape[-1])
        in_h = int(inp.shape[-2])
        in_w = int(inp.shape[-1])
        if out_h > 0 and out_w > 0 and in_h % out_h == 0 and in_w % out_w == 0:
            kh = in_h // out_h
            kw = in_w // out_w
            return F.avg_pool2d(inp, kernel_size=(kh, kw), stride=(kh, kw))
        return orig_avg(inp, output_size)

    def _patched_max(
        inp: torch.Tensor,
        output_size: int | tuple[int | None, int | None],
        return_indices: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not return_indices:
            if isinstance(output_size, int):
                out_h, out_w = output_size, output_size
            else:
                out_h = int(output_size[0]) if output_size[0] is not None else int(inp.shape[-2])
                out_w = int(output_size[1]) if output_size[1] is not None else int(inp.shape[-1])
            if out_h == 1 and out_w == 1:
                return inp.amax(dim=(-2, -1), keepdim=True)
        return orig_max(inp, output_size, return_indices=return_indices)

    setattr(F, "adaptive_avg_pool2d", _patched_avg)
    setattr(F, "adaptive_max_pool2d", _patched_max)
    try:
        yield
    finally:
        setattr(F, "adaptive_avg_pool2d", orig_avg)
        setattr(F, "adaptive_max_pool2d", orig_max)


def load_model(ckpt_path: str | Path, device: torch.device) -> Model:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    head_w = state.get("head.type_head.weight")
    n_types = int(head_w.shape[0]) if head_w is not None else 5
    model = Model(n_types=n_types)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def infer_fpn_shape(model: Model, height: int, width: int, device: torch.device) -> tuple[int, int, int]:
    """根据输入分辨率推导 FPN 输出特征图 (C, H_f4, W_f4)。"""
    with torch.inference_mode():
        dummy = torch.zeros(1, 1, 3, height, width, device=device)
        _, fused, _, _ = model._extract_features(dummy)
    return int(fused.shape[2]), int(fused.shape[3]), int(fused.shape[4])


def make_dummy_inputs(
    wrapper: OnnxStreamModel,
    batch_size: int,
    seq_len: int,
    height: int,
    width: int,
    fpn_shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ch, feat_h, feat_w = fpn_shape
    x = torch.rand(batch_size, seq_len, 3, height, width, device=device, dtype=torch.float32)
    h = torch.zeros(1, batch_size, wrapper.gru_hidden, device=device, dtype=torch.float32)
    tcn_cache = torch.zeros(
        batch_size, wrapper.cache_len, ch, feat_h, feat_w, device=device, dtype=torch.float32
    )
    tcn_mask = torch.zeros(batch_size, wrapper.cache_len, device=device, dtype=torch.float32)
    return x, h, tcn_cache, tcn_mask


@torch.inference_mode()
def verify_wrapper_equivalence(
    model: Model,
    wrapper: OnnxStreamModel,
    height: int,
    width: int,
    fpn_shape: tuple[int, int, int],
    device: torch.device,
) -> float:
    """校验 OnnxStreamModel 在流式推理下与原始 Model 的数值一致性。"""
    max_diff = 0.0
    for chunk_size in (1, 4):
        total_frames = 20
        video = torch.rand(1, total_frames, 3, height, width, device=device)

        h_ref: torch.Tensor | None = None
        c_ref: torch.Tensor | None = None
        _, h_w, c_w, m_w = make_dummy_inputs(wrapper, 1, chunk_size, height, width, fpn_shape, device)

        for start in range(0, total_frames, chunk_size):
            end = min(start + chunk_size, total_frames)
            chunk = video[:, start:end]

            out_ref = model(chunk, h=h_ref, tcn_cache=c_ref, return_heat=wrapper.return_heat)
            out_wrap = wrapper(chunk, h_w, c_w, m_w)

            h_ref, c_ref = out_ref[2], out_ref[3]
            h_w, c_w, m_w = out_wrap[2], out_wrap[3], out_wrap[4]

            max_diff = max(
                max_diff,
                float((out_ref[0] - out_wrap[0]).abs().max().item()),
                float((out_ref[1] - out_wrap[1]).abs().max().item()),
            )
            if wrapper.return_heat:
                max_diff = max(max_diff, float((out_ref[4] - out_wrap[5]).abs().max().item()))

    if max_diff > 1e-4:
        raise RuntimeError(f"封装模型与原模型输出偏差过大: max_diff={max_diff:.6e}")
    return max_diff


def _build_dynamic_axes(
    dynamic_batch: bool,
    dynamic_seq: bool,
    with_heat: bool,
) -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = {}
    if dynamic_batch:
        for name in ("x", "tcn_cache", "tcn_mask", "logits", "coords", "tcn_cache_out", "tcn_mask_out"):
            axes.setdefault(name, {})[0] = "batch"
        for name in ("h", "h_out"):
            axes.setdefault(name, {})[1] = "batch"
        if with_heat:
            axes.setdefault("heat", {})[0] = "batch"
    if dynamic_seq:
        for name in ("x", "logits", "coords"):
            axes.setdefault(name, {})[1] = "seq"
        if with_heat:
            axes.setdefault("heat", {})[1] = "seq"
    return axes


def _choose_exporter(
    requested: Literal["auto", "dynamo", "legacy"],
    dynamic_seq: bool,
) -> Literal["dynamo", "legacy"]:
    if requested != "auto":
        return requested
    # PyTorch 2.x 的 torch.export 会把 nn.GRU 按时间步展开，动态 seq 时改用 legacy 导出原生 GRU 算子
    if dynamic_seq:
        return "legacy"
    return "dynamo"


def _check_onnx_dependencies(exporter: Literal["dynamo", "legacy"]) -> None:
    missing: list[str] = []
    if importlib.util.find_spec("onnx") is None:
        missing.append("onnx")
    if exporter == "dynamo" and importlib.util.find_spec("onnxscript") is None:
        missing.append("onnxscript")
    if missing:
        pkg_str = " ".join(missing)
        raise SystemExit(
            f"缺少导出所需依赖: {pkg_str}\n"
            f"请先在当前 Python 环境安装:\n"
            f"    {sys.executable} -m pip install {pkg_str} onnxruntime"
        )


def verify_onnx_runtime(
    onnx_path: Path,
    wrapper: OnnxStreamModel,
    batch_size: int,
    seq_len: int,
    height: int,
    width: int,
    fpn_shape: tuple[int, int, int],
) -> float:
    """若安装了 onnx / onnxruntime，则校验图合法性与 ONNX Runtime 数值精度。"""
    if importlib.util.find_spec("onnx") is not None:
        import onnx

        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        print("onnx.checker.check_model: 通过")

    if importlib.util.find_spec("onnxruntime") is None:
        print("提示: 未安装 onnxruntime，跳过 ONNX Runtime 推理精度对比")
        return -1.0

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]
    output_names = [out.name for out in sess.get_outputs()]

    cpu = torch.device("cpu")
    wrapper_cpu = wrapper.to(cpu).eval()
    x, h, c, m = make_dummy_inputs(wrapper_cpu, batch_size, seq_len, height, width, fpn_shape, cpu)

    max_diff = 0.0
    with torch.inference_mode():
        for _ in range(5):
            pt_outs = wrapper_cpu(x, h, c, m)
            ort_inputs = {
                input_names[0]: x.numpy(),
                input_names[1]: h.numpy(),
                input_names[2]: c.numpy(),
                input_names[3]: m.numpy(),
            }
            ort_outs = sess.run(output_names, ort_inputs)
            for pt_t, ort_arr in zip(pt_outs, ort_outs, strict=True):
                diff = float(np.max(np.abs(pt_t.numpy() - ort_arr)))
                max_diff = max(max_diff, diff)
            h, c, m = pt_outs[2], pt_outs[3], pt_outs[4]
            x = torch.rand_like(x)

    print(f"ONNX Runtime CPU 5 步流式对比最大误差: {max_diff:.6e}")
    return max_diff


def export_onnx(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise SystemExit(f"找不到权重文件: {ckpt_path}")

    model = load_model(ckpt_path, device)
    wrapper = OnnxStreamModel(model, return_heat=args.with_heat).eval()
    fpn_shape = infer_fpn_shape(model, args.height, args.width, device)

    wrap_diff = verify_wrapper_equivalence(
        model, wrapper, args.height, args.width, fpn_shape, device
    )
    print(f"流式封装等价性校验通过 (max_diff={wrap_diff:.2e})")

    if args.check_only:
        print("已完成 --check-only 检查，未执行文件导出。")
        return

    exporter = _choose_exporter(args.exporter, args.dynamic_seq)
    _check_onnx_dependencies(exporter)

    if exporter == "dynamo" and args.dynamic_seq:
        raise SystemExit(
            "dynamo 导出模式下 nn.GRU 暂不支持动态 seq 维度，请去掉 --dynamic-seq 或改用 --exporter legacy"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 使用 dynamo 动态 batch 时，示例 batch >= 2 可避免 PyTorch 把 batch=1 特化成静态常量
    trace_batch = max(2, args.batch) if (exporter == "dynamo" and args.dynamic_batch) else args.batch
    dummy_inputs = make_dummy_inputs(
        wrapper, trace_batch, args.seq, args.height, args.width, fpn_shape, device
    )

    input_names = ["x", "h", "tcn_cache", "tcn_mask"]
    output_names = ["logits", "coords", "h_out", "tcn_cache_out", "tcn_mask_out"]
    if args.with_heat:
        output_names.append("heat")

    opset_version: int | None = args.opset
    if opset_version is None and exporter == "legacy":
        opset_version = 17

    print(
        f"开始导出 ONNX: ckpt={ckpt_path}, out={out_path}, "
        f"exporter={exporter}, opset={opset_version if opset_version is not None else 'auto'}, "
        f"batch={args.batch}(dynamic={args.dynamic_batch}), "
        f"seq={args.seq}(dynamic={args.dynamic_seq})"
    )

    if exporter == "dynamo":
        b_dim = torch.export.Dim("batch")
        dynamic_shapes = (
            {
                "x": {0: b_dim},
                "h": {1: b_dim},
                "tcn_cache": {0: b_dim},
                "tcn_mask": {0: b_dim},
            }
            if args.dynamic_batch
            else None
        )
        with _onnx_adaptive_pool_patch(enabled=True):
            onnx_prog = torch.onnx.export(
                wrapper,
                dummy_inputs,
                dynamo=True,
                opset_version=opset_version,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=dynamic_shapes,
                external_data=False,
            )
        if onnx_prog is None:
            raise RuntimeError("torch.onnx.export(..., dynamo=True) 未返回 ONNXProgram")
        onnx_prog.save(str(out_path), external_data=False)
    else:
        dynamic_axes = _build_dynamic_axes(args.dynamic_batch, args.dynamic_seq, args.with_heat)
        with _onnx_adaptive_pool_patch(enabled=True):
            torch.onnx.export(
                wrapper,
                dummy_inputs,
                str(out_path),
                dynamo=False,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes or None,
            )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"导出完成: {out_path} ({size_mb:.2f} MB)")

    if not args.no_verify:
        verify_onnx_runtime(
            out_path, wrapper, args.batch, args.seq, args.height, args.width, fpn_shape
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="将 Cortex-Sama 模型导出为 ONNX")
    p.add_argument("--ckpt", default=DEFAULT_CKPT, help="PyTorch 权重文件路径 (.pt)")
    p.add_argument("--out", default=DEFAULT_OUT, help="输出 ONNX 文件路径")
    p.add_argument("--batch", type=int, default=1, help="默认批大小 B")
    p.add_argument("--seq", type=int, default=1, help="每次推理输入帧数 T（流式推荐 1）")
    p.add_argument("--height", type=int, default=INPUT_HEIGHT, help="输入图像高度（默认 180）")
    p.add_argument("--width", type=int, default=INPUT_WIDTH, help="输入图像宽度（默认 320）")
    p.add_argument("--opset", type=int, default=None, help="ONNX opset 版本（默认由导出后端自动选择）")
    p.add_argument("--dynamic-batch", action="store_true", help="将 batch 维设为动态")
    p.add_argument("--dynamic-seq", action="store_true", help="将 seq(T) 维设为动态（自动切至 legacy 导出）")
    p.add_argument(
        "--exporter",
        choices=["auto", "dynamo", "legacy"],
        default="auto",
        help="导出后端（auto 在静态 seq 时用 dynamo，动态 seq 时用 legacy）",
    )
    p.add_argument("--with-heat", action="store_true", help="额外导出 24x40 热力图 logits")
    p.add_argument("--no-verify", action="store_true", help="跳过 ONNX Runtime 数值对比")
    p.add_argument("--check-only", action="store_true", help="仅验证权重加载与封装等价性，不导出文件")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch <= 0 or args.seq <= 0:
        raise SystemExit("--batch 和 --seq 必须大于 0")
    export_onnx(args)


if __name__ == "__main__":
    main()
