"""
dataset.py —— 数据扫描、事件流解析、视频帧读取与 PyTorch Dataset

本文件需要实现的内容：
1. Coordf_with_type / Frame_teacher —— 单帧标签结构：
     - Coordf_with_type: 一个槽位的动作类型 + 归一化坐标
     - Frame_teacher:   一帧的槽位列表（活跃槽位已按 (x, y, type) 规范排序）
2. jsonPhase_to_ActionType(phase) —— 把事件流里的 down/hold/flick/drag 映射成 Action_type
3. parse_finger_jsonl(jsonl_path, total_frames=None) —— 解析预处理后的事件流 JSONL：
     - 每行 = 一个帧对象 {"frame": int, "events": [{"slot", "phase", "x", "y", ...}]}
     - 返回 list[Frame_teacher]，下标 i 严格对应视频第 i 帧
     - 事件流只保留有事件的帧，所以要用 total_frames（视频总帧数）补齐到全 idle
     - 帧内按 (x, y, type) 排序，保证同一幅画面的标签唯一确定
4. VideoChunkDataset(Dataset) —— 滑窗视频块数据集
"""
import json
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

import config as C
from config import Action_type as Action_type


@torch.no_grad()
def yuv420p_to_rgb_chw(
    yuv: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """将 (..., H*3//2, W) uint8 YUV420p (BT.601 limited) 在 GPU 上低显存转为 (..., 3, H, W) ∈ [0, 1]。"""
    prefix = yuv.shape[:-2]
    h32, w = yuv.shape[-2], yuv.shape[-1]
    h = (h32 * 2) // 3
    flat = yuv.reshape(-1, h32, w)
    n = flat.shape[0]

    y = flat[:, :h, :].float()
    y.sub_(16.0).mul_(1.16438356 / 255.0)

    uv = flat[:, h:, :].reshape(n, 2, h // 2, w // 2).float()
    uv.sub_(128.0).mul_(1.0 / 255.0)
    u = uv[:, 0].repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    v = uv[:, 1].repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

    rgb = torch.empty((n, 3, h, w), dtype=out_dtype, device=yuv.device)
    rgb[:, 0].copy_(y.add(v, alpha=1.59602678).clamp_(0.0, 1.0))
    rgb[:, 1].copy_(y.add(u, alpha=-0.39176229).add_(v, alpha=-0.81296765).clamp_(0.0, 1.0))
    rgb[:, 2].copy_(y.add(u, alpha=2.01723214).clamp_(0.0, 1.0))
    return rgb.reshape(*prefix, 3, h, w)




@dataclass
class Coordf_with_type:
    type: Action_type = Action_type.TYPE_IDLE
    x: float = 0.0
    y: float = 0.0


@dataclass
class Frame_teacher:
    slot: list[Coordf_with_type] = field(default_factory=list)

    def isOverSlot(self) -> bool:
        return len(self.slot) > C.n_slot

    def isDad(self):
        for item in self.slot:
            if abs(item.x) > 0.85 or abs(item.y) > 0.85:
                return True
        return False

    def getSlot(self) -> int:
        return len(self.slot)


def jsonPhase_to_ActionType(phase: str) -> Action_type:
    if phase == "down":
        return Action_type.TYPE_DOWN
    elif phase == "hold":
        return Action_type.TYPE_HOLD
    elif phase == "flick":
        return Action_type.TYPE_FLICK
    elif phase == "drag":
        return Action_type.TYPE_DRAG
    else:
        return Action_type.TYPE_IDLE

def count_max_slot(
    label:list[Frame_teacher],
    start:int,
    end:int = -1
):
    if end < 0: 
        end = start + C.seq_len
    max_slot = 0
    end = min(end, len(label))
    for i in range(start, end):
        max_slot = max(max_slot, label[i].getSlot())
        if label[i].isDad(): return 65535
    return max_slot


def parse_finger_jsonl(
    jsonl_path: str,
    total_frames: int | None = None,
) -> list[Frame_teacher]:
    record: dict[int, dict[str, Any]] = {}
    frame_num: int = -1
    with open(jsonl_path, encoding="utf-8") as F:
        for line in F:
            line = line.strip()
            if line:
                obj = json.loads(line)
                frame_id = int(obj["frame"])
                record[frame_id] = obj
                frame_num = max(frame_num, frame_id)

    n_frames = frame_num + 1
    if total_frames is not None:
        n_frames = max(n_frames, total_frames)

    frame_label_list: list[Frame_teacher] = []
    for i in range(n_frames):
        frame_label = Frame_teacher()
        if i in record:
            events: list[dict[str, Any]] = record[i].get("events", [])
            for e in events:
                x = float(e["x"])
                y = float(e["y"])
                slot_label = Coordf_with_type(jsonPhase_to_ActionType(e["phase"]), x, y)
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                frame_label.slot.append(slot_label)
            # 逐帧规范排序：同一幅画面的标签唯一确定
            frame_label.slot.sort(
                key=lambda s: (s.x, s.y, s.type.value)
            )
        frame_label_list.append(frame_label)
    return frame_label_list


class VideoChunkDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """滑窗视频块数据集。

    __getitem__ 返回 (warmup, x, type_label, coord_label)：
      warmup:      (warmup, 3, H, W) float32 ∈ [0,1]（normalize=False 时为 uint8）
      x:           (T, 3, H, W)      float32 ∈ [0,1]（normalize=False 时为 uint8）
      type_label:  (T, n_slots) int64                 每槽位动作类型
      coord_label: (T, n_slots, 2) float32 ∈ [-1,1]   每槽位归一化坐标

    约定：
      - video[i] 可为文件名（相对 video_dir）或已存在的视频路径，teaching_data[i] 是该视频按帧下标的标签列表，
        start[i] 是目标块第一帧的绝对帧号（warmup 帧取 [start-warmup, start)）
      - 槽位编号 = 该帧活跃槽位按 (x, y, type) 排序后的位置，不足 n_slots 的填 TYPE_IDLE

    实现说明：使用 PyAV (libav) 在 worker 进程内直接 seek 并解码目标帧区间，避免每 chunk
    启停 ffmpeg 子进程的开销；build_chunks 保证 [start-warmup, start+T) 都在视频范围内，
    解码帧数不足时直接报错。
    """

    def __init__(
        self,
        video: list[str],
        teaching_data: list[list[Frame_teacher]],
        start: list[int],
        T: int,  # chunk大小
        warmup: int,  # warmup大小
        video_dir: str | Path = C.video_path,
        normalize: bool = True,
        lead_frames: int = C.lead_frames,
    ) -> None:
        if not (len(video) == len(teaching_data) == len(start)):
            raise ValueError("video / teaching_data / start 长度必须一致")
        if T <= 0:
            raise ValueError("T 必须大于 0")
        if warmup < 0:
            raise ValueError("warmup 不能为负数")
        if lead_frames < 0:
            raise ValueError("lead_frames 不能为负数")
        if any(s < warmup for s in start):
            raise ValueError("start 中的帧号必须 >= warmup")
        self.video = video
        self.teaching_data = teaching_data
        self.start = start
        self.T = T
        self.warmup = warmup
        self.lead_frames = lead_frames
        self.video_dir = Path(video_dir)
        self.normalize = normalize
        self.n_slots = C.n_slot
        self._resolved_paths: dict[str, str] = {}

    def _resolve_path(self, name: str) -> str:
        cached = self._resolved_paths.get(name)
        if cached is not None:
            return cached
        p = Path(name)
        resolved = str(p) if p.is_file() else str(self.video_dir / name)
        self._resolved_paths[name] = resolved
        return resolved

    def _read_frames(self, name: str, start_frame: int, count: int) -> torch.Tensor:
        """解码 [start_frame, start_frame+count) 帧，返回 (count, 3, H, W) uint8 张量"""
        if start_frame < 0:
            raise ValueError(f"start_frame 不能为负数: {start_frame}")
        path = self._resolve_path(name)
        with av.open(path) as container:
            if not container.streams.video:
                raise RuntimeError(f"视频文件不含视频流: {path}")
            stream = container.streams.video[0]
            stream.thread_count = 1
            rate = stream.average_rate or stream.guessed_rate
            tb = stream.time_base
            if rate is None or rate <= 0 or tb is None:
                raise RuntimeError(f"无法读取视频帧率或 time_base: {path}")

            start_pts = stream.start_time if stream.start_time is not None else 0
            step_pts = Fraction(1) / (rate * tb)
            target_pts = start_pts + round(start_frame * step_pts)
            min_pts = target_pts - step_pts / 2

            if start_frame > 0:
                container.seek(target_pts, backward=True, any_frame=False, stream=stream)

            buf: np.ndarray | None = None
            got = 0
            for frame in container.decode(stream):
                pts = frame.pts
                if pts is None or pts < min_pts:
                    continue
                if got == 0 and pts > target_pts + step_pts / 2:
                    raise RuntimeError(
                        f"视频 {name} seek 到第 {start_frame} 帧失败（首帧 pts={pts} 超过目标 {target_pts}）"
                    )
                if buf is None:
                    buf = np.empty((count, frame.height, frame.width, 3), dtype=np.uint8)
                buf[got] = frame.to_ndarray(format="rgb24")
                got += 1
                if got == count:
                    break

        if buf is None or got != count:
            raise RuntimeError(
                f"视频 {name} 从第 {start_frame} 帧起只解码出 {got}/{count} 帧，"
                "说明 start 越界或视频/manifest 帧数不一致"
            )
        return torch.from_numpy(buf).permute(0, 3, 1, 2)

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        name = self.video[idx]
        s = self.start[idx]
        labels = self.teaching_data[idx]

        frames = self._read_frames(name, s - self.warmup, self.warmup + self.T)
        warmup = frames[: self.warmup].contiguous()
        x = frames[self.warmup :].contiguous()
        if self.normalize:
            warmup = warmup.float().div_(255.0)
            x = x.float().div_(255.0)

        type_label = torch.zeros(self.T, self.n_slots, dtype=torch.long)
        coord_label = torch.zeros(self.T, self.n_slots, 2, dtype=torch.float32)
        for t in range(self.T):
            pos = s + t + self.lead_frames
            frame_label = labels[pos] if 0 <= pos < len(labels) else None
            if frame_label is None:
                continue
            for i, slot in enumerate(frame_label.slot[: self.n_slots]):
                type_label[t, i] = slot.type.value
                coord_label[t, i, 0] = slot.x
                coord_label[t, i, 1] = slot.y
        return warmup, x, type_label, coord_label


def _build_chunk_labels(
    labels: list[Frame_teacher],
    start: int,
    T: int,
    n_slots: int,
    lead_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    type_label = torch.zeros(T, n_slots, dtype=torch.long)
    coord_label = torch.zeros(T, n_slots, 2, dtype=torch.float32)
    n_labels = len(labels)
    for t in range(T):
        pos = start + t + lead_frames
        if 0 <= pos < n_labels:
            frame_label = labels[pos]
            for i, slot in enumerate(frame_label.slot[:n_slots]):
                type_label[t, i] = slot.type.value
                coord_label[t, i, 0] = slot.x
                coord_label[t, i, 1] = slot.y
    return type_label, coord_label


class _VideoChunkStream:
    """单条视频的顺序解码流：零重复 seek、复用相邻 chunk 重叠的 warmup 帧、直接输出 yuv420p。"""

    def __init__(
        self,
        path: str,
        starts: list[int],
        labels: list[Frame_teacher],
        T: int,
        warmup: int,
        n_slots: int,
        lead_frames: int,
    ) -> None:
        self.path = path
        self.starts = starts
        self.labels = labels
        self.T = T
        self.warmup = warmup
        self.n_slots = n_slots
        self.lead_frames = lead_frames

        self.container = av.open(path)
        if not self.container.streams.video:
            self.container.close()
            raise RuntimeError(f"视频文件不含视频流: {path}")
        self.stream = self.container.streams.video[0]
        self.stream.thread_count = 1
        rate = self.stream.average_rate or self.stream.guessed_rate
        tb = self.stream.time_base
        if rate is None or rate <= 0 or tb is None:
            self.container.close()
            raise RuntimeError(f"无法读取视频帧率或 time_base: {path}")
        self.start_pts = self.stream.start_time if self.stream.start_time is not None else 0
        self.step_pts = Fraction(1) / (rate * tb)

        self._decoder = self.container.decode(self.stream)
        self._chunk_idx = 0
        self._last_decoded = -1
        self._cache: dict[int, np.ndarray] = {}
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cache.clear()
            self.container.close()

    def _seek_before(self, target_frame: int) -> None:
        target_pts = self.start_pts + round(target_frame * self.step_pts)
        self.container.seek(target_pts, backward=True, any_frame=False, stream=self.stream)
        self._decoder = self.container.decode(self.stream)
        self._cache.clear()
        self._last_decoded = -1

    def next_chunk(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self._closed or self._chunk_idx >= len(self.starts):
            self.close()
            return None

        s = self.starts[self._chunk_idx]
        self._chunk_idx += 1
        win_start = s - self.warmup
        win_end = s + self.T  # exclusive

        # 若下一个需要帧距离当前解码位置很远（如跳过很长一段空片头），单次 seek 跳过空段
        if win_start - self._last_decoded > 150:
            self._seek_before(win_start)

        # 释放不再被当前或后续 chunk 需要的历史帧
        if self._cache:
            for k in [k for k in self._cache if k < win_start]:
                del self._cache[k]

        while self._last_decoded < win_end - 1:
            try:
                frame = next(self._decoder)
            except StopIteration:
                self.close()
                raise RuntimeError(
                    f"视频 {self.path} 顺序解码提前结束（需要到第 {win_end - 1} 帧，仅解到 {self._last_decoded} 帧）"
                )
            if frame.pts is not None:
                fidx = round((frame.pts - self.start_pts) / self.step_pts)
            else:
                fidx = self._last_decoded + 1
            self._last_decoded = fidx
            if win_start <= fidx < win_end:
                self._cache[fidx] = frame.to_ndarray(format="yuv420p")

        # 取出 [win_start, win_end) 拼接成 (warmup, H32, W) 和 (T, H32, W) uint8
        frames_list = [self._cache[i] for i in range(win_start, win_end)]
        if self.warmup > 0:
            warmup_np = np.stack(frames_list[: self.warmup], axis=0)
        else:
            h32, w = frames_list[0].shape
            warmup_np = np.empty((0, h32, w), dtype=np.uint8)
        x_np = np.stack(frames_list[self.warmup :], axis=0)

        # 顺手清理比下一 chunk 起点更早的缓存帧
        if self._chunk_idx < len(self.starts):
            next_win_start = self.starts[self._chunk_idx] - self.warmup
            for k in [k for k in self._cache if k < next_win_start]:
                del self._cache[k]
        else:
            self.close()

        type_label, coord_label = _build_chunk_labels(
            self.labels, s, self.T, self.n_slots, self.lead_frames
        )
        return (
            torch.from_numpy(warmup_np),
            torch.from_numpy(x_np),
            type_label,
            coord_label,
        )


class StreamingVideoChunkDataset(
    IterableDataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """高速流式视频块数据集：顺序解码 + 多视频交错 + worker 内随机缓冲池 + raw YUV420p 输出。

    相比随机 seek 的 VideoChunkDataset：
      - 零 GOP 回退浪费、复用相邻 chunk 的 warmup 重叠帧；
      - Worker 不跑 CPU swscale 转 RGB、不做 CPU permute/contiguous；
      - 传输体积减半（YUV420p 为 1.5 B/px），在 GPU 上通过 yuv420p_to_rgb_chw() 转 RGB+CHW。
    """

    def __init__(
        self,
        video: list[str],
        teaching_data: list[list[Frame_teacher]],
        start: list[int],
        T: int,
        warmup: int,
        video_dir: str | Path = C.video_path,
        lead_frames: int = C.lead_frames,
        shuffle: bool = True,
        shuffle_buffer: int = C.shuffle_buffer,
        open_videos: int = C.open_videos,
        seed: int = C.seed,
    ) -> None:
        if not (len(video) == len(teaching_data) == len(start)):
            raise ValueError("video / teaching_data / start 长度必须一致")
        if T <= 0:
            raise ValueError("T 必须大于 0")
        if warmup < 0:
            raise ValueError("warmup 不能为负数")
        if lead_frames < 0:
            raise ValueError("lead_frames 不能为负数")
        if any(s < warmup for s in start):
            raise ValueError("start 中的帧号必须 >= warmup")

        self.T = T
        self.warmup = warmup
        self.lead_frames = lead_frames
        self.n_slots = C.n_slot
        self.video_dir = Path(video_dir)
        self.shuffle = shuffle
        self.shuffle_buffer = max(0, shuffle_buffer) if shuffle else 0
        self.open_videos = max(1, open_videos) if shuffle else 1
        self.seed = seed
        self._iter_epoch = 0

        # 按视频分组，同时保证每条视频内的 start 升序（便于顺序流式解码）
        grouped: dict[str, tuple[list[int], list[Frame_teacher]]] = {}
        for name, lbl, s in zip(video, teaching_data, start):
            entry = grouped.get(name)
            if entry is None:
                grouped[name] = ([s], lbl)
            else:
                entry[0].append(s)

        self.video_specs: list[tuple[str, list[int], list[Frame_teacher]]] = []
        total_chunks = 0
        for name, (starts_list, lbl) in grouped.items():
            starts_list.sort()
            p = Path(name)
            resolved = str(p) if p.is_file() else str(self.video_dir / name)
            self.video_specs.append((resolved, starts_list, lbl))
            total_chunks += len(starts_list)
        self._total_chunks = total_chunks

    def __len__(self) -> int:
        return self._total_chunks

    def set_epoch(self, epoch: int) -> None:
        """设置已完成轮数（续训时在首次迭代 DataLoader 前调用，使打乱序列与中断前衔接）。"""
        self._iter_epoch = max(0, int(epoch))

    def __iter__(
        self,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        self._iter_epoch += 1
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        specs = list(self.video_specs)
        if self.shuffle:
            # 所有 worker 使用相同 epoch 种子打乱视频列表，再按模切分，保证每轮全覆盖且零重复
            epoch_rng = random.Random(self.seed + self._iter_epoch * 100003)
            epoch_rng.shuffle(specs)
        my_specs = specs[worker_id::num_workers]

        rng = random.Random(self.seed + self._iter_epoch * 100003 + worker_id * 997 + 17)
        pending = iter(my_specs)
        active_streams: list[_VideoChunkStream] = []

        def refill_streams() -> None:
            while len(active_streams) < self.open_videos:
                try:
                    path, starts_list, lbl = next(pending)
                except StopIteration:
                    break
                active_streams.append(
                    _VideoChunkStream(
                        path=path,
                        starts=starts_list,
                        labels=lbl,
                        T=self.T,
                        warmup=self.warmup,
                        n_slots=self.n_slots,
                        lead_frames=self.lead_frames,
                    )
                )

        def pull_one() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
            while True:
                refill_streams()
                if not active_streams:
                    return None
                idx = rng.randrange(len(active_streams)) if len(active_streams) > 1 else 0
                sample = active_streams[idx].next_chunk()
                if sample is not None:
                    return sample
                active_streams[idx].close()
                active_streams.pop(idx)

        buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        try:
            if self.shuffle_buffer <= 1:
                while True:
                    sample = pull_one()
                    if sample is None:
                        break
                    yield sample
            else:
                while len(buf) < self.shuffle_buffer:
                    sample = pull_one()
                    if sample is None:
                        break
                    buf.append(sample)
                while buf:
                    out_idx = rng.randrange(len(buf))
                    nxt = pull_one()
                    if nxt is not None:
                        out = buf[out_idx]
                        buf[out_idx] = nxt
                        yield out
                    else:
                        yield buf.pop(out_idx)
        finally:
            for st in active_streams:
                st.close()
