"""
Phigros 规则模型性能评测 Benchmark
====================================
功能定位：
    基于 Phigros 音游判定标准，批量测试多个模型在多张谱面上的打歌性能。
    属于模型推理性能评测工具，**不是训练代码的功能单元测试**。

适配资源：
    - 模型权重：Sora3301/cortex-sama Release
    - 谱面数据：Sora3301/Phira-map-set-for-BeatFlow Release

输出指标：
    - 精度指标：tap/flick 各自的 perfect/good/bad/miss 数量与平均分
    - 性能指标：推理 FPS、单谱耗时、GPU 峰值显存
    - 输出格式：终端汇总表 + 详细 CSV 明细文件
"""

import json
import math
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import torch
import cv2
import numpy as np

import config as C
from config import Action_type
from model import Model


# ---------------------------------------------------------------------------
# 配置区
# ---------------------------------------------------------------------------

# Phigros 分级判定窗口（单位：毫秒）
PHIGROS_WINDOW: Dict[str, Dict[str, int]] = {
    "tap":   {"perfect": 40,  "good": 100, "bad": 160},
    "flick": {"perfect": 60,  "good": 120, "bad": 180},
}

# 各判定等级对应分值
SCORE_WEIGHT: Dict[str, Dict[str, int]] = {
    "tap":   {"perfect": 100, "good": 65, "bad": 0, "miss": 0},
    "flick": {"perfect": 100, "good": 65, "bad": 0, "miss": 0},
}

# 运行设备
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# 路径配置
MODEL_DIR: Path = Path("./checkpoints")   # 模型权重目录
MAP_ROOT: Path  = Path("../map-set-test")  # 谱面数据集根目录
OUTPUT_CSV: Path = Path("./benchmark_result.csv")  # 结果输出文件

# 匹配规则
COORD_THRESHOLD: float = 0.3          # 坐标匹配阈值（归一化欧氏距离）
MAX_TIME_DIFF_MS: int = 500          # 最大允许匹配时间差，过滤错位匹配

# 坐标系对齐
FLIP_Y: bool = True                 # Y轴翻转，与数据集真值坐标系匹配

# 时间对齐
AUTO_TIME_ALIGN: bool = False         # 自动全局时间偏移校准（调试用）
TIME_SEARCH_RANGE: Tuple[int, int] = (-300, 300)  # 自动校准搜索范围
TIME_SEARCH_STEP: int = 10            # 自动校准搜索步长

# 调试与安全开关
DEBUG_MODE: bool = False              # 调试模式：仅跑第一张谱面，快速验证

# 模型超参数（与训练配置保持一致）
SEQ_LEN: int = C.seq_len
WARMUP_FRAMES: int = C.warmup_len

# 模型动作类型 → 音符分类
NOTE_KIND_MAP: Dict[int, str] = {
    Action_type.TYPE_DOWN:  "tap",
    Action_type.TYPE_FLICK: "flick",
}


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class NoteRecord:
    """单个真值音符及其匹配结果"""
    note_id: int
    kind: str                     # 音符类型：tap / flick
    target_time_ms: float         # 真值目标时间（毫秒）
    x: float                      # 真值横坐标 [0, 1]
    y: float                      # 真值纵坐标 [0, 1]
    matched: bool = False         # 是否被预测命中
    hit_time_ms: Optional[float] = None  # 命中时的预测时间
    judge: Optional[str] = None   # 最终判定等级


# ---------------------------------------------------------------------------
# 核心判定引擎
# ---------------------------------------------------------------------------

def calc_judge(dt_ms: float, kind: str) -> Tuple[str, float]:
    """
    根据命中时间差与音符类型，返回判定等级和对应分数。

    参数：
        dt_ms: 时间差 = 预测时间 - 真值时间（毫秒）
        kind:  音符类型，tap 或 flick
    返回：
        (判定等级, 对应分数)
    """
    window = PHIGROS_WINDOW[kind]
    abs_dt = abs(dt_ms)

    if abs_dt <= window["perfect"]:
        grade = "perfect"
    elif abs_dt <= window["good"]:
        grade = "good"
    elif abs_dt <= window["bad"]:
        grade = "bad"
    else:
        grade = "miss"

    return grade, SCORE_WEIGHT[kind][grade]


def find_best_time_offset(
    pred_events: List[Tuple[float, int, float, float, int]],
    target_notes: List[NoteRecord],
    coord_threshold: float,
) -> float:
    """
    自动搜索最优全局时间偏移，使总匹配分数最大化。
    仅在 AUTO_TIME_ALIGN 开启时使用。
    """
    best_offset = 0.0
    best_score = 0.0
    start, end = TIME_SEARCH_RANGE

    for offset_ms in range(start, end + 1, TIME_SEARCH_STEP):
        shifted = [(t + offset_ms, typ, x, y, s) for t, typ, x, y, s in pred_events]
        _, stat = match_prediction_to_notes(shifted, target_notes, coord_threshold)
        total_score = stat["overall"]["avg_score"] * stat["overall"]["total"]
        if total_score > best_score:
            best_score = total_score
            best_offset = offset_ms

    return best_offset


# ---------------------------------------------------------------------------
# 事件匹配逻辑
# ---------------------------------------------------------------------------

def match_prediction_to_notes(
    pred_events: List[Tuple[float, int, float, float, int]],
    target_notes: List[NoteRecord],
    coord_threshold: float,
) -> Tuple[List[NoteRecord], Dict[str, Any]]:
    """
    将预测事件与真值音符一一配对。

    匹配规则：
      1. 类型强约束：tap 只能配 tap，flick 只能配 flick
      2. 坐标过滤：欧氏距离超过阈值不允许匹配
      3. 时间最优：候选中选择时间差绝对值最小的预测
      4. 不重复匹配：一个预测只能对应一个音符
      5. 未命中兜底：匹配失败判定为 miss
    """
    notes = [NoteRecord(**n.__dict__) for n in target_notes]
    unused_preds = pred_events.copy()

    for note in notes:
        if note.matched:
            continue

        best_idx = None
        best_dt = float("inf")
        kind = note.kind

        for idx, pred in enumerate(unused_preds):
            p_time, p_type, px, py, _ = pred
            p_kind = NOTE_KIND_MAP.get(p_type)
            if p_kind != kind:
                continue

            dt = p_time - note.target_time_ms
            if abs(dt) > MAX_TIME_DIFF_MS:
                continue

            dist = math.hypot(px - note.x, py - note.y)
            if dist < coord_threshold and abs(dt) < abs(best_dt):
                best_dt = dt
                best_idx = idx

        if best_idx is not None:
            p_time, _, _, _, _ = unused_preds.pop(best_idx)
            note.matched = True
            note.hit_time_ms = p_time
            note.judge, _ = calc_judge(best_dt, kind)
        else:
            note.judge = "miss"

    # 分类统计
    stat: Dict[str, Any] = {
        cat: {"total": 0, "perfect": 0, "good": 0, "bad": 0, "miss": 0, "sum_score": 0}
        for cat in ("tap", "flick")
    }

    for n in notes:
        cat = n.kind
        stat[cat]["total"] += 1
        stat[cat][n.judge] += 1
        stat[cat]["sum_score"] += SCORE_WEIGHT[cat][n.judge]

    tap_total = stat["tap"]["total"]
    flick_total = stat["flick"]["total"]
    all_total = tap_total + flick_total
    all_score = stat["tap"]["sum_score"] + stat["flick"]["sum_score"]

    stat["overall"] = {
        "total": all_total,
        "avg_score": all_score / all_total if all_total > 0 else 0.0,
    }
    return notes, stat


# ---------------------------------------------------------------------------
# 真值解析模块（自包含，不依赖 dataset.py）
# ---------------------------------------------------------------------------

def parse_target_notes(
    jsonl_path: Path,
    csv_path: Path,
) -> List[NoteRecord]:
    """
    从 BeatFlow 格式文件中解析谱面真值。
      - csv：帧号与音频时间的映射表
      - jsonl：每帧的事件标注

    过滤 bad 标记的异常事件，仅保留 down/flick 有效音符。
    """
    # 1. 建立帧号 → 音频时间（毫秒）映射
    frame2audio: Dict[int, float] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(row["frame"])
            audio_sec = float(row["audio_position"])
            frame2audio[frame_idx] = audio_sec * 1000.0

    # 2. 读取原始事件
    raw_records: Dict[int, dict] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_records[int(obj["frame"])] = obj

    # 3. 提取有效音符
    notes: List[NoteRecord] = []
    note_id = 0
    for frame_idx, frame_data in raw_records.items():
        if frame_idx not in frame2audio:
            continue
        time_ms = frame2audio[frame_idx]

        for event in frame_data.get("events", []):
            if event.get("bad"):
                continue
            phase = event.get("phase", "")
            if phase == "down":
                kind = "tap"
            elif phase == "flick":
                kind = "flick"
            else:
                continue

            notes.append(NoteRecord(
                note_id=note_id,
                kind=kind,
                target_time_ms=time_ms,
                x=float(event["x"]),
                y=float(event["y"]),
            ))
            note_id += 1

    return notes


# ---------------------------------------------------------------------------
# 模型推理模块（滑动窗口 + GRU 流式续传 + 上升沿事件检测）
# ---------------------------------------------------------------------------

def run_model_on_map(
    model: Model,
    video_path: Path,
    csv_path: Path,
    device: str,
) -> Tuple[List[Tuple[float, int, float, float, int]], Dict[str, float]]:
    """
    对单张谱面视频做流式推理，提取有效 tap/flick 事件。

    处理流程：
      - 帧缓冲区维持序列长度，滑动窗口更新
      - GRU 隐状态持续回传，保证时序记忆连续
      - warmup 阶段仅更新状态，不输出预测事件
      - 每个槽位独立做上升沿检测，避免重复触发事件
      - 坐标值域映射：tanh [-1,1] → [0,1]，可选 Y 轴翻转
    """
    # 时间映射表
    frame2audio: Dict[int, float] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(row["frame"])
            audio_sec = float(row["audio_position"])
            frame2audio[frame_idx] = audio_sec * 1000.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[错误] 无法打开视频：{video_path.name}")
        return [], {
            "infer_time_s": 0,
            "total_frames": 0,
            "fps": 0,
            "peak_mem_mb": 0,
        }

    pred_events: List[Tuple[float, int, float, float, int]] = []
    frame_buffer: List[torch.Tensor] = []
    frame_idx = 0
    total_frames = 0
    hidden_state = None
    initialized = False
    n_slot = 0
    prev_slot_action: List[int] = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.eval()
    t_start = time.time()

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1

            # 图像预处理（与训练流程一致）
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224))
            frame = frame.astype(np.float32) / 255.0
            frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)
            frame_buffer.append(frame_tensor.to(device))

            # 滑动窗口维护
            if len(frame_buffer) > SEQ_LEN:
                frame_buffer.pop(0)

            if len(frame_buffer) < SEQ_LEN:
                frame_idx += 1
                continue

            # 模型前向推理
            seq = torch.stack(frame_buffer, dim=0).unsqueeze(0)
            outputs = model(seq, h=hidden_state)
            logits, coords, hidden_state = outputs[:3]

            # 首次推理：动态获取槽位数
            if not initialized:
                n_slot = logits.shape[2]
                prev_slot_action = [Action_type.TYPE_IDLE] * n_slot
                initialized = True

            last_logit = logits[0, -1]
            last_coord = coords[0, -1]

            # 预热阶段：只更新状态，不收集事件
            if frame_idx < WARMUP_FRAMES:
                for s in range(n_slot):
                    prev_slot_action[s] = int(torch.argmax(last_logit[s], dim=0).item())
                frame_idx += 1
                continue

            # 每个槽位独立做上升沿检测
            for s in range(n_slot):
                act_type = int(torch.argmax(last_logit[s], dim=0).item())

                # 坐标值域映射 [-1, 1] → [0, 1]
                x_raw = last_coord[s][0].item()
                y_raw = last_coord[s][1].item()
                x = (x_raw + 1.0) / 2.0
                y = (y_raw + 1.0) / 2.0
                if FLIP_Y:
                    y = 1.0 - y

                # 上升沿触发：仅 idle → 动作 时生成事件
                if prev_slot_action[s] == Action_type.TYPE_IDLE:
                    if act_type in (Action_type.TYPE_DOWN, Action_type.TYPE_FLICK):
                        if frame_idx in frame2audio:
                            t_ms = frame2audio[frame_idx]
                            pred_events.append((t_ms, act_type, x, y, s))

                prev_slot_action[s] = act_type

            frame_idx += 1

    infer_time = time.time() - t_start
    cap.release()

    # 性能指标统计
    peak_mem_mb = 0.0
    if device == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    perf = {
        "infer_time_s": round(infer_time, 3),
        "total_frames": total_frames,
        "fps": round(total_frames / infer_time, 2) if infer_time > 0 else 0,
        "peak_mem_mb": round(peak_mem_mb, 2),
    }
    return pred_events, perf


# ---------------------------------------------------------------------------
# 单谱面评测入口
# ---------------------------------------------------------------------------

def benchmark_one_map(
    model: Model,
    map_folder: Path,
    model_name: str,
) -> Optional[Dict[str, Any]]:
    """评测单个模型在单张谱面上的表现，异常兜底不中断整体流程。"""
    try:
        if DEBUG_MODE:
            print(f"\n[谱面] {map_folder.name}")

        # 匹配 BeatFlow 数据集文件名格式
        jsonl_file = next(map_folder.glob("fingers-*.jsonl"), None)
        csv_file   = next(map_folder.glob("recording-*.csv"), None)
        video_file = next(map_folder.glob("recording-*.mp4"), None)

        if not all((jsonl_file, csv_file, video_file)):
            print(f"[跳过] {map_folder.name}：文件缺失")
            return None

        target_notes = parse_target_notes(jsonl_file, csv_file)
        pred_events, perf = run_model_on_map(model, video_file, csv_file, DEVICE)

        if AUTO_TIME_ALIGN:
            offset = find_best_time_offset(pred_events, target_notes, COORD_THRESHOLD)
            pred_events = [(t + offset, typ, x, y, s) for t, typ, x, y, s in pred_events]
            if DEBUG_MODE:
                print(f"[信息] 自动校准时间偏移：{offset:.1f} ms")

        _, stat = match_prediction_to_notes(pred_events, target_notes, COORD_THRESHOLD)
        stat["map_name"] = map_folder.name
        stat["model_name"] = model_name
        stat["perf"] = perf

        if DEBUG_MODE:
            avg = stat["overall"]["avg_score"]
            fps = perf["fps"]
            print(f"[完成] 平均分={avg:.2f} | FPS={fps:.1f}")

        return stat

    except Exception as exc:
        print(f"[异常] 谱面 {map_folder.name} 出错：{str(exc)}")
        return None


# ---------------------------------------------------------------------------
# 结果导出与汇总
# ---------------------------------------------------------------------------

def write_csv_result(all_stats: List[Dict[str, Any]]) -> None:
    """导出完整评测结果到 CSV 文件。"""
    header = [
        "模型名", "谱面名",
        "tap总数", "tap_perfect", "tap_good", "tap_bad", "tap_miss", "tap平均分",
        "flick总数", "flick_perfect", "flick_good", "flick_bad", "flick_miss", "flick平均分",
        "整体平均分",
        "推理耗时_秒", "总帧数", "FPS", "峰值显存_MB",
    ]

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        for s in all_stats:
            tap = s["tap"]
            flick = s["flick"]
            row = {
                "模型名":   s["model_name"],
                "谱面名":   s["map_name"],
                "tap总数":  tap["total"],
                "tap_perfect": tap["perfect"],
                "tap_good":    tap["good"],
                "tap_bad":     tap["bad"],
                "tap_miss":    tap["miss"],
                "tap平均分":   tap["sum_score"] / tap["total"] if tap["total"] else 0.0,
                "flick总数":   flick["total"],
                "flick_perfect": flick["perfect"],
                "flick_good":    flick["good"],
                "flick_bad":     flick["bad"],
                "flick_miss":    flick["miss"],
                "flick平均分":   flick["sum_score"] / flick["total"] if flick["total"] else 0.0,
                "整体平均分":   s["overall"]["avg_score"],
                "推理耗时_秒":  s["perf"]["infer_time_s"],
                "总帧数":      s["perf"]["total_frames"],
                "FPS":         s["perf"]["fps"],
                "峰值显存_MB": s["perf"]["peak_mem_mb"],
            }
            writer.writerow(row)


def print_summary(all_stats: List[Dict[str, Any]]) -> None:
    """在终端打印所有模型的横向汇总表。"""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_stats:
        groups.setdefault(s["model_name"], []).append(s)

    print("\n" + "=" * 62)
    print(" 模型横向性能汇总")
    print("-" * 62)
    print(f"{'模型名':<20} {'平均分':<10} {'平均FPS':<10} {'谱面数':<8}")
    print("-" * 62)

    for name, stats in groups.items():
        avg_score = sum(s["overall"]["avg_score"] for s in stats) / len(stats)
        avg_fps   = sum(s["perf"]["fps"] for s in stats) / len(stats)
        print(f"{name:<20} {avg_score:<10.2f} {avg_fps:<10.2f} {len(stats):<8}")

    print("=" * 62)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 56)
    print(" Phigros 模型性能评测 Benchmark")
    print("=" * 56)

    # 扫描模型权重
    ckpt_list = sorted(MODEL_DIR.glob("*.pt"))
    if not ckpt_list:
        print("[警告] 未找到模型权重，将使用随机初始化运行")
        ckpt_list = [None]

    # 扫描谱面目录
    map_folders = [p for p in MAP_ROOT.iterdir() if p.is_dir()]
    print(f"[信息] 发现 {len(ckpt_list)} 个模型，{len(map_folders)} 张谱面")

    if DEBUG_MODE:
        map_folders = map_folders[:1]
        print("[调试] 调试模式已开启：仅评测第一张谱面")

    all_stats: List[Dict[str, Any]] = []

    for ckpt_path in ckpt_list:
        model = Model().to(DEVICE)
        if ckpt_path is not None:
            state = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(state)
            model_name = ckpt_path.stem
        else:
            model_name = "random_init"

        model.eval()
        print(f"\n===== 正在评测模型：{model_name} =====")

        for folder in map_folders:
            result = benchmark_one_map(model, folder, model_name)
            if result is not None:
                all_stats.append(result)

    # 导出结果 + 打印汇总
    write_csv_result(all_stats)
    print_summary(all_stats)
    print(f"\n[完成] 全部评测结束，结果已保存至：{OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
