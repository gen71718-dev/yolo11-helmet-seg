"""单路视频跟踪 + PPE 归属：YOLO11-seg + ByteTrack。.

只改下面「配置区」的 MODEL 和 SOURCE，然后直接运行：
    conda run -n yolo python track_video.py

流程：每帧检测 → person 建轨迹 → helmet/no-helmet/vest/no-vest 按几何位置归属到人
→ 丢掉落不到人身上的 PPE → 按 1 秒窗口平滑每个人的头部/躯干状态。

输出（runs/track/时间戳目录/）：
    track.mp4           person 轨迹 ID + 平滑状态（H=头部 V=躯干）+ 已归属的 PPE 框
    tracks.csv          原始检测（assigned_tid = 归属到哪个 person）
    person_states.csv   每个 person 每帧的原始/平滑状态
    still.jpg           第一帧有 person 的画面
"""

# ============================ 配置区：只改这里 ============================
MODEL = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg\weights\best.pt"
SOURCE = r"D:\download\YOLO11\test_video\af425df4af49e3a30c6bc27b4151f7e8.mp4"  # 视频文件路径；填 "0" 表示本机摄像头
OUT_DIR = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\track"

CONF = 0.25  # 检测置信度阈值
IOU = 0.45  # NMS 重叠阈值
IMGSZ = 640  # 推理尺寸
DEVICE = ""  # ""=自动；"0"=第一块显卡；"cpu"=CPU
HALF = True  # 半精度推理，仅 GPU 可用
TRACKER = "bytetrack.yaml"

# 类别 id 对应 helmet_new 的顺序：0 helmet 1 no-helmet 2 no-vest 3 person 4 vest
PERSON_CLASS = 3
HEAD_CLASSES = (0, 1)  # 和头部比较的类：helmet / no-helmet
TORSO_CLASSES = (2, 4)  # 和躯干比较的类：no-vest / vest
CLASSES = (0, 1, 2, 3, 4)  # 参与检测的类别；空元组=全部

# ---- PPE 归属规则 ----
ATTRIBUTE_PPE = True
HEAD_RATIO = 0.40  # 头盔类必须落在 person 框顶部 40% 以内
TORSO_TOP = 0.10  # 躯干类允许的纵向范围（相对 person 框高度）
TORSO_BOTTOM = 0.90
MIN_PERSON_HEIGHT = 40  # person 框高度小于这个像素数不归属 PPE
DRAW_UNASSIGNED = False  # 归属不到人的 PPE 框不画（仍记录在 CSV）

# ---- 状态平滑（消除逐帧闪烁）----
STATE_WINDOW_S = 1.0  # 最近 1 秒内的观测参与投票
STATE_MIN_OBS = 3  # 窗口内至少 3 次观测才更新状态
STATE_HOLD_S = 3.0  # 超过 3 秒没有任何观测才把状态置回未知（避免稀疏观测把标签闪没）

SAMPLE_FPS = 0  # 0=每帧都推理；如填 5 表示每秒只取 5 帧推理
MAX_FRAMES = 0  # 0=不限；冒烟测试可设 100

SAVE_VIDEO = True
SAVE_CSV = True
SAVE_STILL = True
SHOW = False  # True=弹窗实时显示，按 q 退出
LINE_WIDTH = 2
LABEL_FONT = 12  # person 标签字号（画幅大时自动字号会互相压住）
MASK_ALPHA = 0.35
WARMUP = 5  # 前几帧含初始化开销，不算进 FPS 统计
# ==========================================================================

import csv
import os
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors


def parse_source(source):
    text = str(source).strip()
    if text.isdigit():
        return int(text)
    p = Path(text).expanduser().resolve()
    if not p.exists():
        raise SystemExit(f'[错误] 找不到视频：{p}（改顶部 SOURCE，或填 "0" 用摄像头）')
    return str(p)


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def attribute_person(ppe_box, ppe_cls, persons):
    """返回 PPE 应归属的 person track_id；归属不上返回 None。."""
    cx, cy = center(ppe_box)
    ppe_w, ppe_h = ppe_box[2] - ppe_box[0], ppe_box[3] - ppe_box[1]
    best_tid, best_iou = None, -1.0
    for tid, box, _ in persons:
        px1, py1, px2, py2 = box
        pw, ph = px2 - px1, py2 - py1
        if ph < MIN_PERSON_HEIGHT:
            continue
        if not (px1 <= cx <= px2 and py1 <= cy <= py2):
            continue
        rel_y = (cy - py1) / ph
        if ppe_cls in HEAD_CLASSES:
            if rel_y > HEAD_RATIO:  # 头盔必须在头部区域，排除拎在手里/放在地上
                continue
            if ppe_w > 0.9 * pw:
                continue
        else:
            if not (TORSO_TOP <= rel_y <= TORSO_BOTTOM):
                continue
            if ppe_h > 0.8 * ph or ppe_w > 1.1 * pw:
                continue
        score = iou(box, ppe_box)
        if score > best_iou:
            best_tid, best_iou = tid, score
    return best_tid


class StateSmoother:
    """按滑动窗口投票，把逐帧闪烁的 PPE 观测变成稳定状态。."""

    def __init__(self, window_frames, min_obs, hold_frames):
        self.window = window_frames
        self.min_obs = min_obs
        self.hold = hold_frames
        self.tracks = {}

    def update(self, tid, frame, head_label, torso_label):
        st = self.tracks.setdefault(
            tid,
            {
                "obs": {"head": deque(), "torso": deque()},
                "state": {"head": None, "torso": None},
                "last": {"head": None, "torso": None},
            },
        )
        labels = {"head": head_label, "torso": torso_label}
        out = {}
        for attr in ("head", "torso"):
            dq = st["obs"][attr]
            if labels[attr]:
                dq.append((frame, labels[attr]))
                st["last"][attr] = frame
            while dq and dq[0][0] <= frame - self.window:
                dq.popleft()
            counts = Counter(label for _, label in dq)
            prev = st["state"][attr]
            if sum(counts.values()) >= self.min_obs and counts:
                top = counts.most_common(2)
                if len(top) == 1 or top[0][1] > top[1][1]:
                    state = top[0][0]
                else:  # 平票：保持上一状态，避免来回切
                    state = prev if prev in (top[0][0], top[1][0]) else None
            else:
                last = st["last"][attr]
                state = prev if last is not None and frame - last <= self.hold else None
            st["state"][attr] = state
            out[attr] = state
        return out


def draw_result(frame, result, persons, ppe_draw, states, names, person_cls):
    person_polys = []
    if result.masks is not None and len(result.masks.xy):
        for poly, cid in zip(result.masks.xy, result.boxes.cls.tolist()):
            if int(cid) == person_cls and poly is not None and len(poly) >= 3:
                person_polys.append(np.asarray(poly, dtype=np.int32))
    if person_polys:
        overlay = frame.copy()
        for poly in person_polys:
            cv2.fillPoly(overlay, [poly], colors(person_cls, True))
        frame = cv2.addWeighted(overlay, MASK_ALPHA, frame, 1 - MASK_ALPHA, 0)

    code = {
        names.get(0): "Y",
        names.get(1): "N",  # helmet / no-helmet
        names.get(4): "Y",
        names.get(2): "N",  # vest / no-vest
    }
    ann = Annotator(frame, line_width=LINE_WIDTH, font_size=LABEL_FONT)
    for tid, box, cf in persons:
        st = states.get(tid, {})
        head = code.get(st.get("head"), "?")
        torso = code.get(st.get("torso"), "?")
        label = f"#{tid} H:{head} V:{torso} {cf:.2f}"
        ann.box_label(box, label, color=colors(person_cls, True))

    for cls_id, box, cf in ppe_draw:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colors(cls_id, True), 1)
        cv2.putText(
            frame,
            f"{names.get(cls_id, cls_id)} {cf:.2f}",
            (x1 + 2, max(y1 - 3, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colors(cls_id, True),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        "H:Y=helmet N=no-helmet ?=unknown   V:Y=vest N=no-vest",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return frame


def main():
    model_path = Path(MODEL).expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"[错误] 找不到 MODEL：{model_path}")
    src = parse_source(SOURCE)

    model = YOLO(str(model_path))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"[错误] 打不开视频源：{src}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    step = max(1, round(src_fps / SAMPLE_FPS)) if SAMPLE_FPS > 0 else 1
    out_fps = src_fps / step
    window_frames = max(3, round(src_fps / step * STATE_WINDOW_S))
    hold_frames = max(3, round(src_fps / step * STATE_HOLD_S))
    smoother = StateSmoother(window_frames, STATE_MIN_OBS, hold_frames)

    out_dir = Path(OUT_DIR).expanduser().resolve() / time.strftime("track_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if SAVE_VIDEO:
        writer = cv2.VideoWriter(str(out_dir / "track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
        if not writer.isOpened():
            raise SystemExit(f"[错误] 无法创建视频文件：{out_dir / 'track.mp4'}")

    det_file = det_writer = state_file = state_writer = None
    if SAVE_CSV:
        det_file = open(out_dir / "tracks.csv", "w", newline="", encoding="utf-8-sig")
        det_writer = csv.writer(det_file)
        det_writer.writerow(
            [
                "frame",
                "time_s",
                "track_id",
                "assigned_tid",
                "class_id",
                "class_name",
                "conf",
                "x1",
                "y1",
                "x2",
                "y2",
                "foot_x",
                "foot_y",
            ]
        )
        state_file = open(out_dir / "person_states.csv", "w", newline="", encoding="utf-8-sig")
        state_writer = csv.writer(state_file)
        state_writer.writerow(
            [
                "frame",
                "time_s",
                "track_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "foot_x",
                "foot_y",
                "head_raw",
                "torso_raw",
                "head_state",
                "torso_state",
                "conf_helmet",
                "conf_no_helmet",
                "conf_vest",
                "conf_no_vest",
            ]
        )

    print(f"模型   {model_path}")
    print(f"视频   {src}")
    print(
        f"参数   imgsz={IMGSZ} conf={CONF} iou={IOU} half={HALF} 平滑窗口={window_frames}帧/{STATE_WINDOW_S}s "
        f"最少观测={STATE_MIN_OBS}"
    )
    print(f"输出   {out_dir}")

    stats = defaultdict(lambda: {"frames": 0, "raw_head": [], "raw_torso": [], "state_head": [], "state_torso": []})
    raw_counts = Counter()
    attributed_counts = Counter()
    unassigned_counts = Counter()
    dup_dropped = 0
    conflicts = 0

    idx = frames = det_rows = state_rows = 0
    infer_times = []
    still_saved = False
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % step:
            continue
        if MAX_FRAMES and frames >= MAX_FRAMES:
            break

        t0 = time.perf_counter()
        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            conf=CONF,
            iou=IOU,
            imgsz=IMGSZ,
            device=DEVICE or None,
            half=HALF,
            classes=list(CLASSES) if CLASSES else None,
            verbose=False,
        )
        dt = time.perf_counter() - t0
        if frames >= WARMUP:
            infer_times.append(dt)

        r = results[0]
        ids = r.boxes.id.tolist() if r.boxes.id is not None else [None] * len(r.boxes)
        boxes = r.boxes.xyxy.tolist()
        clss = [int(c) for c in r.boxes.cls.tolist()]
        confs = r.boxes.conf.tolist()
        time_s = idx / src_fps

        persons = [
            (int(tid), box, cf)
            for box, cid, cf, tid in zip(boxes, clss, confs, ids)
            if cid == PERSON_CLASS and tid is not None
        ]
        person_ids = {tid for tid, _, _ in persons}

        # ---- PPE 归属 ----
        best_ppe = {}  # (tid, cls) -> (conf, box)
        ppe_rows = []
        for box, cid, cf in zip(boxes, clss, confs):
            if cid == PERSON_CLASS:
                continue
            assigned_tid = attribute_person(box, cid, persons) if ATTRIBUTE_PPE else None
            raw_counts[names.get(cid, cid)] += 1
            if assigned_tid is None:
                unassigned_counts[names.get(cid, cid)] += 1
            else:
                attributed_counts[names.get(cid, cid)] += 1
                key = (assigned_tid, cid)
                if key in best_ppe:
                    dup_dropped += 1
                    if cf > best_ppe[key][0]:
                        best_ppe[key] = (cf, box)
                else:
                    best_ppe[key] = (cf, box)
            ppe_rows.append((box, cid, cf, assigned_tid))

        # ---- 同一人同类只留最高分；头部/躯干组内互斥取高分 ----
        per_tid = defaultdict(dict)
        for (tid, cid), (cf, box) in best_ppe.items():
            per_tid[tid][cid] = (cf, box)
        head_labels, torso_labels = {}, {}
        for tid, d in per_tid.items():
            head = [(cid, v[0]) for cid, v in d.items() if cid in HEAD_CLASSES]
            torso = [(cid, v[0]) for cid, v in d.items() if cid in TORSO_CLASSES]
            if len(head) > 1:
                conflicts += 1
            if len(torso) > 1:
                conflicts += 1
            if head:
                head_labels[tid] = names.get(max(head, key=lambda x: x[1])[0])
            if torso:
                torso_labels[tid] = names.get(max(torso, key=lambda x: x[1])[0])

        # ---- 状态平滑 ----
        states = {}
        for tid in person_ids:
            states[tid] = smoother.update(tid, idx, head_labels.get(tid), torso_labels.get(tid))

        # ---- CSV ----
        if det_writer:
            for box, cid, cf, assigned_tid in ppe_rows:
                det_writer.writerow(
                    [
                        idx,
                        f"{time_s:.3f}",
                        "",
                        int(assigned_tid) if assigned_tid is not None else "",
                        cid,
                        names.get(cid, cid),
                        f"{cf:.4f}",
                        *[f"{v:.1f}" for v in box],
                        f"{(box[0] + box[2]) / 2:.1f}",
                        f"{box[3]:.1f}",
                    ]
                )
                det_rows += 1
            for tid, box, cf in persons:
                det_writer.writerow(
                    [
                        idx,
                        f"{time_s:.3f}",
                        tid,
                        tid,
                        PERSON_CLASS,
                        names.get(PERSON_CLASS, PERSON_CLASS),
                        f"{cf:.4f}",
                        *[f"{v:.1f}" for v in box],
                        f"{(box[0] + box[2]) / 2:.1f}",
                        f"{box[3]:.1f}",
                    ]
                )
                det_rows += 1
        if state_writer:
            for tid, box, cf in persons:
                st = states.get(tid, {})
                d = per_tid.get(tid, {})
                state_writer.writerow(
                    [
                        idx,
                        f"{time_s:.3f}",
                        tid,
                        *[f"{v:.1f}" for v in box],
                        f"{(box[0] + box[2]) / 2:.1f}",
                        f"{box[3]:.1f}",
                        head_labels.get(tid, ""),
                        torso_labels.get(tid, ""),
                        st.get("head") or "",
                        st.get("torso") or "",
                        f"{d.get(0, (0,))[0]:.4f}" if 0 in d else "",
                        f"{d.get(1, (0,))[0]:.4f}" if 1 in d else "",
                        f"{d.get(4, (0,))[0]:.4f}" if 4 in d else "",
                        f"{d.get(2, (0,))[0]:.4f}" if 2 in d else "",
                    ]
                )
                state_rows += 1

        # ---- 统计：逐帧原始状态 vs 平滑状态 ----
        for tid, box, cf in persons:
            s = stats[tid]
            s["frames"] += 1
            s["raw_head"].append(tid in head_labels)
            s["raw_torso"].append(tid in torso_labels)
            s["state_head"].append(states[tid]["head"])
            s["state_torso"].append(states[tid]["torso"])

        # ---- 画图 ----
        if DRAW_UNASSIGNED:
            ppe_draw = [(cid, box, cf) for box, cid, cf, _ in ppe_rows]
        else:
            ppe_draw = [(cid, box, cf) for box, cid, cf, atid in ppe_rows if atid is not None]
        vis = draw_result(frame, r, persons, ppe_draw, states, names, PERSON_CLASS)
        if writer:
            writer.write(vis)
        if SAVE_STILL and not still_saved and persons:
            cv2.imwrite(str(out_dir / "still.jpg"), vis)
            still_saved = True
        if SHOW:
            cv2.imshow("track", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[停止] 用户按 q 退出")
                break

        frames += 1
        if frames % 100 == 0:
            avg_ms = 1000 * sum(infer_times) / len(infer_times) if infer_times else 0
            print(f"  已处理 {frames} 帧（原视频帧 {idx}/{total or '?'}）  推理 {avg_ms:.1f} ms/帧")

    elapsed = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()
    if det_file:
        det_file.close()
    if state_file:
        state_file.close()
    if SHOW:
        cv2.destroyAllWindows()

    if frames == 0:
        raise SystemExit("[错误] 视频一帧都没读到，检查 SOURCE 是否是有效视频")

    def flips(seq):
        return sum(1 for a, b in zip(seq, seq[1:]) if a != b)

    avg_ms = 1000 * sum(infer_times) / len(infer_times) if infer_times else float("nan")
    print("\n[完成]")
    print(f"  处理帧数      {frames}（原视频共 {idx} 帧，跳帧步长 {step}）")
    print(f"  总用时        {elapsed:.1f} 秒")
    print(f"  端到端速度    {frames / elapsed:.1f} FPS")
    print(f"  平均推理      {avg_ms:.1f} ms/帧（已排除前 {WARMUP} 帧）")
    print(f"  person 轨迹   {len(stats)} 条")
    print(f"  原始 PPE       {dict(raw_counts)}")
    print(f"  已归属        {dict(attributed_counts)}")
    print(f"  未归属(丢弃)  {dict(unassigned_counts)}")
    print(f"  同类重复丢弃  {dup_dropped} 个；vest/no-vest 或 helmet/no-helmet 冲突 {conflicts} 次")

    print("\n[平滑效果] 原始逐帧翻转 → 平滑后状态切换（仅列≥30帧的轨迹）")
    for tid, s in sorted(stats.items(), key=lambda kv: -kv[1]["frames"]):
        if s["frames"] < 30:
            continue
        print(
            f"  person#{tid:<3} {s['frames']:<5}帧 | 头部 原始 {flips(s['raw_head']):<4} → 平滑 "
            f"{flips(s['state_head']):<3} | 躯干 原始 {flips(s['raw_torso']):<4} → 平滑 {flips(s['state_torso']):<3}"
        )

    print(f"\n  输出目录      {out_dir}")
    if SAVE_VIDEO:
        print(f"  标注视频      {out_dir / 'track.mp4'}")
    if SAVE_CSV:
        print(f"  原始检测      {out_dir / 'tracks.csv'}")
        print(f"  人员状态      {out_dir / 'person_states.csv'}")
    if still_saved:
        print(f"  首帧截图      {out_dir / 'still.jpg'}")


if __name__ == "__main__":
    main()
