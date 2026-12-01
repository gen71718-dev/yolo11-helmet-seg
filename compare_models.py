"""对比多个训练版本的 best.pt：同一套数据、同一组参数下比指标、参数、曲线图。.

用法：改下面「配置区」的版本路径，然后运行
    conda run -n yolo python compare_models.py

结果（不漏快照、不改任何 run）写到 OUT_DIR/<时间戳>/：
    compare.log      全部日志（参数差异、指标、图清单）
    summary.csv      指标总表
    report.md        可读报告
    <版本名>/        该版本 val 产物（曲线/混淆矩阵/预测图）+ compare_metrics.json
    pair_*.png       两个版本的同类图左右拼图
"""

# ============================ 配置区：只改这里 ============================
VERSIONS = [
    (
        "helmet_seg",
        r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg\weights\best.pt",
    ),
    (
        "helmet_seg2",
        r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg2\weights\best.pt",
    ),
    # 训练出新版本后加在这里，例如：
    # ("helmet_seg2", r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg2\weights\best.pt"),
]

DATA_YAML = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\datasets\helmet_new\helmet_new.yaml"
SPLIT = "val"  # 两个版本都用同一套数据，否则指标不可比
IMGSZ = 640
CONF = 0.001  # val 算 mAP 用低阈值，保证 PR 曲线完整
IOU = 0.7
ALARM_CONF = 0.25  # 业务阈值：统计每类检出条数
ALARM_IOU = 0.45
BENCH = True  # 单帧测速
BENCH_BATCHES = [1]
BENCH_WARMUP = 3
BENCH_RUNS = 30
BENCH_REPEAT = 2  # 测速跑几轮，取最好一轮（笔记本 GPU 有功耗/温度漂移）
OUT_DIR = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\compare"
DIFF_EPS = 0.02  # 指标差小于这个数视为持平（valid 样本少）
# ==========================================================================

import contextlib
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PAIR_IMAGES = [
    "MaskPR_curve.png",
    "MaskF1_curve.png",
    "MaskP_curve.png",
    "MaskR_curve.png",
    "BoxPR_curve.png",
    "BoxF1_curve.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "val_batch0_labels.jpg",
    "val_batch0_pred.jpg",
    "val_batch1_pred.jpg",
    "val_batch2_pred.jpg",
]
CSV_KEYS = [
    ("mask_map50", "mask mAP50"),
    ("mask_map50_95", "mask mAP50-95"),
    ("mask_p", "mask P"),
    ("mask_r", "mask R"),
    ("box_map50", "box mAP50"),
    ("box_map50_95", "box mAP50-95"),
]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_size(n):
    return f"{n / 1024 / 1024:.1f}MB"


def fmt_time(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def env_info():
    import platform

    info = {"python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception as e:
        info["torch_error"] = str(e)
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    return info


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def dataset_root(cfg, data_yaml):
    root = Path(cfg["path"]) if cfg.get("path") else Path(data_yaml).parent
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    return root


def split_images(root, cfg, split):
    key = "val" if split in ("val", "valid", "validation") else split
    rel = cfg.get(key)
    if not rel or isinstance(rel, (list, tuple)):
        raise SystemExit(f"[错误] {DATA_YAML} 里没有可用的 {key} 目录")
    img_dir = root / rel
    if not img_dir.is_dir():
        raise SystemExit(f"[错误] 验证图片目录不存在：{img_dir}")
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"[错误] {img_dir} 里没有图片")
    return img_dir, images


def label_dir_for(img_dir):
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() in ("images", "imgs", "image"):
            parts[i] = "labels"
            return Path(*parts)
    return img_dir.parent / "labels"


def gt_counts(img_dir, names):
    lbl_dir = label_dir_for(img_dir)
    per_class, n_img = Counter(), 0
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
        txt = lbl_dir / f"{img.stem}.txt"
        n_img += 1
        if not txt.exists():
            continue
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                per_class[int(float(parts[0]))] += 1
    out = (
        {names.get(i, str(i)): per_class.get(i, 0) for i in names}
        if names
        else {str(k): v for k, v in sorted(per_class.items())}
    )
    return n_img, out


def run_dir_of(weight_path):
    w = Path(weight_path)
    return w.parent.parent if w.parent.name == "weights" else w.parent


def read_args(run_dir):
    p = run_dir / "args.yaml"
    if not p.exists():
        return None
    try:
        return load_yaml(p)
    except Exception:
        return None


def read_digest(run_dir):
    p = run_dir / "dataset_fingerprint.json"
    if not p.exists():
        return None, None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("digest"), d.get("created")
    except Exception:
        return None, None


def per_class_ap50(metric, names):
    ap50 = getattr(metric, "ap50", None)
    if ap50 is None:
        return {}
    idx = getattr(metric, "ap_class_index", None)
    out = {}
    try:
        if idx is not None and len(idx) == len(ap50):
            for i, a in zip(idx, ap50):
                out[names.get(int(i), str(int(i)))] = float(a)
        else:
            keys = list(names.keys())
            for k, a in zip(keys, ap50):
                out[names.get(int(k), str(k))] = float(a)
    except Exception:
        pass
    return out


def val_metrics(res, names):
    out = {k: None for k, _ in CSV_KEYS}
    out["mask_ap50_per_class"] = {}
    out["box_ap50_per_class"] = {}
    seg = getattr(res, "seg", None)
    box = getattr(res, "box", None)
    if seg is not None:
        out["mask_map50"] = float(seg.map50)
        out["mask_map50_95"] = float(seg.map)
        out["mask_p"] = float(seg.mp)
        out["mask_r"] = float(seg.mr)
        out["mask_ap50_per_class"] = per_class_ap50(seg, names)
    if box is not None:
        out["box_map50"] = float(box.map50)
        out["box_map50_95"] = float(box.map)
        out["box_p"] = float(box.mp)
        out["box_r"] = float(box.mr)
        out["box_ap50_per_class"] = per_class_ap50(box, names)
    return out


def alarm_counts(model, images, names):
    total, per_img = Counter(), []
    for p in images:
        r = model.predict(source=str(p), imgsz=IMGSZ, conf=ALARM_CONF, iou=ALARM_IOU, verbose=False)[0]
        c = Counter(int(x) for x in r.boxes.cls.tolist()) if r.boxes is not None else Counter()
        total.update(c)
        per_img.append(sum(c.values()))
    by_class = (
        {names.get(i, str(i)): total.get(i, 0) for i in names}
        if names
        else {str(k): v for k, v in sorted(total.items())}
    )
    return {
        "total": sum(total.values()),
        "by_class": by_class,
        "per_image": {
            "min": min(per_img) if per_img else 0,
            "median": statistics.median(per_img) if per_img else 0,
            "max": max(per_img) if per_img else 0,
        },
    }


def bench_model(model, images):
    import numpy as np
    import torch
    from PIL import Image

    arrs = [np.array(Image.open(p).convert("RGB")) for p in images]
    out = {}
    for batch in BENCH_BATCHES:
        best = None
        for _ in range(max(1, BENCH_REPEAT)):
            src = [arrs[i % len(arrs)] for i in range(batch)]
            sync = torch.cuda.is_available()

            def once():
                if sync:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model.predict(src, imgsz=IMGSZ, conf=ALARM_CONF, iou=ALARM_IOU, verbose=False)
                if sync:
                    torch.cuda.synchronize()
                return (time.perf_counter() - t0) * 1000 / batch

            for _ in range(max(1, BENCH_WARMUP)):
                once()
            samples = sorted(once() for _ in range(max(1, BENCH_RUNS)))
            p95 = samples[min(len(samples) - 1, round(0.95 * (len(samples) - 1)))]
            stats = {
                "mean_ms": statistics.mean(samples),
                "median_ms": statistics.median(samples),
                "p95_ms": p95,
                "fps": 1000 / statistics.mean(samples),
            }
            if best is None or stats["median_ms"] < best["median_ms"]:
                best = stats
        out[batch] = best
    return out


def compose_pair(paths, labels, dst):
    from PIL import Image, ImageDraw, ImageFont

    imgs = [Image.open(p).convert("RGB") for p in paths]
    bar, pad = 34, 10
    width = sum(i.width for i in imgs) + pad * (len(imgs) - 1)
    height = max(i.height for i in imgs) + bar
    canvas = Image.new("RGB", (width, height), "white")
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    x = 0
    for im, label in zip(imgs, labels):
        canvas.paste(im, (x, bar))
        draw.text((x + 8, 7), label, fill="black", font=font)
        x += im.width + pad
    canvas.save(dst)


def plot_metric_bars(out_root, entries, cls_names):
    """每类 mask AP50 + 总体，按版本分组画柱状图；不依赖 ultralytics 的曲线图。."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"[提示] 画指标对比图失败：{e}")
        return None

    labels = [*list(cls_names), "mAP50(overall)"]
    data = []
    for e in entries:
        vals = [e["metrics"]["mask_ap50_per_class"].get(c) or 0.0 for c in cls_names]
        vals.append(e["metrics"]["mask_map50"] or 0.0)
        data.append(vals)

    x = np.arange(len(labels))
    width = 0.8 / max(1, len(entries))
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(labels)), 4))
    for i, e in enumerate(entries):
        ax.bar(x - 0.4 + width / 2 + i * width, data[i], width=width, label=e["label"])
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mask AP50")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_root / "metrics_compare.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path.name


def print_table(headers, rows):
    cols = len(headers)
    widths = [len(str(headers[i])) for i in range(cols)]
    for r in [headers, *rows]:
        for i in range(cols):
            widths[i] = max(widths[i], len(str(r[i])))
    line = "  ".join(str(headers[i]).ljust(widths[i]) for i in range(cols))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[i]).ljust(widths[i]) for i in range(cols)))


def diff_args(args_list):
    if any(a is None for a in args_list):
        return None
    keys = sorted(set().union(*(a.keys() for a in args_list)))
    skip = {"project", "name", "save_dir", "exist_ok", "verbose"}
    rows = []
    for k in keys:
        vals = [a.get(k) for a in args_list]
        if k in skip:
            continue
        if len({json.dumps(v, ensure_ascii=False, default=str) for v in vals}) > 1:
            rows.append([k] + [str(v) for v in vals])
    return rows


def main():
    versions = []
    missing = []
    for label, path in VERSIONS:
        p = Path(path).expanduser()
        if not p.exists():
            missing.append(str(p))
        versions.append({"label": label, "path": p})
    if missing:
        raise SystemExit("[错误] 找不到权重：\n  " + "\n  ".join(missing))
    if len({v["label"] for v in versions}) != len(versions):
        raise SystemExit("[错误] VERSIONS 里的版本名不能重复")
    if len({str(v["path"].resolve()) for v in versions}) != len(versions):
        print("[提示] 有版本指向同一个权重文件，指标会完全相同\n")

    data_yaml = Path(DATA_YAML).expanduser()
    if not data_yaml.exists():
        raise SystemExit(f"[错误] 找不到 DATA_YAML：{data_yaml}")
    cfg = load_yaml(data_yaml)
    root = dataset_root(cfg, data_yaml)
    img_dir, images = split_images(root, cfg, SPLIT)

    out_root = Path(OUT_DIR).expanduser() / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root.mkdir(parents=True, exist_ok=True)
    log_fh = open(out_root / "compare.log", "w", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(Tee(sys.stdout, log_fh)):
            run_compare(versions, out_root, data_yaml, cfg, root, img_dir, images)
    finally:
        log_fh.close()
    print(f"\n结果目录 {out_root}")


def run_compare(versions, out_root, data_yaml, cfg, root, img_dir, images):
    from ultralytics import YOLO

    # 类别名以 yaml 的 names 为准（classes.txt 可能残留别的类别）
    names = {}
    yaml_names = cfg.get("names")
    if isinstance(yaml_names, dict):
        names = {int(k): str(v) for k, v in yaml_names.items()}
    elif isinstance(yaml_names, list):
        names = {i: str(n) for i, n in enumerate(yaml_names)}
    if not names:
        classes_txt = root / "classes.txt"
        if classes_txt.exists():
            names = {
                i: ln.strip() for i, ln in enumerate(classes_txt.read_text(encoding="utf-8").splitlines()) if ln.strip()
            }

    print("=" * 78)
    print(f"模型版本对比  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)
    print(f"[环境] {env_info()}")
    print(f"[数据] {data_yaml}")
    n_gt, gt = gt_counts(img_dir, names)
    print(f"[数据] split={SPLIT}  图片 {n_gt} 张  GT 实例 " + "  ".join(f"{k}={v}" for k, v in gt.items()))
    print(f"[参数] imgsz={IMGSZ} conf={CONF} iou={IOU} | 业务阈值 conf={ALARM_CONF} iou={ALARM_IOU}")
    print(f"[输出] {out_root}")

    entries = []
    for v in versions:
        p = v["path"].resolve()
        run_dir = run_dir_of(p)
        args = read_args(run_dir)
        digest, fp_created = read_digest(run_dir)
        print(f"\n=== {v['label']} ===")
        print(f"权重   {p}")
        print(f"大小   {fmt_size(p.stat().st_size)}   修改 {fmt_time(p.stat().st_mtime)}")
        print(f"sha256 {sha256_file(p)[:12]}")
        print(f"run    {run_dir}")
        if digest:
            print(f"数据集指纹 {digest[:16]}（{fp_created}）")
        else:
            print("数据集指纹 缺失（该 run 没有 dataset_fingerprint.json）")
        print(f"参数   {args if args else 'args.yaml 缺失'}")

        # 按该版本训练时的 overlap_mask 验证，否则 mask 指标和 results.csv 对不上
        overlap = bool(args.get("overlap_mask", True)) if args else True
        print(f"验证   imgsz={IMGSZ} conf={CONF} iou={IOU} overlap_mask={overlap}")

        model = YOLO(str(p))
        model_nc = int(getattr(getattr(model, "model", None), "nc", 0) or 0)
        data_nc = len(names) if names else model_nc
        plots_ok = (model_nc == 0) or (model_nc == data_nc)
        if not plots_ok:
            print(f"[提示] 类别数不一致：模型 {model_nc} 类 / 数据 {data_nc} 类")
            print("       关闭曲线图（ultralytics 画图会 KeyError）；模型不会预测新增类，其 AP 记 0，均值仅供参考")
        bench = bench_model(model, images) if BENCH else {}
        res = model.val(
            data=str(data_yaml),
            split=SPLIT,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            overlap_mask=overlap,
            plots=plots_ok,
            verbose=False,
            project=str(out_root),
            name=v["label"],
            exist_ok=True,
        )
        res_names = {int(k): str(n) for k, n in (getattr(res, "names", None) or {}).items()}
        if res_names and not names:
            names = res_names
        label_names = {**res_names, **names}
        metrics = val_metrics(res, label_names)
        alarm = alarm_counts(model, images, label_names)

        entry = {
            "label": v["label"],
            "path": str(p),
            "size_mb": round(p.stat().st_size / 1024 / 1024, 2),
            "sha256": sha256_file(p),
            "mtime": fmt_time(p.stat().st_mtime),
            "run_dir": str(run_dir),
            "dataset_digest": digest,
            "args": args,
            "overlap_mask": overlap,
            "model_nc": model_nc,
            "data_nc": data_nc,
            "plots": plots_ok,
            "metrics": metrics,
            "alarm": alarm,
            "bench": bench,
            "val_dir": str(out_root / v["label"]),
        }
        entries.append(entry)
        (out_root / v["label"] / "compare_metrics.json").write_text(
            json.dumps(
                {k: entry[k] for k in ("label", "path", "sha256", "dataset_digest", "metrics", "alarm", "bench")},
                ensure_ascii=False,
                indent=2,
                default=float,
            ),
            encoding="utf-8",
        )

        print(
            f"\n[检出] conf={ALARM_CONF} 合计 {alarm['total']} 条  "
            + "  ".join(f"{k}={c}" for k, c in alarm["by_class"].items())
        )
        print(
            f"[检出] 每图条数 中位 {alarm['per_image']['median']}  min {alarm['per_image']['min']}  max {alarm['per_image']['max']}"
        )
        if bench:
            for b, s in bench.items():
                print(
                    f"[测速] batch={b}  平均 {s['mean_ms']:.2f}ms  中位 {s['median_ms']:.2f}ms  "
                    f"p95 {s['p95_ms']:.2f}ms  {s['fps']:.0f} FPS"
                )

        del model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------- 训练参数差异 ----------
    print("\n" + "=" * 78)
    print("[训练参数差异]（只列不同项）")
    rows = diff_args([e["args"] for e in entries])
    if rows is None:
        print("  有版本的 args.yaml 缺失，无法对比参数")
    elif not rows:
        print("  参数完全一致")
    else:
        print_table(["参数"] + [e["label"] for e in entries], rows)

    # ---------- 数据集指纹 ----------
    if len(entries) > 1:
        digests = [e["dataset_digest"] for e in entries]
        if all(digests) and len(set(digests)) > 1:
            print("\n[警告] 各版本训练用的数据集指纹不同，指标差异不能全归因于模型")
            for e in entries:
                print(f"  {e['label']}: {(e['dataset_digest'] or '缺失')[:16]}")

    # ---------- 指标 ----------
    print("\n" + "=" * 78)
    print(f"[验证指标] split={SPLIT}  {len(images)} 张  imgsz={IMGSZ} conf={CONF} iou={IOU}")
    headers = ["指标"] + [e["label"] for e in entries]
    if len(entries) == 2:
        headers.append("差(B-A)")
    mrows = []
    for key, title in CSV_KEYS:
        vals = [e["metrics"][key] for e in entries]
        row = [title] + [fmt(v) for v in vals]
        if len(entries) == 2:
            row.append("-" if None in vals else f"{vals[1] - vals[0]:+.4f}")
        mrows.append(row)
    print_table(headers, mrows)

    print("\n[每类 mask AP50]")
    cls_names = (
        list(names.values())
        if names
        else sorted(set().union(*(set(e["metrics"]["mask_ap50_per_class"]) for e in entries)))
    )
    ap_rows = []
    for cname in cls_names:
        vals = [e["metrics"]["mask_ap50_per_class"].get(cname) for e in entries]
        row = [cname] + [fmt(v) for v in vals]
        if len(entries) == 2:
            row.append("-" if None in vals else f"{vals[1] - vals[0]:+.4f}")
        ap_rows.append(row)
    if ap_rows:
        print_table(headers, ap_rows)

    print(f"\n[业务阈值检出] conf={ALARM_CONF}")
    alarm_rows = []
    for cname in cls_names:
        vals = [e["alarm"]["by_class"].get(cname, 0) for e in entries]
        row = [cname] + [str(v) for v in vals]
        if len(entries) == 2:
            row.append(f"{vals[1] - vals[0]:+d}")
        alarm_rows.append(row)
    alarm_rows.append(
        ["合计"]
        + [str(e["alarm"]["total"]) for e in entries]
        + ([f"{entries[1]['alarm']['total'] - entries[0]['alarm']['total']:+d}"] if len(entries) == 2 else [])
    )
    print_table(headers, alarm_rows)

    if BENCH:
        print("\n[测速]（多轮取最好，笔记本 GPU 有功耗漂移；差 <20% 别当结论）")
        brows = []
        for b in BENCH_BATCHES:
            vals = [e["bench"].get(b) for e in entries]
            row = [f"batch={b}"] + ["-" if s is None else f"{s['mean_ms']:.2f}ms / {s['fps']:.0f}FPS" for s in vals]
            if len(entries) == 2:
                row.append("-" if None in vals else f"{vals[1]['mean_ms'] - vals[0]['mean_ms']:+.2f}ms")
            brows.append(row)
        print_table(headers, brows)

    # ---------- 指标柱状对比图（不依赖 ultralytics 曲线） ----------
    bar_name = plot_metric_bars(out_root, entries, cls_names) if len(entries) >= 2 else None
    if bar_name:
        print(f"\n[对比图] {bar_name}（每类 mask AP50 分组柱状图）")

    # ---------- 对比图 ----------
    pair_rows = []
    saved = []
    for name in PAIR_IMAGES:
        paths = [out_root / e["label"] / name for e in entries]
        if all(p.exists() for p in paths):
            dst = out_root / f"pair_{Path(name).stem}.png"
            compose_pair(paths, [e["label"] for e in entries], dst)
            saved.append(dst.name)
            pair_rows.append([dst.name, "已保存"])
    print("\n[对比图]")
    if saved:
        for n in saved:
            print(f"  {n}")
    else:
        print("  没有可拼的图（每个版本 val 没产出同名图，或版本数不足 2）")

    # ---------- 结论 ----------
    print("\n" + "=" * 78)
    verdict = judge(entries)
    print("[结论] " + verdict)

    # ---------- 存表 ----------
    write_summary(out_root, entries, cls_names, names)
    write_report(
        out_root,
        entries,
        name_rows=mrows,
        ap_rows=ap_rows,
        pair_rows=([bar_name] if bar_name else []) + saved,
        verdict=verdict,
        data_yaml=data_yaml,
        n_gt=n_gt,
        gt=gt,
    )
    print(f"\n已保存 summary.csv / report.md / compare.log 到 {out_root}")


def judge(entries):
    if len(entries) < 2:
        return "只有一个版本，无法对比；加第二个 best.pt 后重跑"
    key = "mask_map50" if all(e["metrics"]["mask_map50"] is not None for e in entries) else "box_map50"
    vals = [e["metrics"][key] for e in entries]
    if any(v is None for v in vals):
        return "缺少可对比指标"
    order = sorted(range(len(entries)), key=lambda i: vals[i], reverse=True)
    best, second = order[0], order[1]
    gap = vals[best] - vals[second]
    metric = "mask mAP50" if key == "mask_map50" else "box mAP50"
    if gap < DIFF_EPS:
        return f"{metric} 差值 {gap:+.4f} < {DIFF_EPS}，视为持平；建议用同一段业务视频再比一次"
    return f"按 {metric}，{entries[best]['label']} 更好（{vals[best]:.4f} vs {vals[second]:.4f}，差 {gap:+.4f}）"


def write_summary(out_root, entries, cls_names, names):
    path = out_root / "summary.csv"
    headers = ["版本", "权重", "sha256", "大小MB", "权重时间", "数据集指纹"]
    headers += [title for _, title in CSV_KEYS]
    headers += [f"检出_{c}" for c in cls_names] + ["检出合计"]
    if BENCH:
        headers += [f"单帧ms(batch={b})" for b in BENCH_BATCHES]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for e in entries:
            row = [e["label"], e["path"], e["sha256"][:12], e["size_mb"], e["mtime"], (e["dataset_digest"] or "")[:16]]
            row += [fmt(e["metrics"][k]) for k, _ in CSV_KEYS]
            row += [e["alarm"]["by_class"].get(c, 0) for c in cls_names] + [e["alarm"]["total"]]
            if BENCH:
                row += [f"{e['bench'][b]['median_ms']:.2f}" if b in e["bench"] else "" for b in BENCH_BATCHES]
            w.writerow(row)


def write_report(out_root, entries, name_rows, ap_rows, pair_rows, verdict, data_yaml, n_gt, gt):
    labels = [e["label"] for e in entries]
    lines = []
    lines.append("# 模型版本对比\n")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 数据：`{data_yaml}`（{SPLIT}，{n_gt} 张）")
    lines.append("- GT 实例：" + "、".join(f"{k}={v}" for k, v in gt.items()))
    lines.append(f"- 参数：imgsz={IMGSZ} conf={CONF} iou={IOU}；业务阈值 conf={ALARM_CONF}")
    lines.append(f"- 环境：{env_info()}\n")

    lines.append("## 版本信息\n")
    lines.append("| 版本 | 权重 | sha256 | 大小 | 权重时间 | 数据集指纹 | overlap_mask | 类别(模型/数据) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for e in entries:
        lines.append(
            f"| {e['label']} | `{e['path']}` | {e['sha256'][:12]} | {e['size_mb']}MB | "
            f"{e['mtime']} | {(e['dataset_digest'] or '缺失')[:16]} | {e['overlap_mask']} | "
            f"{e['model_nc']}/{e['data_nc']} |"
        )

    if any(not e["plots"] for e in entries):
        lines.append(
            "\n> 类别数与数据不一致的版本已关闭曲线图；它们对新增类别的 AP 记 0，"
            "总体均值会被拉低，跨版本比较请看每类 AP。\n"
        )

    lines.append("\n## 训练参数差异\n")
    rows = diff_args([e["args"] for e in entries])
    if rows is None:
        lines.append("有版本的 args.yaml 缺失，无法对比\n")
    elif not rows:
        lines.append("参数完全一致\n")
    else:
        lines.append("| 参数 | " + " | ".join(labels) + " |")
        lines.append("|---" * (len(labels) + 1) + "|")
        for r in rows:
            lines.append("| " + " | ".join(str(x) for x in r) + " |")

    lines.append(f"\n## 验证指标（{SPLIT}，{n_gt} 张）\n")
    extra = "差(B-A)" if len(entries) == 2 else None
    lines.append("| 指标 | " + " | ".join(labels) + (f" | {extra} |" if extra else " |"))
    lines.append("|---" * (len(labels) + 1 + (1 if extra else 0)) + "|")
    for r in name_rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")

    if ap_rows:
        lines.append("\n## 每类 mask AP50\n")
        lines.append("| 类别 | " + " | ".join(labels) + (f" | {extra} |" if extra else " |"))
        lines.append("|---" * (len(labels) + 1 + (1 if extra else 0)) + "|")
        for r in ap_rows:
            lines.append("| " + " | ".join(str(x) for x in r) + " |")

    lines.append(f"\n## 业务阈值检出数（conf={ALARM_CONF}）\n")
    lines.append("| 版本 | 合计 | " + " | ".join(next(iter(entries))["alarm"]["by_class"].keys()) + " |")
    lines.append("|---" * (len(entries[0]["alarm"]["by_class"]) + 2) + "|")
    for e in entries:
        cells = [str(e["alarm"]["total"])] + [str(e["alarm"]["by_class"].get(c, 0)) for c in e["alarm"]["by_class"]]
        lines.append(f"| {e['label']} | " + " | ".join(cells) + " |")

    if BENCH:
        lines.append("\n## 测速（batch=1 中位毫秒，多轮取最好；差 <20% 别当结论）\n")
        lines.append("| 版本 | " + " | ".join(f"batch={b} 中位ms" for b in BENCH_BATCHES) + " |")
        lines.append("|---" * (len(BENCH_BATCHES) + 1) + "|")
        for e in entries:
            cells = [f"{e['bench'][b]['median_ms']:.2f}" if b in e["bench"] else "-" for b in BENCH_BATCHES]
            lines.append(f"| {e['label']} | " + " | ".join(cells) + " |")

    lines.append("\n## 结论\n")
    lines.append(f"{verdict}\n")
    lines.append(f"判定阈值：mAP50 差 < {DIFF_EPS} 视为持平（验证集只有 {n_gt} 张，噪声大）。\n")

    if pair_rows:
        lines.append("## 对比图\n")
        for p in pair_rows:
            lines.append(f"- `{p}`")
        lines.append("")
    (out_root / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
