"""YOLO 训练通用脚本：先校验数据集，再训练（或按旧 run 复现训练）。

只改下面「配置区」的路径和参数，然后直接运行：
    conda run -n yolo python train_yolo.py

支持检测（detect）和实例分割（segment），由 TASK 决定。
MODE="reproduce" 时按 REPRO_RUN_DIR 里保存的 args.yaml + 数据快照重训。
"""

# ============================ 配置区：只改这里 ============================
MODE = "train"            # train=正常训练；reproduce=按旧 run 的 args.yaml 重训
REPRO_RUN_DIR = r""       # reproduce 用：选择要复现的模型的run 目录（如 ...\runs\segment\helmet_seg2）
REPRO_DATA_YAML = ""      # reproduce 用；留空=自动用该 run 下 data_snapshot 里的 yaml

DATA_YAML = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\datasets\helmet_new\helmet_new.yaml"     #训练项目的配置文件
MODEL = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg\weights\best.pt"       #初始训练的模型
PROJECT_DIR = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment"
RUN_NAME = "helmet_seg3"    #存放的名字
TASK = "segment"          # segment / detect（要和 MODEL 及标签格式一致）

EPOCHS = 300
IMGSZ = 640
BATCH = 8
WORKERS = 4
PATIENCE = 30
DEVICE = ""               # ""=自动；"0"=第一块显卡；"cpu"=只用 CPU
CACHE = False             # 数据集小可以 True，大数据集吃内存就改 False
AUTO_SPLIT = 0.0          # valid 为空时从 train 抽这个比例（如 0.2）；0=不自动划分
OVERLAP_MASK = False      # False=实例掩码允许重叠（person 与 vest 互不抢像素）；True=ultralytics 默认，小实例会覆盖大实例重叠区
FINGERPRINT = True        # 训练前把数据集指纹写入本次 run 目录（dataset_fingerprint.json）
SNAPSHOT = True           # 训练前把当前 train/valid 存进本次 run 目录，保证以后能复现这批数据
SNAPSHOT_MODE = "hardlink"  # hardlink=图片硬链接（同盘不占空间）/ copy=真实复制 / labels=只存标签
DRY_RUN = False           # True=只校验数据集，不训练
# ==========================================================================

import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(data_yaml):
    import yaml

    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(cfg["path"]) if cfg.get("path") else Path(data_yaml).parent
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if not names:
        raise SystemExit(f"[错误] {data_yaml} 里没有 names")
    return cfg, root, [str(n) for n in names]


def list_images(img_dir):
    return sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def label_dir_for(img_dir):
    """images -> labels，保留后面的子目录层级（兼容 images/train 和 train/images）。"""
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() in ("images", "imgs", "image"):
            parts[i] = "labels"
            return Path(*parts)
    return img_dir.parent / "labels"


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_info():
    import platform

    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception as e:  # torch 缺失时仍能生成指纹
        info["torch_error"] = str(e)
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    return info


def build_fingerprint(data_yaml, root, cfg, names, model_path):
    """记录本次训练用的数据版本：每张图/标签的 md5 + 每类实例数与图数 + 一个总摘要。"""
    splits, lines = {}, []
    for split, rel in (("train", cfg.get("train")), ("valid", cfg.get("val"))):
        if not rel or isinstance(rel, (list, tuple)):
            continue
        img_dir = root / rel
        lbl_dir = label_dir_for(img_dir)
        images = list_images(img_dir)
        inst, imgs_cls, files = Counter(), Counter(), []
        for img in images:
            txt = lbl_dir / f"{img.stem}.txt"
            entry = {"file": img.name, "image_md5": file_md5(img)}
            if txt.exists():
                entry["label_md5"] = file_md5(txt)
                seen = set()
                for line in txt.read_text(encoding="utf-8").splitlines():
                    p = line.split()
                    if not p:
                        continue
                    cid = int(float(p[0]))
                    inst[cid] += 1
                    seen.add(cid)
                for c in seen:
                    imgs_cls[c] += 1
            files.append(entry)
            lines.append(f"{split}/{img.name}:{entry['image_md5']}:{entry.get('label_md5', '')}")
        splits[split] = {
            "images": len(images),
            "labels": sum(1 for e in files if "label_md5" in e),
            "per_class_instances": {names[k]: inst.get(k, 0) for k in range(len(names))},
            "per_class_images": {names[k]: imgs_cls.get(k, 0) for k in range(len(names))},
            "files": files,
        }
    return {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_yaml": str(data_yaml),
        "model": str(model_path),
        "task": TASK,
        "params": {
            "epochs": EPOCHS, "imgsz": IMGSZ, "batch": BATCH,
            "patience": PATIENCE, "overlap_mask": OVERLAP_MASK, "seed": 0,
        },
        "digest": hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest(),
        "env": env_info(),
        "splits": splits,
    }


def make_snapshot(run_dir, data_yaml, root, cfg, names, model_path, fingerprint):
    """把本次训练用的 train/valid（图片+标签）复制进 run 目录，并生成可恢复的 yaml。

    复制完会重新算一遍指纹，和训练用的指纹比对；不一致就中止，避免存下错的数据。
    """
    import yaml

    snap = run_dir / "data_snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    mode = SNAPSHOT_MODE if SNAPSHOT_MODE in ("hardlink", "copy", "labels") else "hardlink"
    copied = {"train": 0, "valid": 0, "labels": 0, "linked": 0}

    def place_image(src_file, dst_file):
        if mode == "copy":
            shutil.copy2(src_file, dst_file)
            return
        try:
            os.link(src_file, dst_file)  # 同盘硬链接，不额外占空间
            copied["linked"] += 1
        except OSError:
            shutil.copy2(src_file, dst_file)  # 跨盘/文件系统不支持时退回复制

    for split, rel in (("train", cfg.get("train")), ("valid", cfg.get("val"))):
        if not rel or isinstance(rel, (list, tuple)):
            continue
        src = root / rel
        lbl_src = label_dir_for(src)
        img_dst = snap / split / "images"
        lbl_dst = snap / split / "labels"
        lbl_dst.mkdir(parents=True, exist_ok=True)
        if mode != "labels":
            img_dst.mkdir(parents=True, exist_ok=True)
            for p in src.iterdir():
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    place_image(p, img_dst / p.name)
                    copied[split] += 1
        for p in lbl_src.glob("*.txt"):
            shutil.copy2(p, lbl_dst / p.name)
            copied["labels"] += 1

    snap_cfg = dict(cfg)
    snap_cfg["path"] = str(snap)
    snap_yaml = snap / data_yaml.name
    snap_yaml.write_text(
        yaml.safe_dump(snap_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    for extra in ("classes.txt",):
        if (root / extra).exists():
            shutil.copy2(root / extra, snap / extra)
    if model_path.exists():
        shutil.copy2(model_path, run_dir / f"start_weights{model_path.suffix}")

    extra = f"（其中硬链接 {copied['linked']} 张，不额外占空间）" if copied["linked"] else ""
    print(f"[快照] train {copied['train']} 图 / valid {copied['valid']} 图 / 标签 {copied['labels']} 个{extra} -> {snap}")

    if fingerprint is None:
        print("[快照] 未生成指纹，跳过一致性校验")
        return True
    if mode == "labels":
        print("[快照] 只存了标签；以后恢复训练需要自备原图（清单和 md5 在 dataset_fingerprint.json）")
        return True

    snap_cfg2, snap_root, snap_names = load_config(str(snap_yaml))
    snap_fp = build_fingerprint(snap_yaml, snap_root, snap_cfg2, snap_names, model_path)
    if snap_fp["digest"] != fingerprint["digest"]:
        print("[错误] 快照指纹和训练数据不一致（复制期间数据被改动？）")
        print(f"  训练数据 {fingerprint['digest'][:16]}  快照 {snap_fp['digest'][:16]}")
        raise SystemExit(1)
    print(f"[快照] 指纹校验一致 {snap_fp['digest'][:12]}")
    return True


def next_run_dir(project_dir, run_name):
    d = project_dir / run_name
    if d.exists():
        n = 2
        while (project_dir / f"{run_name}{n}").exists():
            n += 1
        d = project_dir / f"{run_name}{n}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_reproduce():
    """按旧 run 的 args.yaml + 数据快照重训；先核对指纹，数据不一致直接中止。"""
    if not REPRO_RUN_DIR:
        raise SystemExit("[错误] MODE=reproduce 时必须填 REPRO_RUN_DIR")
    src = Path(REPRO_RUN_DIR).expanduser().resolve()
    if not src.is_dir():
        raise SystemExit(f"[错误] REPRO_RUN_DIR 不存在：{src}")
    args_yaml = src / "args.yaml"
    fp_json = src / "dataset_fingerprint.json"
    start = src / "start_weights.pt"
    if not args_yaml.exists():
        raise SystemExit(f"[错误] 缺少训练参数：{args_yaml}")
    if not fp_json.exists():
        raise SystemExit(f"[错误] {src} 没有 dataset_fingerprint.json，无法确认当时的数据")

    if REPRO_DATA_YAML:
        data_yaml = Path(REPRO_DATA_YAML).expanduser().resolve()
    else:
        cands = sorted((src / "data_snapshot").glob("*.yaml")) if (src / "data_snapshot").is_dir() else []
        if not cands:
            raise SystemExit(f"[错误] 找不到数据快照：{src / 'data_snapshot'}（或填 REPRO_DATA_YAML）")
        data_yaml = cands[0]
    if not data_yaml.exists():
        raise SystemExit(f"[错误] 快照 yaml 不存在：{data_yaml}")

    if not start.exists():
        import yaml as _yaml

        start = Path(str(_yaml.safe_load(args_yaml.read_text(encoding="utf-8")).get("model", "")))
        print(f"[提示] 没有 start_weights.pt，改用 args.yaml 记录的起点：{start}")
    if not start.exists():
        raise SystemExit(f"[错误] 找不到起始权重：{start}")

    cfg, root, names = load_config(str(data_yaml))
    now = build_fingerprint(data_yaml, root, cfg, names, start)
    old = json.loads(fp_json.read_text(encoding="utf-8"))
    print(f"复现源   {src}")
    print(f"数据     {data_yaml}")
    print(f"起点权重 {start}")
    print(f"指纹     训练时 {old['digest'][:16]} / 现在 {now['digest'][:16]}")
    for split in ("train", "valid"):
        o = old.get("splits", {}).get(split, {})
        n = now.get("splits", {}).get(split, {})
        print(f"  {split}: 训练时 {o.get('images', '?')} 图 {o.get('per_class_instances')}")
        print(f"          现在   {n.get('images', '?')} 图 {n.get('per_class_instances')}")
    if now["digest"] != old["digest"]:
        raise SystemExit("[错误] 数据指纹不一致：当前快照不是该 run 训练用的那一批，终止")

    print("[校验通过] 数据与当时一致")
    if DRY_RUN:
        print("DRY_RUN=True：只校验，不训练")
        return

    from ultralytics import YOLO

    project_dir = Path(PROJECT_DIR).expanduser().resolve()
    run_dir = next_run_dir(project_dir, RUN_NAME)
    info = {
        "reproduced_from": str(src),
        "source_digest": old["digest"],
        "data_yaml": str(data_yaml),
        "start_weights": str(start),
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "env": env_info(),
    }
    (run_dir / "reproduce_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[复现] 输出到 {run_dir}\n开始训练（参数取自 {args_yaml.name}）")
    YOLO(str(start)).train(
        cfg=str(args_yaml),
        data=str(data_yaml),
        project=str(project_dir),
        name=run_dir.name,
        exist_ok=True,
    )


def check_split(img_dir, names, task, problems):
    lbl_dir = label_dir_for(img_dir)
    split = img_dir.parent.name if img_dir.name.lower() in ("images", "imgs") else img_dir.name

    if not img_dir.is_dir():
        problems.append(f"{split}: 图片目录不存在 {img_dir}")
        return None
    if not lbl_dir.is_dir():
        problems.append(f"{split}: 标签目录不存在 {lbl_dir}")
        return None

    images = list_images(img_dir)
    if not images:
        problems.append(f"{split}: 图片目录是空的 {img_dir}")
        return None

    per_class = Counter()
    empty, wrong_format, bad_lines = 0, 0, []
    missing = []

    for img in images:
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.exists():
            missing.append(img.name)
            continue
        lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            empty += 1
            continue
        for no, line in enumerate(lines, 1):
            parts = line.split()
            if task == "detect":
                if len(parts) != 5:
                    wrong_format += 1
                    bad_lines.append(f"{lbl.name}:{no} 列数={len(parts)}（检测应为 5 列）")
                    continue
                try:
                    cid = int(parts[0])
                    x, y, w, h = (float(v) for v in parts[1:])
                except ValueError:
                    bad_lines.append(f"{lbl.name}:{no} 存在非数字")
                    continue
                ok_range = 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                err = f"坐标越界 {x} {y} {w} {h}"
            else:
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    wrong_format += 1
                    bad_lines.append(
                        f"{lbl.name}:{no} 列数={len(parts)}（分割应为 1+偶数且≥7）"
                    )
                    continue
                try:
                    cid = int(parts[0])
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    bad_lines.append(f"{lbl.name}:{no} 存在非数字")
                    continue
                ok_range = all(0 <= c <= 1 for c in coords)
                err = "坐标应归一化到 0-1"

            if not 0 <= cid < len(names):
                bad_lines.append(f"{lbl.name}:{no} 类别 id={cid} 超出 0..{len(names) - 1}")
                continue
            if not ok_range:
                bad_lines.append(f"{lbl.name}:{no} {err}")
                continue
            per_class[cid] += 1

    if wrong_format:
        hint = ("发现检测格式的 5 列标签，分割训练不认；请按“实例分割(SEG)”重新导出"
                if task == "segment" else
                "发现多边形标签，检测训练不认；请把 TASK 改成 segment 或按检测重新导出")
        problems.append(f"{split}: {hint}（{wrong_format} 行）")
    if bad_lines:
        problems.append(f"{split}: {len(bad_lines)} 行格式错误，例：{bad_lines[:5]}")
    if missing:
        problems.append(
            f"{split}: {len(missing)} 张图没有同名标签，例：{missing[:5]}"
            "（无目标的图也要留一个空 txt）"
        )

    stray = [
        p.name
        for p in lbl_dir.iterdir()
        if p.suffix == ".txt" and p.stem not in {i.stem for i in images}
    ]

    return {
        "split": split,
        "img_dir": img_dir,
        "lbl_dir": lbl_dir,
        "n_img": len(images),
        "n_lbl": len(images) - len(missing),
        "missing": len(missing),
        "empty": empty,
        "per_class": per_class,
        "stray": stray,
    }


def clear_cache(root):
    removed = []
    for p in root.rglob("labels.cache"):
        try:
            p.unlink()
            removed.append(p)
        except OSError as e:
            print(f"[警告] 删除 {p} 失败：{e}")
    return removed


def auto_split(train_img, valid_img, ratio):
    valid_lbl = label_dir_for(valid_img)
    train_lbl = label_dir_for(train_img)
    valid_img.mkdir(parents=True, exist_ok=True)
    valid_lbl.mkdir(parents=True, exist_ok=True)

    images = list_images(train_img)
    if not images:
        raise SystemExit(f"[错误] {train_img} 没有图片，无法自动划分")
    if list_images(valid_img):
        print(f"[跳过] {valid_img} 已有图片，不做自动划分")
        return 0

    picked = random.sample(images, max(1, int(len(images) * ratio)))
    for img in picked:
        shutil.move(str(img), str(valid_img / img.name))
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.exists():
            shutil.move(str(lbl), str(valid_lbl / lbl.name))
    return len(picked)


def print_summary(stats, names):
    print(
        f"  {stats['split']:<5} images={stats['n_img']:<5} labels={stats['n_lbl']:<5} "
        f"空标签={stats['empty']:<4} 缺标签={stats['missing']}"
    )
    dist = "  ".join(
        f"{i}:{names[i]}={stats['per_class'].get(i, 0)}" for i in range(len(names))
    )
    print(f"        实例数 {dist}")
    if stats["stray"]:
        print(f"        [警告] {len(stats['stray'])} 个标签找不到同名图片，例：{stats['stray'][:3]}")


def main():
    if MODE not in ("train", "reproduce"):
        raise SystemExit("[错误] MODE 只能是 train 或 reproduce")
    if MODE == "reproduce":
        run_reproduce()
        return

    data_yaml = Path(DATA_YAML).expanduser().resolve()
    model_path = Path(MODEL).expanduser().resolve()
    project_dir = Path(PROJECT_DIR).expanduser().resolve()

    if not data_yaml.exists():
        raise SystemExit(f"[错误] 找不到 DATA_YAML：{data_yaml}")
    if TASK not in ("segment", "detect"):
        raise SystemExit(f"[错误] TASK 只能是 segment 或 detect，当前是 {TASK}")

    cfg, root, names = load_config(data_yaml)
    print(f"数据集   {root}")
    print(f"任务     {TASK}")
    print(f"类别     {', '.join(f'{i}:{n}' for i, n in enumerate(names))}")

    if AUTO_SPLIT > 0 and not DRY_RUN:
        moved = auto_split(root / cfg["train"], root / cfg["val"], AUTO_SPLIT)
        if moved:
            print(f"[划分] 从 train 抽出 {moved} 张到 valid")

    problems = []
    stats_list = []
    for split, rel in (("train", cfg.get("train")), ("valid", cfg.get("val"))):
        if not rel:
            problems.append(f"yaml 缺少 {split} 字段")
            continue
        if isinstance(rel, (list, tuple)):
            problems.append(f"{split} 是列表，本脚本只支持单个目录")
            continue
        stats = check_split(root / rel, names, TASK, problems)
        if stats:
            stats_list.append(stats)
            print_summary(stats, names)
            if all(stats["per_class"].get(i, 0) == 0 for i in range(len(names))):
                problems.append(f"{split}: 所有类别实例数都是 0")

    test_rel = cfg.get("test")
    if test_rel and not (root / test_rel).exists():
        print(f"[提示] yaml 的 test 目录不存在（{root / test_rel}），训练不影响，建议删掉该行")

    if len(stats_list) == 2:
        train_stems = {i.stem for i in list_images(stats_list[0]["img_dir"])}
        valid_stems = {i.stem for i in list_images(stats_list[1]["img_dir"])}
        dup = train_stems & valid_stems
        if dup:
            print(f"[警告] train/valid 有 {len(dup)} 个同名文件，可能数据泄漏，例：{sorted(dup)[:3]}")

    if problems:
        print("\n[校验失败]")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)

    removed = clear_cache(root)
    if removed:
        print(f"[缓存] 已删除 {len(removed)} 个 labels.cache")
    print(f"[校验通过] 标签格式为 {'SEG（多边形）' if TASK == 'segment' else 'DETECT（5 列）'}")

    fingerprint = None
    if FINGERPRINT:
        fingerprint = build_fingerprint(data_yaml, root, cfg, names, model_path)
        print(f"[数据指纹] {fingerprint['digest'][:12]}（与上次相同=数据没变）")
        for split, s in fingerprint["splits"].items():
            dist = "  ".join(f"{k}={v}" for k, v in s["per_class_instances"].items())
            print(f"  {split}: {s['images']} 图 / {s['labels']} 标签 | {dist}")

    if DRY_RUN:
        print("DRY_RUN=True：到此为止，不训练")
        return

    if not model_path.exists():
        raise SystemExit(f"[错误] 找不到 MODEL：{model_path}")

    from ultralytics import YOLO

    run_dir = next_run_dir(project_dir, RUN_NAME)
    if fingerprint:
        fp = run_dir / "dataset_fingerprint.json"
        fp.write_text(json.dumps(fingerprint, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[数据指纹] 已写入 {fp}")
    if SNAPSHOT:
        make_snapshot(run_dir, data_yaml, root, cfg, names, model_path, fingerprint)

    print(
        f"\n开始训练：{model_path.name}  epochs={EPOCHS} imgsz={IMGSZ} "
        f"batch={BATCH} workers={WORKERS} overlap_mask={OVERLAP_MASK}"
    )
    model = YOLO(str(model_path))
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        patience=PATIENCE,
        device=DEVICE or None,
        cache=CACHE,
        overlap_mask=OVERLAP_MASK,
        project=str(project_dir),
        name=run_dir.name,
        exist_ok=True,
        seed=0,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    metrics = getattr(model.trainer, "metrics", None) or {}
    print("\n训练结束")
    print(f"  结果目录 {save_dir}")
    print(f"  最佳权重 {best}")
    for key in ("metrics/mAP50(M)", "metrics/mAP50-95(M)",
                "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        if key in metrics:
            print(f"  {key} {metrics[key]:.4f}")
    mode = "segment" if TASK == "segment" else "detect"
    print("\n下一步：")
    print(f'  conda run -n yolo yolo {mode} val model="{best}" data="{data_yaml}"')
    print(f'  conda run -n yolo yolo export model="{best}" format=onnx imgsz={IMGSZ} opset=12 simplify=True')


if __name__ == "__main__":
    main()
