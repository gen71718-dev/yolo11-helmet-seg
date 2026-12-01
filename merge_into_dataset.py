"""把标注好的图片合并进数据集（默认复制，不动源文件）。

用法：
    python merge_into_dataset.py                      # 用下面「配置区」
    python merge_into_dataset.py 图片目录 标签目录 train
    python merge_into_dataset.py 图片目录 标签目录 valid --dry

要求：每张图有同名 .txt（X-AnyLabeling 导出 SEG），列数 1+偶数且≥7，
类别 id 与数据集 yaml 的 names 一致，坐标已归一化到 0-1。
合并前会按文件内容去重；目标已有同名但内容不同的文件会跳过并列出。
图片已在目标里、但目标标签为空时，会用源标签补写（SYNC_EMPTY_LABEL）。
"""

# ============================ 配置区：只改这里 ============================
DATA_YAML = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\datasets\helmet_new\helmet_new.yaml"
SRC_IMAGE_DIR = r"D:\download\YOLO11\train_unlabeled"       #要合并的图片
SRC_LABEL_DIR = r"D:\download\YOLO11\train_labeled"   # 对应要合并的标签信息.txt
TARGET_SPLIT = "train"      # train / val，存放到那个集
COPY = True                 # True=复制；False=移动
OVERWRITE = False           # 目标已有同名不同内容的文件时是否覆盖
SYNC_EMPTY_LABEL = True     # 图片已存在、目标标签为空时，用源标签补写
MAX_EXAMPLES = 5
# ==========================================================================

import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_names(data_yaml):
    import yaml

    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(cfg["path"]) if cfg.get("path") else Path(data_yaml).parent
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return root, [str(n) for n in names]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_label(txt, n_cls):
    """返回 (类别计数, 错误列表)。"""
    counts = Counter()
    errors = []
    for no, line in enumerate(txt.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            errors.append(f"{txt.name}:{no} 列数={len(parts)}（分割应为 1+偶数且≥7）")
            continue
        try:
            cid = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"{txt.name}:{no} 存在非数字")
            continue
        if not 0 <= cid < n_cls:
            errors.append(f"{txt.name}:{no} 类别 id={cid} 超出 0..{n_cls - 1}")
        elif not all(0 <= c <= 1 for c in coords):
            errors.append(f"{txt.name}:{no} 坐标未归一化到 0-1")
        else:
            counts[cid] += 1
    return counts, errors


def main():
    argv = sys.argv[1:]
    data_yaml = Path(argv[0]) if len(argv) > 0 else Path(DATA_YAML)
    src_img = Path(argv[1]) if len(argv) > 1 else Path(SRC_IMAGE_DIR)
    src_lbl = Path(argv[2]) if len(argv) > 2 else Path(SRC_LABEL_DIR)
    split = argv[3] if len(argv) > 3 else TARGET_SPLIT
    dry = "--dry" in argv

    if split not in ("train", "valid"):
        raise SystemExit("[错误] 切分只能是 train 或 valid")
    if not src_img.is_dir():
        raise SystemExit(f"[错误] 图片目录不存在：{src_img}")
    if not src_lbl.is_dir():
        raise SystemExit(f"[错误] 标签目录不存在：{src_lbl}（先把 X-AnyLabeling 的 SEG 导出到这里）")

    root, names = load_names(data_yaml)
    dst_img = root / split / "images"
    dst_lbl = root / split / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"[错误] {src_img} 里没有图片")

    problems, missing = [], []
    counts_total = Counter()
    for img in images:
        txt = src_lbl / f"{img.stem}.txt"
        if not txt.exists():
            missing.append(img.name)
            continue
        counts, errors = check_label(txt, len(names))
        problems += errors
        counts_total += counts
    if missing:
        problems.append(f"{len(missing)} 张图没有同名标签，例：{missing[:MAX_EXAMPLES]}")
    if problems:
        print("[合并中止] 先修好这些：")
        for p in problems[:MAX_EXAMPLES]:
            print("  - " + p)
        if len(problems) > MAX_EXAMPLES:
            print(f"  …… 共 {len(problems)} 条")
        raise SystemExit(1)

    existing = {}
    for other in ("train", "valid"):
        for p in (root / other / "images").glob("*"):
            if p.suffix.lower() in IMG_EXTS:
                existing.setdefault(md5(p), f"{other}/{p.name}")

    added, dup, conflict, relabeled, label_conflict = [], [], [], [], []
    for img in images:
        digest = md5(img)
        txt = src_lbl / f"{img.stem}.txt"
        dst = dst_img / img.name
        dst_txt = dst_lbl / txt.name
        src_text = txt.read_text(encoding="utf-8").strip()
        dst_text = dst_txt.read_text(encoding="utf-8").strip() if dst_txt.exists() else ""

        # 目标已有同名图：只处理标签，不动图片
        if dst.exists():
            if md5(dst) != digest:
                conflict.append(img.name)
            elif not src_text or src_text == dst_text:
                dup.append(f"{img.name}（图片和标签都已存在）")
            elif not dst_text and SYNC_EMPTY_LABEL:
                if not dry:
                    shutil.copy2(txt, dst_txt)
                relabeled.append(img.name)
            elif OVERWRITE:
                if not dry:
                    shutil.copy2(txt, dst_txt)
                relabeled.append(f"{img.name}（覆盖旧标签）")
            else:
                label_conflict.append(img.name)
            continue

        # 同一张图已在别的 split/文件名里出现过
        if digest in existing:
            dup.append(f"{img.name}（已存在于 {existing[digest]}）")
            continue

        if not dry:
            if COPY:
                shutil.copy2(img, dst)
                shutil.copy2(txt, dst_txt)
            else:
                shutil.move(str(img), str(dst))
                shutil.move(str(txt), str(dst_txt))
        added.append(img.name)
        existing[digest] = f"{split}/{img.name}"

    print(f"源 {len(images)} 张 -> 目标 {split}")
    print(f"  新增 {len(added)}，补写标签 {len(relabeled)}，重复跳过 {len(dup)}，"
          f"同名不同图跳过 {len(conflict)}，标签冲突跳过 {len(label_conflict)}")
    if added:
        print(f"  新增例：{added[:MAX_EXAMPLES]}")
    if relabeled:
        print(f"  补写例：{relabeled[:MAX_EXAMPLES]}")
    if dup:
        print(f"  重复例：{dup[:MAX_EXAMPLES]}")
    if conflict:
        print(f"  同名不同图例：{conflict[:MAX_EXAMPLES]}（目标同名图片内容不同，未动标签）")
    if label_conflict:
        print(f"  标签冲突例：{label_conflict[:MAX_EXAMPLES]}（目标已有非空标签且不同，OVERWRITE=False）")
    dist = "  ".join(f"{i}:{names[i]}={counts_total.get(i, 0)}" for i in range(len(names)))
    print(f"  新增实例 {dist}")
    if dry:
        print("DRY 模式：没有写任何文件")

    if added and not dry:
        print("\n下一步：")
        print(f'  C:\\ProgramData\\miniconda3\\envs\\yolo\\python.exe check_dataset.py "{data_yaml}"')


if __name__ == "__main__":
    main()
