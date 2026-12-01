"""数据集体检：只检查，不训练、不改数据。

用法：
    python check_dataset.py                              # 用下面「配置区」
    python check_dataset.py 别的.yaml                     # 临时换数据集
    python check_dataset.py 别的.yaml segment             # 再指定任务

检查内容：
  图片与标签配对、标签列数（SEG 多边形 / DETECT 5 列）、类别 id、坐标归一化、
  每类实例数与图片数、多边形顶点数、图片尺寸、多余标签、
  train/valid 同名图与重复图（md5）、近重复图（感知哈希）、图片是否读得出来。
退出码：0=通过（可能有警告），1=有必须修的问题。
"""

# ============================ 配置区：只改这里 ============================
DATA_YAML = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\datasets\helmet_new\helmet_new.yaml"   #检查图片标签信息的配置文件
TASK = "auto"              # auto / segment / detect；auto 按标签列数自动判断
CLEAR_CACHE = True         # 删除 labels.cache（Ultralytics 旧缓存）
VERIFY_IMAGES = True       # 逐张解码，找出损坏/伪装成图片的文件
HASH_DUP_CHECK = True      # 按文件内容查重复图（含 train/valid 泄漏）
CHECK_NEAR_DUP = True      # 感知哈希查"同场景不同帧"这类近似重复（可能误报）
NEAR_DUP_MAX_DIST = 6      # 汉明距离≤该值算近重复（64 位哈希，0=完全相同）
SMALL_SIDE_WARN = 320      # 图片最大边小于该值给警告（放大后模糊）
MAX_EXAMPLES = 5           # 报错时每类最多列几个例子
# ==========================================================================

import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def fail(msg):
    raise SystemExit(f"[错误] {msg}")


def load_names(data_yaml):
    import yaml

    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        fail(f"{data_yaml} 不是合法的 YAML")
    root = Path(cfg["path"]) if cfg.get("path") else Path(data_yaml).parent
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if not names:
        fail(f"{data_yaml} 里没有 names")
    return cfg, root, [str(n) for n in names]


def label_dir_for(img_dir):
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() in ("images", "imgs", "image"):
            parts[i] = "labels"
            return Path(*parts)
    return img_dir.parent / "labels"


def list_images(img_dir):
    return sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def read_lines(txt):
    return [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]


def detect_task(split_dirs):
    cols = set()
    for _, img_dir in split_dirs:
        for txt in label_dir_for(img_dir).glob("*.txt"):
            for line in read_lines(txt)[:3]:
                cols.add(len(line.split()))
            if cols:
                break
        if cols:
            break
    if not cols:
        return "segment", "没有可读标签，按 segment 检查"
    if cols <= {5}:
        return "detect", "标签都是 5 列，判定为 detect"
    even = all(c >= 7 and (c - 1) % 2 == 0 for c in cols)
    if even:
        return "segment", "标签是多边形列数，判定为 segment"
    return "mixed", f"同时出现多种列数 {sorted(cols)}，无法判定任务"


def polygon_area(coords):
    x, y = coords[0::2], coords[1::2]
    n = len(x)
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += x[i] * y[j] - x[j] * y[i]
    return abs(s) / 2


def check_split(split, img_dir, names, task, problems, warnings):
    lbl_dir = label_dir_for(img_dir)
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
    per_class_img = Counter()
    vertices = []
    missing, empty = [], 0
    bad_lines, degenerate = [], 0

    for img in images:
        txt = lbl_dir / f"{img.stem}.txt"
        if not txt.exists():
            missing.append(img.name)
            continue
        lines = read_lines(txt)
        if not lines:
            empty += 1
            continue
        seen = set()
        for no, line in enumerate(lines, 1):
            parts = line.split()
            where = f"{txt.name}:{no}"
            if task == "detect":
                if len(parts) != 5:
                    bad_lines.append(f"{where} 列数={len(parts)}（检测应为 5 列）")
                    continue
                try:
                    cid = int(parts[0])
                    x, y, w, h = (float(v) for v in parts[1:])
                except ValueError:
                    bad_lines.append(f"{where} 存在非数字")
                    continue
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    bad_lines.append(f"{where} 坐标越界/尺寸非正 {x} {y} {w} {h}")
                    continue
            else:
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    bad_lines.append(f"{where} 列数={len(parts)}（分割应为 1+偶数且≥7）")
                    continue
                try:
                    cid = int(parts[0])
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    bad_lines.append(f"{where} 存在非数字")
                    continue
                if not all(0 <= c <= 1 for c in coords):
                    bad_lines.append(f"{where} 坐标应归一化到 0-1")
                    continue
                if polygon_area(coords) < 1e-5:
                    degenerate += 1
                vertices.append(len(coords) // 2)

            if not 0 <= cid < len(names):
                bad_lines.append(f"{where} 类别 id={cid} 超出 0..{len(names) - 1}")
                continue
            per_class[cid] += 1
            seen.add(cid)

        for c in seen:
            per_class_img[c] += 1

    if bad_lines:
        more = f"，还有 {len(bad_lines) - MAX_EXAMPLES} 行" if len(bad_lines) > MAX_EXAMPLES else ""
        problems.append(f"{split}: {len(bad_lines)} 行标签格式错误：{bad_lines[:MAX_EXAMPLES]}{more}")
    if missing:
        more = f"，还有 {len(missing) - MAX_EXAMPLES} 张" if len(missing) > MAX_EXAMPLES else ""
        problems.append(
            f"{split}: {len(missing)} 张图没有同名标签，例：{missing[:MAX_EXAMPLES]}{more}"
            "（无目标的图也要留一个空 txt）"
        )
    if degenerate:
        warnings.append(f"{split}: {degenerate} 个多边形面积≈0，可能画成了一条线")

    stray = [p.name for p in lbl_dir.glob("*.txt")
             if p.stem not in {i.stem for i in images}]
    if stray:
        more = f"，还有 {len(stray) - MAX_EXAMPLES} 个" if len(stray) > MAX_EXAMPLES else ""
        warnings.append(f"{split}: {len(stray)} 个标签找不到同名图片，例：{stray[:MAX_EXAMPLES]}{more}")

    zero = [f"{cid}:{names[cid]}" for cid in range(len(names)) if per_class.get(cid, 0) == 0]
    if zero:
        warnings.append(f"{split}: 这些类别实例数为 0 -> {', '.join(zero)}")

    return {
        "split": split, "img_dir": img_dir, "lbl_dir": lbl_dir,
        "images": images, "per_class": per_class, "per_class_img": per_class_img,
        "vertices": vertices,
        "n_lbl": len(images) - len(missing), "missing": len(missing), "empty": empty,
    }


def image_audit(stats_list, problems, warnings):
    """一次解码完成：可读性、尺寸统计、感知哈希近重复。返回 {split: [(w,h), ...]}。"""
    try:
        import cv2
    except ImportError:
        warnings.append("没装 opencv，跳过尺寸/近重复/可读性检查")
        return {}

    sizes, hashes, bad = {}, [], []
    for st in stats_list:
        sizes[st["split"]] = []
        for img in st["images"]:
            im = cv2.imread(str(img))
            if im is None:
                bad.append(f"{st['split']}/{img.name}")
                continue
            h, w = im.shape[:2]
            sizes[st["split"]].append((w, h))
            if CHECK_NEAR_DUP:
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
                bits = 0
                for r in range(8):
                    for c in range(8):
                        bits = (bits << 1) | int(small[r, c] > small[r, c + 1])
                hashes.append((st["split"], img.name, bits))

    if bad:
        problems.append(f"{len(bad)} 张图解码失败（损坏或不是真图片）：{bad[:MAX_EXAMPLES]}")

    if CHECK_NEAR_DUP and hashes:
        near = []
        for i in range(len(hashes)):
            s1, n1, h1 = hashes[i]
            for j in range(i + 1, len(hashes)):
                s2, n2, h2 = hashes[j]
                dist = bin(h1 ^ h2).count("1")
                if dist <= NEAR_DUP_MAX_DIST:
                    near.append((dist, f"{s1}/{n1}", f"{s2}/{n2}", s1 != s2))
        cross = [x for x in near if x[3]]
        same = [x for x in near if not x[3]]
        if cross:
            warnings.append(
                f"{len(cross)} 对近重复图跨 train/valid（可能同场景泄漏，需人工确认），例："
                + str([(a, b, d) for d, a, b, _ in cross[:3]])
            )
        if same:
            warnings.append(
                f"{len(same)} 对近重复图在同一切分内，例："
                + str([(a, b, d) for d, a, b, _ in same[:3]])
            )
    return sizes


def print_size_stats(sizes, warnings):
    for split, arr in sizes.items():
        if not arr:
            continue
        sides = sorted(max(w, h) for w, h in arr)
        small = sum(1 for s in sides if s < SMALL_SIDE_WARN)
        mid = sides[len(sides) // 2]
        print(f"      尺寸 最大边 {sides[0]}–{sides[-1]}，中位 {mid}；<{SMALL_SIDE_WARN}px {small} 张")
        if small:
            warnings.append(f"{split}: {small} 张图最大边 < {SMALL_SIDE_WARN}px，放大到 imgsz 后会模糊")


def check_duplicates(stats_list, problems, warnings):
    seen = defaultdict(list)
    for st in stats_list:
        for img in st["images"]:
            digest = hashlib.md5(img.read_bytes()).hexdigest()
            seen[digest].append(f"{st['split']}/{img.name}")
    cross, same = [], []
    for paths in seen.values():
        if len(paths) < 2:
            continue
        splits = {p.split("/")[0] for p in paths}
        (cross if len(splits) > 1 else same).append(paths)
    if cross:
        problems.append(f"{len(cross)} 组图同时出现在 train 和 valid（数据泄漏），例：{cross[:MAX_EXAMPLES]}")
    if same:
        warnings.append(f"{len(same)} 组图在同一切分内重复，例：{same[:MAX_EXAMPLES]}")


def clear_cache(root):
    removed = []
    for p in root.rglob("labels.cache"):
        try:
            p.unlink()
            removed.append(p)
        except OSError as e:
            print(f"[警告] 删除 {p} 失败：{e}")
    return removed


def main():
    global TASK
    data_yaml = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else Path(DATA_YAML).expanduser()
    data_yaml = data_yaml.resolve()
    if len(sys.argv) > 2:
        TASK = sys.argv[2].lower()
    if not data_yaml.exists():
        fail(f"找不到 DATA_YAML：{data_yaml}")

    cfg, root, names = load_names(data_yaml)
    splits = []
    for name, rel in (("train", cfg.get("train")), ("valid", cfg.get("val")), ("test", cfg.get("test"))):
        if not rel:
            if name != "test":
                fail(f"{data_yaml} 缺少 {name} 字段")
            continue
        d = root / rel
        if not d.is_dir():
            if name == "test":
                print(f"[提示] test 目录不存在（{d}），不影响训练")
                continue
            fail(f"{name} 目录不存在：{d}")
        splits.append((name, d))

    if TASK == "auto":
        task, why = detect_task(splits)
        print(f"[任务] {why}")
        if task == "mixed":
            fail(why)
    else:
        task = TASK
        if task not in ("segment", "detect"):
            fail("TASK 只能是 auto / segment / detect")
        print(f"[任务] 按配置使用 {task}")

    print(f"数据集 {root}")
    print(f"类别   " + ", ".join(f"{i}:{n}" for i, n in enumerate(names)))

    problems, warnings, stats_list = [], [], []
    for split, d in splits:
        st = check_split(split, d, names, task, problems, warnings)
        if st:
            stats_list.append(st)
            dist = "  ".join(
                f"{i}:{names[i]}={st['per_class'].get(i, 0)}({st['per_class_img'].get(i, 0)}图)"
                for i in range(len(names))
            )
            print(f"\n{split:<5} images={len(st['images']):<5} labels={st['n_lbl']:<5} "
                  f"缺标签={st['missing']:<4} 空标签={st['empty']}")
            print(f"      实例 {dist}")
            if st["vertices"]:
                v = sorted(st["vertices"])
                few = sum(1 for x in v if x < 8)
                print(f"      顶点 最少{v[0]} 中位{v[len(v) // 2]} 最多{v[-1]}；<8 点 {few} 个（{few / len(v):.0%}）")
                if few:
                    warnings.append(f"{split}: {few} 个多边形少于 8 个顶点，形状会偏粗糙")

    sizes = {}
    if VERIFY_IMAGES or CHECK_NEAR_DUP:
        sizes = image_audit(stats_list, problems, warnings)
        print_size_stats(sizes, warnings)
    if HASH_DUP_CHECK:
        check_duplicates(stats_list, problems, warnings)

    removed = []
    if CLEAR_CACHE:
        removed = clear_cache(root)

    if warnings:
        print("\n[警告]")
        for w in warnings:
            print("  - " + w)
    if removed:
        print(f"\n[缓存] 已删除 {len(removed)} 个 labels.cache")
    if problems:
        print("\n[校验失败]")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)

    fmt = "SEG（多边形）" if task == "segment" else "DETECT（5 列）"
    print(f"\n[校验通过] 标签格式为 {fmt}")


if __name__ == "__main__":
    main()
