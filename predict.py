"""批量测试：对一整个图片文件夹跑推理，输出统计表 + 拼图，不用逐张看。.

用法：
    python predict.py                 # 用下面配置
    python predict.py 模型.pt 图片目录
    python predict.py 模型.pt 单张图片.jpg

产物（默认 runs/eval_images/<时间>/）：
    summary.csv      每张图的检测数、每类数量、最低/平均置信度
    annotated/       每张带框/掩码的图单独一份，按平均置信度从低到高加编号（01_ 最可疑）
    grid_1.jpg       按"零检测 > 低置信 > 其他"排序的标注拼图
终端会打印需要细看的图片及其完整路径。
"""

# ============================ 配置区：只改这里 ============================
MODEL = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg3\weights\best.pt"  # 选用哪个模型测试
SOURCE = r"D:\download\YOLO11\test_image"  # 要测试的图片目录
IMGSZ = 640
CONF = 0.01
IOU = 0.45
LOW_CONF = 0.40  # 低于这个置信度的框算"可疑"
GRID_COLS = 4  # 拼图每行几张
TILE = 420  # 每张缩略图边长
SAVE_ANNOTATED = True  # 每张带框/掩码的图单独存一份，方便直接打开看
OUT_DIR = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\eval_images"  # 输出目录
# ==========================================================================

import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def abbr(name):
    return "".join(w[0].upper() for w in name.split("-"))


def letterbox(im, size):
    import cv2
    import numpy as np

    h, w = im.shape[:2]
    s = min(size / w, size / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def main():
    import cv2

    from ultralytics import YOLO

    model_path = sys.argv[1] if len(sys.argv) > 1 else MODEL
    source = sys.argv[2] if len(sys.argv) > 2 else SOURCE
    src = Path(source)
    if src.is_file():
        images = [src]
    elif src.is_dir():
        images = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    else:
        raise SystemExit(f"[错误] 图片目录不存在：{src}")
    if not images:
        raise SystemExit(f"[错误] {src} 里没有图片")

    model = YOLO(model_path)
    names = (
        [str(n) for n in model.names]
        if isinstance(model.names, dict) is False
        else [str(model.names[k]) for k in sorted(model.names)]
    )
    short = [abbr(n) for n in names]

    out = Path(OUT_DIR) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    rows, tiles = [], []
    for i, img in enumerate(images, 1):
        r = model.predict(str(img), imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)[0]
        cls = [int(c) for c in r.boxes.cls.tolist()] if r.boxes is not None else []
        confs = [float(c) for c in r.boxes.conf.tolist()] if r.boxes is not None else []
        counts = {k: cls.count(k) for k in range(len(names))}
        low = sum(1 for c in confs if c < LOW_CONF)
        rows.append(
            {
                "image": img.name,
                "detections": len(cls),
                "conf_min": round(min(confs), 4) if confs else "",
                "conf_mean": round(sum(confs) / len(confs), 4) if confs else "",
                "low_conf": low,
                **{f"n_{names[k]}": counts[k] for k in range(len(names))},
            }
        )
        tiles.append((len(cls), min(confs) if confs else 0.0, img, r.plot(), counts))
        if i % 8 == 0 or i == len(images):
            print(f"  已推理 {i}/{len(images)}", flush=True)

    mean_conf = {row["image"]: (float(row["conf_mean"]) if row["conf_mean"] != "" else -1.0) for row in rows}
    rows.sort(key=lambda x: (x["detections"] > 0, mean_conf[x["image"]]))
    order = {row["image"]: i + 1 for i, row in enumerate(rows)}
    tiles.sort(key=lambda t: order[t[2].name])

    adir = out / "annotated"
    if SAVE_ANNOTATED:
        adir.mkdir(parents=True, exist_ok=True)
        for _, _, img, drawn, _ in tiles:
            cv2.imwrite(str(adir / f"{order[img.name]:02d}_{img.name}"), drawn)

    with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    total = {k: sum(row[f"n_{names[k]}"] for row in rows) for k in range(len(names))}
    zero = [row["image"] for row in rows if row["detections"] == 0]
    lowimgs = [row["image"] for row in rows if row["low_conf"] > 0]
    allc = [row["conf_mean"] for row in rows if row["conf_mean"] != ""]
    print(f"\n图片 {len(images)} 张，总检测 {sum(r['detections'] for r in rows)} 个")
    print("按类合计: " + "  ".join(f"{names[k]}={total[k]}" for k in range(len(names))))
    print(f"每图平均置信度: {sum(allc) / len(allc):.3f}" if allc else "无检测")
    print(f"零检测图片 {len(zero)} 张")
    print(f"含低置信(<{LOW_CONF})框的图片 {len(lowimgs)} 张")

    suspects = [r for r in rows if r["detections"] == 0 or r["low_conf"] > 0]
    if suspects:
        print("\n需要细看的图片（越靠前越可疑，直接打开路径查看）:")
        for row in suspects:
            tag = "零检测" if row["detections"] == 0 else f"低置信 {row['low_conf']} 个，最低 {row['conf_min']}"
            shown = adir / f"{order[row['image']]:02d}_{row['image']}"
            print(f"  {tag:<22} {shown}")

    import numpy as np

    per_page = GRID_COLS * 4
    for page in range(0, len(tiles), per_page):
        chunk = tiles[page : page + per_page]
        rowsn = (len(chunk) + GRID_COLS - 1) // GRID_COLS
        canvas = np.zeros((rowsn * (TILE + 26), GRID_COLS * TILE, 3), dtype=np.uint8)
        for idx, (n, mn, img, drawn, counts) in enumerate(chunk):
            rr, cc = divmod(idx, GRID_COLS)
            tile = letterbox(drawn, TILE)
            y, x = rr * (TILE + 26), cc * TILE
            canvas[y + 26 : y + 26 + TILE, x : x + TILE] = tile
            label = f"#{order[img.name]:02d} {img.name[:26]}  " + " ".join(
                f"{short[k]}:{counts[k]}" for k in range(len(names)) if counts[k]
            )
            cv2.putText(
                canvas, label[:64], (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
            )
        path = out / f"grid_{page // per_page + 1}.jpg"
        cv2.imwrite(str(path), canvas)

    print(f"\nCSV: {out / 'summary.csv'}")
    print(f"单张标注图: {out / 'annotated'}")
    print(f"拼图: {out}（先看 grid_1.jpg，编号越小平均置信度越低）")


if __name__ == "__main__":
    main()
