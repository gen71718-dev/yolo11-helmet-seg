"""测速：模型每帧要多少毫秒。只改配置区，然后运行：

    conda run -n yolo python bench_speed.py
"""

# ============================ 配置区：只改这里 ============================
MODEL = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg\weights\best.pt"  # 也可以填 .onnx
IMAGE_DIR = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\datasets\helmet_new\valid\images"     # 要测的图片目录
IMGSZ = 640
CONF = 0.25
IOU = 0.45
WARMUP = 3            # 预热次数（首帧特别慢，必须预热后再计时）
RUNS = 20             # 正式计时次数
BATCHES = [1, 4, 8]   # 要测哪几种打包方式
# ==========================================================================

import time
from pathlib import Path

import torch
from ultralytics import YOLO


def pick_images(image_dir, max_n=8):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    img_dir = Path(image_dir).expanduser().resolve()
    if not img_dir.is_dir():
        raise SystemExit(f"[错误] 图片目录不存在：{img_dir}")
    imgs = [str(p) for p in sorted(img_dir.glob("*")) if p.suffix.lower() in exts]
    if not imgs:
        raise SystemExit(f"[错误] 目录里没有图片：{img_dir}")
    return imgs[:max_n]


def bench(model, src, n_frames, tag):
    for _ in range(WARMUP):
        model.predict(src, imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(RUNS):
        model.predict(src, imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    print(f"{tag:<10} 每次 {dt * 1000:7.1f} ms | 每帧 {dt * 1000 / n_frames:6.1f} ms | {n_frames / dt:6.1f} 帧/秒")


def main():
    model_path = Path(MODEL).expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"[错误] 找不到模型：{model_path}")

    imgs = pick_images(IMAGE_DIR)
    print(f"模型 {model_path.name}")
    print(f"图片 {len(imgs)} 张（{Path(IMAGE_DIR).resolve()}）")
    print(f"参数 imgsz={IMGSZ} conf={CONF} iou={IOU} 预热={WARMUP} 计时={RUNS}\n")

    model = YOLO(str(model_path))
    for bs in BATCHES:
        batch = imgs[:bs]
        src = batch[0] if len(batch) == 1 else batch
        try:
            bench(model, src, len(batch), f"batch={len(batch)}")
        except Exception as e:
            print(f"batch={bs:<2} 跑不了：{type(e).__name__} {str(e)[:120]}")


main()
