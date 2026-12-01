"""导出 ONNX（并自动生成 X-AnyLabeling 模型配置）通用脚本。

只改下面「配置区」，然后运行：
    conda run -n yolo python export_onnx.py
"""

# ============================ 配置区：只改这里 ============================
PT_PATH = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\runs\segment\helmet_seg\weights\best.pt"   #要更改格式的模型
OUT_DIR = ""            # "" = 和 .pt 放在同一目录；否则填目标目录
IMGSZ = 640
BATCH = 1               # 导出 batch；测多路吞吐可改 8（X-AnyLabeling 标注必须用 1）
OPSET = 12              # X-AnyLabeling 建议 12，别用太新的
SIMPLIFY = False        # True 需要 onnxslim（首次会自动装）
DYNAMIC = False         # True = 动态尺寸，标注工具通常不需要
HALF = False            # True = FP16，需要显卡支持
DEVICE = ""             # "" 自动 / "0" / "cpu"

# 生成 X-AnyLabeling 自定义模型配置
WRITE_ANYLABELING_YAML = True
ANYLABELING_DIR = r"D:\download\YOLO11\4.3.3\anylabeling\configs\auto_labeling"
YAML_NAME = ""          # "" = 自动取实验目录名（best.onnx → helmet_seg2）
CONF_THRESHOLD = 0.25   # 预标注召回不够就调低（0.15），误检多就调高（0.4）
IOU_THRESHOLD = 0.45
OVERWRITE_YAML = False  # 同名 yaml 已存在时不覆盖，改成 True 才覆盖
# ==========================================================================

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

# X-AnyLabeling 的 type 必须和任务匹配，写错会加载失败
TYPE_MAP = {
    "detect": "yolo11",
    "segment": "yolo11_seg",
    "obb": "yolo11_obb",
    "pose": "yolo11_pose",
    "classify": "yolo11_cls",
}


def model_display_name(onnx_path):
    """best.onnx / last.onnx 用实验目录名，避免所有配置都叫 best。"""
    if onnx_path.stem in ("best", "last") and onnx_path.parent.name == "weights":
        return onnx_path.parent.parent.name
    return onnx_path.stem


def write_anylabeling_yaml(onnx_path, model, task):
    if not WRITE_ANYLABELING_YAML:
        return None
    yaml_type = TYPE_MAP.get(task)
    if yaml_type is None:
        print(f"[跳过] 任务 {task} 没有对应的 X-AnyLabeling 模板")
        return None

    out_dir = Path(ANYLABELING_DIR)
    if not out_dir.is_dir():
        print(f"[跳过] X-AnyLabeling 配置目录不存在：{out_dir}")
        return None

    model_name = YAML_NAME or model_display_name(onnx_path)
    yaml_path = out_dir / (model_name + ".yaml")
    if yaml_path.exists() and not OVERWRITE_YAML:
        print(f"[跳过] {yaml_path} 已存在（要覆盖把 OVERWRITE_YAML 改成 True）")
        return yaml_path

    names = model.names
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    classes = "\n".join(f"  - {n}" for n in names)

    text = (
        f"type: {yaml_type}\n"
        f"name: {model_name}\n"
        f"provider: Ultralytics\n"
        f"display_name: {model_name}\n"
        f"model_path: {onnx_path.as_posix()}\n"
        f"iou_threshold: {IOU_THRESHOLD}\n"
        f"conf_threshold: {CONF_THRESHOLD}\n"
        f"classes:\n{classes}\n"
    )
    yaml_path.write_text(text, encoding="utf-8")
    return yaml_path


def main():
    pt_path = Path(PT_PATH).expanduser().resolve()
    if not pt_path.exists():
        raise SystemExit(f"[错误] 找不到 PT_PATH：{pt_path}")
    if pt_path.suffix.lower() != ".pt":
        raise SystemExit(f"[错误] PT_PATH 必须是 .pt 权重，当前是 {pt_path.suffix}")

    import_pip = f'  "{sys.executable}" -m pip install '
    try:
        import onnx  # noqa: F401
    except ImportError:
        raise SystemExit(
            "[错误] 当前 Python 缺少 onnx，先在同一个环境安装后重跑：\n"
            + import_pip + '"onnx>=1.12.0,<1.18.0"'
        )
    if SIMPLIFY:
        try:
            import onnxslim  # noqa: F401
        except ImportError:
            raise SystemExit(
                "[错误] SIMPLIFY=True 需要 onnxslim，安装后重跑：\n"
                + import_pip + '"onnxslim>=0.1.59"'
                + "\n或把 SIMPLIFY 改成 False"
            )

    from ultralytics import YOLO

    model = YOLO(str(pt_path))
    task = getattr(model, "task", "detect")
    print(f"权重     {pt_path}")
    print(f"任务     {task}")
    if task not in TYPE_MAP:
        print(f"[提示] 任务 {task} 暂不支持自动生成标注工具配置")

    print(f"导出参数 format=onnx imgsz={IMGSZ} batch={BATCH} opset={OPSET} "
          f"simplify={SIMPLIFY} dynamic={DYNAMIC} half={HALF}")
    onnx_file = model.export(
        format="onnx",
        imgsz=IMGSZ,
        batch=BATCH,
        opset=OPSET,
        simplify=SIMPLIFY,
        dynamic=DYNAMIC,
        half=HALF,
        device=DEVICE or None,
    )
    onnx_path = Path(onnx_file).resolve()

    if OUT_DIR:
        out_dir = Path(OUT_DIR).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / onnx_path.name
        if target != onnx_path:
            shutil.move(str(onnx_path), str(target))
            onnx_path = target

    size_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"\nONNX 已生成 {onnx_path}  ({size_mb:.1f} MB)")

    yaml_path = write_anylabeling_yaml(onnx_path, model, task)
    if yaml_path:
        print(f"标注配置 {yaml_path}")

    print("\n下一步（X-AnyLabeling）：")
    print("  1) 打开待标注图片目录（Ctrl+U），上传 classes.txt")
    print("  2) Ctrl+A 打开 AI 面板 → 模型下拉选「加载自定义模型」")
    if yaml_path:
        print(f"  3) 选择 {yaml_path.name}")
    print("  4) 按 I 试单张，效果 OK 后 Ctrl+B 批量自动标注")


if __name__ == "__main__":
    main()
