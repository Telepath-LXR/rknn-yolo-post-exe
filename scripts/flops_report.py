"""flops_report.py —— 各模型 GFLOPs 报告
用法: python flops_report.py [imgsz=640]
l-seg 用 896; 矩形用 640x384 (在调用时传)
"""
import sys
from ultralytics import YOLO

MODELS = [
    ("yolov8n", "/home/alientek/rknn152_work/onnx/yolov8n.pt"),
    ("yolov8s", "/home/alientek/rknn152_work/onnx/yolov8s_det/yolov8s.pt"),
    ("yolo11n", "/home/alientek/rknn152_work/onnx/yolo11n_det/yolo11n.pt"),
    ("yolo11s", "/home/alientek/rknn152_work/onnx/yolo11s_det/yolo11s.pt"),
    ("yolov8n-seg", "/home/alientek/yolo8-seg/yolov8n-seg.pt"),
    ("yolov8s-seg", "/home/alientek/rknn152_work/onnx/yolov8s-seg_seg/yolov8s-seg.pt"),
    ("yolo11n-seg", "/home/alientek/rknn152_work/onnx/yolo11n-seg_seg/yolo11n-seg.pt"),
    ("yolo11s-seg", "/home/alientek/rknn152_work/onnx/yolo11s-seg_seg/yolo11s-seg.pt"),
]


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "640"
    if "x" in arg:
        w, h = arg.split("x")
        imgsz = [int(h), int(w)]
    else:
        imgsz = int(arg)
    print(f"{'model':<16}{'imgsz':<12}{'GFLOPs':>10}{'params(M)':>12}")
    for name, path in MODELS:
        try:
            m = YOLO(path)
            info = m.info(imgsz=imgsz)
            # ultralytics info() 返回 dict 或 tuple, 取 flops
            flops = info.get("flops") if isinstance(info, dict) else info[-1]
            params = info.get("parameters") if isinstance(info, dict) else info[1]
            print(f"{name:<16}{str(imgsz):<12}{flops:>10.2f}{params/1e6:>12.2f}")
        except Exception as e:
            print(f"{name:<16} ERROR: {e}")


if __name__ == "__main__":
    main()
