"""通用 ultralytics ONNX 导出: python export_yolo.py <pt名> <工作目录> [imgsz]
imgsz 支持: 640 (正方形) 或 640x384 (宽x高 矩形)
pt 不存在时 ultralytics 自动从 github 下载到工作目录。"""
import os
import sys

from ultralytics import YOLO


def main():
    pt = sys.argv[1]
    workdir = sys.argv[2]
    arg = sys.argv[3] if len(sys.argv) > 3 else "640"
    if "x" in arg:
        w, h = arg.split("x")
        imgsz = [int(h), int(w)]          # ultralytics: [height, width]
    else:
        imgsz = int(arg)
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    m = YOLO(pt)
    m.export(format="onnx", opset=12, simplify=True, imgsz=imgsz)
    print("export done:", pt, imgsz)


if __name__ == "__main__":
    main()
