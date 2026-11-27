#!/bin/bash
# prepare_model.sh <模型名> <det|seg>
# 例: prepare_model.sh yolov8s det / prepare_model.sh yolo11n-seg seg
# 流程: 下载/导出onnx(opset12) → cut_tail_auto → convert_152(INT8) → 模拟器冒烟
set -e
NAME=$1; MODE=$2
ROOT=/home/alientek/rknn152_work
WORK=$ROOT/onnx/${NAME}_${MODE}
mkdir -p "$WORK"
source /home/alientek/anaconda3/etc/profile.d/conda.sh

echo "===== [1/4] 导出 $NAME.pt → onnx (opset12, simplify, 640) ====="
cd "$WORK"
conda run --no-capture-output -n pytorch python -c "
from ultralytics import YOLO
m = YOLO('${NAME}.pt')      # 不存在时自动从 github 下载到当前目录
m.export(format='onnx', opset=12, simplify=True, imgsz=640)
" 2>&1 | tail -4

echo "===== [2/4] cut-tail 图手术 ($MODE) ====="
conda run --no-capture-output -n rknn2 python $ROOT/scripts/cut_tail_auto.py $MODE $WORK/${NAME}.onnx $WORK/${NAME}_cut.onnx 2>&1 | head -15

echo "===== [3/4] 转换 INT8 (toolkit 1.5.2) ====="
conda run --no-capture-output -n rknn152 python $ROOT/scripts/convert_152.py $WORK/${NAME}_cut.onnx $ROOT/rknn/${NAME}_int8.rknn int8 $ROOT/dataset_coco128.txt 2>&1 | tee $WORK/convert.log | tail -4
echo "CPU fallback 数: $(grep -ci 'fallback to CPU' $WORK/convert.log || true)"

echo "===== [4/4] 模拟器冒烟 ====="
conda run --no-capture-output -n rknn152 python $ROOT/scripts/sanity_check.py $WORK/${NAME}_cut.onnx $ROOT/test_images/bus.jpg $MODE int8 $ROOT/dataset_coco128.txt 2>&1 | grep '^\['

ls -lh $ROOT/rknn/${NAME}_int8.rknn | awk '{print "产物:", $5, $9}'
