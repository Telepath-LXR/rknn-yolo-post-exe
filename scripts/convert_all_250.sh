#!/bin/bash
# convert_all_250.sh —— 批量转换全部 8 个 cut 模型 (默认 toolkit 2.3.2)
# 用法: bash /home/alientek/rknn152_work/scripts/convert_all_250.sh [rknn2|rknn250]
#   rknn2   = toolkit 2.3.2 (默认, 全部模型用它)
#   rknn250 = toolkit 2.5.0 (备选)
set -u
ENV=${1:-rknn2}
R=/home/alientek/rknn152_work
OUT=$R/rknn_$ENV
LOGD=$R/onnx/v250_logs
mkdir -p "$OUT" "$LOGD"
source /home/alientek/anaconda3/etc/profile.d/conda.sh

MODELS=(
"yolov8n_det yolov8n_cut.onnx yolov8n"
"yolov8n-seg_seg yolov8n-seg_cut.onnx yolov8n-seg"
"yolov8s_det yolov8s_cut.onnx yolov8s"
"yolov8s-seg_seg yolov8s-seg_cut.onnx yolov8s-seg"
"yolo11n_det yolo11n_cut.onnx yolo11n"
"yolo11n-seg_seg yolo11n-seg_cut.onnx yolo11n-seg"
"yolo11s_det yolo11s_cut.onnx yolo11s"
"yolo11s-seg_seg yolo11s-seg_cut.onnx yolo11s-seg"
)

ok=0; fail=0
for m in "${MODELS[@]}"; do
    set -- $m
    sub=$1; onnx=$2; name=$3
    echo "===== 转换 $name (env=$ENV) ====="
    if conda run --no-capture-output -n "$ENV" python "$R/scripts/convert_152.py" \
            "$R/onnx/$sub/$onnx" "$OUT/${name}_int8.rknn" int8 "$R/dataset_coco128.txt" \
            > "$LOGD/${name}.log" 2>&1; then
        echo "  OK: $OUT/${name}_int8.rknn"
        ok=$((ok+1))
    else
        echo "  FAIL: 见 $LOGD/${name}.log"
        fail=$((fail+1))
    fi
done

echo ""
echo "===== 完成: $ok 成功 / $fail 失败 ====="
ls -lh "$OUT/" | awk '{print $5, $9}'
echo "--- 各模型 fallback to CPU 数 ---"
for f in "$LOGD"/*.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(grep -ci 'fallback to CPU' "$f" || true)"
done
