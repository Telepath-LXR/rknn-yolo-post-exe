#!/bin/bash
# 双流并行: 前相机(det, NPU core0) + 后相机(det, NPU core1)
# 用法: ./dual_stream.sh [det|seg]     停止: Ctrl+C 或 killall yolov8_det_rtsp
set -u
cd "$(dirname "$0")"

MODE=${1:-det}
FRONT=rtsp://10.21.31.103:8554/video1
REAR=rtsp://10.21.31.103:8554/video2

if [ "$MODE" = "seg" ]; then
    BIN=./yolov8_seg_rtsp; MODEL=yolov8n-seg_int8.rknn
else
    BIN=./yolov8_det_rtsp; MODEL=yolov8n_int8.rknn
fi

[ -x "$BIN" ] || { echo "缺 $BIN 或无执行权限 (chmod +x yolov8_*)"; exit 1; }
mkdir -p logs

echo "前相机(core0): $FRONT"
CORE_MASK=1 $BIN $MODEL $FRONT 1280 720 > front.log 2>&1 &
PID1=$!
echo "后相机(core1): $REAR"
CORE_MASK=2 $BIN $MODEL $REAR 1280 720 > rear.log 2>&1 &
PID2=$!

echo "已启动: PID $PID1(前) $PID2(后), 日志 front.log / rear.log"
echo "NPU 占用另开终端看: sudo cat /sys/kernel/debug/rknpu/load"
trap "kill $PID1 $PID2 2>/dev/null; echo 已停止" INT TERM
wait
