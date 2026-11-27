#!/bin/bash
# bench_all.sh —— 模型矩阵统一测速 (推理耗时/FPS + 进程CPU% + 系统CPU% + NPU负载)
# 用法:
#   sudo ./bench_all.sh              # 全模型 × core 0/1/2/7
#   sudo ./bench_all.sh yolov8s      # 只测某个模型
#   sudo ./bench_all.sh all 100      # 全模型, 每核100次 (默认10)
# 结果: results/<模型>_core<N>.json + load_<pid>.csv + 汇总 results/summary.csv
set -u
cd "$(dirname "$0")/.."   # 回到包根目录 (不能停在 deploy/)
PACK_DIR=$(pwd)
DEPLOY=$PACK_DIR/deploy
WEIGHTS=$PACK_DIR/weights_232
IMG=${IMG:-$PACK_DIR/bus.jpg}
RUNS=${2:-10}
FILTER=${1:-all}
CORES=${CORES:-"0 1 2 7"}
mkdir -p results

MODELS_DET="yolov8n yolov8s yolo11n yolo11s"
MODELS_SEG="yolov8n-seg yolov8s-seg yolo11n-seg yolo11s-seg"
[ "$FILTER" != "all" ] && MODELS_DET=$FILTER && MODELS_SEG=""

echo "model,mode,core_mask,runs,avg_ms,min_ms,max_ms,fps,npu_avg_ms,proc_cpu_pct,sys_cpu_pct,npu_load_pct" > results/summary.csv

run_one() {
    local bin=$1 model=$2 mode=$3 core=$4
    local rknn=$WEIGHTS/${model}_int8.rknn
    [ -f "$rknn" ] || { echo "!! 缺模型 $rknn, 跳过"; return; }
    local json=results/${model}_core${core}.json
    echo "== $model ($mode) core_mask=$core x$RUNS =="
    $DEPLOY/yolov8_${mode}_fast "$rknn" "$IMG" results/${model}_core${core}.jpg "$core" \
        --benchmark "$RUNS" --json "$json" &
    local bpid=$!
    ./deploy/load_sampler.sh $bpid 0.2 > results/load_${model}_core${core}.txt 2>&1
    wait $bpid
    local avg min max fps npu_avg pcpu scpu npul
    avg=$(grep -o '"avg_ms":[0-9.]*' "$json" | cut -d: -f2)
    min=$(grep -o '"min_ms":[0-9.]*' "$json" | cut -d: -f2)
    max=$(grep -o '"max_ms":[0-9.]*' "$json" | cut -d: -f2)
    fps=$(grep -o '"fps":[0-9.]*' "$json" | cut -d: -f2)
    npu_avg=$(grep -o '"npu_avg_ms":[0-9.]*' "$json" | cut -d: -f2)
    pcpu=$(grep -o 'proc_cpu=[0-9.]*' results/load_${model}_core${core}.txt | cut -d= -f2)
    scpu=$(grep -o 'sys_cpu=[0-9.]*' results/load_${model}_core${core}.txt | cut -d= -f2)
    npul=$(grep -o 'npu=[0-9]*' results/load_${model}_core${core}.txt | cut -d= -f2)
    echo "$model,$mode,$core,$RUNS,$avg,$min,$max,$fps,$npu_avg,$pcpu,$scpu,$npul" >> results/summary.csv
}

for m in $MODELS_DET; do for c in $CORES; do run_one det "$m" det "$c"; done; done
for m in $MODELS_SEG; do for c in $CORES; do run_one seg "$m" seg "$c"; done; done

echo ""
echo "===== 汇总 results/summary.csv ====="
column -s, -t results/summary.csv
