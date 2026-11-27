#!/bin/bash
# load_sampler.sh <PID> [间隔秒=0.2]
# 采样被测进程的 CPU%、系统总 CPU%、NPU 负载; 进程结束自动退出并打印均值
# 输出: stdout 打印均值行 + 同目录 load_<PID>.csv 明细
PID=$1
INT=${2:-0.2}
OUT=load_${PID}.csv
CLK_TCK=$(getconf CLK_TCK)
[ -d /proc/$PID ] || { echo "进程不存在"; exit 1; }

echo "ts,proc_ticks,proc_cpu_pct,sys_cpu_pct,npu" > "$OUT"

prev_pticks=$(awk '{print $14+$15}' /proc/$PID/stat)
prev_stotal=$(awk '/^cpu /{s=0; for(i=2;i<=NF;i++) s+=$i; print s}' /proc/stat)
prev_sused=$(awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat)

sum_pcpu=0; sum_scpu=0; sum_npu=0; cnt=0
while [ -d /proc/$PID ]; do
    sleep "$INT"
    [ -d /proc/$PID ] || break
    pticks=$(awk '{print $14+$15}' /proc/$PID/stat)
    stotal=$(awk '/^cpu /{s=0; for(i=2;i<=NF;i++) s+=$i; print s}' /proc/stat)
    sused=$(awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat)
    npu=$(cat /sys/kernel/debug/rknpu/load 2>/dev/null | tr -d '\n' | sed 's/ //g')
    pcpu=$(echo "$pticks $prev_pticks $INT $CLK_TCK" | awk '{printf "%.1f", ($1-$2)/$4/$3*100}')
    scpu=$(echo "$sused $prev_sused $stotal $prev_stotal" | awk '{d=$4-$3; if(d>0) printf "%.1f", ($1-$2)/d*100; else print "0.0"}')
    npu_pct=$(echo "$npu" | grep -oE '[0-9]+%' | tr -d '%' | awk '{s+=$1; c++} END{if(c) printf "%.0f", s/c; else print "0"}')
    echo "$(date +%s),$pticks,$pcpu,$scpu,$npu" >> "$OUT"
    sum_pcpu=$(echo "$sum_pcpu $pcpu" | awk '{print $1+$2}')
    sum_scpu=$(echo "$sum_scpu $scpu" | awk '{print $1+$2}')
    sum_npu=$(echo "$sum_npu $npu_pct" | awk '{print $1+$2}')
    cnt=$((cnt+1))
    prev_pticks=$pticks; prev_stotal=$stotal; prev_sused=$sused
done
if [ "$cnt" -eq 0 ]; then
    echo "LOAD_AVG proc_cpu=NA sys_cpu=NA npu=NA samples=0"
else
    echo "LOAD_AVG proc_cpu=$(echo "$sum_pcpu $cnt" | awk '{printf "%.1f",$1/$2}') sys_cpu=$(echo "$sum_scpu $cnt" | awk '{printf "%.1f",$1/$2}') npu=$(echo "$sum_npu $cnt" | awk '{printf "%.0f",$1/$2}') samples=$cnt"
fi
