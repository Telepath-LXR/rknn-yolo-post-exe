# rknn-cut-tail-yolo

面向 RK3588 的 YOLOv8 / YOLOv11（检测 + 实例分割）部署工具链：**cut-tail ONNX 图手术 + INT8 量化 + C++ fast 后处理 + 实时 RTSP 管线**。

## 解决的问题

标准 ultralytics 导出的 ONNX 把 DFL 框解码、sigmoid、掩码合成放进了计算图。直接转 RKNN 会踩两个坑：

1. **INT8 量化后置信度全零 / fp16 框乱码**（图内 DFL 被量化打塌）
2. **后处理效率低**（Python/torch 依赖、全图 matmul、格式转换开销大）

本仓库用 **cut-tail 图手术**把 DFL/sigmoid/NMS 全部移到图外，量化只碰 Conv；再用**零拷贝 + NEON + filter-first** 的 C++ 后处理把板端开销压到最低。

## 核心方法

```
标准 ultralytics 导出 ONNX (opset12, simplify)
   ↓  scripts/cut_tail_auto.py  —— 截到检测头 cv2/cv3/cv4 卷积输出
       检测 6 输出 = 3尺度 × [box DFL(64ch) + cls logit]
       分割 10 输出 = 3尺度 × [box + cls + mask(32ch)] + proto
   ↓  scripts/convert_152.py  —— INT8 量化 (toolkit 1.5.2/2.3.2 通用)
   ↓  postprocess/cpp/fast/   —— 板端 fast 后处理 (零拷贝/NEON/filter-first)
```

**后处理关键适配**：官方优化模型的 cls 在图内已 sigmoid，本项目的 cut 模型是裸 logit——
用 `unsigmoid(threshold)` 在 logit 域直接比阈值（单调等价，零额外开销）。

## 目录结构

```
scripts/                  转换与评测脚本 (PC 端)
  cut_tail.py             YOLOv8 图手术 (固定 model.22)
  cut_tail_auto.py        通用图手术 (v8/v11/v12 自动发现模块号)
  convert_152.py          ONNX → RKNN (INT8)
  convert_all_250.sh      批量转换 (默认 toolkit 2.3.2)
  prepare_model.sh        一键 下载/导出/cut/转换/冒烟
  export_yolo.py          ultralytics 导出 (支持矩形 640x384)
  accuracy_compare.py     fp32 vs int8 置信度对比
  map_eval.py             coco128 mAP50-95 评测
  flops_report.py         各模型 GFLOPs 报告
  bench_all.sh            板端全模型×全核统一测速
  load_sampler.sh         进程CPU/系统CPU/NPU负载采样
  dual_stream.sh          前后相机双流并行
postprocess/
  python/                 numpy+cv2 后处理 (可命令行可import)
  cpp/fast/               fast 版 (零拷贝/NEON/filter-first/矩形支持)
  cpp/                    公共头文件 (yolov8_common.h / dump_reader.h / stb / rknn_api.h)
  tools/verify_and_dump.py  PC 模拟器验证 + dump 生成
data/                     实测数据 (CSV)
  benchmark_matrix.csv    8 模型 × 4 核测速矩阵
  accuracy_confidence.csv fp32/int8 置信度差
  accuracy_map50_95.csv   coco128 bbox mAP50-95 对比
  flops.csv               各模型 GFLOPs (含矩形)
  rectangle_vs_square.csv 矩形输入收益
docs/                     完整总结报告 + 测试手册
```

## 实测结果摘要（RK3588，2.3.2 运行时，20 轮）

| 模型 | 类型 | 平均耗时 | FPS | int8 精度损失 |
|---|---|---|---|---|
| yolov8n | 检测 | 22.5 ms | **44.4** | 置信度差 0.019 / mAP Δ -0.006 |
| yolo11n | 检测 | 27.8 ms | **36.0** | 置信度差 0.026 / mAP Δ -0.005 |
| yolov8s | 检测 | 35.7 ms | **28.0** | 置信度差 0.020 / mAP Δ -0.015 |
| yolo11s | 检测 | 46.7 ms | **21.4** | 置信度差 0.022 / mAP Δ -0.003 |
| yolov8n-seg | 分割 | 25.8 ms | **38.7** | 置信度差 0.017 / mAP Δ -0.008 |
| yolo11n-seg | 分割 | 30.6 ms | **32.7** | 置信度差 0.012 / mAP Δ -0.009 |
| yolov8s-seg | 分割 | 49.9 ms | **20.1** | 置信度差 0.012 / mAP Δ -0.016 |
| yolo11s-seg | 分割 | 55.9 ms | **17.9** | 置信度差 0.019 / mAP Δ -0.011 |

### 关键发现

- **v11 在 toolkit 1.5.2 上比 2.3.2 慢 1.6~2.4 倍**（注意力算子回落 CPU），**必须 2.3.2**
- **矩形输入 640×384**：det 提速 **23%**、seg 提速 **45%**（实测）
- **INT8 量化几乎无损**：检出一致、mAP50-95 下降 < 0.02
- **三核单流没有稳定收益**：单流用单核，多核留给双流/离线批量
- YOLOv12x-seg 在 1.5.2 上实测 46.4 s/帧（注意力全落 CPU），不可用

## 使用方法

### 转换（PC 端）

```bash
# 环境: conda env rknn152 (1.5.2) 或 rknn2 (2.3.2)
python scripts/export_yolo.py yolov8s.pt workdir 640          # 或 640x384 矩形
python scripts/cut_tail_auto.py det workdir/yolov8s.onnx workdir/yolov8s_cut.onnx
python scripts/convert_152.py workdir/yolov8s_cut.onnx out.rknn int8 dataset.txt
```

### 板端后处理

- **Python**：`from postprocess.python.yolov8_det_postprocess import post_process, letterbox, ...`
- **C++ fast**：`postprocess/cpp/fast/` 的 `yolov8_det_fast.h/.cc`（接口：`yolov8_det_fast_post_process(native_tensor_t*, ...)`）
- 自定义类数：类名从 `YOLO_NAMES=<文件>` 运行时加载（一行一类），不用重编译
- 矩形/非 640 输入：引擎/后处理已支持独立 W/H

### 测速（板端）

把 `scripts/` 拷到板端，模型放 `weights_232/`（2.3.2 运行时），图片放包根目录：

```bash
sudo ./scripts/bench_all.sh all 20   # 全模型 × core 0/1/2/7 + CPU/NPU 负载
cat results/summary.csv
```

（bench_all.sh 里 DEPLOY 指到放二进制的目录即可；模型路径默认为 weights_232/）

## 依赖

- PC 端：rknn-toolkit2（1.5.2 或 2.3.2）、ultralytics、onnx、onnxruntime、pycocotools、numpy、opencv
- 板端 C++：librknnrt（2.3.2）+ stb 头文件（已含）+ rknn_api.h（已含）
- 板端 Python：rknn_toolkit_lite2、numpy、opencv

## 许可

- 本项目后处理衍生自 Rockchip rknn_model_zoo（Apache-2.0）与自研 fast 路径。
- stb 头文件为公共领域（public domain）。
- 数据 CSV 为实测结果，可自由引用。
