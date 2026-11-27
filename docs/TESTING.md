# 测试手册 —— rknn152_work 全部程序的使用方法

> 测试原则：**从 PC 到板端分 5 层，每层过了再往下走**，出问题能立刻定位是哪一层的锅。
> 基准图：`test_images/bus.jpg`。基准结果（已验证，见每层）：
> 检测 = 4 person + 1 bus；分割 = 3 person + 1 bus + 掩码。

```
第0层  PC 转换            cut_tail.py → convert_152.py         （已做完，重转时才用）
第1层  PC 模拟器冒烟       sanity_check.py                     （30秒，查置信度塌没塌）
第2层  PC 后处理验证       verify_and_dump.py                  （Python 后处理全链路 + 存图）
第3层  x86 C++ 自测        test_det / test_seg                 （无板子验证 C++ 逻辑）
第4层  板端图片冒烟        yolov8_det / yolov8_seg / *.py      （真机 + 真模型）
第5层  板端实时流          rtsp_test.py                        （FPS / NPU 占用）
```

---

## 第 0 层：PC 端转换（重新转换模型时用）

环境：`conda activate rknn152`（py3.8 + rknn-toolkit2 1.5.2）

### ① scripts/cut_tail.py —— ONNX 图手术

```bash
#            模式          输入onnx            输出onnx
python scripts/cut_tail.py det  yolov8n.onnx      yolov8n_cut.onnx      # 检测: 6 输出
python scripts/cut_tail.py seg  yolov8n-seg.onnx  yolov8n-seg_cut.onnx  # 分割: 10 输出
```
- ✅ 过关：打印输出清单，det 是 6 行、seg 是 10 行，形状 `[1,64,80,80]` 开头
- ❌ 找不到 cut 点会自动打印全部候选节点名 → 说明你的模型结构不同，把打印发出来对照改 KEEP 列表

### ② scripts/convert_152.py —— ONNX → RKNN

```bash
#            输入onnx             输出rknn             精度   [校准集(int8必填)]
python scripts/convert_152.py onnx/yolov8n_cut.onnx rknn/yolov8n_fp16.rknn fp16
python scripts/convert_152.py onnx/yolov8n_cut.onnx rknn/yolov8n_int8.rknn int8 dataset_coco128.txt
```
- ✅ 过关：末尾 `==> DONE`；`grep -ci "fallback to CPU" 日志` = **0**
- ❌ `load_onnx` 报 IR version → ONNX 太新，需 IR≤8 / opset12 重导
- int8 的校准集：`dataset_coco128.txt`（绝对路径版）或 `dataset_coco128_rel.txt`（在本目录运行时）
- 换自己的模型：校准集换成**你实际场景**的 100~300 张图，每行一个路径

---

## 第 1 层：PC 模拟器冒烟（30 秒，只查"塌没塌"）

### scripts/sanity_check.py

```bash
conda activate rknn152
#            onnx                    图片                模式   精度   [校准集]
python scripts/sanity_check.py onnx/yolov8n_cut.onnx test_images/bus.jpg det fp16
python scripts/sanity_check.py onnx/yolov8n_cut.onnx test_images/bus.jpg det int8 dataset_coco128.txt
```
- 原理：1.5.2 模拟器不能直接读 .rknn，所以脚本在会话内重新 build 再推理
- ✅ 过关：`cls 分支最大置信度 > 0.3`（bus.jpg 实测 0.85+）；seg 额外看 `proto std > 0.01`
- ❌ 置信度 ≈ 0 → 量化坍塌（多半是没走 cut-tail，拿标准导出的图直接转了）

---

## 第 2 层：PC 端 Python 后处理全链路验证

### postprocess/tools/verify_and_dump.py

```bash
conda activate rknn152
cd postprocess/tools
#              onnx(相对tools目录)         模式  精度  图片              dump输出          [校准集]
python verify_and_dump.py ../../onnx/yolov8n_cut.onnx     det fp16 ../../test_images/bus.jpg ../dumps/det_fp32.bin
python verify_and_dump.py ../../onnx/yolov8n-seg_cut.onnx seg fp16 ../../test_images/bus.jpg ../dumps/seg_fp32.bin
```
- 做的事：会话内 build → 推理 → **跑 python 后处理并打印框** → 存验证图 → dump 原始输出给第 3 层用
- ✅ 过关（bus.jpg 基准）：
  - det：4 person (0.88/0.88/0.87/0.33) + 1 bus (0.85)，存 `verify_det_py.jpg`
  - seg：3 person + 1 bus，掩码涂色在 verify_seg_py.jpg 里目检
- int8 版把 `fp16` 换 `int8` 并加校准集参数即可，分数掉 0.01~0.03 属正常

---

## 第 3 层：x86 上验证 C++ 后处理（不需要板子）

### postprocess/cpp/test_det / test_seg

```bash
cd postprocess/cpp
# 编译（只需一次）
g++ -O2 -w -o test_det test_det.cc yolov8_det_postprocess.cc
g++ -O2 -w -o test_seg test_seg.cc yolov8_seg_postprocess.cc

# 跑（吃第 2 层生成的 dump）
./test_det ../dumps/det_fp32.bin
./test_seg ../dumps/seg_fp32.bin mask.pgm
```
- ✅ 过关：打印的框/分数与第 2 层 Python 结果**逐位一致**（fp32 dump）；
  i8 dump 允许 ±0.01 分数差、1~2 像素框差；seg 额外打印掩码覆盖率（基准 ~32.5%）并存 PGM
- 换模型/换图后：重跑第 2 层生成新 dump，再跑这层对比，即完成"C++ 与 Python 一致性回归"

---

## 第 4 层：板端图片冒烟（真机第一层）

**传输**（以狗盒子为例，自己开发板同理换 IP/用户）：
```bash
cd /home/alientek/rknn152_work
scp postprocess/cpp/yolov8_det postprocess/cpp/yolov8_seg \
    rknn/yolov8n_int8.rknn rknn/yolov8n-seg_int8.rknn \
    test_images/bus.jpg \
    postprocess/python/yolov8_det_postprocess.py \
    postprocess/python/yolov8_seg_postprocess.py \
    user@10.21.31.104:~/yolov8_test/
# 大文件校验（可选但建议）：两端 md5sum 对比
```

**前提**：板端 librknnrt 和 rknn_toolkit_lite2 都是 **1.5.2**（狗盒子断电后会掉，先重装，见交接文档第 3 步）。

### ④a C++ 版（快、正式）

```bash
cd ~/yolov8_test
./yolov8_det  yolov8n_int8.rknn     bus.jpg r1.jpg
./yolov8_seg  yolov8n-seg_int8.rknn bus.jpg r2.jpg
```
- 输出：模型输入尺寸/输出数/int8 或 fp16 → `rknn_run` 耗时(ms) → 检测框列表 → 存结果图
- ✅ 过关：框和分数与 PC 基准一致；yolov8n int8@640 的 `rknn_run` 应在 **15~25ms** 量级
- 换自己的模型：类别数不是 80 时改源码 `OBJ_CLASS_NUM` 和 `CLASSES` 表后重新编译

### ④b Python 版（灵活、好改）

```bash
python3 yolov8_det_postprocess.py --model yolov8n_int8.rknn     --img bus.jpg --save r1.jpg
python3 yolov8_seg_postprocess.py --model yolov8n-seg_int8.rknn --img bus.jpg --save r2.jpg
```
- 用 rknn_toolkit_lite2，输出与 C++ 版应一致
- 这俩文件同时是**可 import 的模块**：`from yolov8_det_postprocess import post_process, letterbox, ...`

---

## 第 5 层：板端实时流测试

### postprocess/python/rtsp_test.py

```bash
# 狗前相机 RTSP (无需任何相机配置, GOS 自带 RTSP 服务)
python3 rtsp_test.py --model yolov8n_int8.rknn --mode det \
    --source rtsp://10.21.31.103:8554/video1 --max-frames 300

# 视频文件也可以
python3 rtsp_test.py --model yolov8n-seg_int8.rknn --mode seg \
    --source test.mp4 --save out.mp4 --max-frames 300
```
- 参数：`--conf 0.25` 调阈值；`--max-frames 0` 一直跑（Ctrl+C 退出，会正常写完 mp4）
- 输出：每 30 帧打印 **端到端 FPS**（含取流+后处理）和 **纯推理 FPS**（只看 NPU 推理）
- 板端依赖：`pip3 install opencv-python`（没装的话）
- 同时另开终端看 NPU 占用（要在推理跑着的时候读）：
  ```bash
  sudo cat /sys/kernel/debug/rknpu/load
  ```
- ✅ 记录三样：端到端 FPS / 纯推理 FPS / NPU load —— 就是机器狗手册要的算力数据

---

## 故障排查速查

| 症状 | 原因 | 解决 |
|---|---|---|
| `failed to submit (flags 0x5)` | 板端运行时不是 1.5.2 | 重装 lite2 1.5.2 + librknnrt 1.5.2（交接文档第 3 步） |
| PC 上 `init_runtime` 报 not support simulator | 1.5.2 模拟器不能读 .rknn | PC 验证走第 1/2 层（会话内 build），.rknn 只能上板跑 |
| 置信度全 0 / 框乱码 | 用了标准导出的 ONNX 直接转 | 必须先过 `cut_tail.py` |
| 后处理索引越界/崩溃 | 类别数不是 80 | 改 `OBJ_CLASS_NUM` / `CLASSES`（Python 和 C++ 各一处） |
| 框整体偏移 | letterbox 参数没传对 | 确认用的是同一对 scale/pad（demo 里已配对，别拆着改） |
| seg 掩码全黑 | proto 不是最后一个输出 | 检查 cut 后输出顺序（应 10 个，proto 在末尾） |
| RTSP 打不开 | 网络不通 / cv2 没装全 | 先 `ping 10.21.31.103`；`pip3 install opencv-python` 重装 |
| mp4 存了打不开 | Ctrl+C 强杀 | 用 `--max-frames` 让它自然退出 |
| int8 比 fp16 精度掉很多 | 校准集不代表真实场景 | 换实拍图 100~300 张重转 |
