"""
精度对比: 原 ONNX(fp32) vs INT8 量化, 同图同后处理, 逐框比置信度

用法 (rknn250 环境):
  python accuracy_compare.py <cut_onnx> <det|seg> <图片> [校准集.txt]

原理:
  fp32 侧: onnxruntime 直接跑 cut ONNX
  int8 侧: rknn-toolkit2 会话内 build + 模拟器推理
  两侧用同一份 numpy 后处理 (postprocess/python/), 检出按类+IoU 配对比较置信度
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "postprocess", "python"))


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter + 1e-9)


def main():
    onnx_path, mode, img_path = sys.argv[1], sys.argv[2], sys.argv[3]
    dataset = sys.argv[4] if len(sys.argv) > 4 else "/home/alientek/rknn152_work/dataset_coco128.txt"

    if mode == "det":
        import yolov8_det_postprocess as pp
    else:
        import yolov8_seg_postprocess as pp

    img_src = cv2.imread(img_path)
    if img_src is None:
        print("读图失败", img_path); return 1
    img, scale, xpad, ypad = pp.letterbox(cv2.cvtColor(img_src, cv2.COLOR_BGR2RGB))
    inp = np.expand_dims(img, 0)
    inp_f32 = inp.astype(np.float32).transpose(0, 3, 1, 2) / 255.0   # NCHW + 归一化

    # ---- fp32: onnxruntime 跑 cut onnx ----
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_fp32 = sess.run(None, {inp_name: inp_f32})

    # ---- int8: 会话内 build + 模拟器 ----
    from rknn.api import RKNN
    rknn = RKNN(verbose=False)
    assert rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                       target_platform="rk3588") == 0
    assert rknn.load_onnx(model=onnx_path) == 0
    assert rknn.build(do_quantization=True, dataset=dataset) == 0
    assert rknn.init_runtime() == 0
    out_int8 = rknn.inference(inputs=[inp], data_format="nhwc")
    rknn.release()

    # ---- 同一份后处理 ----
    if mode == "det":
        b_f, c_f, s_f = pp.post_process(out_fp32)
        b_q, c_q, s_q = pp.post_process(out_int8)
    else:
        b_f, c_f, s_f, _ = pp.post_process(out_fp32)
        b_q, c_q, s_q, _ = pp.post_process(out_int8)

    print(f"\n=== {os.path.basename(onnx_path)} ({mode}) ===")
    print(f"检出数: fp32={0 if c_f is None else len(c_f)}, int8={0 if c_q is None else len(c_q)}")

    if c_f is None or c_q is None:
        print("有一侧无检出, 无法配对"); return 0

    # 按分数降序排列后按类+IoU 配对
    order_f = np.argsort(-s_f); order_q = np.argsort(-s_q)
    pairs = []
    used_q = set()
    for fi in order_f:
        best_j, best_iou = -1, 0.3
        for qj in order_q:
            if qj in used_q or c_q[qj] != c_f[fi]:
                continue
            ov = iou(b_f[fi], b_q[qj])
            if ov > best_iou:
                best_iou, best_j = ov, qj
        if best_j >= 0:
            used_q.add(best_j)
            pairs.append((fi, best_j, best_iou))

    diffs = []
    print("  类别   fp32置信度  int8置信度   差值     IoU")
    for fi, qj, ov in pairs:
        d = s_f[fi] - s_q[qj]
        diffs.append(abs(d))
        print(f"  cls{c_f[fi]:<3d}   {s_f[fi]:.4f}     {s_q[qj]:.4f}     {d:+.4f}   {ov:.2f}")
    if diffs:
        print(f"\n  配对数={len(pairs)}, 平均绝对差={np.mean(diffs):.4f}, 最大绝对差={np.max(diffs):.4f}")
    return 0


if __name__ == "__main__":
    import cv2  # 放这里避免 import 顺序问题
    sys.exit(main())
