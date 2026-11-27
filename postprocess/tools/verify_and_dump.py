"""
一站式验证 + dump 工具:
  会话内 build(rknn152 模拟器) → 推理 bus.jpg → 跑 python 后处理(打印检测结果)
  → 把模型原始输出 dump 成二进制 (供 C++ 后处理在 x86 上自测)

用法:
  python verify_and_dump.py <onnx> <det|seg> <fp16|int8> <img> <out.bin> [dataset.txt]

dump 格式 (小端):
  magic 'RKD1' | n_output i32
  每个输出: n_dims i32 | dims[4] i32 | zp i32 | scale f32 | dtype i32(0=fp32,1=int8) | nbytes i32 | data
  末尾: orig_w i32 | orig_h i32 | lb_scale f32 | lb_xpad i32 | lb_ypad i32
"""
import os
import sys
import struct
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from rknn.api import RKNN


def quantize_i8(arr):
    """模拟 rknn 输出的非对称 int8 量化 (仅用于测试 C++ i8 代码路径)"""
    fmin, fmax = float(arr.min()), float(arr.max())
    scale = max((fmax - fmin) / 255.0, 1e-12)
    zp = int(round(-128 - fmin / scale))
    q = np.clip(np.round(arr / scale) + zp, -128, 127).astype(np.int8)
    return q, zp, scale


def main():
    onnx_path, mode, dtype, img_path, out_bin = sys.argv[1:6]
    dataset = sys.argv[6] if len(sys.argv) > 6 else None
    do_quant = (dtype == "int8")

    if mode == "det":
        import yolov8_det_postprocess as pp
    else:
        import yolov8_seg_postprocess as pp

    rknn = RKNN(verbose=False)
    assert rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                       target_platform="rk3588") == 0
    assert rknn.load_onnx(model=onnx_path) == 0
    assert rknn.build(do_quantization=do_quant, dataset=dataset) == 0
    assert rknn.init_runtime() == 0

    img_src = cv2.imread(img_path)
    oh, ow = img_src.shape[:2]
    img, scale, xpad, ypad = pp.letterbox(cv2.cvtColor(img_src, cv2.COLOR_BGR2RGB))
    outputs = rknn.inference(inputs=[np.expand_dims(img, 0)], data_format="nhwc")
    outputs = [np.asarray(o, dtype=np.float32) for o in outputs]

    # ---- python 后处理验证 ----
    print(f"===== python post_process ({mode} {dtype}) =====")
    if mode == "det":
        boxes, classes, scores = pp.post_process(outputs)
        if boxes is not None:
            real = pp.reverse_letterbox_boxes(boxes, scale, xpad, ypad)
            vis = pp.draw(img_src.copy(), real, scores, classes)
            cv2.imwrite("verify_det_py.jpg", vis)
        else:
            print("no object")
    else:
        boxes, classes, scores, masks = pp.post_process(outputs)
        if boxes is not None:
            real = pp.reverse_letterbox_boxes(boxes, scale, xpad, ypad)
            vis = pp.draw(img_src.copy(), real, scores, classes, masks, scale, xpad, ypad)
            cv2.imwrite("verify_seg_py.jpg", vis)
        else:
            print("no object")

    # ---- dump 输出 ----
    with open(out_bin, "wb") as f:
        f.write(b"RKD1")
        f.write(struct.pack("<i", len(outputs)))
        for o in outputs:
            o32 = np.ascontiguousarray(o, dtype=np.float32)
            if do_quant:  # 模拟 int8 输出
                q, zp, sc = quantize_i8(o32)
                data, dt, nbytes = q.tobytes(), 1, q.nbytes
            else:
                zp, sc = 0, 1.0
                data, dt, nbytes = o32.tobytes(), 0, o32.nbytes
            dims = list(o32.shape) + [1] * (4 - o32.ndim)
            f.write(struct.pack("<i", o32.ndim))
            f.write(struct.pack("<4i", *dims[:4]))
            f.write(struct.pack("<i", zp))
            f.write(struct.pack("<f", sc))
            f.write(struct.pack("<i", dt))
            f.write(struct.pack("<i", nbytes))
            f.write(data)
        f.write(struct.pack("<iifii", ow, oh, scale, xpad, ypad))
    print("dumped:", out_bin)
    rknn.release()


if __name__ == "__main__":
    main()
