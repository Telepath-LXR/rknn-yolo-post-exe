"""
mAP50-95 评测: coco128 + pycocotools
用法 (rknn250 或 rknn2):
  python map_eval.py <cut_onnx> <det|seg> <fp32|int8> [校准集.txt]
fp32 = onnxruntime; int8 = rknn 会话内 build + 模拟器
seg 模型只评 box mAP (coco128 无多边形分割标注)
"""
import json
import os
import sys
import numpy as np
import cv2

ROOT = "/home/alientek/rknn152_work"
COCO_IMG = "/home/alientek/yolobody/rknn_work/coco128/images/train2017"
COCO_LBL = "/home/alientek/yolobody/rknn_work/coco128/labels/train2017"
GT_JSON = os.path.join(ROOT, "onnx", "coco128_gt.json")


def build_gt():
    """YOLO 标签 → COCO GT json"""
    images, annotations = [], []
    ann_id = 0
    files = sorted(os.listdir(COCO_IMG))
    for f in files:
        if not f.endswith(".jpg"):
            continue
        img_id = int(f.split(".")[0])
        img = cv2.imread(os.path.join(COCO_IMG, f))
        if img is None:
            continue
        h, w = img.shape[:2]
        images.append({"id": img_id, "file_name": f, "width": w, "height": h})
        lbl = os.path.join(COCO_LBL, f.replace(".jpg", ".txt"))
        if not os.path.exists(lbl):
            continue
        for line in open(lbl):
            p = line.split()
            if len(p) < 5:
                continue
            cls = int(p[0])
            cx, cy, bw, bh = map(float, p[1:5])
            x = (cx - bw / 2) * w
            y = (cy - bh / 2) * h
            bw *= w
            bh *= h
            annotations.append({"id": ann_id, "image_id": img_id, "category_id": cls,
                                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
            ann_id += 1
    categories = [{"id": i, "name": f"cls{i}"} for i in range(80)]
    gt = {"images": images, "annotations": annotations, "categories": categories}
    os.makedirs(os.path.dirname(GT_JSON), exist_ok=True)
    json.dump(gt, open(GT_JSON, "w"))
    return gt


def infer_all(onnx_path, mode, backend, dataset):
    """跑全部 coco128 图, 返回 pred json 条目"""
    if mode == "det":
        sys.path.insert(0, os.path.join(ROOT, "postprocess", "python"))
        import yolov8_det_postprocess as pp
    else:
        sys.path.insert(0, os.path.join(ROOT, "postprocess", "python"))
        import yolov8_seg_postprocess as pp

    import onnx
    shape = onnx.load(onnx_path, load_external_data=False).graph.input[0].type.tensor_type.shape.dim
    height, width = shape[-2].dim_value, shape[-1].dim_value
    img_size = (width, height)

    if backend == "fp32":
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        run = lambda x: sess.run(None, {inp_name: x})
    else:
        from rknn.api import RKNN
        rknn = RKNN(verbose=False)
        assert rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                           target_platform="rk3588") == 0
        assert rknn.load_onnx(model=onnx_path) == 0
        assert rknn.build(do_quantization=True, dataset=dataset) == 0
        assert rknn.init_runtime() == 0
        run = lambda x: rknn.inference(inputs=[x], data_format="nhwc")

    preds = []
    for f in sorted(os.listdir(COCO_IMG)):
        if not f.endswith(".jpg"):
            continue
        img_id = int(f.split(".")[0])
        img = cv2.imread(os.path.join(COCO_IMG, f))
        if img is None:
            continue
        oh, ow = img.shape[:2]
        img640, scale, xpad, ypad = pp.letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size=img_size)
        inp = np.expand_dims(img640, 0)
        if backend == "fp32":
            inp = inp.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        outputs = run(inp)

        if mode == "det":
            boxes, classes, scores = pp.post_process(outputs, img_size=img_size)
        else:
            boxes, classes, scores, _ = pp.post_process(outputs, img_size=img_size)
        if boxes is None:
            continue
        real = pp.reverse_letterbox_boxes(boxes, scale, xpad, ypad)
        for b, c, s in zip(real, classes, scores):
            x1, y1, x2, y2 = b
            preds.append({"image_id": img_id, "category_id": int(c),
                          "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                          "score": float(s)})
    if backend != "fp32":
        rknn.release()
    return preds


def eval_map(gt_json, preds):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    coco_gt = COCO(gt_json)
    pred_file = "/tmp/pred.json"
    json.dump(preds, open(pred_file, "w"))
    coco_dt = coco_gt.loadRes(pred_file)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev.stats[0]  # AP @ IoU=0.50:0.95


def main():
    onnx_path, mode, backend = sys.argv[1], sys.argv[2], sys.argv[3]
    dataset = sys.argv[4] if len(sys.argv) > 4 else os.path.join(ROOT, "dataset_coco128.txt")

    if not os.path.exists(GT_JSON):
        build_gt()

    preds = infer_all(onnx_path, mode, backend, dataset)
    ap = eval_map(GT_JSON, preds)
    print(f"\n=== {os.path.basename(onnx_path)} ({mode}, {backend}) ===")
    print(f"预测条目数: {len(preds)}")
    print(f"mAP50-95 (bbox): {ap:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
