"""
YOLOv8 检测后处理 —— 官方 model_zoo 风格, 适配 6 输出 cut-tail 模型
(3 尺度 × [box DFL 64ch + cls 80ch], 无 score_sum 分支)

与官方 yolov8.py 的差异(必要适配, 已逐项标注):
  1. 官方模型 cls 已在图内过 sigmoid; 本模型是裸 logit, 这里补 sigmoid
  2. DFL 用纯 numpy 实现(官方用 torch), 数学等价, 板端无需 torch
  3. NMS 用纯 numpy(官方 yolov8.py 本就是纯 numpy 实现)
  4. 无 score_sum 快速过滤分支(官方 Python 版本来也忽略它)

板端用法 (rknn_toolkit_lite2):
    python3 yolov8_det_postprocess.py --model yolov8n_int8.rknn --img bus.jpg --save result.jpg
"""
import argparse
import cv2
import numpy as np

OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = (640, 640)  # (width, height)
OBJ_NUMB_MAX = 128

CLASSES = ("person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
           "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
           "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
           "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
           "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
           "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
           "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard",
           "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
           "scissors", "teddy bear", "hair drier", "toothbrush")


# ---------------- 预处理 ----------------

def letterbox(img, size=IMG_SIZE, pad_color=(114, 114, 114)):
    """官方 letterbox: 等比缩放 + 居中填充. 返回 (填充后RGB图, scale, x_pad, y_pad)"""
    h, w = img.shape[:2]
    r = min(size[1] / h, size[0] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size[1], size[0], 3), pad_color, np.uint8)
    top, left = (size[1] - nh) // 2, (size[0] - nw) // 2
    canvas[top:top + nh, left:left + nw] = img_r
    return canvas, r, left, top


def reverse_letterbox_boxes(boxes, scale, x_pad, y_pad):
    """框从 640 坐标系反变换回原图坐标系"""
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - x_pad) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - y_pad) / scale
    return out


# ---------------- 后处理核心 ----------------

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def dfl(position):
    """DFL: [1,64,h,w] -> [1,4,h,w], 纯 numpy (与官方 torch 版数学等价)"""
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num                      # 16
    y = position.reshape(n, p_num, mc, h, w)
    e = np.exp(y - np.max(y, axis=2, keepdims=True))
    y = e / np.sum(e, axis=2, keepdims=True)         # softmax over 16 bins
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    return (y * acc).sum(axis=2)


def box_process(position, img_size=None):
    """[1,64,h,w] 原始 DFL -> xyxy [1,4,h,w] (img_size 坐标系)"""
    if img_size is None:
        img_size = IMG_SIZE
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([img_size[1] // grid_h, img_size[0] // grid_w],
                      dtype=np.float32).reshape(1, 2, 1, 1)
    position = dfl(position)
    xy1 = grid + 0.5 - position[:, 0:2]
    xy2 = grid + 0.5 + position[:, 2:4]
    return np.concatenate((xy1 * stride, xy2 * stride), axis=1)


def filter_boxes(boxes, box_class_probs):
    """按阈值过滤. box_class_probs 已是 sigmoid 后的概率 [N,80]"""
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    _class_pos = np.where(class_max_score >= OBJ_THRESH)
    scores = class_max_score[_class_pos]
    return boxes[_class_pos], classes[_class_pos], scores


def nms_boxes(boxes, scores):
    """纯 numpy NMS (同官方 yolov8.py)"""
    x, y = boxes[:, 0], boxes[:, 1]
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    areas = w * h
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
        w1 = np.maximum(0.0, xx2 - xx1)
        h1 = np.maximum(0.0, yy2 - yy1)
        inter = w1 * h1
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[np.where(ovr <= NMS_THRESH)[0] + 1]
    return np.array(keep)


def post_process(input_data, img_size=None):
    """
    input_data: list[6] —— [box0,cls0, box1,cls1, box2,cls2]
        box: [1,64,h,w] DFL 分布;  cls: [1,nc,h,w] 裸 logit
    img_size: (w,h) 模型输入尺寸, 默认 640; 自定义模型(如 896)传入对应值
    return: boxes [N,4] xyxy(输入坐标系), classes [N], scores [N]; 无目标返回 (None,None,None)
    """
    input_data = [np.asarray(o, dtype=np.float32) for o in input_data]
    boxes, classes_conf = [], []
    pair_per_branch = len(input_data) // 3            # = 2
    for i in range(3):
        boxes.append(box_process(input_data[pair_per_branch * i], img_size))
        # 差异点1: 官方模型图内已 sigmoid; 我们的 cut 模型是裸 logit, 这里补
        classes_conf.append(sigmoid(input_data[pair_per_branch * i + 1]))

    def sp_flatten(_in):
        ch = _in.shape[1]
        return _in.transpose(0, 2, 3, 1).reshape(-1, ch)

    boxes = np.concatenate([sp_flatten(v) for v in boxes])              # [8400,4]
    classes_conf = np.concatenate([sp_flatten(v) for v in classes_conf])  # [8400,80]

    boxes, classes, scores = filter_boxes(boxes, classes_conf)
    if boxes.shape[0] == 0:
        return None, None, None

    # 分类别 NMS (同官方)
    nboxes, nclasses, nscores = [], [], []
    for c in set(classes.tolist()):
        inds = np.where(classes == c)
        keep = nms_boxes(boxes[inds], scores[inds])
        if len(keep):
            nboxes.append(boxes[inds][keep])
            nclasses.append(classes[inds][keep])
            nscores.append(scores[inds][keep])
    if not nboxes:
        return None, None, None

    boxes = np.concatenate(nboxes)[:OBJ_NUMB_MAX]
    classes = np.concatenate(nclasses)[:OBJ_NUMB_MAX]
    scores = np.concatenate(nscores)[:OBJ_NUMB_MAX]
    return boxes, classes, scores


def draw(image, boxes, scores, classes):
    for box, score, cl in zip(boxes, scores, classes):
        x1, y1, x2, y2 = [int(b) for b in box]
        print("%s @ (%d %d %d %d) %.3f" % (CLASSES[cl], x1, y1, x2, y2, score))
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(image, '{0} {1:.2f}'.format(CLASSES[cl], score),
                    (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return image


# ---------------- 板端推理入口 ----------------

def run_board(model_path, img_path, save_path=None):
    from rknnlite.api import RKNNLite
    rknn = RKNNLite()
    assert rknn.load_rknn(model_path) == 0
    assert rknn.init_runtime() == 0

    img_src = cv2.imread(img_path)
    img, scale, xpad, ypad = letterbox(cv2.cvtColor(img_src, cv2.COLOR_BGR2RGB))
    outputs = rknn.inference(inputs=[np.expand_dims(img, 0)], data_format="nhwc")

    boxes, classes, scores = post_process(outputs)
    if boxes is not None:
        real_boxes = reverse_letterbox_boxes(boxes, scale, xpad, ypad)
        draw(img_src, real_boxes, scores, classes)
        if save_path:
            cv2.imwrite(save_path, img_src)
            print("saved:", save_path)
    else:
        print("no object detected")
    rknn.release()
    return boxes, classes, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help=".rknn 路径")
    parser.add_argument("--img", required=True, help="图片路径")
    parser.add_argument("--save", default=None, help="结果保存路径")
    args = parser.parse_args()
    run_board(args.model, args.img, args.save)
