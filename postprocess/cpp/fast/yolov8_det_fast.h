#ifndef _YOLOV8_DET_FAST_H_
#define _YOLOV8_DET_FAST_H_

#include "yolov8_fast_common.h"

/*
 * YOLOv8 检测 fast 后处理 —— 6 输出 cut-tail 模型, 零拷贝原生布局 int8
 * outs[6]: [box0,cls0, box1,cls1, box2,cls2] (NC1HWC2 或 NCHW 退化)
 * 方法: filter-first (cls int8 域过阈值) → 幸存锚点 DFL → per-class NMS → 反 letterbox
 */
int yolov8_det_fast_post_process(const native_tensor_t *outs, int n_output,
                                 int model_w, int model_h, letterbox_t *lb,
                                 float conf_thr, float nms_thr,
                                 object_detect_result_list *results);

#endif
