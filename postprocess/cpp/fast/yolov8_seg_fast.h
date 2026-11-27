#ifndef _YOLOV8_SEG_FAST_H_
#define _YOLOV8_SEG_FAST_H_

#include "yolov8_fast_common.h"

/*
 * YOLOv8-seg 分割 fast 后处理 —— 10 输出 cut-tail 模型, 零拷贝原生布局 int8
 * outs[10]: [box0,cls0,mask0, box1,cls1,mask1, box2,cls2,mask2, proto]
 *
 * 掩码合成移植自 rk3588-yolov8-seg-crack 的 NEON 融合路径:
 *   - proto 不做全量反量化: w[c]=coeff[c]*scale, bias=-zp*scale*Σcoeff 预计算,
 *     直接 int8×float NEON 点积 (与先反量化再乘 代数等价)
 *   - 只在框对应的 160 区域内算 (跳过全图 matmul)
 *   - 4×4 块直接光栅化到 640 (最近邻, 省掉单独 resize)
 * 差异: 单类255 → 多类类别id图 (cls_id+1), 按分数序先到先得不覆盖
 *
 * 成功后 results->seg_mask 为原图尺寸类别id图, 调用方 free
 */
int yolov8_seg_fast_post_process(const native_tensor_t *outs, int n_output,
                                 int model_w, int model_h, letterbox_t *lb,
                                 int orig_w, int orig_h,
                                 float conf_thr, float nms_thr,
                                 object_detect_result_list *results);

#endif
