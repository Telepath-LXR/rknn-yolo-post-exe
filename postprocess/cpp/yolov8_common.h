/*
 * YOLOv8 cut-tail 模型后处理 —— 公共结构与工具函数
 * 官方 model_zoo 风格, Apache-2.0 衍生自 Rockchip postprocess.cc
 *
 * 与官方的必要差异(适配 cut-tail 模型):
 *   1. 官方优化模型的 cls 输出已在图内过 sigmoid(值域[0,1]);
 *      cut-tail 模型 cls 是裸 logit —— 本代码在 logit 域比较阈值
 *      (unsigmoid(thresh)), 仅对入选框补 sigmoid, 与官方结果等价
 *   2. 无 score_sum 快速过滤分支 (官方 Python 版本来也忽略它)
 */
#ifndef _YOLOV8_CUT_COMMON_H_
#define _YOLOV8_CUT_COMMON_H_

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <set>
#include "rknn_api.h"

#define OBJ_NAME_MAX_SIZE 64
#define OBJ_NUMB_MAX_SIZE 128
#define OBJ_CLASS_NUM 80        // COCO 80 类; 换自定义模型时改这里
#define NMS_THRESH 0.45f
#define BOX_THRESH 0.25f

typedef struct {
    int left, top, right, bottom;
} image_rect_t;

typedef struct {
    image_rect_t box;
    float prop;
    int cls_id;
} object_detect_result;

typedef struct {
    int id;
    int count;
    object_detect_result results[OBJ_NUMB_MAX_SIZE];
    uint8_t *seg_mask;      // 仅分割用: 原图尺寸的类别id图(0=背景, k+1=类k), 不用则置 nullptr
} object_detect_result_list;

typedef struct {
    int x_pad;
    int y_pad;
    float scale;
} letterbox_t;

/* 后处理上下文 —— 板端用 rknn_query(RKNN_QUERY_OUTPUT_ATTR) 填充 */
typedef struct {
    int model_width;        // 模型输入宽/高 (如 640)
    int model_height;
    int orig_width;         // 原图尺寸 (分割掩码反变换用)
    int orig_height;
    int n_output;           // det=6, seg=10
    bool is_quant;          // int8 模型=true, fp16 模型=false
    rknn_tensor_attr output_attrs[16];
} yolov8_ctx_t;

// ---------------- 共享内联工具 ----------------

static inline int clamp_(float val, int min, int max) { return val > min ? (val < max ? val : max) : min; }

/* 框坐标从模型输入坐标系反变换回原图 (官方 box_reverse 的 float 版) */
static inline float box_reverse_f(float position, int boundary, int pad, float scale)
{
    return (clamp_(position, 0, boundary) - pad) / scale;
}

static inline float sigmoid_(float x) { return 1.0f / (1.0f + expf(-x)); }

/* 关键适配: logit 域阈值。sigmoid(x) > y  ⟺  x > unsigmoid(y) */
static inline float unsigmoid_(float y) { return -1.0f * logf((1.0f / y) - 1.0f); }

static inline int32_t __clip(float val, float min, float max)
{
    float f = val <= min ? min : (val >= max ? max : val);
    return (int32_t)f;
}

static inline int8_t qnt_f32_to_affine(float f32, int32_t zp, float scale)
{
    float dst_val = (f32 / scale) + zp;
    return (int8_t)__clip(dst_val, -128, 127);
}

static inline float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale)
{
    return ((float)qnt - (float)zp) * scale;
}

/* DFL: 官方 compute_dfl 原样 (softmax over 16 bins → 期望) */
static inline void compute_dfl(float *tensor, int dfl_len, float *box)
{
    for (int b = 0; b < 4; b++) {
        float exp_t[64];
        float exp_sum = 0, acc_sum = 0;
        for (int i = 0; i < dfl_len; i++) {
            exp_t[i] = expf(tensor[i + b * dfl_len]);
            exp_sum += exp_t[i];
        }
        for (int i = 0; i < dfl_len; i++)
            acc_sum += exp_t[i] / exp_sum * i;
        box[b] = acc_sum;
    }
}

static inline float CalculateOverlap(float xmin0, float ymin0, float xmax0, float ymax0,
                                     float xmin1, float ymin1, float xmax1, float ymax1)
{
    float w = fmaxf(0.f, fminf(xmax0, xmax1) - fmaxf(xmin0, xmin1) + 1.0f);
    float h = fmaxf(0.f, fminf(ymax0, ymax1) - fmaxf(ymin0, ymin1) + 1.0f);
    float i = w * h;
    float u = (xmax0 - xmin0 + 1.0f) * (ymax0 - ymin0 + 1.0f) +
              (xmax1 - xmin1 + 1.0f) * (ymax1 - ymin1 + 1.0f) - i;
    return u <= 0.f ? 0.f : (i / u);
}

static inline int nms(int validCount, std::vector<float> &outputLocations, std::vector<int> &classIds,
                      std::vector<int> &order, int filterId, float threshold)
{
    for (int i = 0; i < validCount; ++i) {
        int n = order[i];
        if (n == -1 || classIds[n] != filterId) continue;
        for (int j = i + 1; j < validCount; ++j) {
            int m = order[j];
            if (m == -1 || classIds[m] != filterId) continue;
            float iou = CalculateOverlap(outputLocations[n * 4 + 0], outputLocations[n * 4 + 1],
                                         outputLocations[n * 4 + 0] + outputLocations[n * 4 + 2],
                                         outputLocations[n * 4 + 1] + outputLocations[n * 4 + 3],
                                         outputLocations[m * 4 + 0], outputLocations[m * 4 + 1],
                                         outputLocations[m * 4 + 0] + outputLocations[m * 4 + 2],
                                         outputLocations[m * 4 + 1] + outputLocations[m * 4 + 3]);
            if (iou > threshold) order[j] = -1;
        }
    }
    return 0;
}

static inline int quick_sort_indice_inverse(std::vector<float> &input, int left, int right, std::vector<int> &indices)
{
    float key;
    int key_index;
    int low = left, high = right;
    if (left < right) {
        key_index = indices[left];
        key = input[left];
        while (low < high) {
            while (low < high && input[high] <= key) high--;
            input[low] = input[high];
            indices[low] = indices[high];
            while (low < high && input[low] >= key) low++;
            input[high] = input[low];
            indices[high] = indices[low];
        }
        input[low] = key;
        indices[low] = key_index;
        quick_sort_indice_inverse(input, left, low - 1, indices);
        quick_sort_indice_inverse(input, low + 1, right, indices);
    }
    return low;
}

#endif // _YOLOV8_CUT_COMMON_H_
