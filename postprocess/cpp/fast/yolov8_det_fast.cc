/*
 * YOLOv8 检测 fast 后处理 —— filter-first 版
 * 方法移植自 rk3588-yolov8-seg-crack (rknn_seg_zc.cpp), 多类扫描经 NEON 加速
 * 与官方/基础版差异: 不逐点扫80通道找最大类再比阈值, 而是 NEON 整板求 max,
 * 只有超阈值点才进入 argmax + DFL —— 空场景候选收集接近零开销
 */
#include "yolov8_det_fast.h"
#include <stdio.h>
#include <set>

int yolov8_det_fast_post_process(const native_tensor_t *outs, int n_output,
                                 int model_w, int model_h, letterbox_t *lb,
                                 float conf_thr, float nms_thr,
                                 object_detect_result_list *results)
{
    memset(results, 0, sizeof(*results));
    if (n_output != 6) {
        printf("ERROR: det fast 期望 6 输出, 实际 %d\n", n_output);
        return -1;
    }

    std::vector<std::array<float, 4>> boxes640;
    std::vector<float> confs;
    std::vector<int> clsids;
    std::vector<std::array<float, 32>> coeffs;   // det 不用
    filter_first_collect(outs, n_output, false, model_w, model_h, conf_thr,
                         boxes640, confs, clsids, coeffs);
    int validCount = (int)confs.size();
    if (validCount == 0) return 0;

    /* NMS (复用基础版结构: xywh + 快排 + 分类别) */
    std::vector<float> filterBoxes;
    for (auto &b : boxes640) {
        filterBoxes.push_back(b[0]);
        filterBoxes.push_back(b[1]);
        filterBoxes.push_back(b[2] - b[0]);
        filterBoxes.push_back(b[3] - b[1]);
    }
    std::vector<float> objProbs = confs;
    std::vector<int> indexArray;
    for (int i = 0; i < validCount; ++i) indexArray.push_back(i);
    quick_sort_indice_inverse(objProbs, 0, validCount - 1, indexArray);
    std::set<int> class_set(clsids.begin(), clsids.end());
    for (auto c : class_set)
        nms(validCount, filterBoxes, clsids, indexArray, c, nms_thr);

    int last_count = 0;
    for (int i = 0; i < validCount; ++i) {
        if (indexArray[i] == -1 || last_count >= OBJ_NUMB_MAX_SIZE) continue;
        int n = indexArray[i];
        float x1 = filterBoxes[n * 4 + 0] - lb->x_pad;
        float y1 = filterBoxes[n * 4 + 1] - lb->y_pad;
        float x2 = x1 + filterBoxes[n * 4 + 2];
        float y2 = y1 + filterBoxes[n * 4 + 3];
        results->results[last_count].box.left   = (int)(clamp_(x1, 0, model_w) / lb->scale);
        results->results[last_count].box.top    = (int)(clamp_(y1, 0, model_h) / lb->scale);
        results->results[last_count].box.right  = (int)(clamp_(x2, 0, model_w) / lb->scale);
        results->results[last_count].box.bottom = (int)(clamp_(y2, 0, model_h) / lb->scale);
        results->results[last_count].prop = objProbs[i];
        results->results[last_count].cls_id = clsids[n];
        last_count++;
    }
    results->count = last_count;
    return 0;
}
