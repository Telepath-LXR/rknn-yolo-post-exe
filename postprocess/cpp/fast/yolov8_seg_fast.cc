/*
 * YOLOv8-seg 分割 fast 后处理 —— filter-first + NEON 掩码融合
 * 支持独立 W/H (矩形输入, 如 640x384 / 896)
 */
#include "yolov8_seg_fast.h"
#include <stdio.h>
#include <stdlib.h>
#include <set>

#define FAST_SEG_MAX_MASKS 32

int yolov8_seg_fast_post_process(const native_tensor_t *outs, int n_output,
                                 int model_w, int model_h, letterbox_t *lb,
                                 int orig_w, int orig_h,
                                 float conf_thr, float nms_thr,
                                 object_detect_result_list *results)
{
    memset(results, 0, sizeof(*results));
    if (n_output != 10) {
        printf("ERROR: seg fast 期望 10 输出, 实际 %d\n", n_output);
        return -1;
    }

    /* 1. filter-first 收集 (含掩码系数) */
    std::vector<std::array<float, 4>> boxes640;
    std::vector<float> confs;
    std::vector<int> clsids;
    std::vector<std::array<float, 32>> coeffs;
    filter_first_collect(outs, n_output, true, model_w, model_h, conf_thr,
                         boxes640, confs, clsids, coeffs);
    int validCount = (int)confs.size();
    if (validCount == 0) return 0;

    /* 2. NMS (同基础版) */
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

    /* 3. 收集 NMS 后实例 (indexArray 已按分数降序), 框反变换回原图 */
    int last_count = 0;
    std::vector<std::array<float, 4>> keep_boxes640;   // crop/光栅化仍用模型坐标
    std::vector<std::array<float, 32>> keep_coeffs;
    for (int i = 0; i < validCount; ++i) {
        if (indexArray[i] == -1 || last_count >= OBJ_NUMB_MAX_SIZE) continue;
        int n = indexArray[i];
        auto &b = boxes640[n];
        keep_boxes640.push_back(b);
        keep_coeffs.push_back(coeffs[n]);
        results->results[last_count].box.left   = (int)box_reverse_f(b[0], model_w, lb->x_pad, lb->scale);
        results->results[last_count].box.top    = (int)box_reverse_f(b[1], model_h, lb->y_pad, lb->scale);
        results->results[last_count].box.right  = (int)box_reverse_f(b[2], model_w, lb->x_pad, lb->scale);
        results->results[last_count].box.bottom = (int)box_reverse_f(b[3], model_h, lb->y_pad, lb->scale);
        results->results[last_count].prop = objProbs[i];
        results->results[last_count].cls_id = clsids[n];
        last_count++;
    }
    results->count = last_count;

    /* 4. 掩码合成: NEON 融合路径 (单类255 → 多类 id+1 先到先得) */
    const native_tensor_t *proto = &outs[9];
    int n = last_count < FAST_SEG_MAX_MASKS ? last_count : FAST_SEG_MAX_MASKS;
    if (n > 0) {
        const int pC1 = proto->c1, pC2 = proto->c2, pH = proto->h, pW = proto->w;
        const int p_hw2 = pH * pW * pC2, p_w2 = pW * pC2;
        const float psc = proto->scale, pzp = (float)proto->zp;
        const int RATIO_X = model_w / pW;    // 矩形按各自维度 (正方形时相同)
        const int RATIO_Y = model_h / pH;

        // 预计算 w[c] = coeff[c]*scale, bias = -zp*scale*Σcoeff
        std::vector<std::array<float, 32>> w(n);
        std::vector<float> bias(n);
        for (int k = 0; k < n; k++) {
            float sc = 0;
            for (int c = 0; c < 32; c++) sc += keep_coeffs[k][c];
            bias[k] = -pzp * sc * psc;
            for (int c = 0; c < 32; c++) w[k][c] = keep_coeffs[k][c] * psc;
        }

        uint8_t *mask640 = (uint8_t *)calloc((size_t)model_w * model_h, 1);
        // 逐实例: 仅在框内 proto 区域做点积 → 块光栅化
        for (int k = 0; k < n; k++) {
            const float *wk = w[k].data();
            float bk = bias[k];
            uint8_t fill = (uint8_t)(results->results[k].cls_id + 1);
            auto &bb = keep_boxes640[k];
            int x1 = std::max(0, (int)bb[0]), y1 = std::max(0, (int)bb[1]);
            int x2 = std::min(model_w, (int)bb[2]), y2 = std::min(model_h, (int)bb[3]);
            if (x2 <= x1 || y2 <= y1) continue;
            int px1 = std::max(0, x1 / RATIO_X), px2 = std::min(pW, (x2 - 1) / RATIO_X + 1);
            int py1 = std::max(0, y1 / RATIO_Y), py2 = std::min(pH, (y2 - 1) / RATIO_Y + 1);
            for (int py = py1; py < py2; py++) {
                int by0 = std::max(py * RATIO_Y, y1), by1 = std::min(py * RATIO_Y + RATIO_Y, y2);
                for (int px = px1; px < px2; px++) {
                    float s;
                    if (pC2 == 16) {   // 原生 NC1HWC2: 32ch = 2×16 连续
                        const int8_t *row0 = proto->data + py * p_w2 + px * pC2;
                        const int8_t *row1 = proto->data + p_hw2 + py * p_w2 + px * pC2;
                        s = dot16_i8f32(row0, wk) + dot16_i8f32(row1, wk + 16) + bk;
                    } else {           // NCHW 退化 (x86 自测等)
                        s = bk;
                        for (int c = 0; c < 32; c++)
                            s += nt_deq(nt_at(proto, c, py, px), proto->zp, proto->scale)
                               * keep_coeffs[k][c];
                    }
                    if (s > 0) {   // logit>0 ⟺ sigmoid>0.5
                        int bx0 = std::max(px * RATIO_X, x1), bx1 = std::min(px * RATIO_X + RATIO_X, x2);
                        for (int by = by0; by < by1; by++)
                            for (int bx = bx0; bx < bx1; bx++) {
                                uint8_t *p = mask640 + by * model_w + bx;
                                if (*p == 0) *p = fill;   // 先到先得 (分数序)
                            }
                    }
                }
            }
        }

        /* 5. 反 letterbox 到原图 (去 padding + 最近邻缩放) */
        int cropped_w = model_w - lb->x_pad * 2;
        int cropped_h = model_h - lb->y_pad * 2;
        uint8_t *real_mask = (uint8_t *)malloc((size_t)orig_w * orig_h);
        for (int y = 0; y < orig_h; y++) {
            int sy = y * cropped_h / orig_h + lb->y_pad;
            for (int x = 0; x < orig_w; x++) {
                int sx = x * cropped_w / orig_w + lb->x_pad;
                real_mask[y * orig_w + x] = mask640[sy * model_w + sx];
            }
        }
        results->seg_mask = real_mask;
        free(mask640);
    }
    return 0;
}
