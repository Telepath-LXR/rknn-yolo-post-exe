/*
 * x86 自测 (fast det): dump(NCHW int8) → 转成 NC1HWC2 原生布局 → fast 后处理
 * 验证点: NC1HWC2 索引 / filter-first / DFL / NMS 的逻辑正确性
 *        (NEON 在 x86 上走标量回退, 数值路径一致)
 * 用法: ./test_det_fast ../dumps/det_i8.bin
 * 预期: 与基础版 ./test_det ../dumps/det_i8.bin 结果一致
 */
#include <stdio.h>
#include <stdlib.h>
#include "../dump_reader.h"
#include "yolov8_det_fast.h"

/* NCHW [1,C,H,W] int8 → NC1HWC2 [1,C1,H,W,16] int8 (纯置换; C 须为16倍数, 否则右侧补零) */
static void nchw_to_nc1hwc2(const int8_t *src, int C, int H, int W, int8_t *dst, int *out_c1)
{
    int C1 = (C + 15) / 16;
    memset(dst, 0, (size_t)C1 * H * W * 16);
    for (int c = 0; c < C; c++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                dst[(c / 16) * H * W * 16 + y * W * 16 + x * 16 + c % 16] = src[c * H * W + y * W + x];
    *out_c1 = C1;
}

int main(int argc, char **argv)
{
    if (argc < 2) { printf("usage: %s dump_i8.bin\n", argv[0]); return 1; }
    DumpData d;
    if (!d.load(argv[1])) return 1;
    if (d.dtype[0] != 1) { printf("fast 版仅测 int8 dump\n"); return 1; }

    native_tensor_t outs[16];
    std::vector<int8_t *> conv_bufs;
    for (int i = 0; i < d.n_output; i++) {
        int C = d.dims[i][1], H = d.dims[i][2], W = d.dims[i][3];
        int C1 = (C + 15) / 16;
        int8_t *buf = (int8_t *)malloc((size_t)C1 * H * W * 16);
        nchw_to_nc1hwc2((int8_t *)d.bufs[i], C, H, W, buf, &C1);
        conv_bufs.push_back(buf);
        outs[i] = {C1, H, W, 16, C, d.zp[i], d.scale[i], buf};
    }

    letterbox_t lb = {d.lb_xpad, d.lb_ypad, d.lb_scale};
    object_detect_result_list results;
    int ret = yolov8_det_fast_post_process(outs, d.n_output, 640, &lb,
                                           BOX_THRESH, NMS_THRESH, &results);
    if (ret != 0) return ret;

    printf("[fast det] 检测到 %d 个目标:\n", results.count);
    for (int i = 0; i < results.count; i++) {
        auto &r = results.results[i];
        printf("  cls=%2d @ (%4d %4d %4d %4d) %.3f\n",
               r.cls_id, r.box.left, r.box.top, r.box.right, r.box.bottom, r.prop);
    }
    for (auto *b : conv_bufs) free(b);
    return 0;
}
