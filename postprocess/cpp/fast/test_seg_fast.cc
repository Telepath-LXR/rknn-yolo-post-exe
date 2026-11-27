/*
 * x86 自测 (fast seg): dump(NCHW int8) → NC1HWC2 → fast 分割后处理 → 掩码存 PGM
 * 用法: ./test_seg_fast ../dumps/seg_i8.bin [mask.pgm]
 * 预期: 检测框与基础版一致; 掩码覆盖率与基础版接近 (4×4最近邻 vs 双线性, 边缘有差异属正常)
 */
#include <stdio.h>
#include <stdlib.h>
#include "../dump_reader.h"
#include "yolov8_seg_fast.h"

static void nchw_to_nc1hwc2(const int8_t *src, int C, int H, int W, int8_t *dst)
{
    int C1 = (C + 15) / 16;
    memset(dst, 0, (size_t)C1 * H * W * 16);
    for (int c = 0; c < C; c++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                dst[(c / 16) * H * W * 16 + y * W * 16 + x * 16 + c % 16] = src[c * H * W + y * W + x];
}

int main(int argc, char **argv)
{
    if (argc < 2) { printf("usage: %s dump_i8.bin [mask.pgm]\n", argv[0]); return 1; }
    DumpData d;
    if (!d.load(argv[1])) return 1;
    if (d.dtype[0] != 1) { printf("fast 版仅测 int8 dump\n"); return 1; }

    native_tensor_t outs[16];
    std::vector<int8_t *> conv_bufs;
    for (int i = 0; i < d.n_output; i++) {
        int C = d.dims[i][1], H = d.dims[i][2], W = d.dims[i][3];
        int C1 = (C + 15) / 16;
        int8_t *buf = (int8_t *)malloc((size_t)C1 * H * W * 16);
        nchw_to_nc1hwc2((int8_t *)d.bufs[i], C, H, W, buf);
        conv_bufs.push_back(buf);
        outs[i] = {C1, H, W, 16, C, d.zp[i], d.scale[i], buf};
    }

    letterbox_t lb = {d.lb_xpad, d.lb_ypad, d.lb_scale};
    object_detect_result_list results;
    int ret = yolov8_seg_fast_post_process(outs, d.n_output, 640, &lb,
                                           d.orig_w, d.orig_h,
                                           BOX_THRESH, NMS_THRESH, &results);
    if (ret != 0) return ret;

    printf("[fast seg] 检测到 %d 个目标:\n", results.count);
    for (int i = 0; i < results.count; i++) {
        auto &r = results.results[i];
        printf("  cls=%2d @ (%4d %4d %4d %4d) %.3f\n",
               r.cls_id, r.box.left, r.box.top, r.box.right, r.box.bottom, r.prop);
    }

    if (results.seg_mask) {
        const char *out = argc > 2 ? argv[2] : "mask_fast.pgm";
        int n = d.orig_w * d.orig_h, nonzero = 0;
        uint8_t *vis = (uint8_t *)malloc(n);
        for (int i = 0; i < n; i++) {
            vis[i] = results.seg_mask[i] * 40;
            if (results.seg_mask[i]) nonzero++;
        }
        FILE *f = fopen(out, "wb");
        fprintf(f, "P5\n%d %d\n255\n", d.orig_w, d.orig_h);
        fwrite(vis, 1, n, f);
        fclose(f);
        printf("掩码覆盖: %d/%d (%.1f%%), 已存 %s\n", nonzero, n, 100.0 * nonzero / n, out);
        free(vis);
        free(results.seg_mask);
    } else {
        printf("无掩码输出!\n");
    }
    for (auto *b : conv_bufs) free(b);
    return 0;
}
