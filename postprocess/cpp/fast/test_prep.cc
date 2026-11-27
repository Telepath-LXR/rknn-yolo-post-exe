/*
 * x86 自测: prep_fused.h 的 BGR/NV12 融合预处理数值正确性
 * 用纯色块验证: 盒式平均(纯色不变) + 通道序(BGR→RGB) + NV12↔RGB 转换
 */
#include <stdio.h>
#include <math.h>
#include <vector>
#include "prep_fused.h"

static int fails = 0;
static void expect(int got, int want, int tol, const char *what)
{
    if (abs(got - want) > tol) {
        printf("  FAIL %s: got %d want %d (tol %d)\n", what, got, want, tol);
        fails++;
    }
}

int main()
{
    const int W = 16, H = 8, MS = 8;   // 16x8 → 8x4, 正好2×, ypad=2
    const int B = 100, G = 150, R = 200;

    // ---- BGR 源 ----
    std::vector<uint8_t> bgr((size_t)W * H * 3);
    for (size_t i = 0; i < bgr.size(); i += 3) { bgr[i] = B; bgr[i + 1] = G; bgr[i + 2] = R; }

    // ---- NV12 源 (由 RGB 按标准公式算 Y/UV) ----
    std::vector<uint8_t> nv12((size_t)W * H * 3 / 2);
    for (int i = 0; i < W * H; i++) nv12[i] = (uint8_t)(0.299 * R + 0.587 * G + 0.114 * B + 0.5);
    for (int i = W * H; i < (int)nv12.size(); i += 2) {
        nv12[i]     = (uint8_t)(-0.169 * R - 0.331 * G + 0.5 * B + 128.5);  // U
        nv12[i + 1] = (uint8_t)(0.5 * R - 0.419 * G - 0.081 * B + 128.5);   // V
    }

    int8_t *d1 = (int8_t *)calloc(MS * MS * 3, 1);
    int8_t *d2 = (int8_t *)calloc(MS * MS * 3, 1);
    prep_lb_t lb1, lb2;
    prep_bgr_2x(bgr.data(), W, H, d1, MS, &lb1);
    prep_nv12_2x(nv12.data(), W, H, d2, MS, &lb2);

    printf("lb: pad=(%d,%d) scale=%.2f (expect 0,2 0.50)\n", lb1.x_pad, lb1.y_pad, lb1.scale);
    expect(lb1.x_pad, 0, 0, "xpad");
    expect(lb1.y_pad, 2, 0, "ypad");

    int off = (2 * MS + 0) * 3;   // 第一行有效像素 (y=ypad=2)
    printf("BGR 路径 首个像素 R,G,B = %d,%d,%d (expect %d,%d,%d)\n",
           d1[off], d1[off + 1], d1[off + 2], R - 128, G - 128, B - 128);
    expect(d1[off], R - 128, 0, "BGR R");
    expect(d1[off + 1], G - 128, 0, "BGR G");
    expect(d1[off + 2], B - 128, 0, "BGR B");

    printf("NV12 路径 首个像素 R,G,B = %d,%d,%d (期望≈%d,%d,%d, 容差3)\n",
           d2[off], d2[off + 1], d2[off + 2], R - 128, G - 128, B - 128);
    expect(d2[off], R - 128, 3, "NV12 R");
    expect(d2[off + 1], G - 128, 3, "NV12 G");
    expect(d2[off + 2], B - 128, 3, "NV12 B");

    // NV12→BGR 整帧转换抽查
    std::vector<uint8_t> back((size_t)W * H * 3);
    nv12_to_bgr(nv12.data(), W, H, back.data());
    expect(back[2], R, 3, "nv12_to_bgr R");
    expect(back[1], G, 3, "nv12_to_bgr G");
    expect(back[0], B, 3, "nv12_to_bgr B");

    printf(fails ? "\n❌ %d 项失败\n" : "\n✅ 全部通过\n", fails);
    return fails ? 1 : 0;
}
