/*
 * prep_fused.h —— 融合预处理 (A1+A2 优化)
 *
 * 把原先三趟全帧操作合并成一次循环:
 *   降采样(2×盒式平均) + 颜色转换(NV12/BGR→RGB) + 量化(uint8→int8) → 直接写目标缓冲
 * 不再有 临时RGB图 / 整幅memset / 独立uint8→int8扫描。
 *
 * 量化: 与现有引擎口径一致 int8 = pixel - 128 (zp=-128, scale=1/255)
 * padding 预填值 = 114-128 = -14 (init 时填一次即可, 见 rknn_zero_copy.h)
 *
 * 无 rknn 依赖, 可在 x86 上独立自测。
 */
#ifndef _PREP_FUSED_H_
#define _PREP_FUSED_H_

#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct {
    int x_pad, y_pad;
    float scale;
} prep_lb_t;

static inline void prep_lb_params(int w, int h, int ms_w, int ms_h, prep_lb_t *lb,
                                  int *nw, int *nh)
{
    float scale = fminf((float)ms_h / h, (float)ms_w / w);
    *nw = (int)(w * scale + 0.5f);
    *nh = (int)(h * scale + 0.5f);
    lb->x_pad = (ms_w - *nw) / 2;
    lb->y_pad = (ms_h - *nh) / 2;
    lb->scale = scale;
}

static inline uint8_t prep_clamp_u8(int v)
{
    return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v);
}

/* BGR 源 (ffmpeg -pix_fmt bgr24), 2× 整数倍降采样: 2x2 盒式平均 + BGR→RGB + 量化 */
static inline void prep_bgr_2x(const uint8_t *src, int w, int h,
                               int8_t *dst, int ms_w, int ms_h, prep_lb_t *lb)
{
    int nw, nh;
    prep_lb_params(w, h, ms_w, ms_h, lb, &nw, &nh);
    for (int y = 0; y < nh; y++) {
        const uint8_t *r0 = src + (size_t)(2 * y) * w * 3;
        const uint8_t *r1 = r0 + (size_t)w * 3;
        int8_t *d = dst + ((y + lb->y_pad) * ms_w + lb->x_pad) * 3;
        for (int x = 0; x < nw; x++) {
            const uint8_t *a = r0 + x * 6, *b = a + 3;
            const uint8_t *c = r1 + x * 6, *e = c + 3;
            // BGR 源 → RGB 输出 (顺手修正通道序)
            int R = (a[2] + b[2] + c[2] + e[2] + 2) >> 2;
            int G = (a[1] + b[1] + c[1] + e[1] + 2) >> 2;
            int B = (a[0] + b[0] + c[0] + e[0] + 2) >> 2;
            d[x * 3 + 0] = (int8_t)(R - 128);
            d[x * 3 + 1] = (int8_t)(G - 128);
            d[x * 3 + 2] = (int8_t)(B - 128);
        }
    }
}

/* NV12 源 (ffmpeg -pix_fmt nv12), 2× 整数倍降采样:
 * Y 平面 2x2 平均 + UV 共享采样 + YUV→RGB + 量化
 * NV12 布局: Y[w*h] + UV 交错[w*h/2], 每个 2x2 Y 块共享一组 UV */
static inline void prep_nv12_2x(const uint8_t *src, int w, int h,
                                int8_t *dst, int ms_w, int ms_h, prep_lb_t *lb)
{
    int nw, nh;
    prep_lb_params(w, h, ms_w, ms_h, lb, &nw, &nh);
    const uint8_t *yp = src;
    const uint8_t *uvp = src + (size_t)w * h;
    for (int y = 0; y < nh; y++) {
        const uint8_t *r0 = yp + (size_t)(2 * y) * w;
        const uint8_t *r1 = r0 + w;
        const uint8_t *uv = uvp + (size_t)y * w;   // UV 行 stride = w
        int8_t *d = dst + ((y + lb->y_pad) * ms_w + lb->x_pad) * 3;
        for (int x = 0; x < nw; x++) {
            int Y = (r0[x * 2] + r0[x * 2 + 1] + r1[x * 2] + r1[x * 2 + 1] + 2) >> 2;
            int U = uv[x * 2] - 128, V = uv[x * 2 + 1] - 128;
            // 整数近似: R=Y+1.402V, G=Y-0.344U-0.714V, B=Y+1.772U
            int R = Y + ((V * 359) >> 8);
            int G = Y - ((U * 88) >> 8) - ((V * 183) >> 8);
            int B = Y + ((U * 454) >> 8);
            d[x * 3 + 0] = (int8_t)(prep_clamp_u8(R) - 128);
            d[x * 3 + 1] = (int8_t)(prep_clamp_u8(G) - 128);
            d[x * 3 + 2] = (int8_t)(prep_clamp_u8(B) - 128);
        }
    }
}

/* NV12 → BGR 整帧转换 (非2×回退路径用) */
static inline void nv12_to_bgr(const uint8_t *src, int w, int h, uint8_t *dst)
{
    const uint8_t *yp = src;
    const uint8_t *uvp = src + (size_t)w * h;
    for (int y = 0; y < h; y++) {
        const uint8_t *yr = yp + (size_t)y * w;
        const uint8_t *uv = uvp + (size_t)(y / 2) * w;
        for (int x = 0; x < w; x++) {
            int Y = yr[x], U = uv[(x / 2) * 2] - 128, V = uv[(x / 2) * 2 + 1] - 128;
            int R = Y + ((V * 359) >> 8);
            int G = Y - ((U * 88) >> 8) - ((V * 183) >> 8);
            int B = Y + ((U * 454) >> 8);
            uint8_t *d = dst + ((size_t)y * w + x) * 3;
            d[0] = prep_clamp_u8(B);
            d[1] = prep_clamp_u8(G);
            d[2] = prep_clamp_u8(R);
        }
    }
}

/* 通用双线性 RGB 缩放 (非2×回退路径用) */
static inline void prep_resize_bilinear_rgb(const uint8_t *src, int sw, int sh,
                                            uint8_t *dst, int dw, int dh)
{
    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sh / dh - 0.5f;
        int y0 = fy < 0 ? 0 : (int)fy;
        int y1 = y0 + 1 >= sh ? sh - 1 : y0 + 1;
        float wy = fy - y0; if (wy < 0) wy = 0;
        for (int x = 0; x < dw; x++) {
            float fx = (x + 0.5f) * sw / dw - 0.5f;
            int x0 = fx < 0 ? 0 : (int)fx;
            int x1 = x0 + 1 >= sw ? sw - 1 : x0 + 1;
            float wx = fx - x0; if (wx < 0) wx = 0;
            for (int c = 0; c < 3; c++) {
                float v = src[(y0 * sw + x0) * 3 + c] * (1 - wx) * (1 - wy)
                        + src[(y0 * sw + x1) * 3 + c] * wx * (1 - wy)
                        + src[(y1 * sw + x0) * 3 + c] * (1 - wx) * wy
                        + src[(y1 * sw + x1) * 3 + c] * wx * wy;
                dst[(y * dw + x) * 3 + c] = (uint8_t)(v + 0.5f);
            }
        }
    }
}

/* 整幅 RGB uint8 → int8 量化 (回退路径用) */
static inline void prep_quantize_rgb(const uint8_t *rgb, int n, int8_t *dst)
{
    for (int i = 0; i < n; i++) dst[i] = (int8_t)(rgb[i] - 128);
}

#endif // _PREP_FUSED_H_
