/*
 * fast 版后处理公共层 —— 移植自 rk3588-yolov8-seg-crack (rknn_seg_zc.cpp) 的可移植方法:
 *   1. NC1HWC2 原生布局直接访问 (零拷贝输出不转 NCHW, 索引公式见下)
 *   2. filter-first: cls 在 int8 域过阈值, 只对幸存锚点做 DFL/系数读取
 *   3. NEON 加速 (int8 16-lane 点积 / 80类最大值扫描), x86 有标量回退供自测
 *
 * 与裂缝项目的差异:
 *   - 多类支持 (COCO 80): cls 扫描用 NEON 整板 vmax, 替代单类直读
 *   - 1.5.2 运行时: 无 rknn_mem_sync (rknn_run 同步返回即有效), 无 SRAM flag
 *
 * 原生布局 (板端 probe 实测, NC1HWC2):
 *   物理 [1, C1, H, W, C2=16], 逻辑通道 c = c1*16 + c2
 *   访问 (c, y, x): data[(c/C2)*H*W*C2 + y*W*C2 + x*C2 + c%C2]
 *   固定 (y,x) 时 16 个 c2 通道连续 → 一次 vld1q_s8
 *   NCHW 退化兼容: C2=1 时公式退化为 c*H*W + y*W + x
 */
#ifndef _YOLOV8_FAST_COMMON_H_
#define _YOLOV8_FAST_COMMON_H_

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <array>
#include <algorithm>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "../yolov8_common.h"   // object_detect_result_list / letterbox_t / nms / clamp_ 等

// ---------------- 原生张量视图 ----------------

typedef struct {
    int c1, h, w, c2;        // NC1HWC2 物理形状
    int clogical;            // 逻辑通道数 (box=64, cls=80, mask=32, proto=32)
    int32_t zp;
    float scale;
    const int8_t *data;
} native_tensor_t;

/* 读 (c, y, x) 的原始 int8 */
static inline int8_t nt_at(const native_tensor_t *t, int c, int y, int x)
{
    return t->data[(c / t->c2) * t->h * t->w * t->c2 + y * t->w * t->c2 + x * t->c2 + c % t->c2];
}

/* 固定 (y,x) 的 c1 平面连续 16 通道指针 (供 NEON 一次 vld1) */
static inline const int8_t *nt_cell16(const native_tensor_t *t, int c1, int y, int x)
{
    return t->data + c1 * t->h * t->w * t->c2 + y * t->w * t->c2 + x * t->c2;
}

/* 反量化 */
static inline float nt_deq(int8_t v, int32_t zp, float scale)
{
    return ((float)v - (float)zp) * scale;
}

// ---------------- NEON / 标量 原语 ----------------

/* 16-lane int8 × float 点积 (移植自 crack 项目 dot16_i8f32, 含标量回退) */
static inline float dot16_i8f32(const int8_t *p, const float *w)
{
#ifdef __ARM_NEON
    int16x8_t lo = vmovl_s8(vld1_s8(p));
    int16x8_t hi = vmovl_s8(vld1_s8(p + 8));
    int32x4_t l0 = vmovl_s16(vget_low_s16(lo));
    int32x4_t l1 = vmovl_s16(vget_high_s16(lo));
    int32x4_t h0 = vmovl_s16(vget_low_s16(hi));
    int32x4_t h1 = vmovl_s16(vget_high_s16(hi));
    float32x4_t f0 = vcvtq_f32_s32(l0);
    float32x4_t f1 = vcvtq_f32_s32(l1);
    float32x4_t f2 = vcvtq_f32_s32(h0);
    float32x4_t f3 = vcvtq_f32_s32(h1);
    float32x4_t a = vmlaq_f32(vmulq_f32(f0, vld1q_f32(w)),   f1, vld1q_f32(w + 4));
    float32x4_t b = vmlaq_f32(vmulq_f32(f2, vld1q_f32(w + 8)),  f3, vld1q_f32(w + 12));
    float32x4_t s = vaddq_f32(a, b);
    float32x2_t p2 = vadd_f32(vget_low_f32(s), vget_high_f32(s));
    return vget_lane_f32(vpadd_f32(p2, p2), 0);
#else
    float s = 0;
    for (int i = 0; i < 16; i++) s += (float)p[i] * w[i];
    return s;
#endif
}

/*
 * 多类 cls 单元格扫描 (filter-first 核心): 在 int8 域找最大类
 * 返回获胜类的原始值, *out_cls 为类 id; 全 <= thr 时返回 thr 且 *out_cls=-1
 * 80类 = 5 个 c1 平面 × 16 连续通道
 *
 * 注意: clogical 不是 16 倍数时 (如 4 类自定义模型), 末平面含 padding 通道
 * (内容是未定义数据), 必须用掩码屏蔽, 否则 padding 垃圾会被当成高分类
 */
static inline int8_t cls_cell_max(const native_tensor_t *t, int y, int x, int8_t thr, int *out_cls)
{
    int nplane = (t->clogical + t->c2 - 1) / t->c2;
    *out_cls = -1;
#ifdef __ARM_NEON
    if (t->c2 == 16) {
        /* 第一趟: NEON 快速否决 (整板 max, 末平面屏蔽 padding) */
        int8x16_t vmax = vdupq_n_s8(-128);
        for (int p = 0; p < nplane; p++) {
            int8x16_t v = vld1q_s8(nt_cell16(t, p, y, x));
            int valid = t->clogical - p * 16;
            if (valid < 16) {
                int8_t mbuf[16];
                for (int i = 0; i < 16; i++) mbuf[i] = (i < valid) ? (int8_t)-1 : 0;
                int8x16_t m = vld1q_s8(mbuf);
                v = vbslq_s8(vreinterpretq_u8_s8(m), v, vdupq_n_s8(-128));
            }
            vmax = vmaxq_s8(vmax, v);
        }
        if (vmaxvq_s8(vmax) <= thr) return thr;   // 全灭, 快速跳过
        /* 第二趟: 有存活才在有效通道内 argmax (权威值, 不受 padding 影响) */
        int8_t bv = -128; int best = -1;
        for (int c = 0; c < t->clogical; c++) {
            int8_t v = nt_at(t, c, y, x);
            if (v > bv) { bv = v; best = c; }
        }
        *out_cls = best;
        return bv;
    }
#endif
    int8_t mx = -128; int best = -1;
    for (int c = 0; c < t->clogical; c++) {
        int8_t v = nt_at(t, c, y, x);
        if (v > mx) { mx = v; best = c; }
    }
    if (mx <= thr) return thr;
    *out_cls = best;
    return mx;
}

/* DFL 解码: 幸存锚点的 64 通道 → 4 距离 (移植 read_dfl, 16 连续通道友好) */
static inline void dfl_decode(const native_tensor_t *box, int y, int x, float dist[4])
{
    for (int g = 0; g < 4; g++) {
        int c0 = g * 16;
        float v[16], mx = -1e30f;
        if (box->c2 == 16) {   // 快路径: 16 通道连续
            const int8_t *p = nt_cell16(box, c0 / 16, y, x);
            for (int b = 0; b < 16; b++) {
                v[b] = nt_deq(p[b], box->zp, box->scale);
                if (v[b] > mx) mx = v[b];
            }
        } else {
            for (int b = 0; b < 16; b++) {
                v[b] = nt_deq(nt_at(box, c0 + b, y, x), box->zp, box->scale);
                if (v[b] > mx) mx = v[b];
            }
        }
        float sum = 0, acc = 0;
        for (int b = 0; b < 16; b++) sum += expf(v[b] - mx);
        for (int b = 0; b < 16; b++) acc += (expf(v[b] - mx) / sum) * (float)b;
        dist[g] = acc;
    }
}

/* 读 32 通道掩码系数 (反量化后) */
static inline void coeff_read(const native_tensor_t *msk, int y, int x, float coeff[32])
{
    if (msk->c2 == 16) {
        const int8_t *p0 = nt_cell16(msk, 0, y, x);
        const int8_t *p1 = nt_cell16(msk, 1, y, x);
        for (int c = 0; c < 16; c++) coeff[c]      = nt_deq(p0[c], msk->zp, msk->scale);
        for (int c = 0; c < 16; c++) coeff[16 + c] = nt_deq(p1[c], msk->zp, msk->scale);
    } else {
        for (int c = 0; c < 32; c++)
            coeff[c] = nt_deq(nt_at(msk, c, y, x), msk->zp, msk->scale);
    }
}

/*
 * filter-first 候选收集 (det/seg 共用)
 * outs: 原生输出数组, 排布 [box0,cls0,(mask0,) ...] 每分支 stride=2(det)/3(seg)
 * 仅在 cls 超过阈值(logit 域, int8 比较)的锚点上做 DFL/系数读取
 */
static inline int filter_first_collect(const native_tensor_t *outs, int n_output,
                                       bool with_coeff, int model_w, int model_h, float conf_thr,
                                       std::vector<std::array<float, 4>> &boxes640,
                                       std::vector<float> &confs,
                                       std::vector<int> &clsids,
                                       std::vector<std::array<float, 32>> &coeffs)
{
    int n_branch = 3;
    int stride_out = n_output / n_branch;   // det=2, seg=3 (proto 在末尾不算分支)
    if (stride_out < 2) return 0;
    int n_cand = 0;

    for (int s = 0; s < n_branch; s++) {
        const native_tensor_t *box = &outs[s * stride_out];
        const native_tensor_t *cls = &outs[s * stride_out + 1];
        const native_tensor_t *msk = with_coeff ? &outs[s * stride_out + 2] : nullptr;
        int H = cls->h, W = cls->w;
        float stride_x = (float)model_w / W;   // 支持矩形输入 (如 640x384)
        float stride_y = (float)model_h / H;
        // logit 域阈值 → 量化到该张量的 int8 域
        int8_t thr_i8 = qnt_f32_to_affine(unsigmoid_(conf_thr), cls->zp, cls->scale);

        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int cid = -1;
                int8_t mx = cls_cell_max(cls, y, x, thr_i8, &cid);
                if (cid < 0) continue;
                n_cand++;
                float dist[4];
                dfl_decode(box, y, x, dist);
                float gx = x + 0.5f, gy = y + 0.5f;
                boxes640.push_back({(gx - dist[0]) * stride_x, (gy - dist[1]) * stride_y,
                                    (gx + dist[2]) * stride_x, (gy + dist[3]) * stride_y});
                confs.push_back(sigmoid_(nt_deq(mx, cls->zp, cls->scale)));
                clsids.push_back(cid);
                if (with_coeff) {
                    std::array<float, 32> cf;
                    coeff_read(msk, y, x, cf.data());
                    coeffs.push_back(cf);
                }
            }
        }
    }
    return n_cand;
}

#endif // _YOLOV8_FAST_COMMON_H_
