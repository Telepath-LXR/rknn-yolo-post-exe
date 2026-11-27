/*
 * RKNN 零拷贝推理引擎 —— 移植自 rk3588-yolov8-seg-crack (rknn_seg_zc.cpp RknnSeg 类)
 * 已适配 RKNN 1.5.2 运行时 (狗端 GOS 盒子):
 *   - 1.5.2 无 rknn_mem_sync / RKNN_FLAG_ENABLE_SRAM → rknn_run 同步返回后直接读绑定内存
 *     (官方 1.5.2 例程 rknn_yolov5_android_apk_demo/yolo_image.cc 同此用法)
 *   - rknn_set_core_mask / RKNN_QUERY_PERF_RUN 在 1.5.2 可用
 *
 * 用法:
 *   RknnZC engine; engine.init("model.rknn", 6);      // 期望输出数
 *   engine.run(rgb640);                                // 640*640*3 uint8 RGB
 *   auto& outs = engine.outputs();                     // native_tensor_t 视图
 *   ... yolov8_det_fast_post_process(outs.data(), ...) ...
 */
#ifndef _RKNN_ZERO_COPY_H_
#define _RKNN_ZERO_COPY_H_

#include <stdio.h>
#include <string.h>
#include <vector>
#include <chrono>
#include "rknn_api.h"
#include "yolov8_fast_common.h"   // native_tensor_t + NEON 原语
#include "prep_fused.h"           // A1+A2: 融合预处理 (降采样+转换+量化一次完成)

class RknnZC {
public:
    rknn_context ctx = 0;
    rknn_tensor_mem *in_mem = nullptr;
    std::vector<rknn_tensor_mem *> out_mems;
    std::vector<native_tensor_t> outs;
    int model_size = 640;   // 输入高 H
    int model_w = 640;      // 输入宽 W (矩形模型与 H 不同)
    int64_t last_npu_us = 0;         // PERF_RUN 真实 NPU 耗时
    double last_run_ms = 0;          // rknn_run 墙钟

    /* core_mask: 1=C0, 3=C0_1, 7=C0_1_2, 0=AUTO; 也可用 CORE_MASK env 覆盖 */
    int init(const char *model_path, int expect_outputs, int core_mask = 1)
    {
        int ret = rknn_init(&ctx, (void *)model_path, 0, 0, nullptr);
        if (ret < 0) { fprintf(stderr, "rknn_init fail ret=%d\n", ret); return -1; }

        int cm = core_mask;
        if (const char *e = getenv("CORE_MASK")) cm = atoi(e);
        /* 1=C0, 2=C1, 4=C2, 3=C0+C1, 7=三核, 0=AUTO */
        rknn_core_mask cmask =
            cm == 0 ? RKNN_NPU_CORE_AUTO :
            cm == 2 ? RKNN_NPU_CORE_1 :
            cm == 4 ? RKNN_NPU_CORE_2 :
            cm == 3 ? RKNN_NPU_CORE_0_1 :
            cm == 7 ? RKNN_NPU_CORE_0_1_2 : RKNN_NPU_CORE_0;
        rknn_set_core_mask(ctx, cmask);

        rknn_input_output_num io;
        if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) < 0) return -1;
        if ((int)io.n_output != expect_outputs) {
            fprintf(stderr, "输出数不符: 期望 %d, 模型 %u\n", expect_outputs, io.n_output);
            return -1;
        }

        /* ---- 输入: 原生属性 + pass_through (自己做 uint8→int8) ---- */
        rknn_tensor_attr ia;
        memset(&ia, 0, sizeof(ia));
        ia.index = 0;
        if (rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &ia, sizeof(ia)) < 0) return -1;
        in_zp = ia.zp;
        in_scale = ia.scale;
        // NHWC: dims [1,H,W,C]
        model_size = ia.n_dims >= 4 ? (int)ia.dims[1] : 640;
        model_w = ia.n_dims >= 4 ? (int)ia.dims[2] : 640;
        in_mem = rknn_create_mem(ctx, ia.size_with_stride);
        if (!in_mem) { fprintf(stderr, "create input mem fail\n"); return -1; }
        ia.pass_through = 1;
        if (rknn_set_io_mem(ctx, in_mem, &ia) < 0) return -1;
        /* A1: padding 预填一次 (114-128 = -14), 融合路径下每帧只写有效图区 */
        memset(in_mem->virt_addr, 242, ia.size_with_stride);

        /* ---- 输出: 原生 NC1HWC2 + pass_through ---- */
        out_mems.assign(io.n_output, nullptr);
        outs.resize(io.n_output);
        for (uint32_t i = 0; i < io.n_output; i++) {
            rknn_tensor_attr na;
            memset(&na, 0, sizeof(na));
            na.index = i;
            if (rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &na, sizeof(na)) < 0) return -1;
            out_mems[i] = rknn_create_mem(ctx, na.size_with_stride);
            if (!out_mems[i]) { fprintf(stderr, "create out[%u] mem fail\n", i); return -1; }
            na.pass_through = 1;
            if (rknn_set_io_mem(ctx, out_mems[i], &na) < 0) return -1;

            // 逻辑通道数从普通 OUTPUT_ATTR 拿 (NCHW 视图 dims[1])
            rknn_tensor_attr ua;
            memset(&ua, 0, sizeof(ua));
            ua.index = i;
            rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &ua, sizeof(ua));

            native_tensor_t t;
            if (na.n_dims >= 5) {          // NC1HWC2: [1,C1,H,W,C2]
                t.c1 = na.dims[1]; t.h = na.dims[2]; t.w = na.dims[3]; t.c2 = na.dims[4];
            } else {                        // NCHW 退化: [1,C,H,W]
                t.c1 = na.dims[1]; t.h = na.dims[2]; t.w = na.dims[3]; t.c2 = 1;
            }
            t.clogical = ua.dims[1];
            t.zp = na.zp;
            t.scale = na.scale;
            t.data = nullptr;              // run() 后指向绑定内存
            outs[i] = t;
        }
        printf("[RknnZC] init ok: in %dx%d zp=%d scale=%.6f, %u 输出 (native %s)\n",
               model_size, model_size, in_zp, in_scale, io.n_output,
               outs[0].c2 == 16 ? "NC1HWC2" : "NCHW-degenerate");
        return 0;
    }

    /* 写入 640x640 RGB uint8 → 推理 → 输出就绪. 返回墙钟 ms */
    double run(const uint8_t *rgb)
    {
        int n = model_size * model_size * 3;
        int8_t *in = (int8_t *)in_mem->virt_addr;
        /* uint8 pixel → int8: 快路径 pixel-128 (zp=-128, scale=1/255 时严格等价) */
#ifdef __ARM_NEON
        if (in_zp == -128) {
            const uint8x16_t OFF = vdupq_n_u8(128);
            for (int i = 0; i < n; i += 16) {
                uint8x16_t v = vld1q_u8(rgb + i);
                vst1q_u8((uint8_t *)(in + i), vsubq_u8(v, OFF));
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++) {
                float v = (rgb[i] / 255.0f) / in_scale + in_zp;
                in[i] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : (int)(v + 0.5f * (v >= 0 ? 1 : -1))));
            }
        }
        return run_prepared();
    }

    /* A1: 融合预处理 BGR 源 (2×整数倍降采样时走融合快路径) —— 只写 in_mem, 不推理 */
    int prep_bgr(const uint8_t *bgr, int w, int h, letterbox_t *lb)
    {
        prep_lb_t plb;
        int nw, nh;
        prep_lb_params(w, h, model_w, model_size, &plb, &nw, &nh);
        if (w == nw * 2 && h == nh * 2) {
            prep_bgr_2x(bgr, w, h, (int8_t *)in_mem->virt_addr, model_w, model_size, &plb);
            lb->x_pad = plb.x_pad; lb->y_pad = plb.y_pad; lb->scale = plb.scale;
            return 0;
        }
        // 非整数倍回退: 通用双线性缩放 + 按行量化到居中位置
        std::vector<uint8_t> tmp(model_w * model_size * 3);
        prep_resize_bilinear_rgb(bgr, w, h, tmp.data(), nw, nh);
        int8_t *in = (int8_t *)in_mem->virt_addr;
        for (int y = 0; y < nh; y++)
            prep_quantize_rgb(tmp.data() + (size_t)y * nw * 3, nw * 3,
                              in + ((y + plb.y_pad) * model_w + plb.x_pad) * 3);
        lb->x_pad = plb.x_pad; lb->y_pad = plb.y_pad; lb->scale = plb.scale;
        return 0;
    }

    /* A2: 融合预处理 NV12 源 (YUV→RGB + 降采样 + 量化 一次完成) —— 只写 in_mem */
    int prep_nv12(const uint8_t *nv12, int w, int h, letterbox_t *lb)
    {
        prep_lb_t plb;
        int nw, nh;
        prep_lb_params(w, h, model_w, model_size, &plb, &nw, &nh);
        if (w == nw * 2 && h == nh * 2) {
            prep_nv12_2x(nv12, w, h, (int8_t *)in_mem->virt_addr, model_w, model_size, &plb);
            lb->x_pad = plb.x_pad; lb->y_pad = plb.y_pad; lb->scale = plb.scale;
            return 0;
        }
        // 非整数倍回退: NV12→BGR → 通用双线性 → 按行量化到居中位置
        std::vector<uint8_t> bgr((size_t)w * h * 3);
        nv12_to_bgr(nv12, w, h, bgr.data());
        std::vector<uint8_t> tmp(model_w * model_size * 3);
        prep_resize_bilinear_rgb(bgr.data(), w, h, tmp.data(), nw, nh);
        int8_t *in = (int8_t *)in_mem->virt_addr;
        for (int y = 0; y < nh; y++)
            prep_quantize_rgb(tmp.data() + (size_t)y * nw * 3, nw * 3,
                              in + ((y + plb.y_pad) * model_w + plb.x_pad) * 3);
        lb->x_pad = plb.x_pad; lb->y_pad = plb.y_pad; lb->scale = plb.scale;
        return 0;
    }

    /* 输入已就绪 (run/prep_bgr/prep_nv12 已写入 in_mem) → 推理 → 输出就绪 */
    double run_prepared()
    {
        auto t0 = std::chrono::steady_clock::now();
        int ret = rknn_run(ctx, nullptr);
        last_run_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
        if (ret < 0) { fprintf(stderr, "rknn_run fail ret=%d\n", ret); return -1; }

        rknn_perf_run perf;
        memset(&perf, 0, sizeof(perf));
        if (rknn_query(ctx, RKNN_QUERY_PERF_RUN, &perf, sizeof(perf)) == 0)
            last_npu_us = perf.run_duration;

        /* 1.5.2: rknn_run 同步返回后绑定内存即有效 (无 mem_sync API) */
        for (auto &t : outs) { /* data 指针在 init 后固定 */ }
        for (size_t i = 0; i < outs.size(); i++)
            outs[i].data = (const int8_t *)out_mems[i]->virt_addr;
        return last_run_ms;
    }

    std::vector<native_tensor_t> &outputs() { return outs; }

    void release()
    {
        for (auto *m : out_mems) if (m) rknn_destroy_mem(ctx, m);
        if (in_mem) rknn_destroy_mem(ctx, in_mem);
        if (ctx) rknn_destroy(ctx);
        ctx = 0;
    }

private:
    int32_t in_zp = -128;
    float in_scale = 1.0f / 255.0f;
};

#endif // _RKNN_ZERO_COPY_H_
