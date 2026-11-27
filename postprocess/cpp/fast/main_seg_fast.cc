/*
 * YOLOv8-seg 分割板端 demo —— fast 版 (零拷贝 + filter-first + NEON 掩码融合)
 * 用法:
 *   ./yolov8_seg_fast model.rknn input.jpg output.jpg [core_mask] [--benchmark N] [--json out.jsonl]
 *   --benchmark N>1: 预热2次后循环推理N次, 输出 平均/最快/最慢/FPS/NPU纯推理 + json
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "rknn_zero_copy.h"
#include "yolov8_seg_fast.h"

#define STB_IMAGE_IMPLEMENTATION
#include "../stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "../stb_image_resize.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb_image_write.h"
#include "demo_common.h"

static double now_ms_()
{
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        printf("usage: %s model.rknn input.jpg output.jpg [core_mask] [--benchmark N] [--json out.jsonl]\n",
               argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *img_path = argv[2];
    const char *out_path = argv[3];

    int core = 1, runs = 1;
    const char *json_path = NULL;
    int i = 4;
    if (argc > 4 && argv[4][0] != '-') { core = atoi(argv[4]); i = 5; }
    for (; i < argc; i++) {
        if (!strcmp(argv[i], "--benchmark") && i + 1 < argc) runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_path = argv[++i];
    }

    int orig_w, orig_h, c;
    unsigned char *img = stbi_load(img_path, &orig_w, &orig_h, &c, 3);
    if (!img) { printf("decode %s failed\n", img_path); return 1; }

    RknnZC engine;
    if (engine.init(model_path, 10, core) != 0) return 1;   // seg = 10 输出

    int mw = engine.model_w, mh = engine.model_size;
    std::vector<uint8_t> input(mw * mh * 3);
    letterbox_t lb;
    letterbox_stb(img, orig_w, orig_h, input.data(), mw, mh, &lb);

    if (runs > 1) {   // ============ benchmark 模式 ============
        printf("预热 2 次...\n");
        for (int k = 0; k < 2; k++) engine.run(input.data());
        double best = 1e18, worst = 0, sum = 0;
        long npu_sum = 0;
        for (int k = 0; k < runs; k++) {
            double t = now_ms_();
            if (engine.run(input.data()) < 0) { printf("run fail\n"); return 1; }
            double ms2 = now_ms_() - t;
            sum += ms2;
            if (ms2 < best) best = ms2;
            if (ms2 > worst) worst = ms2;
            npu_sum += engine.last_npu_us;
        }
        double avg = sum / runs, npu_avg = npu_sum / 1000.0 / runs;
        printf("\n===== 测速 (core_mask=%d, %d 次) =====\n", core, runs);
        printf("平均推理耗时 %.2f ms | 最快 %.2f | 最慢 %.2f\n", avg, best, worst);
        printf("换算 FPS: %.2f | NPU 纯推理均 %.2f ms\n", 1000.0 / avg, npu_avg);
        if (json_path) {
            FILE *jf = fopen(json_path, "w");
            if (jf) {
                fprintf(jf, "{\"model\":\"%s\",\"core_mask\":%d,\"runs\":%d,"
                            "\"avg_ms\":%.2f,\"min_ms\":%.2f,\"max_ms\":%.2f,"
                            "\"fps\":%.2f,\"npu_avg_ms\":%.2f}\n",
                        model_path, core, runs, avg, best, worst, 1000.0 / avg, npu_avg);
                fclose(jf);
                printf("json: %s\n", json_path);
            }
        }
    } else {          // ============ 单次模式 ============
        struct timeval t0, t1;
        gettimeofday(&t0, NULL);
        double run_ms = engine.run(input.data());
        if (run_ms < 0) return 1;
        printf("rknn_run: %.2f ms (NPU 纯推理 %.2f ms)\n", run_ms, engine.last_npu_us / 1000.0);

        object_detect_result_list results;
        yolov8_seg_fast_post_process(engine.outputs().data(), engine.outputs().size(),
                                     mw, mh, &lb, orig_w, orig_h,
                                     BOX_THRESH, NMS_THRESH, &results);
        gettimeofday(&t1, NULL);
        printf("后处理+推理合计: %.2f ms\n",
               (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_usec - t0.tv_usec) / 1000.0);

        printf("检测到 %d 个目标:\n", results.count);
        for (int j = 0; j < results.count; j++) {
            auto &r = results.results[j];
            const char *name = cls_name(r.cls_id);
            printf("  %s @ (%d %d %d %d) %.3f\n",
                   name, r.box.left, r.box.top, r.box.right, r.box.bottom, r.prop);
            draw_rect(img, orig_w, orig_h, r.box.left, r.box.top, r.box.right, r.box.bottom,
                      255, 0, 0, 2);
        }

        /* 掩码 50% 叠加涂色 */
        if (results.seg_mask) {
            for (int j = 0; j < orig_w * orig_h; j++) {
                int id = results.seg_mask[j];
                if (id > 0) {
                    const unsigned char *pc = PALETTE[(id - 1) % 20];
                    unsigned char *p = img + j * 3;
                    p[0] = (p[0] + pc[0]) / 2;
                    p[1] = (p[1] + pc[1]) / 2;
                    p[2] = (p[2] + pc[2]) / 2;
                }
            }
            free(results.seg_mask);
        }

        stbi_write_jpg(out_path, orig_w, orig_h, 3, img, 90);
        printf("结果已存: %s\n", out_path);
    }

    engine.release();
    stbi_image_free(img);
    return 0;
}
