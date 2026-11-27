/*
 * YOLOv8-seg 分割板端 RTSP 实时 demo —— fast 版 + MPP 硬解
 * 链路同 det 版, 后处理换 yolov8_seg_fast (掩码合成 NEON 融合)
 *
 * 编译: g++ -O2 -o yolov8_seg_rtsp main_seg_rtsp.cc yolov8_seg_fast.cc \
 *          -I. -I.. -L<librknnrt目录> -lrknnrt
 * 用法:
 *   ./yolov8_seg_rtsp yolov8n-seg_int8.rknn rtsp://10.21.31.103:8554/video1 [宽 高] [core_mask]
 * 可选环境变量 SAVE_FRAMES=目录: 每 30 帧存一张 框+掩码涂色 图
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "rknn_zero_copy.h"
#include "yolov8_seg_fast.h"
#include "gst_pipe_source.h"

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "../stb_image_resize.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb_image_write.h"
#include "demo_common.h"

static double now_ms()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        printf("usage: %s model.rknn rtsp://url [width height] [core_mask]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *url = argv[2];
    int w = argc > 4 ? atoi(argv[3]) : 1920;
    int h = argc > 4 ? atoi(argv[4]) : 1080;
    int core = argc > 5 ? atoi(argv[5]) : 1;
    const char *save_dir = getenv("SAVE_FRAMES");
    int benchmark = 0;
    const char *json_path = NULL;
    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--benchmark") && i + 1 < argc) benchmark = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_path = argv[++i];
    }

    RknnZC engine;
    if (engine.init(model_path, 10, core) != 0) return 1;

    GstPipeSource src;
    if (!src.open(url, w, h)) return 1;

    int mw = engine.model_w, mh = engine.model_size;
    std::vector<uint8_t> frame, input(mw * mh * 3);
    letterbox_t lb;
    double t0 = now_ms(), t_prep = 0, t_run = 0, t_post = 0;
    int n = 0, last_count = 0;

    /* 生产者线程: 只保留最新帧 (丢积压, 消延迟) */
    std::atomic<bool> stop(false);
    std::mutex mtx;
    std::condition_variable cv_new;
    std::vector<uint8_t> latest;
    uint64_t seq = 0;
    std::thread reader([&] {
        std::vector<uint8_t> f;
        while (!stop.load() && src.read(f)) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                latest.swap(f);
                seq++;
            }
            cv_new.notify_all();
        }
        stop.store(true);
        cv_new.notify_all();
    });

    printf("开始 (seg fast + 流水线 latest-only), Ctrl+C 退出\n");
    uint64_t seen = 0;
    while (!stop.load() && (benchmark <= 0 || n < benchmark)) {
        {
            std::unique_lock<std::mutex> lk(mtx);
            if (seq == seen)
                cv_new.wait_for(lk, std::chrono::milliseconds(500));
            if (seq == seen) continue;
            frame = latest;
            seen = seq;
        }

        double tb = now_ms();
        const char *pf = getenv("PIPE_PIXFMT");
        bool nv12 = !(pf && strcmp(pf, "bgr24") == 0);
        if (nv12)
            engine.prep_nv12(frame.data(), w, h, &lb);
        else
            engine.prep_bgr(frame.data(), w, h, &lb);
        t_prep += now_ms() - tb;

        double tc = now_ms();
        if (engine.run_prepared() < 0) break;
        t_run += now_ms() - tc;

        double tp = now_ms();
        object_detect_result_list results;
        yolov8_seg_fast_post_process(engine.outputs().data(), engine.outputs().size(),
                                     mw, mh, &lb, w, h, BOX_THRESH, NMS_THRESH, &results);
        t_post += now_ms() - tp;
        last_count = results.count;
        n++;

        if (n % 30 == 0) {
            double el = now_ms() - t0;
            printf("帧 %d: 处理 %.1f FPS | 预处理 %.1f | 推理wall %.1f | 后处理 %.2f ms | 检出 %d\n",
                   n, n / (el / 1000.0), t_prep / n, t_run / n, t_post / n, last_count);
            if (save_dir) {
                if (results.seg_mask) {   // 掩码 50% 叠加涂色
                    for (int i = 0; i < w * h; i++) {
                        int id = results.seg_mask[i];
                        if (id > 0) {
                            const unsigned char *pc = PALETTE[(id - 1) % 20];
                            uint8_t *p = frame.data() + i * 3;
                            p[0] = (p[0] + pc[0]) / 2;
                            p[1] = (p[1] + pc[1]) / 2;
                            p[2] = (p[2] + pc[2]) / 2;
                        }
                    }
                }
                for (int i = 0; i < results.count; i++) {
                    auto &r = results.results[i];
                    draw_rect(frame.data(), w, h, r.box.left, r.box.top, r.box.right,
                              r.box.bottom, 255, 0, 0, 2);
                }
                char path[256];
                snprintf(path, sizeof(path), "%s/frame_%06d.jpg", save_dir, n);
                stbi_write_jpg(path, w, h, 3, frame.data(), 85);
            }
        }
        if (results.seg_mask) free(results.seg_mask);
    }

    stop.store(true);
    cv_new.notify_all();
    reader.join();

    double el = now_ms() - t0;
    printf("\n共处理 %d 帧 / %.1fs: %.2f FPS | 预处理均 %.1fms | 推理wall均 %.1fms | 后处理均 %.2fms\n",
           n, el / 1000.0, n / (el / 1000.0), t_prep / n, t_run / n, t_post / n);
    if (json_path) {
        FILE *jf = fopen(json_path, "w");
        if (jf) {
            fprintf(jf, "{\"model\":\"%s\",\"mode\":\"rtsp\",\"core_mask\":%d,"
                        "\"frames\":%d,\"fps\":%.2f,\"prep_ms\":%.2f,"
                        "\"infer_wall_ms\":%.2f,\"post_ms\":%.2f}\n",
                    model_path, core, n, n / (el / 1000.0),
                    t_prep / n, t_run / n, t_post / n);
            fclose(jf);
            printf("json: %s\n", json_path);
        }
    }
    src.close();
    engine.release();
    return 0;
}
