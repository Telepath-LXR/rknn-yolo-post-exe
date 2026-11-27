/*
 * YOLOv8 检测板端 RTSP 实时 demo —— fast 版 + MPP 硬解
 * 链路 (对应 rk3588-yolov8-seg-crack 的 cam 模式):
 *   GstPipeSource(mppvideodec 硬解) → letterbox → RknnZC 零拷贝推理 → fast 后处理
 *
 * 编译: g++ -O2 -o yolov8_det_rtsp main_det_rtsp.cc yolov8_det_fast.cc \
 *          -I. -I.. -L<librknnrt目录> -lrknnrt
 * 用法:
 *   ./yolov8_det_rtsp yolov8n_int8.rknn rtsp://10.21.31.103:8554/video1 [宽 高] [core_mask]
 *   ./yolov8_det_rtsp yolov8n_int8.rknn rtsp://... 1920 1080 7
 *
 * 每 30 帧打印: 取流 / 推理 / 后处理 分项耗时 + 端到端 FPS
 * 可选环境变量 SAVE_FRAMES=目录: 每 30 帧存一张带框图 (验证用)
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
#include "yolov8_det_fast.h"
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
    /* 可选命名参数: --benchmark N (帧数上限, 默认0=不限) --json path */
    int benchmark = 0;
    const char *json_path = NULL;
    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--benchmark") && i + 1 < argc) benchmark = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_path = argv[++i];
    }

    RknnZC engine;
    if (engine.init(model_path, 6, core) != 0) return 1;

    GstPipeSource src;
    if (!src.open(url, w, h)) return 1;

    int mw = engine.model_w, mh = engine.model_size;
    std::vector<uint8_t> frame, input(mw * mh * 3);
    letterbox_t lb;
    double t0 = now_ms(), t_prep = 0, t_run = 0, t_post = 0;
    int n = 0, last_count = 0;

    /* 生产者线程: 持续拉帧, 只保留最新一帧 (丢弃积压 → 消除排队延迟)
     * 解决: 串行模式下 "等上一帧走完流水线" + "处理的是过期帧" 双重浪费 */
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

    printf("开始 (det fast + 流水线 latest-only), Ctrl+C 退出\n");
    uint64_t seen = 0;
    while (!stop.load() && (benchmark <= 0 || n < benchmark)) {
        {
            std::unique_lock<std::mutex> lk(mtx);
            if (seq == seen)
                cv_new.wait_for(lk, std::chrono::milliseconds(500));
            if (seq == seen) continue;          // 超时仍无新帧, 继续等
            frame = latest;                     // 拿最新帧 (旧帧直接弃)
            seen = seq;
        }

        double tb = now_ms();
        // A1+A2: 融合预处理 (NV12默认 / bgr24 由 PIPE_PIXFMT 切换)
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
        yolov8_det_fast_post_process(engine.outputs().data(), engine.outputs().size(),
                                     mw, mh, &lb, BOX_THRESH, NMS_THRESH, &results);
        t_post += now_ms() - tp;
        last_count = results.count;
        n++;

        if (n % 30 == 0) {
            double el = now_ms() - t0;
            printf("帧 %d: 处理 %.1f FPS | 预处理 %.1f | 推理wall %.1f | 后处理 %.2f ms | 检出 %d\n",
                   n, n / (el / 1000.0), t_prep / n, t_run / n, t_post / n, last_count);
            if (save_dir) {   // 每 30 帧存一张带框图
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
