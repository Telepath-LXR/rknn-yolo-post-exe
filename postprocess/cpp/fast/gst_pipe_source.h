/*
 * GstPipeSource —— 狗盒子上的 RTSP 解码输入源 (ffmpeg/gst 双引擎管道)
 * 架构对应 rk3588-yolov8-seg-crack 的 RtspSource (rtsp_source.cpp):
 *   RtspSource:    ffmpeg(hevc_rkmpp) → drm_prime dma-buf → RGA → 640x640 BGR
 *   GstPipeSource: 子进程解码 (ffmpeg多线程软解 / gst mppvideodec硬解) → pipe → BGR帧
 *
 * 通过 popen 启动解码子进程, 不链接任何 ffmpeg/gstreamer 库, 零新增依赖。
 *
 * 引擎选择 (环境变量 PIPE_ENGINE):
 *   ffmpeg = ffmpeg CLI 多线程软解 (默认, 狗板实测最稳; opencv内置ffmpeg是单线程)
 *   gst    = gst-launch mppvideodec 硬解 (插件正常时最省CPU; GST_DECODER=avdec 切软解)
 *
 * 用法 (接口形态对齐 RtspSource):
 *   GstPipeSource src;
 *   if(!src.open("rtsp://...", 1280, 720)) return -1;
 *   std::vector<uint8_t> f; while(src.read(f)) { ... f 是 w*h*3 BGR ... }
 *   src.close();
 */
#ifndef _GST_PIPE_SOURCE_H_
#define _GST_PIPE_SOURCE_H_

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

class GstPipeSource {
public:
    GstPipeSource() = default;
    ~GstPipeSource() { close(); }

    /* 打开 RTSP 流. w/h 为流的真实分辨率 (先用 python 探测或日志确认).
     * codec: "h265"(默认, 狗相机实测) 或 "h264". */
    bool open(const std::string &url, int w, int h, const char *codec = "h265")
    {
        close();
        w_ = w; h_ = h;
        frame_bytes_ = (size_t)w * h * 3;

        const char *engine = getenv("PIPE_ENGINE");
        bool use_gst = engine && strcmp(engine, "gst") == 0;

        // A2: 像素格式选择 —— 默认 NV12 (省一次全帧 BGR 转换),
        //     PIPE_PIXFMT=bgr24 回退旧行为
        const char *pf = getenv("PIPE_PIXFMT");
        bool nv12 = !(pf && strcmp(pf, "bgr24") == 0);
        frame_bytes_ = nv12 ? (size_t)w * h * 3 / 2 : (size_t)w * h * 3;

        char cmd[1024];
        if (use_gst) {
            const char *dec_env = getenv("GST_DECODER");
            bool use_avdec = dec_env && strcmp(dec_env, "avdec") == 0;
            char dec[64];
            if (use_avdec)
                snprintf(dec, sizeof(dec), "avdec_%s max-threads=4",
                         strcmp(codec, "h264") == 0 ? "h264" : "h265");
            else
                snprintf(dec, sizeof(dec), "mppvideodec");
            // latency=200: 别用 0 (rtspsrc 会把包全判迟到丢光)
            // fdsink fd=3 + 3>&1 1>/dev/null: 帧走 fd3; libmpp 日志会污染 stdout
            snprintf(cmd, sizeof(cmd),
                     "gst-launch-1.0 -q rtspsrc location=%s latency=200 ! %s ! %s ! "
                     "videoconvert ! video/x-raw,format=%s ! "
                     "fdsink fd=3 sync=false 3>&1 1>/dev/null",
                     url.c_str(),
                     strcmp(codec, "h264") == 0 ? "rtph264depay ! h264parse"
                                                : "rtph265depay ! h265parse",
                     dec, nv12 ? "NV12" : "BGR");
        } else {
            // ffmpeg 多线程软解管道 (CLI 默认多线程; opencv 内置 ffmpeg 是单线程)
            snprintf(cmd, sizeof(cmd),
                     "ffmpeg -loglevel error -rtsp_transport udp -fflags nobuffer "
                     "-flags low_delay -threads 4 -i %s -an -f rawvideo -pix_fmt %s - "
                     "2>/dev/null",
                     url.c_str(), nv12 ? "nv12" : "bgr24");
        }
        fp_ = popen(cmd, "r");
        if (!fp_) { fprintf(stderr, "[pipe] popen fail\n"); return false; }
        opened_ = true;
        fprintf(stderr, "[pipe] 已启动: %s (%dx%d, engine=%s)\n",
                url.c_str(), w, h, use_gst ? "gst" : "ffmpeg");
        return true;
    }

    /* 读一帧 BGR (w*h*3). false = 流断/出错. 对应 RtspSource::read */
    bool read(std::vector<uint8_t> &out)
    {
        if (!opened_) return false;
        out.resize(frame_bytes_);
        size_t got = fread(out.data(), 1, frame_bytes_, fp_);
        if (got != frame_bytes_) {
            fprintf(stderr, "[pipe] 帧读取不完整 (%zu/%zu), 流结束?\n", got, frame_bytes_);
            return false;
        }
        return true;
    }

    void close()
    {
        if (fp_) { pclose(fp_); fp_ = nullptr; }
        opened_ = false;
    }

    bool is_open() const { return opened_; }
    int width() const { return w_; }
    int height() const { return h_; }

private:
    bool opened_ = false;
    FILE *fp_ = nullptr;
    int w_ = 0, h_ = 0;
    size_t frame_bytes_ = 0;
};

#endif // _GST_PIPE_SOURCE_H_
