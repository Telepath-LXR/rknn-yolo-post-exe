/* 板端 demo 共用: 读文件 / letterbox(stb) / 画框 / 类名表 */
#ifndef _DEMO_COMMON_H_
#define _DEMO_COMMON_H_

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../yolov8_common.h"   // letterbox_t

static const char *CLASSES[] = {
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
    "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard",
    "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase",
    "scissors","teddy bear","hair drier","toothbrush"};

static const unsigned char PALETTE[20][3] = {
    {255,56,56},{255,157,151},{255,112,31},{255,178,29},{207,210,49},
    {72,249,10},{146,204,23},{61,219,134},{26,147,52},{0,212,187},
    {44,153,168},{0,194,255},{52,69,147},{100,115,255},{0,24,236},
    {132,56,255},{82,0,133},{203,56,255},{255,149,200},{255,55,199}};

static unsigned char *read_file(const char *path, int *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = (unsigned char *)malloc(*len);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fclose(f); free(buf); return NULL; }
    fclose(f);
    return buf;
}

/* 类名查询: 默认 COCO 80; 环境变量 YOLO_NAMES=文件路径 时从该文件加载 (一行一类),
 * 用于自定义模型 (如 road/water/railing 三类), 不用重编译 */
static const char *cls_name(int id)
{
    static const char **custom = NULL;
    static int n_custom = -1;
    if (n_custom < 0) {
        n_custom = 0;
        const char *f = getenv("YOLO_NAMES");
        if (f) {
            FILE *fp = fopen(f, "r");
            if (fp) {
                custom = (const char **)calloc(64, sizeof(char *));
                char line[64];
                while (n_custom < 64 && fgets(line, sizeof(line), fp)) {
                    line[strcspn(line, "\r\n")] = 0;
                    if (line[0]) custom[n_custom++] = strdup(line);
                }
                fclose(fp);
            }
        }
    }
    if (id >= 0 && id < n_custom) return custom[id];
    if (id >= 0 && id < OBJ_CLASS_NUM) return CLASSES[id];
    return "?";
}

/* 2× 整数倍降采样快路径: 2x2 盒式平均 (如 1280x720→640x360).
 * 比 stbir (老版无SIMD, Mitchell卷积) 快一个数量级, 检测精度无损 */
static void downscale_2x_rgb(const unsigned char *src, int sw, int sh,
                             unsigned char *dst, int dw, int dh)
{
    for (int y = 0; y < dh; y++) {
        const unsigned char *r0 = src + (size_t)(2 * y) * sw * 3;
        const unsigned char *r1 = r0 + sw * 3;
        unsigned char *d = dst + (size_t)y * dw * 3;
        for (int x = 0; x < dw; x++) {
            const unsigned char *p00 = r0 + x * 6, *p10 = p00 + 3;
            const unsigned char *p01 = r1 + x * 6, *p11 = p01 + 3;
            d[x * 3 + 0] = (unsigned char)((p00[0] + p10[0] + p01[0] + p11[0] + 2) >> 2);
            d[x * 3 + 1] = (unsigned char)((p00[1] + p10[1] + p01[1] + p11[1] + 2) >> 2);
            d[x * 3 + 2] = (unsigned char)((p00[2] + p10[2] + p01[2] + p11[2] + 2) >> 2);
        }
    }
}

/* 等比缩放 + 居中 padding 到 ms_w×ms_h (stb resize), 返回 letterbox 参数 */
static void letterbox_stb(const unsigned char *img, int w, int h,
                          unsigned char *out, int ms_w, int ms_h, letterbox_t *lb)
{
    float scale = fminf((float)ms_h / h, (float)ms_w / w);
    int nw = (int)(w * scale + 0.5f), nh = (int)(h * scale + 0.5f);
    lb->x_pad = (ms_w - nw) / 2;
    lb->y_pad = (ms_h - nh) / 2;
    lb->scale = scale;
    unsigned char *resized = (unsigned char *)malloc(nw * nh * 3);
    if (w == nw * 2 && h == nh * 2)
        downscale_2x_rgb(img, w, h, resized, nw, nh);   // 快路径: 正好2倍
    else
        stbir_resize_uint8(img, w, h, 0, resized, nw, nh, 0, 3);
    memset(out, 114, ms_w * ms_h * 3);
    for (int y = 0; y < nh; y++)
        memcpy(out + ((y + lb->y_pad) * ms_w + lb->x_pad) * 3, resized + y * nw * 3, nw * 3);
    free(resized);
}

static void draw_rect(unsigned char *img, int w, int h, int x1, int y1, int x2, int y2,
                      unsigned char r, unsigned char g, unsigned char b, int thick)
{
    for (int t = 0; t < thick; t++) {
        int xs = x1 - t < 0 ? 0 : x1 - t, xe = x2 + t >= w ? w - 1 : x2 + t;
        int ys = y1 - t < 0 ? 0 : y1 - t, ye = y2 + t >= h ? h - 1 : y2 + t;
        for (int x = xs; x <= xe; x++) {
            unsigned char *p1 = img + (ys * w + x) * 3, *p2 = img + (ye * w + x) * 3;
            p1[0] = r; p1[1] = g; p1[2] = b;
            p2[0] = r; p2[1] = g; p2[2] = b;
        }
        for (int y = ys; y <= ye; y++) {
            unsigned char *p1 = img + (y * w + xs) * 3, *p2 = img + (y * w + xe) * 3;
            p1[0] = r; p1[1] = g; p1[2] = b;
            p2[0] = r; p2[1] = g; p2[2] = b;
        }
    }
}

#endif // _DEMO_COMMON_H_
