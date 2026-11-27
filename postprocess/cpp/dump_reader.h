/*
 * dump 读取器 —— 读取 tools/verify_and_dump.py 生成的二进制
 * 格式: magic 'RKD1' | n_output i32
 *       每输出: n_dims i32 | dims[4] i32 | zp i32 | scale f32 | dtype i32(0=fp32,1=int8) | nbytes i32 | data
 *       末尾: orig_w i32 | orig_h i32 | lb_scale f32 | lb_xpad i32 | lb_ypad i32
 */
#ifndef _DUMP_READER_H_
#define _DUMP_READER_H_

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "yolov8_common.h"

struct DumpData {
    int n_output = 0;
    std::vector<void *> bufs;
    std::vector<uint32_t> dims[16];
    int zp[16];
    float scale[16];
    int dtype[16];
    int orig_w, orig_h;
    float lb_scale;
    int lb_xpad, lb_ypad;
    rknn_output outputs[16];

    bool load(const char *path) {
        FILE *f = fopen(path, "rb");
        if (!f) { printf("open %s failed\n", path); return false; }
        char magic[4];
        if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RKD1", 4) != 0) {
            printf("bad magic\n"); fclose(f); return false;
        }
        fread(&n_output, 4, 1, f);
        for (int i = 0; i < n_output; i++) {
            int n_dims, dims[4], nbytes;
            fread(&n_dims, 4, 1, f);
            fread(dims, 4, 4, f);
            fread(&zp[i], 4, 1, f);
            fread(&scale[i], 4, 1, f);
            fread(&dtype[i], 4, 1, f);
            fread(&nbytes, 4, 1, f);
            void *buf = malloc(nbytes);
            if (fread(buf, 1, nbytes, f) != (size_t)nbytes) {
                printf("truncated\n"); fclose(f); return false;
            }
            bufs.push_back(buf);
            for (int d = 0; d < 4; d++) this->dims[i].push_back(dims[d]);
        }
        fread(&orig_w, 4, 1, f);
        fread(&orig_h, 4, 1, f);
        fread(&lb_scale, 4, 1, f);
        fread(&lb_xpad, 4, 1, f);
        fread(&lb_ypad, 4, 1, f);
        fclose(f);
        for (int i = 0; i < n_output; i++) {
            memset(&outputs[i], 0, sizeof(rknn_output));
            outputs[i].buf = bufs[i];
            outputs[i].index = i;
        }
        return true;
    }

    void fill_ctx(yolov8_ctx_t *ctx, int model_w, int model_h) {
        memset(ctx, 0, sizeof(*ctx));
        ctx->model_width = model_w;
        ctx->model_height = model_h;
        ctx->orig_width = orig_w;
        ctx->orig_height = orig_h;
        ctx->n_output = n_output;
        ctx->is_quant = (dtype[0] == 1);
        for (int i = 0; i < n_output; i++) {
            rknn_tensor_attr *a = &ctx->output_attrs[i];
            memset(a, 0, sizeof(*a));
            a->index = i;
            a->n_dims = 4;
            for (int d = 0; d < 4; d++) a->dims[d] = dims[i][d];
            a->zp = zp[i];
            a->scale = scale[i];
        }
    }
};

#endif // _DUMP_READER_H_
