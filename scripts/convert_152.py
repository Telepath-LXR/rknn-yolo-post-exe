"""
rknn-toolkit2 1.5.2 通用 ONNX→RKNN 转换脚本

用法:
  python convert_152.py <onnx> <out.rknn> [fp16|int8] [dataset.txt]

  fp16: 不量化, 不需要 dataset
  int8: 量化, 需要校准图片清单 dataset.txt (每行一张图片绝对路径)

  可选第5参数: 要禁用的融合规则名 (逗号分隔), 用于绕过 toolkit 的融合 bug
"""
import sys
from rknn.api import RKNN


def main():
    onnx_path, out_path = sys.argv[1], sys.argv[2]
    dtype = sys.argv[3] if len(sys.argv) > 3 else "fp16"
    dataset = sys.argv[4] if len(sys.argv) > 4 else None
    disable = sys.argv[5] if len(sys.argv) > 5 else None
    do_quant = (dtype == "int8")
    if do_quant and not dataset:
        print("ERROR: int8 需要 dataset.txt")
        sys.exit(1)

    rknn = RKNN(verbose=False)

    print("--> config (target=rk3588, mean=0, std=255)")
    cfg = dict(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
               target_platform="rk3588")
    if disable:
        cfg["disable_rules"] = disable.split(",")
        print("    disable_rules =", cfg["disable_rules"])
    if len(sys.argv) > 6:
        cfg["optimization_level"] = int(sys.argv[6])
        print("    optimization_level =", cfg["optimization_level"])
    ret = rknn.config(**cfg)
    if ret != 0:
        print("config failed"); sys.exit(ret)

    print(f"--> load_onnx: {onnx_path}")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print("load_onnx failed"); sys.exit(ret)

    print(f"--> build (do_quantization={do_quant})")
    ret = rknn.build(do_quantization=do_quant, dataset=dataset)
    if ret != 0:
        print("build failed"); sys.exit(ret)

    print(f"--> export: {out_path}")
    ret = rknn.export_rknn(out_path)
    if ret != 0:
        print("export failed"); sys.exit(ret)

    rknn.release()
    print("==> DONE")


if __name__ == "__main__":
    main()
