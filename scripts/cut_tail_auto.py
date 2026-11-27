"""
通用 cut-tail 图手术 v2 —— 自动发现检测头模块号 (YOLOv8/v11/v12-seg 通吃)

与 cut_tail.py 的区别: 不写死 /model.22/, 用正则自动定位 cv2/cv3/cv4 所在模块,
proto 直接复用标准导出的第二输出 (output1)。适合 best_0827 (YOLOv12x-seg) 等
模块号未知的模型。

用法:
  python cut_tail_auto.py seg best_0827.onnx best_0827_cut.onnx
  python cut_tail_auto.py det xxx.onnx xxx_cut.onnx
"""
import re
import sys
import onnx
from onnx import shape_inference


def discover_head_prefix(names):
    """从候选名里找检测头模块号: 匹配 /model.N/cv2.0/cv2.0.2/Conv_output_0"""
    pat = re.compile(r"/model\.(\d+)/cv2\.0/cv2\.0\.2/Conv_output_0$")
    for nm in names:
        m = pat.search(nm)
        if m:
            return m.group(1)
    return None


def main():
    mode, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    assert mode in ("det", "seg")

    model = onnx.load(src)
    model = shape_inference.infer_shapes(model)

    name2vi = {}
    for vi in list(model.graph.output) + list(model.graph.value_info):
        name2vi[vi.name] = vi

    # ---- 自动发现检测头模块号 ----
    prefix = discover_head_prefix(name2vi.keys())
    if prefix is None:
        # 兜底: 打印所有疑似 head 的节点供人工排查
        print("!! 自动发现失败, 图中所有 cv2/cv3 相关输出:")
        for nm in sorted(name2vi):
            if "cv2." in nm or "cv3." in nm:
                print("   ", nm)
        raise SystemExit(1)
    print(f"==> 检测头模块号: model.{prefix}")

    # ---- 组装 cut 点 ----
    keep = []
    for i in range(3):
        keep.append(f"/model.{prefix}/cv2.{i}/cv2.{i}.2/Conv_output_0")   # box DFL 64ch
        keep.append(f"/model.{prefix}/cv3.{i}/cv3.{i}.2/Conv_output_0")   # cls logits
        if mode == "seg":
            keep.append(f"/model.{prefix}/cv4.{i}/cv4.{i}.2/Conv_output_0")  # mask 32ch

    if mode == "seg":
        # proto: 标准导出的 4 维输出里通道=32 的那个 (一般是 output1)
        proto_name = None
        for o in model.graph.output:
            dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
            if len(dims) == 4 and dims[1] == 32:
                proto_name = o.name
                break
        if proto_name is None:
            print("!! 找不到 proto 输出 (4维且32通道的图输出)")
            raise SystemExit(1)
        keep.append(proto_name)

    # ---- 执行 cut ----
    new_outputs, missing = [], []
    for nm in keep:
        if nm in name2vi:
            new_outputs.append(name2vi[nm])
        else:
            missing.append(nm)
    if missing:
        print("!! 以下 cut 点没找到:")
        for nm in missing:
            print("   ", nm)
        raise SystemExit(1)

    del model.graph.output[:]
    model.graph.output.extend(new_outputs)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"==> 输出: {dst}  ({len(model.graph.output)} 个输出)")
    for i, o in enumerate(model.graph.output):
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"    out{i:2d} {dims}  {o.name}")


if __name__ == "__main__":
    main()
