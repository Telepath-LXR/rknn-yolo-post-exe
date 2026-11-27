"""
通用 YOLOv8 cut-tail 图手术: det(6输出) / seg(10输出)
参考 yolo8-seg/export_coco_seg_cut.py 的 cut 点约定。

用法:
  python cut_tail.py det  yolov8n.onnx      yolov8n_cut.onnx
  python cut_tail.py seg  yolov8n-seg.onnx  yolov8n-seg_cut.onnx
"""
import sys
import onnx
from onnx import shape_inference


def keep_names(mode, available):
    names = []
    for i in range(3):                      # P3/P4/P5 三个尺度
        names.append(f"/model.22/cv2.{i}/cv2.{i}.2/Conv_output_0")   # box DFL 64ch
        names.append(f"/model.22/cv3.{i}/cv3.{i}.2/Conv_output_0")   # cls logits
        if mode == "seg":
            names.append(f"/model.22/cv4.{i}/cv4.{i}.2/Conv_output_0")  # mask coeff 32ch
    if mode == "seg":
        # proto 末端名字因 ultralytics 版本而异: SiLU 的 Mul 输出, 或直接是图输出 output1
        for cand in ("/model.22/proto/cv3/act/Mul_output_0", "output1"):
            if cand in available:
                names.append(cand)
                break
        else:
            names.append("/model.22/proto/cv3/act/Mul_output_0")  # 触发 missing 提示
    return names


def main():
    mode, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    assert mode in ("det", "seg")

    model = onnx.load(src)
    model = shape_inference.infer_shapes(model)

    name2vi = {}
    for vi in list(model.graph.output) + list(model.graph.value_info):
        name2vi[vi.name] = vi

    keep = keep_names(mode, set(name2vi))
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
        print("\nmodel.22 下可用的节点输出:")
        seen = set()
        for node in model.graph.node:
            for o in node.output:
                if "/model.22/" in o and o not in seen:
                    seen.add(o)
                    print("   ", node.op_type, o)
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
