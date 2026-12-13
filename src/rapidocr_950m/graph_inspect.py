#!/usr/bin/env python3
"""Deep ONNX topology & RepLK reparameterization inspector for PP-OCRv6_medium + PP-OCRv5 cls_server."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import onnx


from .paths import get_rapidocr_models_dir

MODELS_DIR = get_rapidocr_models_dir()


def inspect_model(path: Path) -> dict:
    model = onnx.load(str(path))
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    op_counts = Counter(n.op_type for n in g.node)

    producer = {}
    consumers = defaultdict(list)
    for idx, n in enumerate(g.node):
        for o in n.output:
            if o:
                producer[o] = (idx, n)
        for inp in n.input:
            if inp:
                consumers[inp].append((idx, n))

    # Inspect all Conv nodes and kernel shapes
    conv_info = []
    conv_by_input = defaultdict(list)
    for idx, n in enumerate(g.node):
        if n.op_type != "Conv":
            continue
        w = inits.get(n.input[1])
        w_shape = list(w.dims) if w is not None else []
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        grp = int(attrs.get("group", 1))
        kh = w_shape[2] if len(w_shape) == 4 else 0
        kw = w_shape[3] if len(w_shape) == 4 else 0
        strides = list(attrs.get("strides", [1, 1]))
        pads = list(attrs.get("pads", [0, 0, 0, 0]))
        dilations = list(attrs.get("dilations", [1, 1]))
        rec = {
            "idx": idx,
            "name": n.name,
            "in": n.input[0],
            "out": n.output[0],
            "w_shape": w_shape,
            "has_bias": len(n.input) >= 3 and bool(n.input[2]),
            "group": grp,
            "k": [kh, kw],
            "strides": strides,
            "pads": pads,
            "dilations": dilations,
        }
        conv_info.append(rec)
        conv_by_input[n.input[0]].append(rec)

    # Check for parallel linear Conv branches (RepLK / RepVGG style) sharing the same input tensor
    parallel_groups = []
    for inp_name, clist in conv_by_input.items():
        if len(clist) < 2:
            continue
        # Follow each branch through optional BatchNormalization / Add chains
        branch_sinks = []
        for c in clist:
            cur = c["out"]
            chain = [f"Conv{tuple(c['k'])}(g={c['group']},s={tuple(c['strides'])})"]
            for _ in range(4):
                cons = consumers.get(cur, [])
                if len(cons) == 1 and cons[0][1].op_type in ("BatchNormalization", "Identity"):
                    chain.append(cons[0][1].op_type)
                    cur = cons[0][1].output[0]
                else:
                    break
            next_ops = [f"{cn.op_type}({ci})" for ci, cn in consumers.get(cur, [])]
            branch_sinks.append({"conv_idx": c["idx"], "w_shape": c["w_shape"], "k": c["k"], "group": c["group"], "chain": chain, "sink_tensor": cur, "next_ops": next_ops})
        parallel_groups.append({"shared_input": inp_name, "num_branches": len(clist), "branches": branch_sinks})

    # Inspect large/asymmetric kernels specifically (k != [1,1] and k != [3,3])
    asym_convs = []
    for c in conv_info:
        if c["k"] not in ([1, 1], [3, 3]):
            cons = [(ci, cn.op_type) for ci, cn in consumers.get(c["out"], [])]
            prod = producer.get(c["in"])
            prod_str = f"{prod[1].op_type}({prod[0]})" if prod else "INPUT"
            asym_convs.append({
                "idx": c["idx"],
                "w_shape": c["w_shape"],
                "k": c["k"],
                "group": c["group"],
                "strides": c["strides"],
                "prod": prod_str,
                "cons": cons,
            })

    # Check final output ops (e.g. Rec vocab 18,710 head)
    tail_nodes = []
    for n in g.node[-12:]:
        w_shapes = [list(inits[i].dims) for i in n.input if i in inits]
        tail_nodes.append({"op": n.op_type, "name": n.name, "init_shapes": w_shapes})

    return {
        "file": path.name,
        "ir_version": model.ir_version,
        "opset": [op.version for op in model.opset_import],
        "num_nodes": len(g.node),
        "op_counts": dict(op_counts.most_common()),
        "num_convs": len(conv_info),
        "num_parallel_conv_fanouts": len(parallel_groups),
        "parallel_groups_sample": parallel_groups[:12],
        "asym_convs_sample": asym_convs[:24],
        "tail_nodes": tail_nodes,
    }


def main() -> None:
    targets = [
        MODELS_DIR / "PP-OCRv6_det_medium.onnx",
        MODELS_DIR / "PP-OCRv6_rec_medium.onnx",
        MODELS_DIR / "ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx",
    ]
    summary = {}
    for p in targets:
        if not p.exists():
            print(f"MISSING: {p}")
            continue
        info = inspect_model(p)
        summary[p.name] = info
        print(f"\n================ {p.name} ({info['num_nodes']} nodes) ================")
        print("Op counts:", info["op_counts"])
        print(f"Parallel Conv fanouts sharing same input: {info['num_parallel_conv_fanouts']}")
        for pg in info["parallel_groups_sample"][:6]:
            print(f"  Input={pg['shared_input']} ({pg['num_branches']} branches):")
            for b in pg["branches"]:
                print(f"    idx={b['conv_idx']} w={b['w_shape']} k={b['k']} g={b['group']} -> {b['chain']} -> {b['next_ops']}")
        if info["asym_convs_sample"]:
            print(f"Non-1x1/3x3 Convs ({len(info['asym_convs_sample'])} shown):")
            for a in info["asym_convs_sample"][:12]:
                print(f"  idx={a['idx']} w={a['w_shape']} k={a['k']} g={a['group']} s={a['strides']} prod={a['prod']} cons={a['cons']}")
        print("Tail nodes:", [(t["op"], t["init_shapes"]) for t in info["tail_nodes"][-6:]])

    out_path = Path("bench/graph_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full graph audit to {out_path}")


if __name__ == "__main__":
    main()
