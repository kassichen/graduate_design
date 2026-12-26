# -*- coding: utf-8 -*-
"""
P2 跨架构实验：TabICL v2 维度曲线（与 TabPFN 同协议对比）

协议复用 attention_dilution_experiment.py 的 load_dataset / build_split / eval_baselines，
维度 d 从 50 往上到显存允许的最大维度（500/1000/2000，不硬改 TabICL 上限）。

注意力诊断口径（关键）
----
TabICL v2 三阶段：列嵌入 -> 行交互 -> 数据集级 ICL。与 TabPFN 的 AlongRowAttention
（特征间注意力）直接对应的是【行交互阶段】的自注意力：
  - 通过 monkeypatch tabicl._model.attention.sdpa_with_flattened_batch 捕获；
  - 行交互自注意力判据: q.dim()==5 and ssmax_layer is None and q.shape[-2]==k.shape[-2]
    （列嵌入用诱导点/交叉注意力或 SSMax，ICL 是 4 维张量，均被排除）；
  - 该阶段使用标准 softmax(qk^T/√d)，与 TabPFN 口径一致，可直接对比 top1 / H_norm / 有效秩。

若显存或 TabICL 自身限制导致某维度失败，则记录该维度为 failed 并停止更高维度，
明确标注实际跑到的最大维度，不硬改上限绕过。

用法:
  python tabicl_dimension_curve.py --quick
  python tabicl_dimension_curve.py --datasets gisette,ibd --dims 50,100,200,500,1000,2000
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_dilution_experiment import (
    load_dataset, build_split, eval_baselines, OUT_DIR,
)
from sklearn.metrics import accuracy_score
import tabicl._model.attention as tattn
from tabicl import TabICLClassifier

_ORIG_SDPA = tattn.sdpa_with_flattened_batch

# 诊断采集状态
CAP = {"enabled": False, "records": [], "max_b": 4, "max_t": 4, "chunk": 128}


def _diag_from_qk(q, k, max_b, max_t, chunk):
    """q,k: (B,T,nh,C,hs) -> 采样 B,T 后分块算标准 softmax 注意力诊断"""
    B, T, nh, C, hs = q.shape
    b = min(max_b, B)
    t = min(max_t, T)
    q = q[:b, :t].float()  # (b,t,nh,C,hs)
    k = k[:b, :t].float()
    scale = hs ** 0.5
    ent_sum = top1_sum = top10_sum = 0.0
    n_rows = 0
    for s in range(0, C, chunk):
        qb = q[..., s:s + chunk, :]  # (b,t,nh,blk,hs)
        A = torch.softmax(torch.matmul(qb, k.transpose(-1, -2)) / scale, dim=-1)
        ent = -(A * A.clamp_min(1e-12).log()).sum(-1)
        ent_sum += ent.sum().item()
        top1_sum += A.max(-1).values.sum().item()
        top10_sum += torch.topk(A, min(10, C), dim=-1).values.sum(-1).sum().item()
        n_rows += ent.numel()
    H_mean = ent_sum / max(n_rows, 1)
    return {
        "H_mean": H_mean,
        "H_norm": H_mean / np.log(C),
        "eff_rank": np.exp(H_mean),
        "eff_ratio": np.exp(H_mean) / C,
        "top1_mass": top1_sum / max(n_rows, 1),
        "top10_mass": top10_sum / max(n_rows, 1),
        "C": int(C), "nh": int(nh), "hs": int(hs),
        "samples_b": int(b), "samples_t": int(t),
    }


def _patched_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, ssmax_layer=None):
    # 行交互阶段自注意力：标准 softmax、q/k 同长、5 维张量
    if CAP["enabled"] and q.dim() == 5 and ssmax_layer is None and q.shape[-2] == k.shape[-2]:
        try:
            with torch.no_grad():
                CAP["records"].append(
                    _diag_from_qk(q, k, CAP["max_b"], CAP["max_t"], CAP["chunk"])
                )
        except Exception as e:
            CAP["records"].append({"diag_err": f"{type(e).__name__}: {str(e)[:100]}"})
    return _ORIG_SDPA(q, k, v, attn_mask, dropout_p, ssmax_layer)


def install_tabicl_attn_patch():
    tattn.sdpa_with_flattened_batch = _patched_sdpa


def aggregate_tabicl_diag(records):
    good = [r for r in records if "diag_err" not in r]
    if not good:
        return None
    def avg(key):
        return round(float(np.mean([r[key] for r in good])), 5)
    return {
        "H_norm": avg("H_norm"), "eff_rank": avg("eff_rank"),
        "eff_ratio": avg("eff_ratio"), "top1_mass": avg("top1_mass"),
        "C": good[0]["C"], "nh": good[0]["nh"], "hs": good[0]["hs"],
        "n_blocks": len(good),
    }


def run_dataset(dataset, dims, n_train=600, n_test=200, max_samples=1200,
                seed=42, n_estimators=2, measure_baselines=True):
    X, y, task = load_dataset(dataset, max_samples=max_samples, seed=seed)
    Xtr, Xte, ytr, yte, perm = build_split(X, y, task, n_train, n_test, seed)
    assert task == "class", "TabICL 本实验只覆盖分类数据集 gisette / ibd"
    print(f"\n{'='*72}\n数据集={dataset} d网格={dims} n_estimators={n_estimators}", flush=True)
    records = []
    max_ok_d = None
    stopped_reason = None
    for d_raw in dims:
        d = min(d_raw, X.shape[1])
        xtr, xte = Xtr[:, perm[:d]], Xte[:, perm[:d]]
        t0 = time.time()
        rec = {"d": d, "metric": "accuracy", "TabICL": None, "attention": None, "baselines": {}}
        try:
            clf = TabICLClassifier(
                n_estimators=n_estimators, device="cuda",
                batch_size=8, random_state=seed, verbose=False,
            )
            clf.fit(xtr, ytr)
            CAP["records"] = []
            CAP["enabled"] = True
            pred = clf.predict(xte)
            CAP["enabled"] = False
            score = accuracy_score(yte, pred)
            rec["TabICL"] = round(float(score), 4)
            rec["attention"] = aggregate_tabicl_diag(CAP["records"])
            max_ok_d = d
            del clf
            torch.cuda.empty_cache()
        except Exception as e:
            CAP["enabled"] = False
            rec["TabICL_err"] = f"{type(e).__name__}: {str(e)[:200]}"
            stopped_reason = rec["TabICL_err"]
            torch.cuda.empty_cache()
            print(f"  d={d:5d} FAILED: {stopped_reason}", flush=True)
            records.append(rec)
            break  # 达到显存/特征上限，停止更高维度（不硬改绕过）
        if measure_baselines:
            rec["baselines"] = eval_baselines(task, xtr, xte, ytr, yte)
        rec["time"] = round(time.time() - t0, 1)
        a = rec["attention"] or {}
        print(f"  d={d:5d} C={a.get('C','-')} | TabICL={rec['TabICL']:>7} "
              f"| H_norm={a.get('H_norm','-')} top1={a.get('top1_mass','-')} "
              f"eff_rank={a.get('eff_rank','-')} | {rec['time']}s", flush=True)
        records.append(rec)
    return {"dataset": dataset, "task": task, "metric": "accuracy", "seed": seed,
            "n_estimators": n_estimators, "max_ok_d": max_ok_d,
            "stopped_reason": stopped_reason, "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="gisette,ibd")
    ap.add_argument("--dims", default="50,100,200,500,1000,2000")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--n-estimators", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="tabicl_dimension_results.json")
    args = ap.parse_args()

    install_tabicl_attn_patch()
    datasets = [x.strip() for x in args.datasets.split(",")]
    dims = [int(x) for x in args.dims.split(",")]
    if args.quick:
        datasets, dims, args.n_estimators = ["ibd"], [50, 100, 200], 1

    all_res = {"config": vars(args),
               "attn_protocol": "TabICL v2 row-interaction self-attention (standard softmax, matched to TabPFN AlongRowAttention)",
               "datasets": {}}
    out_path = os.path.join(OUT_DIR, args.out)
    t_start = time.time()
    for ds in datasets:
        all_res["datasets"][ds] = run_dataset(
            ds, dims, n_train=args.n_train, n_test=args.n_test,
            max_samples=args.max_samples, seed=args.seed,
            n_estimators=args.n_estimators,
        )
        all_res["elapsed_sec"] = round(time.time() - t_start, 1)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_res, f, ensure_ascii=False, indent=2)
    print(f"\n完成，总耗时 {all_res['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
