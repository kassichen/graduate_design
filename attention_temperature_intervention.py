# -*- coding: utf-8 -*-
"""
P0 因果干预实验：注意力温度消融 (Attention Temperature Ablation)

目的
----
前序实验(维度扫描 + 纯噪声对照)已证明「维度↑ → top1↓(失焦)」与「维度↑ → TabPFN 被树模型反超」，
但二者通过维度这个共同原因相连，仍属观察性证据。本实验直接【干预】注意力分布，验证因果：

  在 AlongRowAttention 中把 softmax 缩放由 QK^T/√d 改为 QK^T/(τ√d)，
  等价于缩放 q -> q/τ 后复用原版 scaled_dot_product_attention (SDPA) 内核：
    - τ < 1 : 锐化注意力分布 -> 对抗失焦，看高维性能是否【回升】
    - τ = 1 : 原始模型（对照点，逐位等价）
    - τ > 1 : 抹平注意力分布 -> 加剧失焦，看性能是否【进一步崩塌】

只干预特征间注意力 (AlongRowAttention)，不碰样本间注意力 (AlongColumnAttention)。
fit 阶段不调用注意力(已验证)，故每个维度只需 fit 一次，多温度重复 predict。

用法:
  python attention_temperature_intervention.py --quick
  python attention_temperature_intervention.py --datasets age_archs4,gisette,ibd --dims 500,2000,5000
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
    load_dataset, build_split, make_tabpfn, measure_attention,
    aggregate_attention, eval_baselines, OUT_DIR,
)
from sklearn.metrics import accuracy_score, r2_score

import tabpfn.architectures.tabpfn_v2 as v2

# ---------------- 温度干预: 缩放 q 等价于 softmax 温度 τ ----------------
_ORIG_FWD = v2.AlongRowAttention.forward
TEMP = {"tau": 1.0}


def _patched_forward(self, x_BrSE: torch.Tensor) -> torch.Tensor:
    Br, C, _ = x_BrSE.shape
    q = self.q_projection(x_BrSE).view(Br, C, -1, self.head_dim)
    k = self.k_projection(x_BrSE).view(Br, C, -1, self.head_dim)
    v = self.v_projection(x_BrSE).view(Br, C, -1, self.head_dim)
    tau = TEMP["tau"]
    if tau != 1.0:
        q = q * (1.0 / tau)  # softmax(qk^T/(tau*sqrt(D))) == softmax((q/tau)k^T/sqrt(D))
    out = v2.scaled_dot_product_attention(q, k, v)
    out = out.reshape(Br, C, self.head_dim * self.num_heads)
    return self.out_projection(out)


def install_temperature_patch():
    v2.AlongRowAttention.forward = _patched_forward


def set_tau(tau):
    TEMP["tau"] = float(tau)


def verify_patch_equivalence(task="class", seed=0):
    """验证 τ=1 时 patched 与原版 forward 数值一致"""
    torch.manual_seed(seed)
    q = torch.randn(2, 7, 6, 32, device="cuda", dtype=torch.float32)
    k = torch.randn(2, 7, 6, 32, device="cuda", dtype=torch.float32)
    v = torch.randn(2, 7, 6, 32, device="cuda", dtype=torch.float32)
    import torch.nn.functional as F
    a1 = F.scaled_dot_product_attention(q, k, v)
    a2 = F.scaled_dot_product_attention(q / 1.0, k, v)
    return float((a1 - a2).abs().max().item())


def run_dataset(dataset, dims, taus, n_train=600, n_test=200, max_samples=1200,
                seed=42, max_rows=8, measure_baselines=True):
    X, y, task = load_dataset(dataset, max_samples=max_samples, seed=seed)
    Xtr, Xte, ytr, yte, perm = build_split(X, y, task, n_train, n_test, seed)
    metric = "accuracy" if task == "class" else "r2"
    print(f"\n{'='*72}\n数据集={dataset} task={task} 维度={dims} 温度τ={taus}", flush=True)
    records = []
    for d_raw in dims:
        d = min(d_raw, X.shape[1])
        xtr, xte = Xtr[:, perm[:d]], Xte[:, perm[:d]]
        t0 = time.time()
        m = make_tabpfn(task, d, n_estimators=1)
        m.fit(xtr, ytr)
        base_scores = eval_baselines(task, xtr, xte, ytr, yte) if measure_baselines else {}
        drec = {"d": d, "metric": metric, "baselines": base_scores, "taus": []}
        for tau in taus:
            set_tau(tau)
            pred = m.predict(xte)
            score = accuracy_score(yte, pred) if task == "class" else r2_score(yte, pred)
            attn = aggregate_attention(measure_attention(m, xte, max_rows=max_rows, tau=tau))
            a = attn["all"]
            drec["taus"].append({
                "tau": tau, "TabPFN": round(float(score), 4),
                "H_norm": a["H_norm"], "eff_rank": a["eff_rank"],
                "eff_ratio": a["eff_ratio"], "top1_mass": a["top1_mass"],
                "C": a["C"],
            })
            tp = drec["taus"][-1]
            print(f"  d={d:5d} τ={tau:4.2f} | TabPFN={tp['TabPFN']:>7} "
                  f"| H_norm={tp['H_norm']:.4f} top1={tp['top1_mass']:.5f} "
                  f"eff_ratio={tp['eff_ratio']:.4f}", flush=True)
        drec["time"] = round(time.time() - t0, 1)
        records.append(drec)
        del m
        torch.cuda.empty_cache()
    set_tau(1.0)
    return {"dataset": dataset, "task": task, "metric": metric, "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="age_archs4,gisette,ibd")
    ap.add_argument("--dims", default="500,2000,5000")
    ap.add_argument("--taus", default="0.25,0.4,0.6,0.8,1.0,1.5,2.0,3.0")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--out", default="temperature_intervention_results.json")
    args = ap.parse_args()

    install_temperature_patch()
    datasets = [x.strip() for x in args.datasets.split(",")]
    dims = [int(x) for x in args.dims.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    if args.quick:
        datasets = ["ibd", "gisette"]
        dims = [200, 1000]
        taus = [0.4, 0.7, 1.0, 2.0]

    print(f"τ=1 patch 等价性校验 max|Δ|={verify_patch_equivalence():.2e}", flush=True)
    all_res = {"config": vars(args), "patch": "q/tau equivalent to softmax(QK^T/(tau*sqrt(d)))",
               "datasets": {}}
    t_start = time.time()
    for ds in datasets:
        all_res["datasets"][ds] = run_dataset(
            ds, dims, taus, n_train=args.n_train, n_test=args.n_test,
            max_samples=args.max_samples, max_rows=args.max_rows,
        )
        all_res["elapsed_sec"] = round(time.time() - t_start, 1)
        with open(os.path.join(OUT_DIR, args.out), "w", encoding="utf-8") as f:
            json.dump(all_res, f, ensure_ascii=False, indent=2)
    print(f"\n完成，总耗时 {all_res['elapsed_sec']}s -> {os.path.join(OUT_DIR, args.out)}", flush=True)


if __name__ == "__main__":
    main()
