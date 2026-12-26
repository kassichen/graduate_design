# -*- coding: utf-8 -*-
"""
P2 补充实验：缓解对照 —— 特征选择 / PCA 能否把「注意力失焦」的损失补回来？

设计
----
数据集：age_archs4（回归）。协议与《注意力失焦实证分析报告》的维度扫描一致：
  max_samples=1200, n_train=600, n_test=200, seed=42（标准化 + 固定特征排列 perm）。

对 d_raw ∈ {2000, 5000}（原空间的嵌套子集，与扫描中的 d=2000 / d=5000 两个点对应）：
  1) full       : 全部 d_raw 维喂 TabPFN（失焦基准）
  2) ftest_500  : 仅在训练集上做 F-test（f_regression）取 top-500 特征
  3) pca_500    : 训练集上拟合 PCA(500)，训练/测试同时投影到 500 维主成分
  4) rand_500   : 从同一 d_raw 维中随机取 500 维，重复 5 次（不同随机种子）-> mean ± std

指标：TabPFN R²、注意力 top1、H_norm、eff_ratio；记录耗时/峰值显存。
输出：
  benchmark_results/pca_vs_ftest_results.json
  benchmark_results/pca_vs_ftest.png

用法：
  python mitigation_feature_reduction_experiment.py
  python mitigation_feature_reduction_experiment.py --dims 2000
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.feature_selection import f_regression
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_dilution_experiment import (
    load_dataset, build_split, make_tabpfn, measure_attention, aggregate_attention, OUT_DIR,
)

DIMS = [2000, 5000]
N_RAND = 5
N_TOP = 500


def run_point(label, xtr, xte, ytr, yte, d_used, device):
    t0 = time.time()
    rec = {"method": label, "d_used": int(d_used)}
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    m = make_tabpfn("reg", d_used, n_estimators=1, device=device)
    m.fit(xtr, ytr)
    pred = m.predict(xte)
    rec["R2"] = round(float(r2_score(yte, pred)), 4)
    a = aggregate_attention(measure_attention(m, xte, max_rows=8))["all"]
    rec.update({"C": a["C"], "H_norm": a["H_norm"], "eff_ratio": a["eff_ratio"],
                "top1_mass": a["top1_mass"], "top10_mass": a["top10_mass"]})
    if str(device).startswith("cuda"):
        rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    del m
    torch.cuda.empty_cache()
    rec["time"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="age_archs4")
    ap.add_argument("--dims", default="")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-rand", type=int, default=N_RAND)
    ap.add_argument("--out", default="pca_vs_ftest_results.json")
    args = ap.parse_args()

    dims = [int(x) for x in args.dims.split(",")] if args.dims else list(DIMS)
    out_path = os.path.join(OUT_DIR, args.out)
    results = {"config": vars(args), "datasets": {}}
    t0 = time.time()

    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        X, y, task = load_dataset(ds, max_samples=args.max_samples, seed=args.seed)
        Xtr, Xte, ytr, yte, perm = build_split(X, y, task, args.n_train, args.n_test, args.seed)
        drec = {"task": task, "n_train": args.n_train, "n_test": args.n_test,
                "dims": {}, "n_rand": args.n_rand, "perm_seed": args.seed}
        results["datasets"][ds] = drec
        for d_raw in dims:
            d = min(d_raw, X.shape[1])
            xtr_d = Xtr[:, perm[:d]]
            xte_d = Xte[:, perm[:d]]
            recs = []
            drec["dims"][str(d)] = recs

            def save():
                results["elapsed_sec"] = round(time.time() - t0, 1)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)

            # 1) full
            rec = run_point("full", xtr_d, xte_d, ytr, yte, d, args.device)
            rec["d_raw"] = d
            recs.append(rec); save()
            print(f"[{ds} d={d}] full   | R2={rec['R2']:.4f} top1={rec['top1_mass']:.5f} "
                  f"H={rec['H_norm']:.4f} | {rec['time']}s", flush=True)

            # 2) F-test top-500（仅训练集）
            F, _ = f_regression(xtr_d, ytr)
            F = np.nan_to_num(np.asarray(F, dtype=float), nan=-1.0)
            idx_ft = np.sort(np.argsort(F)[-N_TOP:])
            rec = run_point("ftest_500", xtr_d[:, idx_ft], xte_d[:, idx_ft], ytr, yte, N_TOP, args.device)
            rec["d_raw"] = d
            recs.append(rec); save()
            print(f"[{ds} d={d}] ftest  | R2={rec['R2']:.4f} top1={rec['top1_mass']:.5f} "
                  f"H={rec['H_norm']:.4f} | {rec['time']}s", flush=True)

            # 3) PCA-500（训练集拟合）
            pca = PCA(n_components=N_TOP, svd_solver="randomized", random_state=args.seed)
            ztr = pca.fit_transform(xtr_d)
            zte = pca.transform(xte_d)
            rec = run_point("pca_500", ztr, zte, ytr, yte, N_TOP, args.device)
            rec["d_raw"] = d
            rec["pca_explained_var"] = round(float(pca.explained_variance_ratio_.sum()), 4)
            recs.append(rec); save()
            print(f"[{ds} d={d}] pca    | R2={rec['R2']:.4f} top1={rec['top1_mass']:.5f} "
                  f"H={rec['H_norm']:.4f} evr={rec['pca_explained_var']} | {rec['time']}s", flush=True)

            # 4) 随机 500 维 × n_rand
            for r in range(args.n_rand):
                rng = np.random.RandomState(1000 + r)
                idx = np.sort(rng.choice(d, N_TOP, replace=False))
                rec = run_point("rand_500", xtr_d[:, idx], xte_d[:, idx], ytr, yte, N_TOP, args.device)
                rec["d_raw"] = d
                rec["rand_draw"] = r
                recs.append(rec); save()
                print(f"[{ds} d={d}] rand{r}  | R2={rec['R2']:.4f} top1={rec['top1_mass']:.5f} "
                      f"H={rec['H_norm']:.4f} | {rec['time']}s", flush=True)

    print(f"完成，总耗时 {results.get('elapsed_sec')}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
