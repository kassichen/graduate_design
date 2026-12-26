# -*- coding: utf-8 -*-
"""
P2 补强实验：样本量混淆排除 —— 高维退化是「p>>n 样本不足」还是「注意力失焦」？

目的 / 回应质疑
---------------
现有实验全部固定在 n_train=600 / n_test=200，高维下属典型 p>>n。
答辩必问：「高维差是不是只是训练样本太少 / 过拟合，而不是注意力失焦？」
本实验固定维度 d，只增大 n_train，同时记录 TabPFN 性能与失焦指标 top1 / H_norm：

  - 若 top1 随 n_train 基本不变（注意力依旧被摊平），而性能随 n_train 变化
    → 样本量不是「失焦」的因，失焦是维度驱动的机制；
  - 若 top1 随 n_train 显著回升 → 说明样本量可缓解失焦，需在文中如实讨论。

设计
----
- 数据集：age_archs4（回归）/ gisette（分类），可选 ibd
- 维度网格 d ∈ {50, 500, 2000, 10000}（嵌套列子集；d=50 作低维参照）
- 训练样本 n_train ∈ {300, 600, 1500, 2000, 2500}（d=10000 时仅 {300, 600}，受 24GB 显存约束）；**测试集固定为同一批 500 个样本**
  （先按最大 n_train 划分好，再对训练池做分层嵌套子抽样，保证各 n 的测试集一致）
- 每点记录：TabPFN test / train 分数、12 层注意力诊断 top1 / H_norm / eff_ratio、
  RF / XGB / LogReg(Ridge) 基线

用法:
  python sample_size_experiment.py
  python sample_size_experiment.py --quick
  python sample_size_experiment.py --datasets age_archs4 --dims 500,10000 --n-trains 300,600,1500,3000
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from sklearn.metrics import accuracy_score, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_dilution_experiment import (
    load_dataset, build_split, make_tabpfn, measure_attention,
    aggregate_attention, eval_baselines, OUT_DIR,
)

DIMS = [50, 500, 2000, 10000]
# 显存上限约束（RTX 3090 24GB，实测；measure_attention 已修复 hook 持张量泄漏后）：
#   d=500:  n=1500 11.2GB, n=2000 14.9GB, n=2500 18.5GB, n=3000 超出 24GB（溢出到共享内存，>3h 未回）
#   d=2000: n=600 2.8GB, n=1500 6.3GB, n=2000 8.3GB
#   d=10000: n=600 13.4GB, n=1500 超时
# 因此 n 网格按维度的可行域裁剪：d<=2000 用 [300,600,1500,2000,2500]；d=10000 只测 [300,600]
N_TRAINS = [300, 600, 1500, 2000, 2500]
N_TRAINS_LARGE_D = [300, 600]   # d > 5000 时只保留小 n
LARGE_D_THRESHOLD = 5000  # d >= 5000 时只测小 n（gisette 原始 5000 维亦适用）


def score_of(task, y, pred):
    return accuracy_score(y, pred) if task == "class" else r2_score(y, pred)


def subsample_train(Xtr_big, ytr_big, task, n, seed):
    """从大训练池里做分层（分类）或随机（回归）子抽样，在固定 rng 下可复现"""
    rng = np.random.RandomState(seed + 7)
    if task == "class":
        classes = np.unique(ytr_big)
        per = max(5, n // len(classes))
        idx = []
        for c in classes:
            ci = np.where(ytr_big == c)[0]
            ci = rng.permutation(ci)[:per]
            idx.extend(ci)
        idx = np.sort(np.asarray(idx))
    else:
        idx = np.sort(rng.choice(len(ytr_big), n, replace=False))
    return Xtr_big[idx], ytr_big[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="age_archs4,gisette")
    ap.add_argument("--dims", default="")
    ap.add_argument("--n-trains", default="")
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--train-score", action="store_true",
                    help="额外计算训练集分数（最多用 500 个训练样本，检查过拟合 gap）")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="sample_size_results.json")
    args = ap.parse_args()

    dims = [int(x) for x in args.dims.split(",")] if args.dims else list(DIMS)
    n_trains = [int(x) for x in args.n_trains.split(",")] if args.n_trains else list(N_TRAINS)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if args.quick:
        dims = [50, 200]
        n_trains = [100, 200]
        args.n_test = 60
        args.device = "cpu"

    n_max = max(n_trains)
    out_path = os.path.join(OUT_DIR, args.out)
    prev = None
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("dims") != dims or prev.get("n_trains") != n_trains:
                prev = None
        except Exception:
            prev = None
    results = {"config": vars(args), "dims": dims, "n_trains": n_trains, "datasets": {}}
    t0 = time.time()

    for ds in datasets:
        seeds = [int(s) for s in args.seeds.split(",")]
        X, y, task = load_dataset(ds, max_samples=n_max + args.n_test + 100, seed=seeds[0])
        ds_rec = (prev or {}).get("datasets", {}).get(ds)
        if ds_rec is None:
            ds_rec = {"task": task, "metric": "accuracy" if task == "class" else "r2", "seeds": {}}
        results["datasets"][ds] = ds_rec
        for seed in seeds:
            # 用最大 n_train 一次性划出固定测试集 + 大训练池
            Xtr_big, Xte, ytr_big, yte, perm = build_split(X, y, task, n_max, args.n_test, seed)
            recs = ds_rec["seeds"].get(str(seed), [])
            ds_rec["seeds"][str(seed)] = recs
            done_keys = {(r.get("d"), r.get("n_train")) for r in recs if not r.get("err")}
            for d_raw in dims:
                d = min(d_raw, X.shape[1])
                xtr_big = Xtr_big[:, perm[:d]]
                xte = Xte[:, perm[:d]]
                n_grid = [n for n in n_trains
                          if not (d >= LARGE_D_THRESHOLD and n not in N_TRAINS_LARGE_D)]
                for n in n_grid:
                    if n > len(ytr_big):
                        continue
                    if (d, n) in done_keys:
                        print(f"[{ds} seed={seed}] d={d} n_train={n} 已完成，跳过", flush=True)
                        continue
                    xtr, ytr = subsample_train(xtr_big, ytr_big, task, n, seed)
                    t1 = time.time()
                    rec = {"seed": seed, "d": d, "n_train": int(len(ytr)),
                           "n_test": int(len(yte))}
                    if str(args.device).startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats()
                    try:
                        m = make_tabpfn(task, d, n_estimators=1, device=args.device)
                        m.fit(xtr, ytr)
                        rec["TabPFN"] = round(float(score_of(task, yte, m.predict(xte))), 4)
                        if args.train_score:
                            k = min(500, len(ytr))
                            rec["TabPFN_train"] = round(
                                float(score_of(task, ytr[:k], m.predict(xtr[:k]))), 4)
                        a = aggregate_attention(measure_attention(m, xte, max_rows=args.max_rows))["all"]
                        rec.update({"C": a["C"], "H_norm": a["H_norm"], "eff_ratio": a["eff_ratio"],
                                    "top1_mass": a["top1_mass"]})
                        rec["baselines"] = eval_baselines(task, xtr, xte, ytr, yte)
                        if str(args.device).startswith("cuda"):
                            rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
                        del m
                        torch.cuda.empty_cache()
                    except Exception as e:
                        rec["err"] = f"{type(e).__name__}: {str(e)[:200]}"
                    rec["time"] = round(time.time() - t1, 1)
                    recs.append(rec)
                    results["elapsed_sec"] = round(time.time() - t0, 1)
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)
                    print(f"[{ds} seed={seed}] d={d:5d} n_train={len(ytr):4d} | "
                          f"TabPFN={rec.get('TabPFN')} | top1={rec.get('top1_mass')} "
                          f"H={rec.get('H_norm')} | base={rec.get('baselines')} | {rec['time']}s",
                          flush=True)
        results["elapsed_sec"] = round(time.time() - t0, 1)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"--- {ds} 完成，累计 {results['elapsed_sec']}s，已保存 -> {out_path}\n", flush=True)

    print(f"完成，总耗时 {results['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
