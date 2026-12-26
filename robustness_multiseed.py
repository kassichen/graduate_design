# -*- coding: utf-8 -*-
"""
P1 稳健性补强：多随机种子重复实验（3~5 组），支撑全部核心结论

目的
----
现有四条主线结论均基于单一种子 seed=42、单次训练/测试划分。答辩易被质疑「单次偶然」。
本脚本在多个种子上重复主线实验，输出每种子的原始指标，供后续做误差棒 + 显著性检验：
  - 主线 A 维度扫描：top1 随维度单调下降、归一化熵上升、Age-ARCHS4 高维被 RF/XGB 反超
  - 主线 B 纯噪声对照：固定信息特征 + 噪声，top1 单调下降、TabPFN 3/3 被树模型反超
  - 主线 C 温度干预：τ>1 加剧失焦压垮性能、失焦致损随维度放大、top1-性能剂量响应

为控制时长，每条主线只取「关键结论点」的精简网格（非全量），但覆盖低/中/高维。
每条主线、每个数据集、每个种子都独立重采样划分（噪声种子亦随主种子变化）。

用法:
  python robustness_multiseed.py --seeds 42,123,456,789,2024
  python robustness_multiseed.py --quick   # 2 种子快速验证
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
from noise_injection_experiment import select_informative_features
from attention_temperature_intervention import install_temperature_patch, set_tau
from sklearn.metrics import accuracy_score, r2_score

DATASETS = ["age_archs4", "gisette", "ibd"]
DIMS_SCAN = [50, 500, 2000, 5000]
NOISE_DIMS = [0, 500, 4900]
D_SIG = 50
TEMP_DIMS = [1000, 5000]
TEMP_TAUS = [0.7, 1.0, 2.0]


def score_of(task, yte, pred):
    return accuracy_score(yte, pred) if task == "class" else r2_score(yte, pred)


def run_scan_line(Xtr, Xte, ytr, yte, perm, task, max_rows, do_baselines):
    """主线 A：维度扫描（精简网格），返回 [{d, TabPFN, top1, H_norm, eff_ratio, C, baselines}]"""
    out = []
    for d in DIMS_SCAN:
        d = min(d, Xtr.shape[1])
        xtr, xte = Xtr[:, perm[:d]], Xte[:, perm[:d]]
        m = make_tabpfn(task, d, n_estimators=1)
        m.fit(xtr, ytr)
        pred = m.predict(xte)
        a = aggregate_attention(measure_attention(m, xte, max_rows=max_rows))["all"]
        bases = eval_baselines(task, xtr, xte, ytr, yte) if do_baselines else {}
        out.append({"d": d, "C": a["C"], "TabPFN": round(float(score_of(task, yte, pred)), 4),
                    "H_norm": a["H_norm"], "top1_mass": a["top1_mass"],
                    "eff_ratio": a["eff_ratio"], "baselines": bases})
        del m
        torch.cuda.empty_cache()
    return out


def run_noise_line(Xtr, Xte, ytr, yte, task, seed, max_rows, do_baselines):
    """主线 B：固定信息特征 + 纯噪声"""
    sig_idx, _ = select_informative_features(Xtr, ytr, task, D_SIG)
    Xtr_sig, Xte_sig = Xtr[:, sig_idx], Xte[:, sig_idx]
    out = []
    for d_noise in NOISE_DIMS:
        rng = np.random.RandomState(seed * 1000 + d_noise + 7)
        if d_noise > 0:
            xtr = np.hstack([Xtr_sig, rng.randn(Xtr_sig.shape[0], d_noise).astype(np.float64)])
            xte = np.hstack([Xte_sig, rng.randn(Xte_sig.shape[0], d_noise).astype(np.float64)])
        else:
            xtr, xte = Xtr_sig.copy(), Xte_sig.copy()
        d_total = xtr.shape[1]
        m = make_tabpfn(task, d_total, n_estimators=1)
        m.fit(xtr, ytr)
        pred = m.predict(xte)
        a = aggregate_attention(measure_attention(m, xte, max_rows=max_rows))["all"]
        bases = eval_baselines(task, xtr, xte, ytr, yte) if do_baselines else {}
        out.append({"d_noise": d_noise, "d_total": d_total, "C": a["C"],
                    "TabPFN": round(float(score_of(task, yte, pred)), 4),
                    "H_norm": a["H_norm"], "top1_mass": a["top1_mass"],
                    "eff_ratio": a["eff_ratio"], "baselines": bases})
        del m
        torch.cuda.empty_cache()
    return out


def run_temp_line(Xtr, Xte, ytr, yte, perm, task, max_rows):
    """主线 C：温度干预（每维度 fit 一次，多 τ 重复 predict）"""
    out = []
    for d in TEMP_DIMS:
        d = min(d, Xtr.shape[1])
        xtr, xte = Xtr[:, perm[:d]], Xte[:, perm[:d]]
        m = make_tabpfn(task, d, n_estimators=1)
        m.fit(xtr, ytr)
        taus = []
        for tau in TEMP_TAUS:
            set_tau(tau)
            pred = m.predict(xte)
            a = aggregate_attention(measure_attention(m, xte, max_rows=max_rows, tau=tau))["all"]
            taus.append({"tau": tau, "TabPFN": round(float(score_of(task, yte, pred)), 4),
                         "H_norm": a["H_norm"], "top1_mass": a["top1_mass"]})
        out.append({"d": d, "taus": taus})
        del m
        torch.cuda.empty_cache()
    set_tau(1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,123,456,789,2024")
    ap.add_argument("--datasets", default="age_archs4,gisette,ibd")
    ap.add_argument("--max-rows", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--out", default="robustness_multiseed_results.json")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    datasets = [x.strip() for x in args.datasets.split(",")]
    if args.quick:
        seeds = seeds[:2]
    do_baselines = not args.no_baselines
    install_temperature_patch()

    results = {
        "config": vars(args),
        "grid": {"DIMS_SCAN": DIMS_SCAN, "NOISE_DIMS": NOISE_DIMS, "D_SIG": D_SIG,
                 "TEMP_DIMS": TEMP_DIMS, "TEMP_TAUS": TEMP_TAUS},
        "runs": {},
    }
    out_path = os.path.join(OUT_DIR, args.out)
    t0 = time.time()

    for seed in seeds:
        results["runs"][str(seed)] = {}
        for ds in datasets:
            tr = time.time()
            X, y, task = load_dataset(ds, max_samples=args.max_samples, seed=seed)
            Xtr, Xte, ytr, yte, perm = build_split(X, y, task, args.n_train, args.n_test, seed)
            rec = {"task": task, "metric": "accuracy" if task == "class" else "r2"}
            rec["scan"] = run_scan_line(Xtr, Xte, ytr, yte, perm, task, args.max_rows, do_baselines)
            rec["noise"] = run_noise_line(Xtr, Xte, ytr, yte, task, seed, args.max_rows, do_baselines)
            rec["temp"] = run_temp_line(Xtr, Xte, ytr, yte, perm, task, args.max_rows)
            results["runs"][str(seed)][ds] = rec
            results["elapsed_sec"] = round(time.time() - t0, 1)
            # 增量保存，防中断
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[seed={seed} {ds:11s}] {round(time.time()-tr,1)}s "
                  f"| scan top1={[r['top1_mass'] for r in rec['scan']]} "
                  f"| noise top1={[r['top1_mass'] for r in rec['noise']]} "
                  f"| temp(d=5000)={[t['TabPFN'] for t in rec['temp'][-1]['taus']]} "
                  f"| total={results['elapsed_sec']}s", flush=True)
    print(f"\n完成，总耗时 {results['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
