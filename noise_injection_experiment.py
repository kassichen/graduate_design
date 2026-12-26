# -*- coding: utf-8 -*-
"""
对照实验：「固定信息特征 + 注入纯噪声维度」——干净分离注意力失焦的净效应

背景 / 动机
-----------
前一轮 attention_dilution_experiment.py 的维度扫描把两个变量混在了一起：
  (1) 特征维度 d 增大 -> 特征 token 数 C 增大 -> softmax 摊平 -> 注意力失焦；
  (2) 新增真实特征可能带来额外信号（信息增益）。
因此「熵升」与「性能变化」的简单相关无法证明因果。

本对照实验固定信息量、只改变维度：
  - 在【训练集上】用单变量 F 检验选出携带标签信号的 top-d_sig 个信息特征，
    固定这些列（训练/测试同列），信息量恒定 = d_sig；
  - 向其注入与标签完全无关的 i.i.d. 标准高斯纯噪声维度 d_noise
    （训练/测试各自独立采样），总维度 d = d_sig + d_noise；
  - 扫描 d_noise = 0, 50, 100, ..., 9900，观测：
      * 注意力熵 H_norm / 有效秩 / top1 是否仍随总维度单调上升（纯机制效应）
      * TabPFN 性能相对 d_noise=0 的净退化幅度
      * RF / XGBoost / LogReg 基线在同样噪声下的退化（是否基础模型特有脆弱）

若「信号恒定、仅加噪声」仍触发熵升 + 性能退化，且退化较传统基线更陡，
则证明失焦是维度驱动的净效应，而非信息增益的伴随现象。

用法:
  python noise_injection_experiment.py --quick
  python noise_injection_experiment.py --datasets age_archs4,gisette,ibd
"""
import os
import sys
import json
import time
import warnings
import argparse
import numpy as np
import torch

warnings.filterwarnings("ignore", message="Features .* are constant")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.feature_selection")
from sklearn.feature_selection import f_classif, f_regression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_dilution_experiment import (
    load_dataset, build_split, make_tabpfn, measure_attention,
    aggregate_attention, eval_baselines, OUT_DIR,
)
from sklearn.metrics import accuracy_score, r2_score

NOISE_DIMS_DEFAULT = [0, 50, 100, 200, 400, 900, 1900, 4900, 9900]


def select_informative_features(Xtr, ytr, task, d_sig):
    """仅用训练集做单变量 F 检验，选出 top-d_sig 信息特征索引"""
    if task == "class":
        scores = f_classif(Xtr, ytr)[0]
    else:
        scores = f_regression(Xtr, ytr)[0]
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    d_sig = min(d_sig, Xtr.shape[1])
    idx = np.argsort(scores)[::-1][:d_sig]
    return idx, scores[idx]


def run_one(dataset, d_sig, noise_dims, n_train=600, n_test=200, max_samples=1200,
            seed=42, measure_baselines=True, max_rows=8, label=""):
    X, y, task = load_dataset(dataset, max_samples=max_samples, seed=seed)
    Xtr, Xte, ytr, yte, _ = build_split(X, y, task, n_train, n_test, seed)
    sig_idx, sig_scores = select_informative_features(Xtr, ytr, task, d_sig)
    Xtr_sig, Xte_sig = Xtr[:, sig_idx], Xte[:, sig_idx]
    metric = "accuracy" if task == "class" else "r2"
    print(f"\n{'='*72}\n[{label}] 数据集={dataset} task={task} 固定信息特征 d_sig={Xtr_sig.shape[1]} "
          f"训练={Xtr.shape[0]} 测试={Xte.shape[0]} 噪声网格={noise_dims}", flush=True)
    print(f"  top-5 信息特征 F 值: {np.round(sig_scores[:5], 2).tolist()}", flush=True)

    records = []
    for d_noise in noise_dims:
        rng = np.random.RandomState(seed * 1000 + d_noise + 7)
        if d_noise > 0:
            Ztr = rng.randn(Xtr_sig.shape[0], d_noise).astype(np.float64)
            Zte = rng.randn(Xte_sig.shape[0], d_noise).astype(np.float64)
            xtr = np.hstack([Xtr_sig, Ztr])
            xte = np.hstack([Xte_sig, Zte])
        else:
            xtr, xte = Xtr_sig.copy(), Xte_sig.copy()
        d_total = xtr.shape[1]
        t0 = time.time()
        rec = {
            "d_sig": int(Xtr_sig.shape[1]), "d_noise": int(d_noise), "d_total": int(d_total),
            "signal_density": round(Xtr_sig.shape[1] / d_total, 6),
            "metric": metric, "C": None, "TabPFN": None, "attention": None, "baselines": {},
        }
        # 1) TabPFN 性能 + 12 层注意力诊断
        try:
            m = make_tabpfn(task, d_total, n_estimators=1)
            m.fit(xtr, ytr)
            pred = m.predict(xte)
            score = accuracy_score(yte, pred) if task == "class" else r2_score(yte, pred)
            rec["TabPFN"] = round(float(score), 4)
            attn = measure_attention(m, xte, max_rows=max_rows)
            rec["attention"] = aggregate_attention(attn)
            rec["C"] = rec["attention"]["all"]["C"]
            del m
            torch.cuda.empty_cache()
        except Exception as e:
            rec["TabPFN_err"] = f"{type(e).__name__}: {str(e)[:200]}"
        # 2) 基线性能
        if measure_baselines:
            rec["baselines"] = eval_baselines(task, xtr, xte, ytr, yte)
        rec["time"] = round(time.time() - t0, 2)
        a = rec["attention"]["all"] if rec["attention"] else {}
        print(f"  d_total={d_total:5d} (noise={d_noise:5d}) C={str(rec['C']):>5s} "
              f"| TabPFN={str(rec['TabPFN']):>7s} "
              f"| H_norm={a.get('H_norm','-')} eff_rank={a.get('eff_rank','-')} "
              f"top1={a.get('top1_mass','-')} | base={rec['baselines']} | {rec['time']}s", flush=True)
        records.append(rec)
    return {"dataset": dataset, "task": task, "d_sig": int(Xtr_sig.shape[1]),
            "n_train": n_train, "n_test": n_test, "metric": metric,
            "sig_idx": sig_idx.tolist(), "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="快速验证: age_archs4+gisette, 噪声<=500")
    ap.add_argument("--datasets", default="age_archs4,gisette,ibd")
    ap.add_argument("--d-sig", default="50", help="固定信息特征数，逗号分隔可多组")
    ap.add_argument("--noise-dims", default="", help="逗号分隔纯噪声维度, 默认自动")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--out", default="noise_injection_results.json")
    args = ap.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",")]
    d_sigs = [int(x) for x in args.d_sig.split(",")]
    if args.quick:
        noise_dims = [0, 50, 100, 200, 500]
        datasets = datasets[:2]
    elif args.noise_dims:
        noise_dims = [int(x) for x in args.noise_dims.split(",")]
    else:
        noise_dims = NOISE_DIMS_DEFAULT

    all_results = {"config": vars(args), "experiments": {}}
    t_start = time.time()
    for ds in datasets:
        for d_sig in d_sigs:
            key = f"{ds}_dsig{d_sig}"
            all_results["experiments"][key] = run_one(
                ds, d_sig, noise_dims, n_train=args.n_train, n_test=args.n_test,
                max_samples=args.max_samples, measure_baselines=not args.no_baselines,
                max_rows=args.max_rows, label=key,
            )
            all_results["elapsed_sec"] = round(time.time() - t_start, 1)
            with open(os.path.join(OUT_DIR, args.out), "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n完成，总耗时 {all_results['elapsed_sec']}s，结果 -> {os.path.join(OUT_DIR, args.out)}", flush=True)


if __name__ == "__main__":
    main()
