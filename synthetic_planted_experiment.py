# -*- coding: utf-8 -*-
"""
P2 补强实验：可控合成数据上的「注意力失焦」——planted-signal 验证

目的 / 回应质疑
---------------
真实数据上的维度扫描无法排除：(1) 数据偶然 / 异质性；(2) 特征相关结构差异；
(3) 新增真实特征带来的信息量变化。本实验用完全可控的合成数据严格验证：
信息量恒定（仅 k 个已知信号特征，其余维度为纯噪声）、无真实数据噪声的条件下，
「维度↑ → top1↓（失焦）」与「维度↑ → 性能退化 / 被树模型反超」是否仍然成立。

设计
----
- 4 个 regime：iid_cls / corr_cls / iid_reg / corr_reg
  * iid  : 特征独立 N(0,1)
  * corr : 沿特征维的 AR(1) 高斯过程，ρ=0.8（贴近基因表达等真实高维表格的强相关结构）
  * cls  : 二分类，y = 1[s + ε > 0]，Var(s)=1, ε~N(0,1) → 贝叶斯最优准确率 Φ(1)≈0.841
  * reg  : 回归 y = s + ε，ε~N(0,0.5²) → 噪声上限 R² = 0.8
- 信号特征固定为前 k=10 列（w 按真实协方差归一化，保证两类 regime 信号方差都是 1）。
- 维度网格 d ∈ {50, 200, 500, 1000, 2000, 5000, 10000}（嵌套列子集）。
- 每 (regime, seed, d) 记录：TabPFN 性能 + 12 层注意力诊断 + RF/XGB/LogReg(Ridge) 基线。

用法:
  python synthetic_planted_experiment.py
  python synthetic_planted_experiment.py --quick          # CPU 冒烟测试
  python synthetic_planted_experiment.py --regimes iid_cls,corr_cls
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
    make_tabpfn, measure_attention, aggregate_attention, eval_baselines, OUT_DIR,
)

DIMS = [50, 200, 500, 1000, 2000, 5000, 10000]
REGIMES = {
    "iid_cls": {"rho": 0.0, "task": "class"},
    "corr_cls": {"rho": 0.8, "task": "class"},
    "iid_reg": {"rho": 0.0, "task": "reg"},
    "corr_reg": {"rho": 0.8, "task": "reg"},
}


def make_synthetic(n_total, d, k, rho, task, seed):
    """生成 planted-signal 合成数据（返回 X float32, y）。信号方差恒为 1。"""
    rng = np.random.RandomState(seed)
    if rho <= 0.0:
        X = rng.randn(n_total, d)
    else:
        eps = rng.randn(n_total, d)
        X = np.empty_like(eps)
        X[:, 0] = eps[:, 0]
        sc = np.sqrt(1.0 - rho * rho)
        for j in range(1, d):
            X[:, j] = rho * X[:, j - 1] + sc * eps[:, j]
    w0 = rng.randn(k)
    if rho <= 0.0:
        var = float(w0 @ w0)
    else:
        idx = np.arange(k)
        Sigma = rho ** np.abs(idx[:, None] - idx[None, :])
        var = float(w0 @ Sigma @ w0)
    w = w0 / np.sqrt(var)
    sig = X[:, :k] @ w
    if task == "class":
        noise = rng.randn(n_total) * 1.0          # Bayes acc = Phi(1) ≈ 0.841
        y = (sig + noise > 0).astype(np.int32)
    else:
        noise = rng.randn(n_total) * 0.5          # 噪声上限 R² = 0.8
        y = sig + noise
    return X.astype(np.float32), y


def score_of(task, yte, pred):
    return accuracy_score(yte, pred) if task == "class" else r2_score(yte, pred)


def run_regime(name, cfg, dims, args):
    task, rho = cfg["task"], cfg["rho"]
    n_train, n_test, k = args.n_train, args.n_test, args.k
    n_total = n_train + n_test
    out = {"task": task, "rho": rho, "metric": "accuracy" if task == "class" else "r2",
           "n_train": n_train, "n_test": n_test, "k_signal": k, "records": []}
    for seed in [int(s) for s in args.seeds.split(",")]:
        X, y = make_synthetic(n_total, max(dims), k, rho, task, seed)
        Xtr_raw, Xte_raw = X[:n_train].astype(np.float64), X[n_train:].astype(np.float64)
        ytr, yte = y[:n_train], y[n_train:]
        mu, sd = Xtr_raw.mean(0), Xtr_raw.std(0)
        sd[sd < 1e-8] = 1.0
        Xtr, Xte = (Xtr_raw - mu) / sd, (Xte_raw - mu) / sd
        for d in dims:
            d = min(d, Xtr.shape[1])
            xtr, xte = Xtr[:, :d], Xte[:, :d]
            t0 = time.time()
            rec = {"seed": seed, "d": d}
            try:
                m = make_tabpfn(task, d, n_estimators=1, device=args.device)
                m.fit(xtr, ytr)
                pred = m.predict(xte)
                rec["TabPFN"] = round(float(score_of(task, yte, pred)), 4)
                rec["TabPFN_train"] = round(float(score_of(task, ytr, m.predict(xtr))), 4) if args.train_score else None
                if task == "class":
                    from scipy.special import expit
                    proba = m.predict_proba(xte)
                    rec["NLL"] = round(float(-np.mean(np.log(np.clip(proba[np.arange(len(yte)), yte], 1e-9, 1.0)))), 4)
                    rec["ECE"] = round(float(ece_score(proba[:, 1], yte)), 4)
                a = aggregate_attention(measure_attention(m, xte, max_rows=args.max_rows))["all"]
                rec.update({"C": a["C"], "H_norm": a["H_norm"], "eff_rank": a["eff_rank"],
                            "eff_ratio": a["eff_ratio"], "top1_mass": a["top1_mass"],
                            "top10_mass": a["top10_mass"]})
                rec["baselines"] = eval_baselines(task, xtr, xte, ytr, yte)
                del m
                torch.cuda.empty_cache()
            except Exception as e:
                rec["err"] = f"{type(e).__name__}: {str(e)[:200]}"
            rec["time"] = round(time.time() - t0, 1)
            out["records"].append(rec)
            b = rec.get("baselines", {})
            print(f"[{name} seed={seed}] d={d:5d} C={rec.get('C')} | TabPFN={rec.get('TabPFN')} "
                  f"| top1={rec.get('top1_mass')} H={rec.get('H_norm')} "
                  f"| base={b} | {rec['time']}s", flush=True)
    return out


def ece_score(prob_pos, y, n_bins=10):
    """Expected Calibration Error（等宽分箱）"""
    p = np.clip(prob_pos, 0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, n = 0.0, len(y)
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1]) if i > 0 else (p >= bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return ece


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="iid_cls,corr_cls,iid_reg,corr_reg")
    ap.add_argument("--dims", default="")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--train-score", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="synthetic_planted_results.json")
    args = ap.parse_args()

    dims = [int(x) for x in args.dims.split(",")] if args.dims else list(DIMS)
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]
    if args.quick:
        dims = [50, 200]
        args.n_train, args.n_test, args.device = 120, 60, "cpu"

    results = {"config": vars(args), "dims": dims, "regimes": {}}
    out_path = os.path.join(OUT_DIR, args.out)
    t0 = time.time()
    for name in regimes:
        results["regimes"][name] = run_regime(name, REGIMES[name], dims, args)
        results["elapsed_sec"] = round(time.time() - t0, 1)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"--- {name} 完成，累计 {results['elapsed_sec']}s，已保存 -> {out_path}\n", flush=True)
    print(f"完成，总耗时 {results['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
