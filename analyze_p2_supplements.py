# -*- coding: utf-8 -*-
"""
P2 补强实验分析：产出图 + 报告
输入:
  benchmark_results/synthetic_planted_results.json   (synthetic_planted_experiment.py)
  benchmark_results/sample_size_results.json         (sample_size_experiment.py)
输出:
  synthetic_planted_curves.png
  sample_size_curves.png
  补强实验报告_合成数据与样本量.md

用法:
  python analyze_p2_supplements.py
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

OUT_DIR = r"D:\graduation_project\benchmark_results"
SYN = os.path.join(OUT_DIR, "synthetic_planted_results.json")
SS = os.path.join(OUT_DIR, "sample_size_results.json")
MD = os.path.join(OUT_DIR, "补强实验报告_合成数据与样本量.md")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

REGIME_CN = {
    "iid_cls": "分类 · 独立噪声 (iid)",
    "corr_cls": "分类 · 相关噪声 (AR1, ρ=0.8)",
    "iid_reg": "回归 · 独立噪声 (iid)",
    "corr_reg": "回归 · 相关噪声 (AR1, ρ=0.8)",
}
DS_CN = {"age_archs4": "Age-ARCHS4 (回归)", "gisette": "Gisette (分类)", "ibd": "IBD (分类)"}


def best_tree(base):
    vals = [base.get(k) for k in ("RandomForest", "XGBoost")
            if isinstance(base.get(k), (int, float))]
    return max(vals) if vals else np.nan


def best_linear(base):
    for k in ("LogReg", "Ridge"):
        if isinstance(base.get(k), (int, float)):
            return base[k]
    return np.nan


def rho(x, y):
    try:
        return float(spearmanr(x, y).statistic)
    except Exception:
        return float("nan")


def fmt(x, nd=3):
    if x is None:
        return "—"
    try:
        x = float(x)
    except Exception:
        return "—"
    return "—" if not np.isfinite(x) else f"{x:.{nd}f}"


# ---------------- 合成数据 ----------------
def analyze_synthetic(lines):
    if not os.path.exists(SYN):
        lines.append("> （尚未生成 `synthetic_planted_results.json`）\n")
        return
    data = json.load(open(SYN, encoding="utf-8"))
    regimes = data["regimes"]
    order = [r for r in ["iid_cls", "corr_cls", "iid_reg", "corr_reg"] if r in regimes]
    n_reg = len(order)
    ncol = 2
    nrow = int(np.ceil(n_reg / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 4.2 * nrow))
    axes = np.atleast_1d(axes).ravel()

    lines += ["## 一、可控合成数据 planted-signal 实验", "",
              "严格已知 k=10 个信号特征（其他维度为纯噪声），信号方差恒为 1："
              "分类 y=1[s+ε>0], ε~N(0,1)（贝叶斯最优 ≈0.841）；回归 y=s+ε, ε~N(0,0.5²)（噪声上限 R²=0.8）。"
              "n_train=600, n_test=500, seed=42。`corr` 为沿特征维 AR(1) ρ=0.8 的相关噪声（贴近基因表达等真实高维表格）。", ""]

    for i, name in enumerate(order):
        recs = sorted(regimes[name]["records"], key=lambda r: r["d"])
        d = [r["d"] for r in recs]
        top1 = [r.get("top1_mass", np.nan) for r in recs]
        H = [r.get("H_norm", np.nan) for r in recs]
        tab = [r.get("TabPFN", np.nan) for r in recs]
        trees = [best_tree(r.get("baselines", {})) for r in recs]
        lin = [best_linear(r.get("baselines", {})) for r in recs]
        metric = regimes[name].get("metric", "accuracy")
        task_cn = "Accuracy" if metric == "accuracy" else "R²"

        r_top1 = rho(d, top1)
        r_perf = rho(d, tab)
        # 反超点：首个 TabPFN < 最佳树的 d
        overtake = next((r["d"] for r, t, b in zip(recs, tab, trees)
                         if np.isfinite(t) and np.isfinite(b) and t < b), None)
        drop = (1 - top1[-1] / top1[0]) * 100 if np.isfinite(top1[0]) and top1[0] else np.nan

        ax = axes[i]
        ax.plot(d, tab, "o-", color="#2b6cb0", lw=2, label="TabPFN v2")
        ax.plot(d, trees, "s--", color="#c53030", lw=1.6, label="最佳树模型 (RF/XGB)")
        ax.plot(d, lin, "^:", color="#718096", lw=1.4, label="线性模型")
        ax.set_xscale("log")
        ax.set_xlabel("维度 d（嵌套列子集）")
        ax.set_ylabel(task_cn)
        ax.set_title(f"{REGIME_CN.get(name, name)}\nρ(d,top1)={r_top1:+.2f}, ρ(d,{task_cn})={r_perf:+.2f}", fontsize=10)
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(d, top1, "D-.", color="#6b46c1", lw=1.5, ms=4, label="top1 权重")
        ax2.set_ylabel("top1 注意力权重", color="#6b46c1")
        ax2.tick_params(axis="y", colors="#6b46c1")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best", framealpha=0.9)

        lines += [f"### {REGIME_CN.get(name, name)}", "",
                  f"- **top1 随 d 的 Spearman ρ = {r_top1:+.3f}**；TabPFN {task_cn} 随 d 的 ρ = {r_perf:+.3f}",
                  f"- top1：{fmt(top1[0], 4)} → {fmt(top1[-1], 4)}（降幅 {fmt(drop, 1)}%）",
                  f"- TabPFN {task_cn}：{fmt(tab[0], 4)} → {fmt(tab[-1], 4)}；最佳树：{fmt(trees[0], 4)} → {fmt(trees[-1], 4)}",
                  f"- 被树模型反超的首个维度点：{overtake if overtake is not None else '无（全程 TabPFN ≥ 树模型）'}", "",
                  f"| d | C | top1 | H_norm | eff_ratio | TabPFN | 最佳树 | 线性 |", "|---|---|---|---|---|---|---|---|"]
        for r in recs:
            lines.append(f"| {r['d']} | {r.get('C', '—')} | {fmt(r.get('top1_mass'), 4)} | {fmt(r.get('H_norm'), 4)} | "
                         f"{fmt(r.get('eff_ratio'), 4)} | {fmt(r.get('TabPFN'), 4)} | "
                         f"{fmt(best_tree(r.get('baselines', {})), 4)} | {fmt(best_linear(r.get('baselines', {})), 4)} |")
        lines.append("")

    for j in range(n_reg, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "synthetic_planted_curves.png"), bbox_inches="tight")
    plt.close(fig)
    lines += ["![synthetic_planted_curves](synthetic_planted_curves.png)", ""]


# ---------------- 样本量 ----------------
def analyze_sample_size(lines):
    if not os.path.exists(SS):
        lines.append("> （尚未生成 `sample_size_results.json`）\n")
        return
    data = json.load(open(SS, encoding="utf-8"))
    datasets = data["datasets"]
    n_ds = len(datasets)
    fig, axes = plt.subplots(n_ds, 2, figsize=(12.6, 4.2 * n_ds))
    if n_ds == 1:
        axes = np.atleast_2d(axes)

    lines += ["## 二、样本量对照实验（排除「p≫n 样本不足」混淆）", "",
              "固定 d、固定测试集（同一批 500 个样本），只增大 n_train ∈ {300, 600, 1500, 3000}；"
              "若 top1 随 n_train 基本不变而性能随 n 变化，则样本量不是失焦的因。", ""]

    for k, (ds, drec) in enumerate(datasets.items()):
        task = drec.get("task", "class")
        metric_cn = "Accuracy" if task == "class" else "R²"
        seed = list(drec.get("seeds", {}).keys())[0]
        recs = drec["seeds"][seed]
        ds_cn = DS_CN.get(ds, ds)
        dims = sorted({r["d"] for r in recs})
        nts = sorted({r["n_train"] for r in recs})
        lines += [f"### {ds_cn}", "",
                  "| d | n_train | n_test | top1 | H_norm | TabPFN | 最佳树 | 线性 |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(recs, key=lambda r: (r["d"], r["n_train"])):
            lines.append(f"| {r['d']} | {r['n_train']} | {r.get('n_test', '—')} | {fmt(r.get('top1_mass'), 4)} | "
                         f"{fmt(r.get('H_norm'), 4)} | {fmt(r.get('TabPFN'), 4)} | "
                         f"{fmt(best_tree(r.get('baselines', {})), 4)} | {fmt(best_linear(r.get('baselines', {})), 4)} |")
        lines.append("")

        # 每个 d：top1 与性能随 n_train 的变化
        for dval in dims:
            sub = sorted([r for r in recs if r["d"] == dval], key=lambda r: r["n_train"])
            ns = [r["n_train"] for r in sub]
            t1 = [r.get("top1_mass", np.nan) for r in sub]
            pf = [r.get("TabPFN", np.nan) for r in sub]
            bt = [best_tree(r.get("baselines", {})) for r in sub]
            lines.append(f"- d={dval}: top1 {fmt(t1[0], 4)}→{fmt(t1[-1], 4)}（n {ns[0]}→{ns[-1]}，变化 "
                         f"{fmt((t1[-1] - t1[0]) / t1[0] * 100, 1) if np.isfinite(t1[0]) and t1[0] else '—'}%）；"
                         f"TabPFN {metric_cn} {fmt(pf[0], 4)}→{fmt(pf[-1], 4)}；最佳树 {fmt(bt[0], 4)}→{fmt(bt[-1], 4)}")
        lines.append("")

        ax, ax2 = axes[k, 0], axes[k, 1]
        colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(dims)))
        for ci, dval in enumerate(dims):
            sub = sorted([r for r in recs if r["d"] == dval], key=lambda r: r["n_train"])
            ns = [r["n_train"] for r in sub]
            ax.plot(ns, [r.get("TabPFN", np.nan) for r in sub], "o-", color=colors[ci], label=f"d={dval}")
            ax.plot(ns, [best_tree(r.get("baselines", {})) for r in sub], "s--", color=colors[ci],
                    alpha=0.55, lw=1.2)
            ax2.plot(ns, [r.get("top1_mass", np.nan) for r in sub], "o-", color=colors[ci], label=f"d={dval}")
        ax.set_title(f"{ds_cn}：性能 vs n_train（实线 TabPFN，虚线 最佳树）", fontsize=10)
        ax.set_xlabel("n_train（测试集固定 500）"); ax.set_ylabel(metric_cn); ax.grid(alpha=0.25); ax.legend(fontsize=7)
        ax2.set_title(f"{ds_cn}：top1 注意力权重 vs n_train", fontsize=10)
        ax2.set_xlabel("n_train"); ax2.set_ylabel("top1 权重"); ax2.grid(alpha=0.25); ax2.legend(fontsize=7)
        ax.set_xscale("log"); ax2.set_xscale("log")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sample_size_curves.png"), bbox_inches="tight")
    plt.close(fig)
    lines += ["![sample_size_curves](sample_size_curves.png)", ""]


def main():
    lines = ["# 补强实验报告：可控合成数据验证 & 样本量混淆排除", "",
             "对应《可补强实验建议》中的 ① 合成数据 planted-signal 与 ② 样本量混淆排除。"
             "目标：回应答辩高频质疑——「是不是数据偶然 / 是不是只是 p≫n 样本不足 / 是不是信息增益」。", ""]
    analyze_synthetic(lines)
    analyze_sample_size(lines)
    lines += ["---", "由 `analyze_p2_supplements.py` 自动生成。", ""]
    with open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("写入", MD)


if __name__ == "__main__":
    main()
