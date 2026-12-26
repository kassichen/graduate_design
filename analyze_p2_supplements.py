# -*- coding: utf-8 -*-
"""
P2 补强实验分析：产出图 + 报告
输入:
  benchmark_results/synthetic_planted_results.json           (seed=42)
  benchmark_results/synthetic_planted_multiseed_results.json (seed=123,456)
  benchmark_results/sample_size_results.json                 (样本量对照)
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
SYNMS = os.path.join(OUT_DIR, "synthetic_planted_multiseed_results.json")
SS = os.path.join(OUT_DIR, "sample_size_results.json")
MIT = os.path.join(OUT_DIR, "pca_vs_ftest_results.json")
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


def best_tree_of(rec):
    return best_tree(rec.get("baselines", {}) or {})


def best_linear_of(rec):
    return best_linear(rec.get("baselines", {}) or {})


def rho(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.allclose(x[m], x[m][0]) or np.allclose(y[m], y[m][0]):
        return float("nan")
    try:
        return float(spearmanr(x[m], y[m]).statistic)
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


def mean_std(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), 0.0
    return float(v.mean()), float(v.std(ddof=1))


def ms(vals, nd=4):
    """跨种子 mean ± std（样本标准差 ddof=1；单种子只显示值）"""
    m, s = mean_std(vals)
    if not np.isfinite(m):
        return "—"
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if len(v) == 1:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def _ms(vals, nd=4):
    return ms(vals, nd)


# ---------------- 合成数据（多种子合并） ----------------
def load_synthetic():
    """返回 {regime: {seed: {d: record}}}，自动合并 seed=42 与多种子文件"""
    by = {}
    for fp in (SYN, SYNMS):
        if not os.path.exists(fp):
            continue
        data = json.load(open(fp, encoding="utf-8"))
        for name, v in data.get("regimes", {}).items():
            for r in v.get("records", []):
                if r.get("err"):
                    continue
                by.setdefault(name, {}).setdefault(int(r["seed"]), {})[int(r["d"])] = r
    return by


def analyze_synthetic(lines):
    by = load_synthetic()
    if not by:
        lines.append("> （尚未生成 `synthetic_planted_results.json`）\n")
        return
    regimes = [r for r in ["iid_cls", "corr_cls", "iid_reg", "corr_reg"] if r in by]
    all_seeds = sorted({s for reg in regimes for s in by[reg]})
    n_seeds = len(all_seeds)
    seed_txt = "/".join(str(s) for s in all_seeds)
    n_reg = len(regimes)
    ncol = 2
    nrow = int(np.ceil(n_reg / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 4.2 * nrow))
    axes = np.atleast_1d(axes).ravel()

    lines += ["## 一、可控合成数据 planted-signal 实验", "",
              "严格已知 k=10 个信号特征（其他维度为纯噪声），信号方差恒为 1："
              "分类 y=1[s+ε>0], ε~N(0,1)（贝叶斯最优 ≈0.841）；回归 y=s+ε, ε~N(0,0.5²)（噪声上限 R²=0.8）。"
              "n_train=600, n_test=500；`corr` 为沿特征维 AR(1) ρ=0.8 的相关噪声（贴近基因表达等真实高维表格）。",
              "",
              f"**多种子稳健性**：共 {n_seeds} 个种子（{seed_txt}；seed 42 为初版结果，"
              f"其余见 `synthetic_planted_multiseed_results.json`）。所有数值为跨种子 **mean ± std**"
              "（样本标准差 ddof=1）；曲线为均值，误差棒为 ±1 std。"
              "每个种子均使用同一生成器/划分/维度网格，仅改变随机种子。", ""]

    for i, name in enumerate(regimes):
        seed_map = by[name]
        seeds = sorted(seed_map)
        ds = sorted({d for s in seeds for d in seed_map[s]})

        def col(key_fn, d):
            return [key_fn(seed_map[s][d]) if d in seed_map[s] else np.nan for s in seeds]

        top1 = [col(lambda r: r.get("top1_mass"), d) for d in ds]
        Hn = [col(lambda r: r.get("H_norm"), d) for d in ds]
        effr = [col(lambda r: r.get("eff_ratio"), d) for d in ds]
        tab = [col(lambda r: r.get("TabPFN"), d) for d in ds]
        trees = [col(best_tree_of, d) for d in ds]
        lins = [col(best_linear_of, d) for d in ds]
        metric = "accuracy" if name.endswith("cls") else "r2"
        task_cn = "Accuracy" if metric == "accuracy" else "R²"

        top1_m = [mean_std(v)[0] for v in top1]
        top1_s = [mean_std(v)[1] for v in top1]
        tab_m = [mean_std(v)[0] for v in tab]
        tab_s = [mean_std(v)[1] for v in tab]
        tree_m = [mean_std(v)[0] for v in trees]
        tree_s = [mean_std(v)[1] for v in trees]
        lin_m = [mean_std(v)[0] for v in lins]

        r_top1_seeds = [rho(ds, [seed_map[s][d].get("top1_mass") for d in ds]) for s in seeds]
        r_perf_seeds = [rho(ds, [seed_map[s][d].get("TabPFN") for d in ds]) for s in seeds]
        r_top1 = rho(ds, top1_m)
        r_perf = rho(ds, tab_m)
        overtakes = []
        for s in seeds:
            ov = None
            for d in ds:
                r = seed_map[s][d]
                t, b = r.get("TabPFN"), best_tree_of(r)
                if np.isfinite(t) and np.isfinite(b) and t < b:
                    ov = d
                    break
            overtakes.append(ov)
        ov_txt = "、".join(f"seed{s}={ov if ov is not None else '无'}" for s, ov in zip(seeds, overtakes))
        drop = (1 - top1_m[-1] / top1_m[0]) * 100 if top1_m[0] else np.nan

        rel_std = [mean_std(v)[1] / mean_std(v)[0] * 100 if mean_std(v)[0] else np.nan for v in top1]
        max_rel_std = np.nanmax(rel_std)
        max_rel_d = ds[int(np.nanargmax(rel_std))]
        all_mono = all(np.isclose(x, -1) for x in r_top1_seeds if np.isfinite(x))

        ax = axes[i]
        if n_seeds >= 2:
            ax.errorbar(ds, tab_m, yerr=tab_s, fmt="o-", color="#2b6cb0", lw=2, ms=4,
                        capsize=2, label="TabPFN v2")
            ax.errorbar(ds, tree_m, yerr=tree_s, fmt="s--", color="#c53030", lw=1.6, ms=4,
                        capsize=2, label="最佳树模型 (RF/XGB)")
        else:
            ax.plot(ds, tab_m, "o-", color="#2b6cb0", lw=2, label="TabPFN v2")
            ax.plot(ds, tree_m, "s--", color="#c53030", lw=1.6, label="最佳树模型 (RF/XGB)")
        ax.plot(ds, lin_m, "^:", color="#718096", lw=1.4, label="线性模型")
        ax.set_xscale("log")
        ax.set_xlabel("维度 d（嵌套列子集）")
        ax.set_ylabel(task_cn)
        ax.set_title(f"{REGIME_CN.get(name, name)}\nρ(d,top1)={r_top1:+.2f}, ρ(d,{task_cn})={r_perf:+.2f}",
                     fontsize=10)
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        if n_seeds >= 2:
            ax2.errorbar(ds, top1_m, yerr=top1_s, fmt="D-.", color="#6b46c1", lw=1.5, ms=4,
                         capsize=2, label="top1 权重")
        else:
            ax2.plot(ds, top1_m, "D-.", color="#6b46c1", lw=1.5, ms=4, label="top1 权重")
        ax2.set_ylabel("top1 注意力权重", color="#6b46c1")
        ax2.tick_params(axis="y", colors="#6b46c1")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best", framealpha=0.9)

        lines += [f"### {REGIME_CN.get(name, name)}", "",
                  f"- **top1 随 d 的 Spearman ρ（逐种子）**：{' / '.join(fmt(x, 3) for x in r_top1_seeds)}；"
                  f"均值 {ms(r_top1_seeds, 3)}",
                  f"- TabPFN {task_cn} 随 d 的 ρ（逐种子）：{' / '.join(fmt(x, 3) for x in r_perf_seeds)}；"
                  f"均值 {ms(r_perf_seeds, 3)}",
                  f"- top1：{ms(top1[0], 4)} → {ms(top1[-1], 4)}（均值降幅 {fmt(drop, 1)}%）",
                  f"- TabPFN {task_cn}：{ms(tab[0], 4)} → {ms(tab[-1], 4)}；"
                  f"最佳树：{ms(trees[0], 4)} → {ms(trees[-1], 4)}",
                  f"- 被树模型反超的首个维度点：{ov_txt}",
                  f"- 跨种子稳定性：各 d 上 top1 的跨种子相对标准差最大 {fmt(max_rel_std, 1)}%（d={max_rel_d}）；"
                  f"top1 曲线在{'全部' if all_mono else '多数'}种子下严格单调下降",
                  ""]

        hdr = "| d | C | top1 | H_norm | eff_ratio | TabPFN | 最佳树 | 线性 |" + (" ECE |" if metric == "accuracy" else "")
        sep = "|---|---|---|---|---|---|---|---|" + ("---|" if metric == "accuracy" else "")
        lines += [hdr, sep]
        for j, d in enumerate(ds):
            row = (f"| {d} | {seed_map[seeds[0]][d].get('C', '—')} | {ms(top1[j], 4)} | {ms(Hn[j], 4)} | "
                   f"{ms(effr[j], 4)} | {ms(tab[j], 4)} | {ms(trees[j], 4)} | {fmt(lin_m[j], 4)} |")
            if metric == "accuracy":
                ece = [seed_map[s][d].get("ECE") if d in seed_map[s] else np.nan for s in seeds]
                row += f" {ms(ece, 4)} |"
            lines.append(row)
        lines.append("")

    for j in range(n_reg, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "synthetic_planted_curves.png"), bbox_inches="tight")
    plt.close(fig)
    lines += ["![synthetic_planted_curves](synthetic_planted_curves.png)", ""]

    # ---------- ECE 小节（仅分类；回归无类别概率） ----------
    cls_regs = [r for r in regimes if r.endswith("cls")]
    if cls_regs:
        lines += ["### ECE 校准随维度恶化（JSON 已记录、此前报告漏掉）", "",
                  "ECE（Expected Calibration Error，10 个等宽概率箱）= Σ (n_b/N)·|avg_conf_b − acc_b|；"
                  "同时给出 NLL（负对数似然）。ECE 越低校准越好；它是**排序无关**的置信度校准指标，"
                  "可补充 top1 仅描述注意力集中度的不足。回归 regime 无类别概率，故无 ECE。",
                  "原始 JSON（seed=42）中的 ECE 端点为 iid_cls 0.0527→0.3650、corr_cls 0.0515→0.2516；"
                  "下表为 3 种子 mean ± std。", ""]
        ds_all = sorted({d for r in cls_regs for s in by[r] for d in by[r][s]})
        hdr = "| d | " + " | ".join(f"{r} ECE" for r in cls_regs) + " | " + " | ".join(f"{r} NLL" for r in cls_regs) + " |"
        sep = "|---|" + "---|" * (2 * len(cls_regs))
        lines += [hdr, sep]
        ece_series = {r: [] for r in cls_regs}
        for d in ds_all:
            cells = []
            for r in cls_regs:
                seeds_r = sorted(by[r])
                vals = [by[r][s][d].get("ECE") if d in by[r][s] else np.nan for s in seeds_r]
                ece_series[r].append(mean_std(vals)[0])
                cells.append(ms(vals, 4))
            for r in cls_regs:
                seeds_r = sorted(by[r])
                vals = [by[r][s][d].get("NLL") if d in by[r][s] else np.nan for s in seeds_r]
                cells.append(ms(vals, 4))
            lines.append(f"| {d} | " + " | ".join(cells) + " |")
        lines.append("")
        for r in cls_regs:
            seeds_r = sorted(by[r])
            ds_r = sorted({d for s in seeds_r for d in by[r][s]})
            y = np.asarray(ece_series[r], dtype=float)
            r_seeds = [rho(ds_r, [by[r][s][d].get("ECE") for d in ds_r]) for s in seeds_r]
            lo = [j for j, d in enumerate(ds_r) if d <= 1000]
            hi = [j for j, d in enumerate(ds_r) if d >= 1000]
            r_lo = rho([ds_r[j] for j in lo], [y[j] for j in lo])
            r_hi = rho([ds_r[j] for j in hi], [y[j] for j in hi])
            diffs = np.diff(y)
            n_up, n_dn = int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())
            first_big = next((ds_r[j] for j in range(len(ds_r)) if y[j] > 0.1), None)
            lines.append(
                f"- **{r}**：ECE {fmt(y[0], 4)} → {fmt(y[-1], 4)}（d=50→{ds_r[-1]}，"
                f"×{fmt(y[-1] / y[0], 1) if y[0] else '—'}）；"
                f"整体 Spearman ρ(d, ECE) 逐种子 {' / '.join(fmt(x, 3) for x in r_seeds)}，均值 {ms(r_seeds, 3)}；"
                f"前段 d≤1000 ρ={fmt(r_lo, 2)}（基本平稳），d≥1000 ρ={fmt(r_hi, 2)}；"
                f"全段 {n_up} 升 / {n_dn} 降（非严格单调），首次 >0.1 出现在 d={first_big}。")
        lines += ["",
                  "**解读**：两个分类 regime 上 ECE 均在 d≤1000 时平稳（≈0.04–0.05，校准良好），"
                  "自 d=2000 起抬升（0.075–0.109），d≥5000 急剧恶化（0.19–0.30，d=10000 达 0.26–0.35），"
                  "与 top1 下降、H_norm 上升的临界维度一致；配合 NLL 同向上升，"
                  "说明高维下 TabPFN 不仅「注意力摊平」，输出置信度也系统性失准（过度自信）。"
                  "趋势并非严格逐点单调（d≤1000 有 1–2 处小幅回落），但整体 ρ≈0.74–0.89 且 d≥1000 段 ρ=1.00，跨种子稳定。", ""]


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
              "固定 d、固定测试集（同一批 500 个样本），只增大 n_train ∈ {300, 600, 1500, 2000, 2500}"
              "（d=10000 为 {300, 600}）；另含 d=50 低维参照。"
              "若 top1 随 n_train 基本不变而性能随 n 变化，则样本量不是失焦的因。", "",
              "> **口径说明（重要，防误读）**：",
              "> - **d=10000 只有 n=300/600 两个点**（24GB 显存上限：n=1500 已超显存，n=3000 溢出共享显存），"
              "**只能作点估计，不能当作随 n 的趋势**；Gisette 原始仅 5000 维，其 d=5000 行同理只有 {300, 600} 两点。",
              "> - 以下结论的准确表述是「**增大样本量不能把注意力集中度（top1）恢复到低维水平**」，"
              "而不是「top1 完全不受 n 影响」：如 Gisette d=500 上 top1 从 0.1487→0.1844（+24%），"
              "但同期 Accuracy 从 0.888→0.940（+5.2pp）——**n 对 top1 的影响远小于对性能的影响**。", ""]

    for k, (ds, drec) in enumerate(datasets.items()):
        task = drec.get("task", "class")
        metric_cn = "Accuracy" if task == "class" else "R²"
        seed = list(drec.get("seeds", {}).keys())[0]
        recs = drec["seeds"][seed]
        ds_cn = DS_CN.get(ds, ds)
        dims = sorted({r["d"] for r in recs})
        lines += [f"### {ds_cn}", "",
                  "| d | n_train | n_test | top1 | H_norm | TabPFN | 最佳树 | 线性 |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(recs, key=lambda r: (r["d"], r["n_train"])):
            lines.append(f"| {r['d']} | {r['n_train']} | {r.get('n_test', '—')} | {fmt(r.get('top1_mass'), 4)} | "
                         f"{fmt(r.get('H_norm'), 4)} | {fmt(r.get('TabPFN'), 4)} | "
                         f"{fmt(best_tree(r.get('baselines', {})), 4)} | {fmt(best_linear(r.get('baselines', {})), 4)} |")
        lines.append("")

        for dval in dims:
            sub = sorted([r for r in recs if r["d"] == dval], key=lambda r: r["n_train"])
            ns = [r["n_train"] for r in sub]
            t1 = [r.get("top1_mass", np.nan) for r in sub]
            pf = [r.get("TabPFN", np.nan) for r in sub]
            bt = [best_tree(r.get("baselines", {})) for r in sub]
            t1_chg = (t1[-1] - t1[0]) / t1[0] * 100 if np.isfinite(t1[0]) and t1[0] else np.nan
            s = (f"- d={dval}: top1 {fmt(t1[0], 4)}→{fmt(t1[-1], 4)}（n {ns[0]}→{ns[-1]}，变化 "
                 f"{fmt(t1_chg, 1)}%）；TabPFN {metric_cn} {fmt(pf[0], 4)}→{fmt(pf[-1], 4)}；"
                 f"最佳树 {fmt(bt[0], 4)}→{fmt(bt[-1], 4)}")
            if len(sub) <= 2:
                s += "  ← 仅 2 个 n 点（受 24GB 显存上限限制），**不作趋势解读**"
            if ds == "gisette" and dval == 500 and len(sub) >= 2:
                pp = (pf[-1] - pf[0]) * 100
                s += (f"  ← 限定：top1 +{fmt(t1_chg, 1)}% vs Accuracy {fmt(pp, 1)}pp；"
                      "n 对 top1 的影响远小于对性能的影响（不能写成 top1 完全不受 n 影响）")
            lines.append(s)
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


# ---------------- 缓解对照：特征选择 / PCA ----------------
METHODS = ["full", "ftest_500", "pca_500", "rand_500"]
METHOD_CN = {"full": "全维", "ftest_500": "F-test top-500", "pca_500": "PCA-500", "rand_500": "随机 500"}
COLORS = {"full": "#a0aec0", "ftest_500": "#2b6cb0", "pca_500": "#2f855a", "rand_500": "#c05621"}


def analyze_mitigation(lines):
    if not os.path.exists(MIT):
        return
    data = json.load(open(MIT, encoding="utf-8"))
    ref = {}
    scan_fp = os.path.join(OUT_DIR, "attention_dilution_results.json")
    if os.path.exists(scan_fp):
        try:
            sd = json.load(open(scan_fp, encoding="utf-8"))
            for x in sd["datasets"]["age_archs4"]["records"]:
                a = x.get("attention", {}).get("all", {})
                ref[int(x["d"])] = (x.get("TabPFN"), a.get("top1_mass"), a.get("H_norm"))
        except Exception:
            ref = {}

    lines += ["## 三、缓解对照：特征选择 / PCA-500 能否补回失焦损失", "",
              "问题：如果失焦由「维度稀释」驱动，把输入压到 500 维（F-test top-500 / PCA-500 / 随机 500）"
              "应能回升 top1 与性能；若选择特征也无法恢复，则损失不是单纯维度数量。"
              "协议与维度扫描一致：`age_archs4`，n_train=600，n_test=200，seed=42；"
              "F-test 只在训练集上计算（无泄漏）；PCA 训练集拟合、测试集投影；随机 500 重复 5 次取 mean ± std。"
              "来源：`pca_vs_ftest_results.json`。", ""]

    ds_items = list(data.get("datasets", {}).items())
    n_rows = sum(len(v["dims"]) for _, v in ds_items)
    fig, axes = plt.subplots(max(n_rows, 1), 3, figsize=(13.5, 3.9 * max(n_rows, 1)), squeeze=False)
    row = 0
    for ds, drec in ds_items:
        for dk in sorted(drec["dims"].keys(), key=lambda x: int(x)):
            recs = drec["dims"][dk]
            lines += [f"### {DS_CN.get(ds, ds)} · d={dk}", "",
                      "| 方法 | 输入维度 | R² | top1 | H_norm | eff_ratio | 耗时(s) |", "|---|---|---|---|---|---|---|"]
            agg = {}
            for m in METHODS:
                sub = [r for r in recs if r.get("method") == m]
                if not sub:
                    continue
                agg[m] = {k: [r.get(k) for r in sub] for k in ("R2", "top1_mass", "H_norm", "eff_ratio")}
                tmean = float(np.mean([r.get("time", np.nan) for r in sub]))
                lines.append(f"| {METHOD_CN[m]} | {sub[0].get('d_used', '—')} | {_ms(agg[m]['R2'])} | "
                             f"{_ms(agg[m]['top1_mass'], 5)} | {_ms(agg[m]['H_norm'])} | "
                             f"{_ms(agg[m]['eff_ratio'])} | {tmean:.1f} |")
            lines.append("")

            def mm(m, k):
                return mean_std(agg.get(m, {}).get(k, []))[0]

            lines.append(
                f"- **d={dk} 数值**：全维 R²={fmt(mm('full', 'R2'), 4)}、top1={fmt(mm('full', 'top1_mass'), 5)}；"
                f"F-test-500 R²={fmt(mm('ftest_500', 'R2'), 4)}、top1={fmt(mm('ftest_500', 'top1_mass'), 5)}；"
                f"PCA-500 R²={fmt(mm('pca_500', 'R2'), 4)}、top1={fmt(mm('pca_500', 'top1_mass'), 5)}；"
                f"随机-500 R²={_ms(agg.get('rand_500', {}).get('R2', []), 4)}、"
                f"top1={_ms(agg.get('rand_500', {}).get('top1_mass', []), 5)}。")
            # 相对全维的变化
            ch = []
            for m in ("ftest_500", "pca_500", "rand_500"):
                t0, t1 = mm("full", "top1_mass"), mm(m, "top1_mass")
                r0, r1 = mm("full", "R2"), mm(m, "R2")
                if np.isfinite(t0) and np.isfinite(t1) and np.isfinite(r0) and np.isfinite(r1):
                    ch.append(f"{METHOD_CN[m]}：top1 {t1 - t0:+.5f}（{t1 / t0 * 100 - 100:+.0f}%），"
                              f"R² {r1 - r0:+.4f}")
            if ch:
                lines.append("- **相对全维**：" + "；".join(ch) + "。")
            if ref:
                ref_txt = "、".join(f"d={k}: top1={fmt(v[1], 4)}/R²={fmt(v[0], 4)}"
                                    for k, v in sorted(ref.items()) if k in (500, 1000, 2000, 5000, 10000))
                lines.append(f"- 原维度扫描参照（同一协议）：{ref_txt}。")
            lines.append("")

            for j, (key, cn) in enumerate((("R2", "TabPFN R²"), ("top1_mass", "top1 权重"), ("H_norm", "H_norm"))):
                ax = axes[row, j]
                means, errs, cols = [], [], []
                for m in METHODS:
                    v = np.asarray([x for x in agg.get(m, {}).get(key, []) if x is not None and np.isfinite(x)], dtype=float)
                    means.append(v.mean() if len(v) else np.nan)
                    errs.append(v.std(ddof=1) if len(v) > 1 else 0.0)
                    cols.append(COLORS[m])
                ax.bar(range(len(METHODS)), means, yerr=errs, capsize=3, color=cols, alpha=0.88)
                ax.set_xticks(range(len(METHODS)))
                ax.set_xticklabels([METHOD_CN[m] for m in METHODS], fontsize=8, rotation=12)
                ax.set_title(f"{DS_CN.get(ds, ds)} · d={dk} · {cn}", fontsize=9.5)
                ax.grid(axis="y", alpha=0.25)
                for xi, v in enumerate(means):
                    if np.isfinite(v):
                        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
                ylo, yhi = ax.get_ylim()
                ax.set_ylim(ylo, yhi + max(0.02, 0.12 * (yhi - ylo)))
            row += 1

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pca_vs_ftest.png"), bbox_inches="tight")
    plt.close(fig)
    lines += ["![pca_vs_ftest](pca_vs_ftest.png)", "",
              "**结论（三点）**", "",
              "1. **注意力集中度可由降维恢复**：把输入从 2000/5000 维压到 500 维后，top1 从 0.126 / 0.103 回升到 0.187–0.200"
              "（+50%～+94%），H_norm 从 0.835 / 0.854 回落到 0.76–0.79，基本回到原维度扫描 d=500 的水平（top1≈0.182）。"
              "且 F-test / PCA / 随机 500 三条路径的 top1 几乎一致（差 <0.015）：top1 主要由「喂进模型的维度数量」决定，"
              "选出的特征是否「更好」对 top1 影响很小。",
              "2. **性能没有同步稳定恢复**：d=2000 时 F-test-500（R²=0.1505）与随机-500（0.1426±0.0381）≈ 或略优于全维（0.1394），"
              "而 PCA-500 明显掉点（0.0607）；d=5000 时随机-500 最高（0.1435±0.0280），F-test-500（0.0990）与 PCA-500（0.0836）"
              "均低于全维（0.1166）。可能原因：n_train=600 下 F-test 从 2000/5000 维里选 500 维存在较大的选择方差；"
              "PCA 主成分把单特征信号混合，破坏了 TabPFN 逐特征处理有效的结构（即使 EVR>99.9%）。",
              "3. **对答辩口径的含义**：可作为建设性的「缓解路径」证据——把输入维度控制在 ~500 维可让注意力重新集中；"
              "但「注意力恢复 ≠ 性能等比例恢复」，且在本数据上「选特征（F-test）」并不优于「随机降维」，PCA 更差。"
              "因此结论应表述为「降维可以恢复注意力集中度，性能收益不确定；失焦是重要但非唯一的机制」，"
              "不要写成「特征选择就能解决高维退化」。", ""]


def main():
    lines = ["# 补强实验报告：可控合成数据验证 & 样本量混淆排除", "",
             "对应《可补强实验建议》中的 ① 合成数据 planted-signal 与 ② 样本量混淆排除。"
             "目标：回应答辩高频质疑——「是不是数据偶然 / 是不是只是 p≫n 样本不足 / 是不是信息增益」。", ""]
    analyze_synthetic(lines)
    analyze_sample_size(lines)
    analyze_mitigation(lines)
    lines += ["---", "由 `analyze_p2_supplements.py` 自动生成。", ""]
    with open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("写入", MD)


if __name__ == "__main__":
    main()
