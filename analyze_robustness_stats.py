# -*- coding: utf-8 -*-
"""
P1 统计补充：多重比较校正 + Wilcoxon 精确检验 + bootstrap 95% CI + 逐种子原始值

背景
----
`analyze_robustness.py` 对 3 数据集 × 约 7 个假设做单样本一侧 t 检验（n = 5 个种子），
未做多重比较校正、未报告置信区间，也未给出逐种子原始值。答辩场景下这三点最容易被追问：
  - p 值做过校正吗？（21 个检验，α=0.05 下期望假阳性 ≈ 1 个）
  - 5 个种子下 t 检验的置信区间有多宽？
  - 结论是不是被个别种子带出来的？

本脚本不修改 `robustness_multiseed_results.json` 与另一会话的 `analyze_robustness.py`，
只读取同一份结果 JSON，输出独立的《稳健性统计补充_多重校正与CI.md》与
`robustness_stats_summary.json`。

检验族（与 analyze_robustness.py 一致，另加 2 个辅助检验）：
  1. scan_top1      : 每种子 Spearman ρ(d, top1) < 0          （维度↑→top1↓）
  2. scan_entropy   : 每种子 Spearman ρ(d, H_norm) > 0        （维度↑→归一化熵↑，辅助）
  3. scan_overtake  : 最高维 TabPFN − max(RF,XGB) < 0        （被树模型反超）
  4. noise_top1     : 每种子 Spearman ρ(d_noise, top1) < 0    （纯噪声↑→top1↓）
  5. noise_overtake : 最大噪声 TabPFN − max(RF,XGB) < 0      （纯噪声下被反超）
  6. temp_loss@d    : τ=1 − τ=2 > 0                          （加剧失焦致损，每个 d 一条）
  7. temp_amp       : (高维损失 − 低维损失) > 0               （失焦致损随维度放大）
  8. temp_dose      : 跨 (d, τ) 的 top1_mass 与性能 Spearman ρ > 0（剂量-响应，辅助）

统计量
  - mean ± std（ddof=1）
  - 单样本一侧 t 检验 p（方向与假设一致）
  - Wilcoxon 符号秩精确一侧 p（n=5 时一侧最小 p=0.03125，双侧最小 0.0625，双侧不可能 <0.05）
  - 均值的 bootstrap 95% CI（10,000 次有放回重采样，百分位法）
  - Holm-Bonferroni 校正 p（对全部主检验一起校正，Family-wise 0.05）
  - 逐种子原始值表（附录）

用法:
  python analyze_robustness_stats.py
  python analyze_robustness_stats.py --input robustness_multiseed_results.json --out 稳健性统计补充_多重校正与CI.md
"""
import os
import json
import argparse
import numpy as np
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

OUT_DIR = r"D:\graduation_project\benchmark_results"
RES = os.path.join(OUT_DIR, "robustness_multiseed_results.json")
B = 10000
RNG_SEED = 20261226


# ---------------- 工具 ----------------
def best_tree(base):
    vals = [base.get(k) for k in ("RandomForest", "XGBoost")
            if isinstance(base.get(k), (int, float))]
    return max(vals) if vals else np.nan


def sig_tag(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def bh_holm(pvals):
    """Holm-Bonferroni 校正，返回与输入同序的校正后 p"""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def bootstrap_ci_mean(arr, B=B, seed=RNG_SEED, alpha=0.05):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan)
    rng = np.random.RandomState(seed)
    means = arr[rng.randint(0, len(arr), size=(B, len(arr)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def run_tests_one_sample(vals, direction):
    """vals: 每种子一个统计量; direction: 'less' 或 'greater' (备择假设)"""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    n = len(v)
    if n == 0:
        return dict(n=0, mean=np.nan, std=np.nan, ci=(np.nan, np.nan),
                    p_t=np.nan, p_w=np.nan, p_eff=np.nan, degenerate=True)
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if n > 1 else np.nan
    ci = bootstrap_ci_mean(v)
    degenerate = False
    if n < 3:
        p_t, p_w = np.nan, np.nan
    elif np.allclose(v, v[0]):
        # 统计量跨种子全等（如 Spearman ρ 饱和在 ±1 或 0）：t/Wilcoxon 无定义，
        # 改用精确符号检验：若全部落在假设方向一侧，p = 0.5^n（n=5 时 0.03125）
        degenerate = True
        on_side = (v[0] < 0) if direction == "less" else (v[0] > 0)
        p_t, p_w = np.nan, (0.5 ** n if on_side else 1.0)
    else:
        p_t = float(ttest_1samp(v, 0.0, alternative=direction).pvalue)
        try:
            p_w = float(wilcoxon(v, alternative=direction, method="exact").pvalue)
        except Exception:
            p_w = np.nan
    p_eff = p_t if (p_t is not None and np.isfinite(p_t)) else p_w
    return dict(n=n, mean=mean, std=std, ci=ci, p_t=p_t, p_w=p_w,
                p_eff=p_eff, degenerate=degenerate, raw=[float(x) for x in v])


# ---------------- 主流程 ----------------
def collect(runs):
    """返回 tests 列表: 每条 {key, family, conclusion, ds, stat, direction, vals(逐种子)}"""
    seeds = sorted(runs.keys(), key=int)
    datasets = sorted({ds for s in seeds for ds in runs[s].keys()})
    tests = []
    aux_keys = {"scan_entropy", "temp_dose"}

    for ds in datasets:
        sd = [s for s in seeds if ds in runs[s]]  # 处理种子未跑完的情况
        if len(sd) < 2:
            continue

        def add(key, conclusion, stat, direction, vals, note=""):
            tests.append(dict(key=key, family=key.split("@")[0], conclusion=conclusion, ds=ds,
                              stat=stat, direction=direction, vals=vals, note=note,
                              is_aux=(key.split("@")[0] in aux_keys)))

        # 1. 维度扫描：top1 随维度单调下降
        vals = []
        for s in sd:
            rec = runs[s][ds]["scan"]
            xs = [r["d"] for r in rec]
            ys = [r["top1_mass"] for r in rec]
            try:
                vals.append(float(spearmanr(xs, ys).statistic))
            except Exception:
                vals.append(np.nan)
        add("scan_top1", "维度↑ → top1↓（失焦单调性）", "Spearman ρ", "less", vals)

        # 2. 维度扫描：H_norm 随维度单调上升（辅助）
        vals_h = []
        for s in sd:
            rec = runs[s][ds]["scan"]
            xs = [r["d"] for r in rec]
            ys = [r["H_norm"] for r in rec]
            try:
                vals_h.append(float(spearmanr(xs, ys).statistic))
            except Exception:
                vals_h.append(np.nan)
        add("scan_entropy", "维度↑ → H_norm↑（辅助）", "Spearman ρ", "greater", vals_h)

        # 3. 维度扫描：最高维被树模型反超
        vals = []
        for s in sd:
            r = runs[s][ds]["scan"][-1]
            vals.append(float(r["TabPFN"]) - best_tree(r.get("baselines", {})))
        add("scan_overtake", "最高维被最佳树模型反超", "Δ(TabPFN−树)", "less", vals)

        # 4. 纯噪声：top1 随噪声维度单调下降
        vals = []
        for s in sd:
            rec = runs[s][ds]["noise"]
            xs = [r["d_noise"] for r in rec]
            ys = [r["top1_mass"] for r in rec]
            try:
                vals.append(float(spearmanr(xs, ys).statistic))
            except Exception:
                vals.append(np.nan)
        add("noise_top1", "纯噪声↑ → top1↓（机制净效应）", "Spearman ρ", "less", vals)

        # 5. 纯噪声：最大噪声点被树模型反超
        vals = []
        for s in sd:
            r = runs[s][ds]["noise"][-1]
            vals.append(float(r["TabPFN"]) - best_tree(r.get("baselines", {})))
        add("noise_overtake", "纯噪声最大点被树模型反超", "Δ(TabPFN−树)", "less", vals)

        # 6. 温度干预：τ=2 相对 τ=1 的失焦致损（每个 d 一条）
        n_d = len(runs[sd[0]][ds]["temp"])
        for di in range(n_d):
            dval = runs[sd[0]][ds]["temp"][di]["d"]
            vals = []
            for s in sd:
                ts = {t["tau"]: t["TabPFN"] for t in runs[s][ds]["temp"][di]["taus"]}
                vals.append(float(ts[1.0]) - float(ts[2.0]))
            add(f"temp_loss@{dval}", f"加剧失焦致损 d={dval}", "Δ(τ1−τ2)", "greater", vals)

        # 7. 失焦致损随维度放大：高维损失 − 低维损失
        vals = []
        for s in sd:
            tlo = {t["tau"]: t["TabPFN"] for t in runs[s][ds]["temp"][0]["taus"]}
            thi = {t["tau"]: t["TabPFN"] for t in runs[s][ds]["temp"][-1]["taus"]}
            vals.append((float(thi[1.0]) - float(thi[2.0])) - (float(tlo[1.0]) - float(tlo[2.0])))
        add("temp_amp", "失焦致损随维度放大", "Δ(高维−低维)", "greater", vals)

        # 8. 剂量-响应：跨 (d, τ) 的 top1 与性能 Spearman ρ（辅助）
        vals = []
        for s in sd:
            xs, ys = [], []
            for drec in runs[s][ds]["temp"]:
                for t in drec["taus"]:
                    xs.append(t["top1_mass"])
                    ys.append(t["TabPFN"])
            try:
                vals.append(float(spearmanr(xs, ys).statistic))
            except Exception:
                vals.append(np.nan)
        add("temp_dose", "跨温度 top1-性能正相关（辅助）", "Spearman ρ", "greater", vals)

    return tests


def build_report(data, tests, out_md):
    runs = data["runs"]
    seeds = sorted(runs.keys(), key=int)
    n_seed = len(seeds)
    lines = ["# 多随机种子稳健性统计补充：多重比较校正 · Wilcoxon 精确检验 · 置信区间", "",
             f"数据源：`robustness_multiseed_results.json`（{n_seed} 个种子：{', '.join(seeds)}）。",
             "本文件与《多随机种子稳健性检验报告.md》互为补充：主报告给出误差棒与单样本 t 检验，"
             "本文进一步给出 **Holm-Bonferroni 多重校正 p、Wilcoxon 符号秩精确检验 p、均值的 bootstrap 95% CI、逐种子原始值**。", "",
             "方法说明：", "",
             f"- 每个检验族的 n = {n_seed}（每种子的标量统计量），单样本一侧 t 检验（方向与假设一致），"
             f"bootstrap 均值 95% CI 由 {B:,} 次有放回重采样得到（百分位法，仅描述均值抽样波动）。",
             "- Wilcoxon 符号秩精确检验：n=5 时一侧最小可能 p=0.03125、双侧最小 0.0625——因此 **n=5 时不可能得到双侧 p<0.05**，"
             "本文均用与假设方向一致的一侧检验，并同时报告 Holms 校正后的 p。",
             "- Holm 校正对**全部主检验**（下方带 `*` 的表格行，含 3 个数据集）统一做 family-wise 0.05 校正；"
             "辅助检验（标 `aux`）不参与校正，仅作参考。",
             "- † 标记：该统计量跨种子全等（如 Spearman ρ 饱和在 ±1 或 0），t 检验与 Wilcoxon 无定义，"
             "改用精确符号检验 p=0.5^n（n=5 → 0.03125），显著性列与 Holm 校正使用该 p。", "",
             "## 一、主检验结果（含 Holm 校正）", "",
             "| 结论 | 数据集 | 统计量 | mean ± std | 95% CI（bootstrap） | t 检验 p | Wilcoxon 精确 p | Holm 校正 p | 显著性 |",
             "|---|---|---|---|---|---|---|---|---|"]

    # Holm 只对主检验做
    for t in tests:
        t["result"] = run_tests_one_sample(t["vals"], t["direction"])
    main_idx = [i for i, t in enumerate(tests) if not t["is_aux"]]
    p_list = [t["result"]["p_eff"] for t in tests]   # 退化情形用精确符号检验 p 替代
    # 对 nan 处理：用 1.0 代替参与排序（保持最不显著）
    p_for_holm = np.array([(p if (p is not None and np.isfinite(p)) else 1.0) for p in p_list])
    adj_all = np.ones(len(tests))
    if main_idx:
        adj_main = bh_holm(p_for_holm[main_idx])
        for k, i in enumerate(main_idx):
            adj_all[i] = adj_main[k]

    for i, t in enumerate(tests):
        res = t["result"]
        t["p_holm"] = float(adj_all[i]) if not t["is_aux"] else np.nan
        ci = res["ci"]
        mark = "aux" if t["is_aux"] else "—"
        fmt = lambda x, nd=3: ("—" if (x is None or not np.isfinite(x)) else f"{x:.{nd}f}")
        lines.append(
            f"| {t['conclusion']} | {t['ds']} | {t['stat']} | "
            f"{fmt(res['mean'], 4)} ± {fmt(res['std'], 4)} | "
            f"[{fmt(ci[0], 4)}, {fmt(ci[1], 4)}] | "
            f"{fmt(res['p_t'])} | {fmt(res['p_w'])} | "
            f"{('—' if t['is_aux'] else fmt(t['p_holm']))} | {sig_tag(res['p_eff'])}{('†' if res['degenerate'] else '')} {mark} |")

    # 汇总：通过 Holm 的检验数
    n_main = len(main_idx)
    n_holm_sig = sum(1 for i in main_idx if np.isfinite(adj_all[i]) and adj_all[i] < 0.05)
    n_raw_sig = sum(1 for i in main_idx if tests[i]["result"]["p_eff"] is not None and np.isfinite(tests[i]["result"]["p_eff"]) and tests[i]["result"]["p_eff"] < 0.05)
    lines += ["", f"**汇总**：主检验 {n_main} 个，未校正 t 检验 p<0.05 的有 {n_raw_sig} 个；"
                  f"Holm 校正后仍 <0.05 的有 **{n_holm_sig}** 个。", "",
              "> 解读提醒：n=5 个种子的功效有限，未通过校正 ≠ 结论不成立，只说明「5 个种子的证据还不足以在"
              "多重比较下达到严格显著」。答辩时应以「效应量（mean ± std、CI）+ 逐种子一致性（附录原始值）」为主、p 值为辅，"
              "若需更强显著性应把种子数扩到 10–20。", ""]

    # 自动提示：精简网格末端点与全量网格结论不一致的数据集
    notes = []
    for t in tests:
        if t["key"] in ("scan_overtake", "noise_overtake"):
            m = t["result"]["mean"]
            if m is not None and np.isfinite(m) and m > 0:
                notes.append(f"- **{t['ds']}** 的「{t['conclusion']}」在 P1 精简网格末端点 Δ = {m:+.4f}，"
                             "TabPFN 并未低于最佳树模型；全量网格中该数据集的反超出现在更靠后的维度点"
                             "（扫描 d=10000 / 噪声 d_noise=9900），P1 精简网格未覆盖。该结论应以全量网格为准，"
                             "或在 P1 网格补测末端点。")
    if notes:
        lines += ["", "**⚠ 网格点一致性提示**：", ""] + notes + [""]

    # ---------- 附录：逐种子原始值 ----------
    lines += ["## 二、附录：逐种子原始值（排除「被个别种子带出」）", "",
              "| 结论 | 数据集 | " + " | ".join(f"seed {s}" for s in seeds) + " |",
              "|---|---|" + "|".join(["---"] * len(seeds)) + "|"]
    # 按 key 逐种子对齐 seeds 顺序（从 runs 现场重算，避免顺序错位）
    for t in tests:
        # 现场重算逐种子值，避免顺序错位
        family, _, arg = t["key"].partition("@")
        ds = t["ds"]
        per_seed = []
        for s in seeds:
            v = np.nan
            try:
                if family == "scan_top1":
                    rec = runs[s][ds]["scan"]
                    v = spearmanr([r["d"] for r in rec], [r["top1_mass"] for r in rec]).statistic
                elif family == "scan_entropy":
                    rec = runs[s][ds]["scan"]
                    v = spearmanr([r["d"] for r in rec], [r["H_norm"] for r in rec]).statistic
                elif family == "scan_overtake":
                    r = runs[s][ds]["scan"][-1]
                    v = float(r["TabPFN"]) - best_tree(r.get("baselines", {}))
                elif family == "noise_top1":
                    rec = runs[s][ds]["noise"]
                    v = spearmanr([r["d_noise"] for r in rec], [r["top1_mass"] for r in rec]).statistic
                elif family == "noise_overtake":
                    r = runs[s][ds]["noise"][-1]
                    v = float(r["TabPFN"]) - best_tree(r.get("baselines", {}))
                elif family == "temp_loss":
                    dv = float(arg)
                    rec = next(r for r in runs[s][ds]["temp"] if float(r["d"]) == dv)
                    ts = {tt["tau"]: tt["TabPFN"] for tt in rec["taus"]}
                    v = float(ts[1.0]) - float(ts[2.0])
                elif family == "temp_amp":
                    tlo = {tt["tau"]: tt["TabPFN"] for tt in runs[s][ds]["temp"][0]["taus"]}
                    thi = {tt["tau"]: tt["TabPFN"] for tt in runs[s][ds]["temp"][-1]["taus"]}
                    v = (float(thi[1.0]) - float(thi[2.0])) - (float(tlo[1.0]) - float(tlo[2.0]))
                elif family == "temp_dose":
                    xs, ys = [], []
                    for drec in runs[s][ds]["temp"]:
                        for tt in drec["taus"]:
                            xs.append(tt["top1_mass"])
                            ys.append(tt["TabPFN"])
                    v = spearmanr(xs, ys).statistic
            except Exception:
                v = np.nan
            per_seed.append(v)
        lines.append(f"| {t['conclusion']} | {ds} | " +
                     " | ".join("—" if not np.isfinite(x) else f"{x:.4f}" for x in per_seed) + " |")

    lines += ["", "---", f"由 `analyze_robustness_stats.py` 自动生成；重采样种子 {RNG_SEED}，B={B:,}。", ""]

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 同时保存机器可读汇总
    summary = {"n_seeds": n_seed, "seeds": seeds, "B": B, "n_main": n_main,
               "n_raw_sig": n_raw_sig, "n_holm_sig": n_holm_sig, "tests": []}
    for t in tests:
        r = t["result"]
        summary["tests"].append({
            "key": t["key"], "ds": t["ds"], "conclusion": t["conclusion"], "stat": t["stat"],
            "direction": t["direction"], "is_aux": t["is_aux"], "n": r["n"],
            "mean": r["mean"], "std": r["std"], "ci95": list(r["ci"]),
            "p_t": r["p_t"], "p_wilcoxon": r["p_w"], "p_holm": (None if t["is_aux"] else t["p_holm"]),
            "raw": r["raw"],
        })
    with open(os.path.join(OUT_DIR, "robustness_stats_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=RES)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "稳健性统计补充_多重校正与CI.md"))
    args = ap.parse_args()
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    tests = collect(data["runs"])
    build_report(data, tests, args.out)
    runs = data["runs"]
    print(f"种子数: {sorted(runs.keys(), key=int)} -> 写入 {args.out}")


if __name__ == "__main__":
    main()
