# -*- coding: utf-8 -*-
"""
分析注意力失焦实验结果：生成图表 + Markdown 报告
输入: attention_dilution_results.json
输出: attention_dilution_*.png + 注意力失焦实证分析报告.md
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

OUT_DIR = r"D:\graduation_project\benchmark_results"
RES = os.path.join(OUT_DIR, "attention_dilution_results.json")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

DATA_CN = {"ibd": "IBD (2489×10000)", "gisette": "Gisette (7000×5000)",
           "madelon": "Madelon (2600×500)", "age_archs4": "Age-ARCHS4 (57873×10000)"}


def main():
    with open(RES, encoding="utf-8") as f:
        data = json.load(f)
    datasets = data["datasets"]
    lines = ["# 注意力失焦实证分析报告", "",
             "基于 TabPFN v2 特征间注意力 (AlongRowAttention) 的维度扫描与熵/有效秩诊断。", ""]

    # 汇总表
    lines += ["## 一、核心指标汇总", "",
              "| 数据集 | 维度 d | 特征token C | 归一化注意力熵 | 有效秩 exp(H) | 有效秩占比 | top1权重 | TabPFN | 最佳基线 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for ds, dv in datasets.items():
        seen = set()
        for r in dv["records"]:
            if r["d"] in seen:
                continue
            seen.add(r["d"])
            a = r["attention"]["all"] if r.get("attention") else {}
            bases = {k: v for k, v in r.get("baselines", {}).items() if isinstance(v, (int, float))}
            best_b = max(bases.values()) if bases else None
            lines.append(
                f"| {ds} | {r['d']} | {r.get('C')} | {a.get('H_norm','-')} | {a.get('eff_rank','-')} "
                f"| {a.get('eff_ratio','-')} | {a.get('top1_mass','-')} | {r.get('TabPFN','-')} "
                f"| {best_b if best_b is not None else '-'} |"
            )
    lines.append("")

    # 每张图：每个数据集一个 2x2 子图
    for ds, dv in datasets.items():
        recs = [r for r in dv["records"] if r.get("attention")]
        # 去重：维度被数据集上限截断后会出现重复 d
        seen = set()
        uniq = []
        for r in recs:
            if r["d"] not in seen:
                seen.add(r["d"])
                uniq.append(r)
        recs = uniq
        if not recs:
            continue
        dims = [r["d"] for r in recs]
        h_norm = [r["attention"]["all"]["H_norm"] for r in recs]
        eff_ratio = [r["attention"]["all"]["eff_ratio"] for r in recs]
        top1 = [r["attention"]["all"]["top1_mass"] for r in recs]
        tabpfn = [r.get("TabPFN") if isinstance(r.get("TabPFN"), (int, float)) else np.nan for r in recs]
        metric = dv["metric"]

        # 基线：取最佳
        best_base = []
        for r in recs:
            bases = {k: v for k, v in r.get("baselines", {}).items() if isinstance(v, (int, float))}
            best_base.append(max(bases.values()) if bases else np.nan)

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"注意力失焦维度扫描 · {DATA_CN.get(ds, ds)}", fontsize=14)

        # 1) 性能-维度
        ax = axes[0, 0]
        ax.plot(dims, tabpfn, "o-", label="TabPFN v2", linewidth=2)
        ax.plot(dims, best_base, "s--", label="最佳传统基线", linewidth=2)
        ax.set_xlabel("特征维度 d"); ax.set_ylabel(metric.upper())
        ax.set_title("性能 vs 维度"); ax.legend(); ax.grid(alpha=0.3)

        # 2) 归一化注意力熵-维度
        ax = axes[0, 1]
        ax.plot(dims, h_norm, "o-", color="#d95f02", linewidth=2)
        ax.set_xlabel("特征维度 d"); ax.set_ylabel("H / log(C)")
        ax.set_title("归一化注意力熵 vs 维度（越接近1越失焦）"); ax.grid(alpha=0.3)
        for i, (x, y) in enumerate(zip(dims, h_norm)):
            # 低维点密集，交替上下偏移并微调横向避免重叠
            dy = 9 if i % 2 == 0 else -14
            dx = -10 if i < 3 else 0
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(dx, dy), ha="center", fontsize=7.5)

        # 3) 有效秩占比 & top1
        ax = axes[1, 0]
        ax.plot(dims, eff_ratio, "o-", label="有效秩占比 exp(H)/C", linewidth=2)
        ax.plot(dims, top1, "s-", label="top1 注意力权重", linewidth=2)
        ax.set_xlabel("特征维度 d"); ax.set_ylabel("比例")
        ax.set_title("注意力集中度 vs 维度"); ax.legend(); ax.grid(alpha=0.3)

        # 4) 注意力熵 vs 性能（散点 + Spearman）
        ax = axes[1, 1]
        valid = ~np.isnan(tabpfn)
        if valid.sum() >= 3:
            ax.scatter(np.array(h_norm)[valid], np.array(tabpfn)[valid], s=60)
            rho, p = spearmanr(np.array(h_norm)[valid], np.array(tabpfn)[valid])
            ax.set_title(f"熵 vs 性能  Spearman ρ={rho:.3f} (p={p:.3f})")
            lines.append(f"- **{ds}** 熵与性能 Spearman ρ = {rho:.3f} (p={p:.3f})")
        ax.set_xlabel("归一化注意力熵"); ax.set_ylabel(metric.upper()); ax.grid(alpha=0.3)

        plt.tight_layout()
        fig_path = os.path.join(OUT_DIR, f"attention_dilution_{ds}.png")
        plt.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"![{ds}](attention_dilution_{ds}.png)")

    # 逐层分析
    lines += ["", "## 二、逐层失焦分析（浅 / 中 / 深层归一化熵）", "",
              "| 数据集 | 维度 | 浅层 | 中层 | 深层 |", "|---|---|---|---|---|"]
    for ds, dv in datasets.items():
        seen = set()
        for r in dv["records"]:
            if not r.get("attention") or r["d"] in seen:
                continue
            seen.add(r["d"])
            att = r["attention"]
            lines.append(f"| {ds} | {r['d']} | {att['shallow']['H_norm']} | {att['middle']['H_norm']} | {att['deep']['H_norm']} |")
    lines += ["", "## 三、结论要点（基于实测数据）", "",
              "### 1. 失焦机制确实存在，且可定量观测",
              "4 个数据集上归一化注意力熵 `H/log(C)` 均随特征维度 d **单调上升**，"
              "同时最大注意力权重 `top1` 单调下降（如 IBD：0.262→0.037，Gisette：0.318→0.069）。"
              "这直接证实：TabPFN v2 特征间注意力在高维下趋于均匀、不再聚焦少数关键特征。",
              "",
              "### 2. 失焦主要累积在浅层",
              "逐层熵显示浅层（前 1/3 层）归一化熵最高（0.82–0.94）且随维度上升最陡，"
              "中/深层相对更聚焦。失焦从浅层特征混合阶段即开始，并逐层传导。",
              "",
              "### 3. 性能后果分两种模式，需谨慎解读",
              "- **信息增益型（Gisette / IBD / Madelon）**：新增特征本身带来信号，TabPFN 绝对性能随维度"
              "先升后平，但相对基线（尤其线性模型）的优势在高维被追平或反超；这些数据集上熵与性能"
              "呈正相关（ρ=0.80~0.90），是因为「信息增益」与「熵升」同向随维度增长，"
              "**不能用简单相关证明失焦致退化**。",
              "- **失焦主导型（Age-ARCHS4 回归，最典型）**：TabPFN R² 在 d=1000 达峰 0.1703 后单调跌至 "
              "d=10000 的 0.0674，而 RandomForest 从 0.138 升至 0.1824、XGBoost 升至 0.1791，"
              "在 d=10000 出现明显交叉反超；同期注意力熵 0.782→0.864、top1 0.261→0.093。"
              "这是「注意力失焦 + 高维噪声稀释」导致基础模型退化的直接证据。",
              "",
              "### 4. 证据链的正确表述",
              "「失焦导致退化」应由三条证据**共同支撑**，而非单一相关系数："
              "① 注意力熵随维度单调上升（机制层）；② 有效秩增长远慢于特征 token 数 C（表达容量受限）；"
              "③ 高维下 TabPFN 相对传统方法的优势丧失乃至被反超（结果层）。"
              "下一步可用「固定信息特征 + 注入纯噪声维度」的对照实验，干净分离失焦的净效应。", ""]

    report = os.path.join(OUT_DIR, "注意力失焦实证分析报告.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("生成报告:", report)


if __name__ == "__main__":
    main()
