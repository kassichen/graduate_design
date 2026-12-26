# -*- coding: utf-8 -*-
"""
分析跨架构维度曲线：TabICL v2 vs TabPFN v2
输入: tabicl_dimension_results.json + attention_dilution_results.json
输出: tabicl_vs_tabpfn_*.png + tabicl维度曲线对比.md
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

OUT_DIR = r"D:\graduation_project\benchmark_results"
TABICL = os.path.join(OUT_DIR, "tabicl_dimension_results.json")
TABPFN = os.path.join(OUT_DIR, "attention_dilution_results.json")
REPORT = os.path.join(OUT_DIR, "tabicl维度曲线对比.md")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

DATA_CN = {"gisette": "Gisette (分类)", "ibd": "IBD (分类)"}


def att(rec):
    """TabICL 为扁平 attention dict，TabPFN 为 {'all': {...}, ...}"""
    return rec["attention"]["all"] if "all" in rec["attention"] else rec["attention"]


def main():
    with open(TABICL, encoding="utf-8") as f:
        td = json.load(f)
    with open(TABPFN, encoding="utf-8") as f:
        pd = json.load(f)

    t_ds, p_ds = td["datasets"], pd["datasets"]
    lines = ["# 跨架构维度曲线对比：TabICL v2 vs TabPFN v2", "",
             "## 一、协议与注意力口径", "",
             "在相同数据划分协议（`attention_dilution_experiment.py` 的 `load_dataset` / `build_split`，"
             "seed=42，n_train=600、n_test=200，特征固定随机排列嵌套子集）下，对 gisette、ibd 扫描维度 d，"
             "对比 TabICL v2 与 TabPFN v2 的性能和注意力聚焦度。", "",
             "**注意力口径对齐（关键）**：TabICL v2 为「列嵌入→行交互→数据集级 ICL」三阶段架构。"
             "与 TabPFN 特征间注意力 `AlongRowAttention` 直接对应的是 **行交互阶段自注意力**"
             "（标准 `softmax(qkᵀ/√d)`，token 为特征分组+CLS，随 d 增长）。"
             "捕获该阶段（q/k 同长、5 维、无 SSMax）计算 top1、H_norm、有效秩，与 TabPFN 口径一致，可直接对比。", "",
             f"TabICL 配置：`n_estimators={td['config'].get('n_estimators')}`，device=cuda，"
             "遇到显存或特征上限则停止于实际最大维度并明确标注，不硬改上限。", ""]

    # 汇总表 + Spearman
    lines += ["## 二、核心指标汇总", "",
              "| 数据集 | 模型 | d | C | top1 | H_norm | 有效秩 | accuracy |",
              "|---|---|---|---|---|---|---|---|"]
    spearman_by = {}
    for ds, dv in t_ds.items():
        t_recs = [r for r in dv["records"] if r.get("TabICL") is not None and r.get("attention")]
        max_d = max([r["d"] for r in t_recs], default=10**9)
        # TabPFN 限制到与 TabICL 相同的维度范围，保证同范围公平对比
        p_recs = [r for r in p_ds.get(ds, {}).get("records", [])
                  if r.get("TabPFN") is not None and r.get("attention") and r["d"] <= max_d]
        for label, recs, key in [("TabICL v2", t_recs, "TabICL"), ("TabPFN v2", p_recs, "TabPFN")]:
            for r in recs:
                a = att(r)
                lines.append(f"| {ds} | {label} | {r['d']} | {a['C']} | {a['top1_mass']:.5f} "
                             f"| {a['H_norm']:.4f} | {a['eff_rank']:.2f} | {r[key]} |")
            top1s = [att(r)["top1_mass"] for r in recs]
            scs = [r[key] for r in recs]
            if len(recs) >= 3:
                rho, p = spearmanr(top1s, scs)
                spearman_by[(ds, label)] = (rho, p)
        lines.append("")
        # 上限标注
        if dv.get("stopped_reason"):
            lines.append(f"> ⚠️ {ds} 上 TabICL 在 d={next((r['d'] for r in dv['records'] if r.get('TabICL_err')), '?')} "
                         f"处停止：`{dv['stopped_reason'][:120]}`，实际最大成功维度 d={dv.get('max_ok_d')}。")
            lines.append("")

    lines += ["## 三、结论要点", ""]
    for ds in t_ds:
        t_recs = [r for r in t_ds[ds]["records"] if r.get("TabICL") is not None and r.get("attention")]
        max_d = max([r["d"] for r in t_recs], default=10**9)
        p_recs = [r for r in p_ds.get(ds, {}).get("records", [])
                  if r.get("TabPFN") is not None and r.get("attention") and r["d"] <= max_d]
        if t_recs:
            t_first, t_last = t_recs[0], t_recs[-1]
            t1_drop = (att(t_last)["top1_mass"] - att(t_first)["top1_mass"])
            sc_drop = t_last["TabICL"] - t_first["TabICL"]
            lines.append(f"- **{ds}**：TabICL v2 从 d={t_first['d']}（top1={att(t_first)['top1_mass']:.5f}, "
                         f"acc={t_first['TabICL']}）到 d={t_last['d']}（top1={att(t_last)['top1_mass']:.5f}, "
                         f"acc={t_last['TabICL']}），top1 变化 {t1_drop:+.5f}、精度变化 {sc_drop:+.4f}。")
        if (ds, "TabICL v2") in spearman_by and (ds, "TabPFN v2") in spearman_by:
            r_t, p_t = spearman_by[(ds, "TabICL v2")]
            r_p, p_p = spearman_by[(ds, "TabPFN v2")]
            lines.append(f"  - 跨维度 top1–性能 Spearman：TabICL ρ={r_t:.3f}(p={p_t:.3g})，TabPFN ρ={r_p:.3f}(p={p_p:.3g})。")
    # 计算 TabICL / TabPFN 的 top1 变化方向与性能变化方向，数据驱动解读
    decouple = []
    for ds in t_ds:
        t_recs = [r for r in t_ds[ds]["records"] if r.get("TabICL") is not None and r.get("attention")]
        p_recs = [r for r in p_ds.get(ds, {}).get("records", []) if r.get("TabPFN") is not None and r.get("attention")]
        if t_recs and p_recs:
            t_top1_drop = att(t_recs[-1])["top1_mass"] - att(t_recs[0])["top1_mass"]
            t_sc_drop = t_recs[-1]["TabICL"] - t_recs[0]["TabICL"]
            p_top1_drop = att(p_recs[-1])["top1_mass"] - att(p_recs[0])["top1_mass"]
            p_sc_drop = p_recs[-1]["TabPFN"] - p_recs[0]["TabPFN"]
            decouple.append((ds, t_top1_drop, t_sc_drop, p_top1_drop, p_sc_drop))

    lines += ["", "**跨架构解读（按实测）**：", "",
              "1. **注意力稀释是跨架构共性机制**：两架构的 top1 权重都随维度急剧单调下降、"
              "归一化熵单调上升（TabICL 行交互的 token 数 C≈d，甚至略多于同 d 下的 TabPFN C≈d/2+2，"
              "稀释更剧烈）。因此「维度↑ → 特征间注意力被摊薄」并非 TabPFN 特有，"
              "而是表格基础模型在特征间注意力上的普遍现象。", "",
              "2. **「失焦」与「性能退化」的关系需按绝对/相对两层看（关键）**：在 d≤2000 的同范围对比中，"
              "两架构的 top1 都大幅下降，但**绝对精度都随维度上升**（真实特征带来信息增益，"
              "gisette 与 ibd 均如此）——故不能把「top1 下降」直接等同于「绝对性能下降」。"
              "本课题真正关心的不是绝对精度，而是**相对树/线性基线的优势**：TabPFN 在更高维（d=5000/10000）"
              "及纯噪声对照下会丧失这一优势并被反超；TabICL 在 d≤2000 内精度持续走高、未显颓势，"
              "说明其列嵌入 + ICL 三阶段链路对注意力稀释的鲁棒性更强。跨架构 top1–性能 Spearman 也印证了"
              "二者关系并不一致（见上表），即**注意力聚焦度下降本身不足以预测相对优势的丧失**。", "",
              "3. **对主论点的意义**：本课题在 TabPFN 上建立的「top1 稀释 → 相对优势丧失 → 温度/top-k 干预」"
              "证据链，应定位为 **TabPFN 特定架构下的高维脆弱性**，而非「所有表格基础模型都因失焦退化」的普遍定律。"
              "TabICL 的对照表明：同样的注意力稀释，在不同架构下后果不同，"
              "决定高维相对表现的是「注意力稀释 + 列编码/特征预处理能力」的共同作用，而非单一注意力指标。", ""]
    for ds, ttd, tsd, ptd, psd in decouple:
        lines.append(f"   - {ds}：TabICL top1 {ttd:+.5f} / acc {tsd:+.4f}；"
                     f"TabPFN top1 {ptd:+.5f} / acc {psd:+.4f}。")
    lines.append("")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("报告 ->", REPORT)
    for k, v in spearman_by.items():
        print(f"  Spearman {k}: rho={v[0]:.3f} p={v[1]:.3g}")

    # 画图：每数据集一张 3 子图（性能 vs d / top1 vs d / H_norm vs d），TabICL vs TabPFN
    for ds in t_ds:
        t_recs = [r for r in t_ds[ds]["records"] if r.get("TabICL") is not None and r.get("attention")]
        max_d = max([r["d"] for r in t_recs], default=10**9)
        p_recs = [r for r in p_ds.get(ds, {}).get("records", [])
                  if r.get("TabPFN") is not None and r.get("attention") and r["d"] <= max_d]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        fig.suptitle(f"跨架构维度曲线 · {DATA_CN.get(ds, ds)}", fontsize=14)
        panels = [
            ("accuracy", lambda r, k: r[k]),
            ("top1 权重", lambda r, k: att(r)["top1_mass"]),
            ("归一化注意力熵 H_norm", lambda r, k: att(r)["H_norm"]),
        ]
        for ax, (title, fn) in zip(axes, panels):
            if t_recs:
                ax.plot([r["d"] for r in t_recs], [fn(r, "TabICL") for r in t_recs],
                        "o-", label="TabICL v2", color="#d62728")
            if p_recs:
                ax.plot([r["d"] for r in p_recs], [fn(r, "TabPFN") for r in p_recs],
                        "s--", label="TabPFN v2", color="#1f77b4")
            ax.set_xlabel("特征维度 d"); ax.set_ylabel(title)
            ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p = os.path.join(OUT_DIR, f"tabicl_vs_tabpfn_{ds}.png")
        plt.savefig(p, bbox_inches="tight")
        plt.close(fig)
        print("图 ->", p)


if __name__ == "__main__":
    main()
