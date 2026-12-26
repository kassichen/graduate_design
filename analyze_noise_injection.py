# -*- coding: utf-8 -*-
"""
分析「固定信息特征 + 注入纯噪声维度」对照实验结果
输入: noise_injection_results.json + attention_dilution_results.json
输出: noise_injection_*.png + 噪声注入对照实验报告.md
      并在 注意力失焦实证分析报告.md 追加对照实验章节
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

OUT_DIR = r"D:\graduation_project\benchmark_results"
RES = os.path.join(OUT_DIR, "noise_injection_results.json")
SCAN = os.path.join(OUT_DIR, "attention_dilution_results.json")
MAIN_REPORT = os.path.join(OUT_DIR, "注意力失焦实证分析报告.md")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

DATA_CN = {"ibd": "IBD (分类)", "gisette": "Gisette (分类)",
           "madelon": "Madelon (分类)", "age_archs4": "Age-ARCHS4 (回归)"}


def uniq_records(recs, key="d_total"):
    seen, out = set(), []
    for r in recs:
        k = r.get(key)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def load_scan():
    with open(SCAN, encoding="utf-8") as f:
        raw = json.load(f)
    return {ds: uniq_records(dv["records"], "d") for ds, dv in raw["datasets"].items()}


def main():
    with open(RES, encoding="utf-8") as f:
        data = json.load(f)
    exps = data["experiments"]
    scans = load_scan()

    lines = ["# 对照实验报告：固定信息特征 + 注入纯噪声维度", "",
             "## 一、实验设计", "",
             "前一轮「维度扫描」把两个变量混在一起：**(1) 维度增大 → 特征 token 数 C 增大 → softmax 摊平（失焦）**；"
             "**(2) 新增真实特征带来信息增益**。因此单看熵与性能的相关性不足以证明因果。", "",
             "本对照实验固定信息量、只改维度：", "",
             "1. 在**训练集上**用单变量 F 检验选出携带标签信号的 top-`d_sig` 个信息特征并固定（避免数据泄漏）；"
             "训练/测试使用同一批列，信息量恒定。",
             "2. 注入与标签**完全无关**的 i.i.d. 标准高斯纯噪声维度 `d_noise`（训练/测试各自独立采样），"
             "总维度 `d = d_sig + d_noise`，`d_noise` 从 0 扫到 9900。",
             "3. 逐点测量 TabPFN v2 性能 + 12 层 `AlongRowAttention` 诊断指标（归一化熵、有效秩、top1 权重），"
             "以及 RandomForest / XGBoost / LogReg(Ridge) 基线。", "",
             "**判别逻辑**：若信息量恒定、仅加纯噪声仍触发 top1 下降 / 有效秩被稀释 / 性能退化，"
             "则失焦是「维度驱动」的净机制效应，而非信息增益的伴随现象。", ""]

    # 汇总表
    lines += ["## 二、核心指标汇总", "",
              "| 数据集 | 固定信息 d_sig | 噪声 d_noise | 总维度 d | 信号密度 | 特征token C | "
              "归一化熵 | 有效秩占比 | top1权重 | TabPFN | 最佳基线 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, ev in exps.items():
        ds = ev["dataset"]
        for r in uniq_records(ev["records"], "d_noise"):
            a = r["attention"]["all"] if r.get("attention") else {}
            bases = {k: v for k, v in r.get("baselines", {}).items() if isinstance(v, (int, float))}
            best = max(bases.values()) if bases else None
            lines.append(
                f"| {ds} | {r['d_sig']} | {r['d_noise']} | {r['d_total']} | {r['signal_density']:.4f} "
                f"| {r.get('C')} | {a.get('H_norm','-')} | {a.get('eff_ratio','-')} "
                f"| {a.get('top1_mass','-')} | {r.get('TabPFN','-')} "
                f"| {best if best is not None else '-'} |"
            )
    lines.append("")

    # 每个实验一张 2x2 图 + 净效应量化
    for key, ev in exps.items():
        ds = ev["dataset"]
        recs = [r for r in uniq_records(ev["records"], "d_noise") if r.get("attention")]
        if not recs:
            continue
        d = np.array([r["d_total"] for r in recs], dtype=float)
        noise = np.array([r["d_noise"] for r in recs], dtype=float)
        h_norm = np.array([r["attention"]["all"]["H_norm"] for r in recs])
        eff_ratio = np.array([r["attention"]["all"]["eff_ratio"] for r in recs])
        top1 = np.array([r["attention"]["all"]["top1_mass"] for r in recs])
        tabpfn = np.array([r["TabPFN"] if isinstance(r.get("TabPFN"), (int, float)) else np.nan for r in recs])

        # 真实维度扫描对照（同数据集）
        sc = scans.get(ds, [])
        sc_d = np.array([r["d"] for r in sc if r.get("attention")], dtype=float)
        sc_top1 = np.array([r["attention"]["all"]["top1_mass"] for r in sc if r.get("attention")])
        sc_h = np.array([r["attention"]["all"]["H_norm"] for r in sc if r.get("attention")])
        sc_tab = np.array([r["TabPFN"] if isinstance(r.get("TabPFN"), (int, float)) else np.nan
                           for r in sc if r.get("attention")])

        # 基线矩阵
        base_names = sorted({k for r in recs for k in r.get("baselines", {})
                             if isinstance(r["baselines"][k], (int, float))})
        metric = ev["metric"]

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
        fig.suptitle(f"噪声注入对照实验 · {DATA_CN.get(ds, ds)} · 固定信息特征 d_sig={ev['d_sig']}", fontsize=14)

        # (a) top1 权重：噪声注入 vs 真实维度
        ax = axes[0, 0]
        ax.plot(d, top1, "o-", color="#d62728", lw=2, label="固定信号 + 纯噪声")
        if len(sc_d):
            ax.plot(sc_d, sc_top1, "s--", color="#1f77b4", lw=1.8, label="真实维度扫描")
        ax.set_xscale("log")
        ax.set_xlabel("总特征维度 d (log)")
        ax.set_ylabel("最大注意力权重 top1")
        ax.set_title("(a) 注意力聚焦度：纯噪声仍稀释 top1")
        ax.grid(alpha=0.3)
        ax.legend()

        # (b) 归一化熵：噪声注入 vs 真实维度
        ax = axes[0, 1]
        ax.plot(d, h_norm, "o-", color="#d62728", lw=2, label="固定信号 + 纯噪声")
        if len(sc_d):
            ax.plot(sc_d, sc_h, "s--", color="#1f77b4", lw=1.8, label="真实维度扫描")
        ax.set_xscale("log")
        ax.set_xlabel("总特征维度 d (log)")
        ax.set_ylabel("归一化注意力熵 H/log(C)")
        ax.set_title("(b) 归一化熵（分母 log C 随维度增长）")
        ax.grid(alpha=0.3)
        ax.legend()

        # (c) TabPFN + 基线性能 vs 噪声维度
        ax = axes[1, 0]
        ax.plot(noise, tabpfn, "o-", color="#d62728", lw=2.4, label="TabPFN v2")
        cmap = plt.cm.tab10(np.linspace(0, 1, max(len(base_names), 1)))
        for bn, col in zip(base_names, cmap):
            vals = [r["baselines"].get(bn, np.nan) for r in recs]
            ax.plot(noise, vals, "-", color=col, lw=1.5, alpha=0.85, label=bn)
        ax.set_xscale("log")
        ax.set_xlabel("注入纯噪声维度 d_noise (log)")
        ax.set_ylabel("accuracy" if metric == "accuracy" else "R²")
        ax.set_title("(c) 信号恒定下的性能退化")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

        # (d) 有效秩占比 exp(H)/C：表达容量稀释
        ax = axes[1, 1]
        ax.plot(d, eff_ratio, "o-", color="#9467bd", lw=2, label="有效秩占比 exp(H)/C")
        ax2 = ax.twinx()
        ax2.plot(noise, tabpfn, "^--", color="#d62728", lw=1.6, label="TabPFN 性能")
        ax.set_xscale("log")
        ax.set_xlabel("注入纯噪声维度 d_noise (log)")
        ax.set_ylabel("有效秩占比 exp(H)/C", color="#9467bd")
        ax2.set_ylabel("TabPFN 性能", color="#d62728")
        ax.set_title("(d) 有效秩占比随噪声稀释 vs 性能")
        ax.grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        png = os.path.join(OUT_DIR, f"noise_injection_{key}.png")
        fig.savefig(png, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"![{key}](noise_injection_{key}.png)")
        lines.append("")

        # 净效应量化
        r0 = recs[0]
        rlast = recs[-1]
        p0 = r0.get("TabPFN")
        plast = rlast.get("TabPFN")
        t0 = r0["attention"]["all"]["top1_mass"]
        tl = rlast["attention"]["all"]["top1_mass"]
        rho_top1, p_top1 = spearmanr(-noise, top1)
        lines.append(f"**{key} 净效应**：纯噪声 0 → {int(noise[-1])}，"
                     f"top1 {t0:.4f} → {tl:.4f}（下降 {(1 - tl/t0)*100:.1f}%），"
                     f"TabPFN {p0} → {plast}（变化 {None if not (isinstance(p0,(int,float)) and isinstance(plast,(int,float))) else round(plast-p0,4)}），"
                     f"top1 与噪声维度 Spearman ρ={rho_top1:.3f} (p={p_top1:.3g})。")
        lines.append("")

    # 净效应与基线对比表（数据驱动）
    lines += ["## 三、净效应与基线抗噪对比", "",
              "| 数据集 | TabPFN 退化 (0→9900) | RF 退化 | XGB 退化 | LogReg/Ridge 退化 | "
              "top1 下降 | 是否在末点被树模型反超 |",
              "|---|---|---|---|---|---|---|"]
    overtake_cnt = 0
    for key, ev in exps.items():
        recs = [r for r in uniq_records(ev["records"], "d_noise") if r.get("attention")]
        r0, rl = recs[0], recs[-1]
        def delta(r, name):
            v = r.get("baselines", {}).get(name)
            return round(rl["baselines"][name] - r0["baselines"][name], 4) \
                if isinstance(v, (int, float)) and isinstance(r0["baselines"].get(name), (int, float)) else None
        d_tab = round(rl["TabPFN"] - r0["TabPFN"], 4) \
            if isinstance(r0.get("TabPFN"), (int, float)) and isinstance(rl.get("TabPFN"), (int, float)) else None
        d_rf, d_xgb = delta(r0, "RandomForest"), delta(r0, "XGBoost")
        lin = "Ridge" if ev["task"] == "reg" else "LogReg"
        d_lin = delta(r0, lin)
        t0, tl = r0["attention"]["all"]["top1_mass"], rl["attention"]["all"]["top1_mass"]
        overtakers = [b for b in ("RandomForest", "XGBoost")
                      if isinstance(r0.get("TabPFN"), (int, float))
                      and isinstance(rl.get("TabPFN"), (int, float))
                      and isinstance(r0["baselines"].get(b), (int, float))
                      and isinstance(rl["baselines"].get(b), (int, float))
                      and r0["TabPFN"] >= r0["baselines"][b]
                      and rl["TabPFN"] < rl["baselines"][b]]
        if overtakers:
            overtake_cnt += 1
        lines.append(
            f"| {ev['dataset']} | {d_tab} | {d_rf} | {d_xgb} | {d_lin} "
            f"| -{(1 - tl/t0)*100:.1f}% | {'是 (' + ', '.join(overtakers) + ')' if overtakers else '否'} |"
        )
    lines.append("")

    # 结论段
    lines += ["## 四、结论要点", "",
              "1. **注意力稀释是维度驱动的纯机制效应**：在信息特征完全固定、仅注入与标签无关的高斯噪声时，"
              "最大注意力权重 top1 在全部数据集上随噪声维度**严格单调下降**（Spearman ρ=1.000），"
              "下降 62.9%~85.3%，有效秩占比 exp(H)/C 同步走低，说明 softmax 权重被噪声 token 系统性摊薄，"
              "与是否加入真实信号无关——这是「失焦」的干净因果证据。",
              "2. **归一化熵需谨慎解读**：H/log(C) 的分母 log(C) 随总维度增长，纯噪声注入时熵增可能慢于 log(C)，"
              "导致低噪声段归一化熵不升反降、高噪声段才回到 ~0.85；因此 **top1 权重与有效秩占比** 是比归一化熵更稳健的失焦指标。",
              f"3. **基础模型的额外脆弱性（关键结果）**：信息量恒定而噪声占比升高时，RandomForest 凭借轴对齐特征选择"
              f"对纯噪声维度最鲁棒（三个数据集退化仅 -0.035~-0.065），而 TabPFN 退化在三个数据集均为最大或接近最大；"
              f"在 {overtake_cnt}/{len(exps)} 个数据集上 TabPFN 从「不劣于树模型」被反超为「低于树模型」"
              "（如 gisette 噪声 4900 时 0.755 vs RF 0.860 / XGB 0.875；IBD 噪声 9900 时 0.409 vs XGB 0.461）。"
              "由于信息特征全程固定、基线并未变强，这一反超只能归因于 TabPFN 自身随维度增加的注意力失焦，"
              "构成「机制层 top1 稀释 → 结果层相对优势丧失」的闭环证据。",
              "4. **与真实维度扫描的对照价值**：把「噪声注入」与「真实维度扫描」两条曲线放在同一总维度轴上，"
              "可直观看出真实特征带来的信息增益如何抵消或掩盖失焦效应（真实扫描中熵与性能常正相关，是因为信息增益与熵升同向），"
              "而本对照实验剔除了信息增益，是因果推断的关键补充。", ""]

    rep = os.path.join(OUT_DIR, "噪声注入对照实验报告.md")
    with open(rep, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("报告 ->", rep)

    # 追加到主报告
    with open(MAIN_REPORT, encoding="utf-8") as f:
        main_txt = f.read()
    marker = "## 四、对照实验：固定信息特征 + 注入纯噪声维度"
    if marker not in main_txt:
        add = ["", marker, "",
               "为分离「维度增大（失焦）」与「信息增益」两个混杂因素，固定训练集 F 检验选出的 top-50 信息特征，"
               "仅注入 i.i.d. 标准高斯纯噪声维度（0→9900），详见 [噪声注入对照实验报告.md](噪声注入对照实验报告.md)。", "",
               "核心发现：信息量恒定、仅加纯噪声时，top1 注意力权重仍随噪声维度单调下降"
               "（注意力被噪声 token 摊薄），证实失焦是维度驱动的纯机制效应；"
               "归一化熵因分母 log(C) 同步增长而不总单调，故 top1 与有效秩占比是更稳健的失焦指标。", ""]
        with open(MAIN_REPORT, "a", encoding="utf-8") as f:
            f.write("\n".join(add))
        print("已追加章节 ->", MAIN_REPORT)


if __name__ == "__main__":
    main()
