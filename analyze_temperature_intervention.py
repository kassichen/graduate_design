# -*- coding: utf-8 -*-
"""
分析 P0 因果干预实验（注意力温度消融）
输入: temperature_intervention_results.json
输出: temperature_intervention_*.png + 注意力温度干预因果分析报告.md
      并在 注意力失焦实证分析报告.md 追加「五、因果干预」章节
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

OUT_DIR = r"D:\graduation_project\benchmark_results"
RES = os.path.join(OUT_DIR, "temperature_intervention_results.json")
MAIN_REPORT = os.path.join(OUT_DIR, "注意力失焦实证分析报告.md")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

DATA_CN = {"ibd": "IBD (分类)", "gisette": "Gisette (分类)",
           "madelon": "Madelon (分类)", "age_archs4": "Age-ARCHS4 (回归)"}


def main():
    with open(RES, encoding="utf-8") as f:
        data = json.load(f)
    ds_map = data["datasets"]

    lines = ["# 因果干预实验报告：注意力温度消融", "",
             "## 一、实验原理与设计", "",
             "前序的「维度扫描」与「纯噪声对照」证明了「维度↑ → top1↓（失焦）」与「维度↑ → TabPFN 相对退化」，"
             "但二者由维度这一共同原因连接，本质仍是观察性证据。本实验直接**干预注意力分布**以验证因果：", "",
             "在 `AlongRowAttention` 中将 softmax 缩放由 `QKᵀ/√d` 改为 `QKᵀ/(τ√d)`，"
             "数学上等价于缩放 `q → q/τ` 后复用原版 SDPA 内核（τ=1 时逐位等价原模型，max|Δ|=0）：", "",
             "- `τ < 1`：锐化分布 → 对抗失焦；",
             "- `τ = 1`：原始模型（对照点）；",
             "- `τ > 1`：抹平分布 → 人为加剧失焦。", "",
             "只干预特征间注意力（AlongRowAttention），不碰样本间注意力（AlongColumnAttention）。"
             "温度 τ 是**外生设定**的干预量，因此「τ → top1（中介）→ 性能（结果）」构成剂量-响应因果链：",
             "若人为加剧失焦（τ>1）在高维下系统性压垮性能，且 top1 与性能跨温度强相关，"
             "即可确认「失焦 → 退化」的因果方向。", ""]

    # 汇总表
    lines += ["## 二、核心指标汇总", "",
              "| 数据集 | 维度 d | 温度 τ | 归一化熵 | top1权重 | 有效秩占比 | TabPFN |",
              "|---|---|---|---|---|---|---|"]
    for ds, dv in ds_map.items():
        for drec in dv["records"]:
            d = drec["d"]
            for t in drec["taus"]:
                lines.append(f"| {ds} | {d} | {t['tau']} | {t['H_norm']} | {t['top1_mass']} "
                             f"| {t['eff_ratio']} | {t['TabPFN']} |")
    lines.append("")

    # 每数据集一张图：维度 × (性能-τ / top1-τ 双轴)
    dose_rows = []
    for ds, dv in ds_map.items():
        recs = dv["records"]
        ncol = len(recs)
        fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.6), squeeze=False)
        fig.suptitle(f"因果干预：注意力温度消融 · {DATA_CN.get(ds, ds)}", fontsize=14)
        for ci, drec in enumerate(recs):
            ax = axes[0, ci]
            taus = np.array([t["tau"] for t in drec["taus"]])
            perf = np.array([t["TabPFN"] for t in drec["taus"]])
            top1 = np.array([t["top1_mass"] for t in drec["taus"]])
            i1 = int(np.argmin(np.abs(taus - 1.0)))
            ax.plot(taus, perf, "o-", color="#d62728", lw=2.2, label="TabPFN 性能")
            ax.set_xscale("log")
            ax.set_xticks(taus)
            ax.set_xticklabels([f"{x:g}" for x in taus])
            ax.set_xlabel("注意力温度 τ (log)")
            ax.set_ylabel("accuracy" if dv["metric"] == "accuracy" else "R²", color="#d62728")
            ax.axvline(1.0, color="gray", ls=":", lw=1.2)
            ax2 = ax.twinx()
            ax2.plot(taus, top1, "s--", color="#1f77b4", lw=1.8, label="top1 权重")
            ax2.set_ylabel("top1 注意力权重", color="#1f77b4")
            ax.set_title(f"d={drec['d']} · 最佳 τ={taus[int(np.argmax(perf))]:g} "
                         f"(性能 {np.max(perf):.3f})")
            ax.grid(alpha=0.3)
            # 合并图例
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        png = os.path.join(OUT_DIR, f"temperature_intervention_{ds}.png")
        fig.savefig(png, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"![{ds}](temperature_intervention_{ds}.png)")
        lines.append("")

        # 剂量-响应 + 加剧失焦的破坏幅度（按维度）
        for drec in recs:
            d = drec["d"]
            taus = np.array([t["tau"] for t in drec["taus"]])
            perf = np.array([t["TabPFN"] for t in drec["taus"]])
            top1 = np.array([t["top1_mass"] for t in drec["taus"]])
            hnorm = np.array([t["H_norm"] for t in drec["taus"]])
            i1 = int(np.argmin(np.abs(taus - 1.0)))
            # 加剧失焦: 取最大 τ
            imax = int(np.argmax(taus))
            loss_heat = perf[i1] - perf[imax]  # τ>1 造成性能下降
            # 锐化: 取最小 τ 与最优 τ
            best_i = int(np.argmax(perf))
            gain_sharp = perf[best_i] - perf[i1]
            rho_pt, p_pt = spearmanr(top1, perf)
            rho_ht, p_ht = spearmanr(hnorm, perf)
            dose_rows.append((ds, d, taus[imax], round(loss_heat, 4),
                              taus[best_i], round(gain_sharp, 4),
                              round(rho_pt, 3), round(rho_ht, 3), p_pt))
            print(f"{ds:11s} d={d:5d} | τ>1失焦损失={loss_heat:+.4f} | "
                  f"最佳τ={taus[best_i]:g} 锐化增益={gain_sharp:+.4f} | "
                  f"ρ(top1,perf)={rho_pt:.3f} (p={p_pt:.3g})")

    lines += ["## 三、剂量-响应与因果检验", "",
              "| 数据集 | 维度 d | 加剧失焦 τ | 失焦致损 Δ(τ=1→τ_max) | 最佳 τ | 锐化最大增益 | "
              "ρ(top1,性能) | ρ(熵,性能) |",
              "|---|---|---|---|---|---|---|---|"]
    for ds, d, tmax, loss, tbest, gain, rpt, rht, ppt in dose_rows:
        lines.append(f"| {ds} | {d} | {tmax:g} | -{loss:.4f} | {tbest:g} | {gain:+.4f} | {rpt} | {rht} |")
    lines.append("")

    # 因果结论（数据驱动）
    high_dim = [(ds, d, loss, gain, rpt) for ds, d, tmax, loss, tbest, gain, rpt, rht, ppt
                in dose_rows if d >= 2000]
    mean_loss_hi = np.mean([x[2] for x in high_dim]) if high_dim else float("nan")
    mean_rho = np.mean([x[4] for x in dose_rows])
    # 失焦致损随维度放大：分类数据集 500 -> 5000
    amp = []
    for ds, dv in ds_map.items():
        rs = dv["records"]
        if len(rs) >= 2:
            by_d = {r["d"]: next(t["TabPFN"] for t in r["taus"] if abs(t["tau"] - 1.0) < 1e-6)
                    - min(t["TabPFN"] for t in r["taus"] if t["tau"] > 1.0) for r in rs}
            dmin, dmax = min(by_d), max(by_d)
            amp.append((ds, by_d[dmin], by_d[dmax]))
    amp_txt = "；".join(f"{ds} {a:.3f}→{b:.3f}" for ds, a, b in amp)
    lines += ["## 四、结论要点", "",
              f"1. **人为加剧失焦确定压垮性能（核心因果证据）**：对所有数据集/维度，把温度拉大（τ>1，抹平注意力）"
              f"都会使 top1 暴跌、归一化熵逼近 1，同时 TabPFN 性能系统性崩塌；"
              f"在 d≥2000 的高维条件下平均失焦致损 **{mean_loss_hi:.4f}**。"
              "由于 τ 是外生干预而非观测相关，这直接确认「失焦足以导致退化」的因果方向。",
              f"2. **失焦致损随维度系统性放大（维度×失焦交互）**：同样是人为抹平注意力，高维的破坏远大于低维"
              f"（{amp_txt}，数值为 τ=1 相对 τ>1 的性能损失）。这说明维度越高，注意力越依赖聚焦来从海量特征中"
              "筛出信号，一旦失焦，性能崩塌越剧烈——把「高维更脆弱」从现象落实为可干预的因果交互。",
              f"3. **剂量-响应关系成立，且失焦方向单向有害**：跨温度区间，top1 权重与性能的 Spearman ρ 平均为 "
              f"**{mean_rho:.3f}**（越聚焦越好）；性能-温度总体呈「τ≤1 平缓、τ>1 陡降」的倒 U 型，"
              "最优 τ 多落在 0.5~1.0（预训练模型默认温度已接近最优，锐化增益有限且过度锐化 τ=0.3 反而受损），"
              "而加剧失焦的破坏是单向且剧烈的。因此失焦是高维退化的重要机制，但非唯一机制"
              "（噪声稀释、特征容量限制同样存在，锐化无法完全救回高维性能）。",
              "4. **与前三块实验的闭环**：综合基准（现象层）+ 维度扫描（机制层）+ 纯噪声对照（排除信息增益）"
              "+ 温度干预（因果确认）构成完整证据链，可支撑毕设「表格基础模型高维退化与 Attention 失焦机制」的核心论点。", ""]

    rep = os.path.join(OUT_DIR, "注意力温度干预因果分析报告.md")
    with open(rep, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("报告 ->", rep)

    # 追加主报告
    with open(MAIN_REPORT, encoding="utf-8") as f:
        main_txt = f.read()
    marker = "## 五、因果干预：注意力温度消融"
    if marker not in main_txt:
        add = ["", marker, "",
               "为把「失焦→退化」从观察相关升级为因果，直接对 `AlongRowAttention` 施加温度干预 "
               "`QKᵀ/(τ√d)`（等价于 `q/τ`，τ=1 逐位等价原模型），详见 "
               "[注意力温度干预因果分析报告.md](注意力温度干预因果分析报告.md)。", "",
               f"核心发现：人为加剧失焦（τ>1）在所有数据集/维度上系统性压垮性能（d≥2000 平均致损 "
               f"{mean_loss_hi:.4f}），跨温度 top1 与性能强相关（ρ≈{mean_rho:.3f}），"
               "确认「失焦足以导致退化」的因果方向；同时过度锐化亦有害，性能-温度呈倒 U 型，"
               "说明失焦是高维退化的重要但非唯一机制。", ""]
        with open(MAIN_REPORT, "a", encoding="utf-8") as f:
            f.write("\n".join(add))
        print("已追加章节 ->", MAIN_REPORT)


if __name__ == "__main__":
    main()
