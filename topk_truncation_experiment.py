# -*- coding: utf-8 -*-
"""
P2 机制链实验：top-k 注意力截断干预 (Top-k Attention Truncation)

动机
----
P0 温度干预通过缩放 q -> q/τ 改变 softmax 输出尺度，可能被质疑「只是改了输出尺度 / 温度」，
而非真正约束注意力「只看少数特征」。本实验做更结构化的干预：

  冻结 TabPFN v2，完全不改温度 (τ=1)，在特征间注意力 (AlongRowAttention) 上，
  对注意力权重矩阵 A 的每一行只保留 top-k 个最大权重，其余置 0 后重新归一化，
  再用截断后的 A 加权 v：
      A = softmax(QK^T / √d)
      A_topk = renorm(topk(A, k))     # 逐行保留 top-k 并重归一化
      out = A_topk @ V

  这样严格限制每个特征 token 只能聚合至多 k 个其它 token 的信息（稀疏注意力结构约束），
  与「只改 softmax 温度」在机制上正交。

对照设置（逐层可配置）
----
  - full     : 原始全注意力（不施加 top-k，逐位等价原版模型）
  - shallow  : 只在浅层（前 1/3 层，L00~L03）施加 top-k
  - all      : 全部 12 层施加 top-k
  k ∈ {8, 16, 32, 64}

指标
----
  top1、H_norm、有效秩 eff_rank、eff_ratio、任务分数 (acc / R²)、
  最佳树/线性对照、跨设置 top1 与性能 Spearman 相关。

用法
----
  python topk_truncation_experiment.py --quick
  python topk_truncation_experiment.py --datasets gisette,ibd --dims 500,2000,5000 --seeds 42
  python topk_truncation_experiment.py --datasets gisette,ibd --dims 500,2000,5000 --seeds 123,456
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
    load_dataset, build_split, make_tabpfn, eval_baselines,
    aggregate_attention, OUT_DIR,
)
from sklearn.metrics import accuracy_score, r2_score
import tabpfn.architectures.tabpfn_v2 as v2
from tabpfn.architectures.tabpfn_v2 import AlongRowAttention

# ---------------- 全局 top-k 干预状态 ----------------
TOPK = {"mode": "full", "k": None, "layer_indices": set(), "chunk": 128}


def _topk_sdpa_manual(q, k, v, topk_k, chunk):
    """
    q,k,v: (Br, C, H, D) -> (Br, C, H*D)
    逐行保留 logits 的 top-k 后重归一化再加权 v（分块控显存）。
    """
    Br, C, H, D = q.shape
    q = q.transpose(1, 2).float()  # (Br,H,C,D)
    k = k.transpose(1, 2).float()
    v = v.transpose(1, 2).float()
    scale = D ** 0.5
    kk = min(topk_k, C)
    out = torch.empty((Br, H, C, D), dtype=torch.float32, device=q.device)
    for s in range(0, C, chunk):
        qb = q[:, :, s:s + chunk, :]
        logits = torch.matmul(qb, k.transpose(-1, -2)) / scale  # (Br,H,blk,C)
        if kk < C:
            vals, idx = torch.topk(logits, kk, dim=-1)
            mask = torch.full_like(logits, float("-inf"))
            logits = mask.scatter(-1, idx, vals)
        A = torch.softmax(logits, dim=-1)
        out[:, :, s:s + chunk, :] = torch.matmul(A, v)
    return out.transpose(1, 2).reshape(Br, C, H * D).to(v.dtype)


def _patched_forward(self, x_BrSE: torch.Tensor) -> torch.Tensor:
    Br, C, _ = x_BrSE.shape
    q = self.q_projection(x_BrSE).view(Br, C, -1, self.head_dim)
    k = self.k_projection(x_BrSE).view(Br, C, -1, self.head_dim)
    v = self.v_projection(x_BrSE).view(Br, C, -1, self.head_dim)
    li = getattr(self, "_layer_idx", None)
    apply_topk = (
        TOPK["mode"] != "full"
        and li in TOPK["layer_indices"]
        and TOPK["k"] is not None
    )
    if apply_topk:
        out = _topk_sdpa_manual(q, k, v, TOPK["k"], TOPK["chunk"])
    else:
        out = v2.scaled_dot_product_attention(q, k, v)
    out = out.reshape(Br, C, self.head_dim * self.num_heads)
    return self.out_projection(out)


def install_topk_patch():
    v2.AlongRowAttention.forward = _patched_forward


def set_topk_config(mode, k, n_layers=12, chunk=128):
    if mode == "full":
        layers = set()
    elif mode == "shallow":
        layers = set(range(n_layers // 3))  # 前 1/3 层 = L00..L03
    elif mode == "all":
        layers = set(range(n_layers))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    TOPK.update({
        "mode": mode,
        "k": (None if mode == "full" else int(k)),
        "layer_indices": layers,
        "chunk": chunk,
    })


def tag_layers(model):
    """给每个 AlongRowAttention 实例绑定层序号，供逐层配置使用"""
    net = model.models_[0]
    attn_mods = [t for n, t in net.named_modules() if isinstance(t, AlongRowAttention)]
    for li, mod in enumerate(attn_mods):
        mod._layer_idx = li
    return len(attn_mods)


def measure_attention_topk(model, Xte, max_rows=8, head_chunk=128, topk_diag=10):
    """
    按当前 TOPK 配置计算每层【干预后】的注意力分布指标，并返回预测。
    一次前向同时拿到诊断与预测，节省 GPU 时间。
    """
    net = model.models_[0]
    attn_mods = [t for n, t in net.named_modules() if isinstance(t, AlongRowAttention)]
    results = {}

    def compute_layer(name, mod, q_raw, k_raw):
        H, D = mod.num_heads, mod.head_dim
        Br = q_raw.shape[0]
        q = q_raw.float().view(Br, -1, H, D).transpose(1, 2)  # (Br,H,C,D)
        k = k_raw.float().view(Br, -1, H, D).transpose(1, 2)
        C = q.shape[2]
        r = min(max_rows, Br)
        rows = torch.linspace(0, Br - 1, r).long()
        q, k = q[rows], k[rows]
        scale = D ** 0.5
        li = getattr(mod, "_layer_idx", None)
        kk = None
        if TOPK["mode"] != "full" and li in TOPK["layer_indices"] and TOPK["k"] is not None:
            kk = min(TOPK["k"], C)
        ent_sum = top1_sum = top10_sum = 0.0
        n_rows = 0
        for s in range(0, C, head_chunk):
            qb = q[:, :, s:s + head_chunk, :]
            logits = torch.matmul(qb, k.transpose(-1, -2)) / scale
            if kk is not None and kk < C:
                vals, idx = torch.topk(logits, kk, dim=-1)
                mask = torch.full_like(logits, float("-inf"))
                logits = mask.scatter(-1, idx, vals)
            A = torch.softmax(logits, dim=-1)
            ent = -(A * A.clamp_min(1e-12).log()).sum(-1)
            ent_sum += ent.sum().item()
            top1_sum += A.max(-1).values.sum().item()
            top10_sum += torch.topk(A, min(topk_diag, C), dim=-1).values.sum(-1).sum().item()
            n_rows += ent.numel()
        H_mean = ent_sum / max(n_rows, 1)
        results[name] = {
            "H_mean": round(H_mean, 4),
            "H_norm": round(H_mean / np.log(C), 4),
            "eff_rank": round(np.exp(H_mean), 2),
            "eff_ratio": round(np.exp(H_mean) / C, 4),
            "top1_mass": round(top1_sum / max(n_rows, 1), 5),
            "top10_mass": round(top10_sum / max(n_rows, 1), 5),
            "C": int(C), "H": int(H), "D": int(D), "rows_sampled": int(r),
            "topk_applied": bool(kk is not None and kk < C),
        }

    handles = []
    for li, mod in enumerate(attn_mods):
        cap = {}
        name = f"L{li:02d}"
        hq = mod.q_projection.register_forward_hook(
            lambda mo, inp, out, c=cap: c.__setitem__("q", out.detach())
        )

        def k_hook(mo, inp, out, c=cap, m=mod, nm=name):
            c["k"] = out.detach()
            if "q" in c:
                compute_layer(nm, m, c["q"], c["k"])
                c.pop("q", None)
                c.pop("k", None)

        hk = mod.k_projection.register_forward_hook(k_hook)
        handles += [hq, hk]
    try:
        with torch.no_grad():
            pred = model.predict(Xte)
    finally:
        for h in handles:
            h.remove()
    return results, pred


def verify_patch_equivalence(device="cpu"):
    """验证 full 模式与原版 forward 数值一致（CPU 小配置，无需 GPU）"""
    torch.manual_seed(0)
    Br, C, E, H, D = 2, 12, 32, 4, 8
    mod = AlongRowAttention(E, H, D, device=device, dtype=torch.float32)
    x = torch.randn(Br, C, E, device=device)
    orig = v2.AlongRowAttention.forward
    set_topk_config("full", None)
    with torch.no_grad():
        y_orig = orig(mod, x)
        y_patched = _patched_forward(mod, x)
    return float((y_orig - y_patched).abs().max().item())


def verify_topk_math(device="cpu"):
    """验证 top-k 截断确实产出一个更稀疏/更聚焦的分布（k 越小 top1 越大）"""
    torch.manual_seed(0)
    Br, C, H, D = 1, 20, 2, 4
    q = torch.randn(Br, C, H, D, device=device)
    k = torch.randn(Br, C, H, D, device=device)
    v = torch.randn(Br, C, H, D, device=device)
    scale = D ** 0.5
    A_full = torch.softmax((q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-1, -2)) / scale, dim=-1)
    t1_full = A_full.max(-1).values.mean().item()
    out = {}
    for kk in (4, 8, 16):
        vals, idx = torch.topk((q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-1, -2)) / scale, kk, dim=-1)
        mask = torch.full_like(vals, 0.0)
        # 重归一化后的 top1 = exp(vals_max - logsumexp(vals))
        A_k = torch.softmax(vals, dim=-1)
        out[kk] = round(A_k.max(-1).values.mean().item(), 5)
    return round(t1_full, 5), out


def setting_name(mode, k):
    return "full" if mode == "full" else f"{mode}_k{k}"


def run_dataset(dataset, dims, ks, modes, n_train=600, n_test=200, max_samples=1200,
                seed=42, max_rows=8, chunk=128, measure_baselines=True, device="cuda"):
    X, y, task = load_dataset(dataset, max_samples=max_samples, seed=seed)
    Xtr, Xte, ytr, yte, perm = build_split(X, y, task, n_train, n_test, seed)
    metric = "accuracy" if task == "class" else "r2"
    print(f"\n{'='*72}\n数据集={dataset} task={task} 维度={dims} k={ks} 层范围={modes} device={device}", flush=True)
    records = []
    for d_raw in dims:
        d = min(d_raw, X.shape[1])
        xtr, xte = Xtr[:, perm[:d]], Xte[:, perm[:d]]
        t0 = time.time()
        m = make_tabpfn(task, d, n_estimators=1, device=device)
        m.fit(xtr, ytr)
        n_layers = tag_layers(m)
        base_scores = eval_baselines(task, xtr, xte, ytr, yte) if measure_baselines else {}
        best_base = max([v for v in base_scores.values() if isinstance(v, (int, float))], default=None)
        drec = {"d": d, "metric": metric, "n_layers": n_layers,
                "baselines": base_scores, "best_baseline": best_base, "settings": {}}
        for mode in modes:
            k_list = [None] if mode == "full" else ks
            for kk in k_list:
                set_topk_config(mode, kk, n_layers=n_layers, chunk=chunk)
                layers, pred = measure_attention_topk(m, xte, max_rows=max_rows)
                agg = aggregate_attention(layers)
                a = agg["all"]
                score = accuracy_score(yte, pred) if task == "class" else r2_score(yte, pred)
                sname = setting_name(mode, kk)
                drec["settings"][sname] = {
                    "mode": mode, "k": kk,
                    "score": round(float(score), 4),
                    "top1": a["top1_mass"], "H_norm": a["H_norm"],
                    "eff_rank": a["eff_rank"], "eff_ratio": a["eff_ratio"],
                    "C": a["C"],
                }
                s = drec["settings"][sname]
                print(f"  d={d:5d} {sname:<16s} | score={s['score']:>7} "
                      f"| top1={s['top1']:.5f} H_norm={s['H_norm']:.4f} "
                      f"eff_rank={s['eff_rank']:.2f} | best_base={best_base}", flush=True)
        drec["time"] = round(time.time() - t0, 1)
        records.append(drec)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    set_topk_config("full", None)
    return {"dataset": dataset, "task": task, "metric": metric, "seed": seed, "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="gisette,ibd")
    ap.add_argument("--dims", default="500,2000,5000")
    ap.add_argument("--ks", default="8,16,32,64")
    ap.add_argument("--modes", default="full,shallow,all")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="topk_truncation_results.json")
    args = ap.parse_args()

    install_topk_patch()
    print(f"full 等价性校验 max|Δ|={verify_patch_equivalence('cpu'):.2e}", flush=True)
    t1_full, t1_k = verify_topk_math("cpu")
    print(f"top-k 数学校验 top1(full)={t1_full} -> top1(k)={t1_k}", flush=True)

    datasets = [x.strip() for x in args.datasets.split(",")]
    dims = [int(x) for x in args.dims.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    modes = [x.strip() for x in args.modes.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.quick:
        datasets, dims, ks, modes, seeds = ["ibd"], [200], [8, 32], ["full", "shallow", "all"], [42]

    out_path = os.path.join(OUT_DIR, args.out)
    # 增量合并：若已有结果文件，保留其它 seed 的结果
    all_res = {"config": vars(args), "patch": "row-wise top-k renorm on AlongRowAttention (no temperature change)",
               "datasets": {}}
    if os.path.exists(out_path) and not args.quick:
        try:
            with open(out_path, encoding="utf-8") as f:
                prev = json.load(f)
            all_res["datasets"] = prev.get("datasets", {})
        except Exception as e:
            print("读取旧结果失败，将覆盖:", e, flush=True)

    t_start = time.time()
    for seed in seeds:
        for ds in datasets:
            key = f"{ds}_seed{seed}"
            print(f"\n>>> seed={seed} dataset={ds}", flush=True)
            all_res["datasets"][key] = run_dataset(
                ds, dims, ks, modes, n_train=args.n_train, n_test=args.n_test,
                max_samples=args.max_samples, seed=seed, max_rows=args.max_rows,
                chunk=args.chunk, device=args.device,
            )
            all_res["elapsed_sec"] = round(time.time() - t_start, 1)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(all_res, f, ensure_ascii=False, indent=2)
    print(f"\n完成，总耗时 {all_res['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
