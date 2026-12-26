# -*- coding: utf-8 -*-
"""
注意力失焦实证分析：特征维度扫描 + 注意力熵 / 有效秩诊断

核心假设：TabPFN v2 的特征间注意力 (AlongRowAttention) 权重矩阵 A 的每行是
softmax 概率分布；随特征维度 d 增大，权重被摊平 -> 归一化注意力熵上升 -> 有效秩
增长停滞 -> "注意力失焦"，导致高维性能退化。

诊断指标 (逐层, 12 层 AlongRowAttention)：
  - H_norm   : 归一化平均行熵 H / log(C)   (0=完全聚焦, 1=完全均匀)
  - eff_rank : 有效秩 exp(H)               (等效参与的特征 token 数)
  - eff_ratio: 有效秩占比 exp(H)/C
  - top1_mass: 最大注意力权重均值
  - top10_mass: top-10 注意力质量占比

同时记录 TabPFN / RF / XGBoost / LogisticReg 的性能-维度曲线，供相关性分析。

用法:
  python attention_dilution_experiment.py --quick          # 最小验证
  python attention_dilution_experiment.py --datasets all   # 全量
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor

from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.preprocessing import PreprocessorConfig
from tabpfn.architectures.tabpfn_v2 import AlongRowAttention

DATA_DIR = r"D:\graduation_data"
OUT_DIR = r"D:\graduation_project\benchmark_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------- 数据加载 ----------------
def load_dataset(name, max_samples=1200, seed=42):
    """返回 (X, y, task)，特征固定随机排列（嵌套子集用）"""
    if name == "ibd":
        d = np.load(os.path.join(DATA_DIR, "ibd.npz"))
        X, y, task = d["X"], d["y"], "class"
    elif name == "age_archs4":
        d = np.load(os.path.join(DATA_DIR, "age_archs4.npz"))
        X, y, task = d["X"], d["y"], "reg"
    elif name == "gisette":
        d = np.load(os.path.join(DATA_DIR, "gisette_41026.npz"))
        X, y, task = d["X"], d["y"], "class"
    elif name == "madelon":
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml(data_id=1485, return_X_y=True, as_frame=False, parser="liac-arff")
        X = np.asarray(X, dtype=np.float32)
        y = y.astype(np.int32)
        task = "class"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    # 控制样本量（分层抽样，保证类别比例）
    if len(y) > max_samples:
        if task == "class":
            X, _, y, _ = train_test_split(
                X, y, train_size=max_samples, random_state=seed, stratify=y
            )
        else:
            idx = np.random.RandomState(seed).choice(len(y), max_samples, replace=False)
            X, y = X[idx], y[idx]
    return X, y, task


def build_split(X, y, task, n_train=600, n_test=200, seed=42):
    """固定训练/测试划分，特征标准化，返回嵌套子集用的固定特征排列"""
    if task == "class":
        # 每类至少留若干样本
        classes = np.unique(y)
        per_class_train = max(10, n_train // len(classes))
        per_class_test = max(5, n_test // len(classes))
        tr_idx, te_idx = [], []
        rng = np.random.RandomState(seed)
        for c in classes:
            ci = np.where(y == c)[0]
            ci = rng.permutation(ci)
            tr_idx.extend(ci[:per_class_train])
            te_idx.extend(ci[per_class_train:per_class_train + per_class_test])
        tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)
    else:
        tr_idx, te_idx = train_test_split(
            np.arange(len(y)), train_size=n_train, test_size=n_test, random_state=seed
        )
    Xtr, Xte = X[tr_idx].astype(np.float64), X[te_idx].astype(np.float64)
    ytr, yte = y[tr_idx], y[te_idx]
    if task == "class":
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        ytr = le.fit_transform(ytr)
        yte = le.transform(yte)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    perm = np.random.RandomState(seed).permutation(X.shape[1])
    return Xtr, Xte, ytr, yte, perm


# ---------------- 注意力诊断 ----------------
def make_tabpfn(task, max_features, n_estimators=1, device="cuda"):
    version = ModelVersion.V2
    cls = TabPFNClassifier if task == "class" else TabPFNRegressor
    cfg = {
        "PREPROCESS_TRANSFORMS": [
            PreprocessorConfig("quantile_norm", max_features_per_estimator=max_features + 20)
        ],
        "MAX_NUMBER_OF_FEATURES": max_features + 20,
    }
    return cls.create_default_for_version(
        version, device=device, n_estimators=n_estimators,
        inference_config=cfg, ignore_pretraining_limits=True
    )


def measure_attention(model, Xte, max_rows=8, head_chunk=128, topk=10, tau=1.0):
    """
    挂 hook 到全部 12 层 AlongRowAttention，分块计算注意力诊断指标。
    tau: 注意力温度缩放因子，A=softmax(qk^T/(tau*sqrt(D)))，与温度干预前向保持一致。
    返回 dict: {layer_i: {H_norm, eff_rank, eff_ratio, top1_mass, top10_mass, C, H, D}}
    """
    net = model.models_[0]
    attn_mods = [t for n, t in net.named_modules() if isinstance(t, AlongRowAttention)]
    results = {}

    def compute_layer(layer_name, mod, q_raw, k_raw):
        H, D = mod.num_heads, mod.head_dim
        Br = q_raw.shape[0]
        q = q_raw.float().view(Br, -1, H, D).transpose(1, 2)  # (Br,H,C,D)
        k = k_raw.float().view(Br, -1, H, D).transpose(1, 2)
        C = q.shape[2]
        # 采样行 (样本)，避免全量 Br×C×C
        r = min(max_rows, Br)
        rows = torch.linspace(0, Br - 1, r).long()
        q = q[rows]  # (r,H,C,D)
        k = k[rows]
        scale = tau * (D ** 0.5)
        ent_sum = 0.0
        top1_sum = 0.0
        top10_sum = 0.0
        n_rows = 0
        for s in range(0, C, head_chunk):
            qb = q[:, :, s:s + head_chunk, :]
            A = torch.softmax(qb @ k.transpose(-1, -2) / scale, dim=-1)  # (r,H,blk,C)
            ent = -(A * A.clamp_min(1e-12).log()).sum(-1)  # (r,H,blk)
            ent_sum += ent.sum().item()
            top1_sum += A.max(-1).values.sum().item()
            top10_sum += torch.topk(A, min(topk, C), dim=-1).values.sum(-1).sum().item()
            n_rows += ent.numel()
        H_mean = ent_sum / max(n_rows, 1)
        results[layer_name] = {
            "H_mean": round(H_mean, 4),
            "H_norm": round(H_mean / np.log(C), 4),
            "eff_rank": round(np.exp(H_mean), 2),
            "eff_ratio": round(np.exp(H_mean) / C, 4),
            "top1_mass": round(top1_sum / max(n_rows, 1), 5),
            "top10_mass": round(top10_sum / max(n_rows, 1), 5),
            "C": int(C), "H": int(H), "D": int(D), "rows_sampled": int(r),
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
                # 统计量已算出，立即释放本层的 q/k，避免 12 层同时持有大张量导致显存溢出
                c.pop("q", None)
                c.pop("k", None)
        hk = mod.k_projection.register_forward_hook(k_hook)
        handles += [hq, hk]
    try:
        with torch.no_grad():
            _ = model.predict(Xte)
    finally:
        for h in handles:
            h.remove()
    return results


def aggregate_attention(layers):
    """汇总所有层 + 浅/中/深层"""
    vals = list(layers.values())
    def avg(key, subset):
        return round(float(np.mean([v[key] for v in subset])), 5)
    n = len(vals)
    return {
        "all": {
            "H_norm": avg("H_norm", vals),
            "eff_rank": avg("eff_rank", vals),
            "eff_ratio": avg("eff_ratio", vals),
            "top1_mass": avg("top1_mass", vals),
            "top10_mass": avg("top10_mass", vals),
            "C": vals[0]["C"],
        },
        "shallow": {"H_norm": avg("H_norm", vals[:n // 3])},
        "middle": {"H_norm": avg("H_norm", vals[n // 3:2 * n // 3])},
        "deep": {"H_norm": avg("H_norm", vals[2 * n // 3:])},
        "per_layer": layers,
    }


# ---------------- 基线性能 ----------------
def eval_baselines(task, Xtr, Xte, ytr, yte):
    out = {}
    if task == "class":
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        ytr = le.fit_transform(ytr)
        yte = le.transform(yte)
        models = {
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "XGBoost": XGBClassifier(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1),
            "LogReg": LogisticRegression(max_iter=3000, random_state=42),
        }
        for name, m in models.items():
            try:
                m.fit(Xtr, ytr)
                out[name] = round(float(accuracy_score(yte, m.predict(Xte))), 4)
            except Exception as e:
                out[name] = f"ERR:{type(e).__name__}"
    else:
        models = {
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "XGBoost": XGBRegressor(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1),
            "Ridge": Ridge(),
        }
        for name, m in models.items():
            try:
                m.fit(Xtr, ytr)
                out[name] = round(float(r2_score(yte, m.predict(Xte))), 4)
            except Exception as e:
                out[name] = f"ERR:{type(e).__name__}"
    return out


# ---------------- 单数据集维度扫描 ----------------
def run_scan(dataset, dims, n_train=600, n_test=200, max_samples=1200, seed=42,
             measure_baselines=True, max_rows=8):
    print(f"\n{'='*70}\n数据集: {dataset}  维度网格: {dims}", flush=True)
    X, y, task = load_dataset(dataset, max_samples=max_samples, seed=seed)
    Xtr, Xte, ytr, yte, perm = build_split(X, y, task, n_train, n_test, seed)
    print(f"  载入 X={X.shape} task={task} -> train={Xtr.shape} test={Xte.shape}", flush=True)
    metric = "accuracy" if task == "class" else "r2"
    records = []
    for d in dims:
        d = min(d, X.shape[1])
        cols = perm[:d]
        xtr, xte = Xtr[:, cols], Xte[:, cols]
        t0 = time.time()
        rec = {"d": d, "metric": metric, "C": None, "TabPFN": None, "attention": None, "baselines": {}}
        # 1) TabPFN 性能 + 注意力诊断（同一次 predict）
        try:
            m = make_tabpfn(task, d, n_estimators=1)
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
        print(f"  d={d:5d} C={str(rec['C']):>5s} | TabPFN={str(rec['TabPFN']):>7s} "
              f"| H_norm={a.get('H_norm','-')} eff_rank={a.get('eff_rank','-')} "
              f"top1={a.get('top1_mass','-')} | base={rec['baselines']} | {rec['time']}s", flush=True)
        records.append(rec)
    return {"dataset": dataset, "task": task, "n_train": n_train, "n_test": n_test,
            "metric": metric, "records": records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="最小验证: IBD+Gisette, d<=500")
    ap.add_argument("--datasets", default="ibd,gisette,madelon", help="逗号分隔")
    ap.add_argument("--dims", default="", help="逗号分隔维度, 默认自动")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--out", default="attention_dilution_results.json")
    args = ap.parse_args()

    if args.quick:
        datasets = ["ibd", "gisette"]
        dims_map = {"ibd": [50, 100, 200, 400, 500], "gisette": [50, 100, 200, 400, 500]}
    else:
        datasets = [x.strip() for x in args.datasets.split(",")]
        dims_map = {}
    dims_override = [int(x) for x in args.dims.split(",")] if args.dims else None

    all_results = {"config": vars(args), "datasets": {}}
    t_start = time.time()
    for ds in datasets:
        dims = dims_override or dims_map.get(ds, [50, 100, 200, 500, 1000, 2000, 5000, 10000])
        all_results["datasets"][ds] = run_scan(
            ds, dims, n_train=args.n_train, n_test=args.n_test,
            max_samples=args.max_samples, measure_baselines=not args.no_baselines,
            max_rows=args.max_rows
        )
        # 增量保存，防止中断丢失
        all_results["elapsed_sec"] = round(time.time() - t_start, 1)
        with open(os.path.join(OUT_DIR, args.out), "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n完成，总耗时 {all_results['elapsed_sec']}s，结果 -> {os.path.join(OUT_DIR, args.out)}", flush=True)


if __name__ == "__main__":
    main()
