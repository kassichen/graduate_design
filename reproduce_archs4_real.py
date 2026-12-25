"""
严格复现论文: "The Limitations of TabPFN for High-Dimensional RNA-seq Analysis"
基于 ARCHS4 原始数据提取的两个真实数据集:
  - Age-ARCHS4: 57873样本 × 10000基因, 回归(预测年龄)
  - IBD:         2489样本 × 10000基因, 3分类(UC/CD/Control)

论文核心实验逻辑:
  Phase 1 (等条件): 所有模型使用相同特征数(500), TabPFN 有竞争力
  Phase 2 (非等条件): TabPFN 受限500维, 传统方法用全部10000维 -> 传统方法反超

运行: D:/miniconda/envs/cfm/python.exe reproduce_archs4_real.py
"""
import os, time, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

RAW = r'D:\graduation_project\raw_data'
OUT = r'D:\graduation_project\benchmark_results'
os.makedirs(OUT, exist_ok=True)

# 模型检测
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
import xgboost as xgb
print('✅ TabPFN v2 / XGBoost / RandomForest / Linear 已就绪', flush=True)

N_FEAT_TABPFN = 500
rng = np.random.RandomState(42)
all_results = {}


def run_experiment(name, X, y, is_regression):
    print(f"\n{'='*70}\n📊 {name}: X={X.shape}, {'回归' if is_regression else '分类'}\n{'='*70}", flush=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42,
        stratify=None if is_regression else y
    )
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr.astype(np.float64))
    X_te = sc.transform(X_te.astype(np.float64))

    # 固定 500 维特征子集
    idx = rng.choice(X.shape[1], N_FEAT_TABPFN, replace=False)
    X_tr_500, X_te_500 = X_tr[:, idx], X_te[:, idx]

    def score_fn(yt, yp):
        return r2_score(yt, yp) if is_regression else accuracy_score(yt, yp)

    metric = 'R2' if is_regression else 'Accuracy'
    res = {'n_samples': X.shape[0], 'n_features': X.shape[1], 'metric': metric}

    # ---------- Phase 1: 等条件 500 维 ----------
    print(f"\n── Phase 1: 等条件 (全部模型 500 维) [{metric}] ──", flush=True)
    phase1 = {}
    # TabPFN v2 (500维, 样本限制10000)
    try:
        sub = rng.choice(len(y_tr), min(10000, len(y_tr)), replace=False)
        t0 = time.time()
        if is_regression:
            m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device='cuda', n_estimators=2)
        else:
            m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device='cuda', n_estimators=2)
        m.fit(X_tr_500[sub], y_tr[sub])
        s = score_fn(y_te, m.predict(X_te_500))
        phase1['TabPFN v2 (500维)'] = (s, time.time()-t0)
        print(f"  TabPFN v2:    {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  ❌ TabPFN v2: {type(e).__name__}: {str(e)[:100]}", flush=True)
        phase1['TabPFN v2 (500维)'] = (None, None)

    # RF / XGB / Linear (500维)
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) if is_regression \
        else RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    t0 = time.time(); rf.fit(X_tr_500, y_tr)
    s = score_fn(y_te, rf.predict(X_te_500)); phase1['RF (500维)'] = (s, time.time()-t0)
    print(f"  RF:           {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    xm = xgb.XGBRegressor(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1) if is_regression \
        else xgb.XGBClassifier(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1)
    t0 = time.time(); xm.fit(X_tr_500, y_tr)
    s = score_fn(y_te, xm.predict(X_te_500)); phase1['XGBoost (500维)'] = (s, time.time()-t0)
    print(f"  XGBoost:      {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    lm = Ridge(alpha=1.0) if is_regression else LogisticRegression(max_iter=5000, random_state=42)
    t0 = time.time(); lm.fit(X_tr_500, y_tr)
    s = score_fn(y_te, lm.predict(X_te_500)); phase1['Linear (500维)'] = (s, time.time()-t0)
    print(f"  {'Ridge' if is_regression else 'LogisticReg'}:      {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    # ---------- Phase 2: 非等条件 ----------
    print(f"\n── Phase 2: 非等条件 (TabPFN 500维 vs 传统方法全{X.shape[1]}维) ──", flush=True)
    phase2 = {'TabPFN v2 (受限500维)': phase1['TabPFN v2 (500维)']}

    rf2 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) if is_regression \
        else RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    t0 = time.time(); rf2.fit(X_tr, y_tr)
    s = score_fn(y_te, rf2.predict(X_te)); phase2['RF (全10000维)'] = (s, time.time()-t0)
    print(f"  RF (全):      {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    xm2 = xgb.XGBRegressor(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1) if is_regression \
        else xgb.XGBClassifier(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1)
    t0 = time.time(); xm2.fit(X_tr, y_tr)
    s = score_fn(y_te, xm2.predict(X_te)); phase2['XGBoost (全10000维)'] = (s, time.time()-t0)
    print(f"  XGBoost (全): {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    lm2 = Ridge(alpha=1.0) if is_regression else LogisticRegression(max_iter=5000, random_state=42)
    t0 = time.time(); lm2.fit(X_tr, y_tr)
    s = score_fn(y_te, lm2.predict(X_te)); phase2[f"{'Ridge' if is_regression else 'LogisticReg'} (全10000维)"] = (s, time.time()-t0)
    print(f"  {'Ridge' if is_regression else 'LogisticReg'} (全):  {metric}={s:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    res['phase1'] = {k: (v[0], v[1]) for k, v in phase1.items()}
    res['phase2'] = {k: (v[0], v[1]) for k, v in phase2.items()}
    all_results[name] = res


# IBD 分类
ibd = np.load(os.path.join(RAW, 'ibd.npz'))
run_experiment('IBD (GSE193677)', ibd['X'], ibd['y'], False)

# Age-ARCHS4 回归
age_path = os.path.join(RAW, 'age_archs4.npz')
if os.path.exists(age_path):
    age = np.load(age_path)
    run_experiment('Age-ARCHS4', age['X'], age['y'], True)

# 保存结果
jpath = os.path.join(OUT, 'reproduce_archs4_real.json')
with open(jpath, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
print(f"\n📁 结果已保存: {jpath}", flush=True)
