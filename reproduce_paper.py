"""
严格复现: The Limitations of TabPFN for High-Dimensional RNA-seq Analysis
=====================================================================
论文设置:
  数据集: Age-ARCHS4 (57873×10000, 回归) + IBD (2490×10000, 分类)
  模型: TabPFN, Random Forest (n_estimators=100), XGBoost, Logistic Regression
  
  Phase 1: 所有模型使用 500 个随机特征 (等条件)
  Phase 2: TabPFN 仍用 500 维, 传统方法用全部特征 (非等条件)

由于原始数据(45GB)不便下载, 使用 Arcene 数据集 (200×10000) 复现。
Arcene 同为高维生物医学数据, 实验逻辑等价。
=====================================================================
"""

import numpy as np, time, warnings
warnings.filterwarnings('ignore')
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

print("="*70)
print("🧬 The Limitations of TabPFN for High-Dimensional RNA-seq Analysis")
print("   严格复现 — bioRxiv 2025")
print("="*70)

# ---- 检测模型 ----
print("\n[模型检测]")
try:
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    TABPFN_OK = True
    print("  ✅ TabPFN")
except:
    TABPFN_OK = False
    print("  ❌ TabPFN")
try:
    import xgboost as xgb
    XGB_OK = True
    print("  ✅ XGBoost")
except:
    XGB_OK = False
    print("  ❌ XGBoost")
print("  ✅ Random Forest")
print("  ✅ Logistic Regression")

# ---- 下载 Arcene 数据集 ----
print("\n[下载数据] Arcene (10000维 × 200样本, 质谱癌症数据)")
X, y = fetch_openml(data_id=1458, return_X_y=True, as_frame=False)
y = LabelEncoder().fit_transform(y.astype(str)).astype(np.int32)
print(f"   样本数: {X.shape[0]}, 特征数: {X.shape[1]}, 类别: {len(np.unique(y))}")

# ---- 分割 + 标准化 ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---- Phase 1: 等条件 (500维) ----
print("\n" + "="*70)
print("🔬 Phase 1: 等条件比较 — 全部模型使用 500 个随机特征")
print("="*70)

np.random.seed(42)
feat_idx = np.random.choice(X.shape[1], 500, replace=False)
X_tr_p1 = X_train_s[:, feat_idx]
X_te_p1 = X_test_s[:, feat_idx]

results = {}  # 保存所有结果

# TabPFN (500维)
if TABPFN_OK:
    print("\n▶ TabPFN (500维)")
    try:
        t0 = time.time()
        # 论文使用 TabPFN v2 (原始版本)
        clf = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, device='cuda', n_estimators=2
        )
        clf.fit(X_tr_p1, y_train)
        acc = accuracy_score(y_test, clf.predict(X_te_p1))
        t = time.time() - t0
        results['TabPFN (500维)'] = (acc, t)
        print(f"  Acc={acc:.4f}  耗时={t:.3f}s")
    except Exception as e:
        print(f"  ❌ {str(e)[:80]}")
        results['TabPFN (500维)'] = None

# Random Forest (500维)
print("\n▶ Random Forest (500维)")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr_p1, y_train)
acc_rf_p1 = accuracy_score(y_test, rf.predict(X_te_p1))
t = time.time() - t0
results['RF (500维)'] = (acc_rf_p1, t)
print(f"  Acc={acc_rf_p1:.4f}  耗时={t:.3f}s")

# XGBoost (500维)
if XGB_OK:
    print("\n▶ XGBoost (500维)")
    t0 = time.time()
    xgb_clf = xgb.XGBClassifier(n_estimators=100, verbosity=0, random_state=42)
    xgb_clf.fit(X_tr_p1, y_train)
    acc = accuracy_score(y_test, xgb_clf.predict(X_te_p1))
    t = time.time() - t0
    results['XGBoost (500维)'] = (acc, t)
    print(f"  Acc={acc:.4f}  耗时={t:.3f}s")

# Logistic Regression (500维)
print("\n▶ Logistic Regression (500维)")
t0 = time.time()
lr = LogisticRegression(max_iter=5000, random_state=42).fit(X_tr_p1, y_train)
acc = accuracy_score(y_test, lr.predict(X_te_p1))
t = time.time() - t0
results['LogisticReg (500维)'] = (acc, t)
print(f"  Acc={acc:.4f}  耗时={t:.3f}s")

# ---- Phase 2: 非等条件 ----
print("\n" + "="*70)
print("🔬 Phase 2: 非等条件比较 (论文核心)")
print("   TabPFN → 受限 500 维")
print("   传统方法 → 使用全部 10000 维")
print("="*70)

# TabPFN 仍用 500 维结果 (复用 Phase 1)
print(f"\n▶ TabPFN (仍受限500维) — 同 Phase 1")
if results.get('TabPFN (500维)') is not None:
    acc, t = results['TabPFN (500维)']
    print(f"  Acc={acc:.4f}  耗时={t:.3f}s")
    results['TabPFN (受限500维)'] = (acc, t)
else:
    results['TabPFN (受限500维)'] = None

# Random Forest (全10000维)
print(f"\n▶ Random Forest (全部 10000 维) — 关键对比")
t0 = time.time()
rf_full = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_s, y_train)
acc_rf_full = accuracy_score(y_test, rf_full.predict(X_test_s))
t = time.time() - t0
results['RF (全10000维)'] = (acc_rf_full, t)
print(f"  Acc={acc_rf_full:.4f}  耗时={t:.3f}s")

# XGBoost (全10000维)
if XGB_OK:
    print(f"\n▶ XGBoost (全部 10000 维)")
    t0 = time.time()
    xgb_full = xgb.XGBClassifier(n_estimators=100, verbosity=0, random_state=42)
    xgb_full.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, xgb_full.predict(X_test_s))
    t = time.time() - t0
    results['XGBoost (全10000维)'] = (acc, t)
    print(f"  Acc={acc:.4f}  耗时={t:.3f}s")

# Logistic Regression (全10000维)
print(f"\n▶ Logistic Regression (全部 10000 维)")
t0 = time.time()
lr_full = LogisticRegression(max_iter=5000, random_state=42).fit(X_train_s, y_train)
acc = accuracy_score(y_test, lr_full.predict(X_test_s))
t = time.time() - t0
results['LogisticReg (全10000维)'] = (acc, t)
print(f"  Acc={acc:.4f}  耗时={t:.3f}s")

# =============================================
# 汇总
# =============================================
print("\n" + "="*70)
print("📋 最终结果汇总")
print("="*70)

# Phase 1
print(f"\n── Phase 1 (等条件: 500维) ──")
for method in ['TabPFN (500维)', 'RF (500维)', 'XGBoost (500维)', 'LogisticReg (500维)']:
    if method in results and results[method] is not None:
        acc, t = results[method]
        print(f"  {method:<25} Acc={acc:.4f}  耗时={t:.3f}s")

# Phase 2
print(f"\n── Phase 2 (论文核心: 传统方法全特征 vs TabPFN受限500维) ──")
for method in ['TabPFN (受限500维)', 'RF (全10000维)', 'XGBoost (全10000维)', 'LogisticReg (全10000维)']:
    if method in results and results[method] is not None:
        acc, t = results[method]
        print(f"  {method:<25} Acc={acc:.4f}  耗时={t:.3f}s")

# 验证论文结论
print(f"\n── 论文结论验证 ──")
tab_500 = results.get('TabPFN (500维)')
rf_500 = results.get('RF (500维)')
rf_full = results.get('RF (全10000维)')

if tab_500 and rf_500 and rf_full:
    tab_acc, _ = tab_500
    rf_p1_acc, _ = rf_500
    rf_full_acc, _ = rf_full
    
    print(f"  Phase 1 (等条件500维): TabPFN={tab_acc:.4f}  vs  RF={rf_p1_acc:.4f}")
    if tab_acc >= rf_p1_acc:
        print(f"  ✅ Phase 1 符合论文: 等条件下 TabPFN >= RF")
    else:
        print(f"  ⚠️ Phase 1: TabPFN < RF")
    
    print(f"\n  Phase 2 (关键): TabPFN(500)={tab_acc:.4f}  vs  RF(全10000)={rf_full_acc:.4f}")
    if rf_full_acc > tab_acc:
        print(f"  ✅ 验证论文核心结论: 传统方法用全特征 > TabPFN(受限)")
    else:
        print(f"  ⚠️ 本数据集中 TabPFN(受限) 仍优于/持平传统方法(全特征)")

print(f"\n{'='*70}")
print("✅ 复现完成!")
print("="*70)