"""
复现 "The Limitations of TabPFN for High-Dimensional RNA-seq Analysis"
====================================================================
论文核心实验逻辑：
1. 在高维基因数据上，对比 TabPFN 和传统方法的表现
2. 当所有方法使用相同数量的特征(500)时，TabPFN 有竞争力
3. 但当传统方法用全部特征而 TabPFN 只能用 500 维时，TabPFN 落后

由于原始 ARCHS4 数据(45GB)不便直接下载，我们使用公开高维生物数据集
来复现论文的核心实验逻辑。

数据集：
- Arcene:     200样本 × 10000特征（质谱癌症数据）
- Madelon:    2600样本 × 500特征（含噪声，专门设计）
- Gisette:    7000样本 × 5000特征（数字识别）
"""

import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# =============================================
# 检查模型可用性
# =============================================
print("=" * 70)
print("🧬 复现: The Limitations of TabPFN for High-Dimensional RNA-seq Analysis")
print("=" * 70)

# 检查 TabPFN
try:
    from tabpfn import TabPFNClassifier
    MODEL_NAME = "TabPFN"
    print(f"✅ {MODEL_NAME} 已安装")
except ImportError:
    try:
        from tabicl import TabICLClassifier
        TabPFNClassifier = None
        TabICLClassifier = TabICLClassifier
        MODEL_NAME = "TabICL"
        print(f"✅ {MODEL_NAME} 已安装（作为 TabPFN 替代）")
    except ImportError:
        print("❌ TabPFN 和 TabICL 都未安装，将仅跑传统方法作为参考")
        TabPFNClassifier = None
        TabICLClassifier = None
        MODEL_NAME = None

# =============================================
# 定义数据集 (用 sklearn fetch_openml)
# =============================================
# data_id 从 OpenML 获取
datasets_to_try = [
    # (名称, data_id, 描述)
    ('Arcene', 1458, '质谱数据: 200样本 × 10000特征, 癌症vs正常'),
    ('Madelon', 1485, '人工噪声: 2600样本 × 500特征, 仅20个有用'),
    ('Gisette', 1467, '数字识别: 7000样本 × 5000特征'),
]

results = []

for name, data_id, desc in datasets_to_try:
    print(f"\n{'='*70}")
    print(f"📊 数据集: {name}")
    print(f"   {desc}")
    print(f"{'='*70}")
    
    try:
        # 下载数据
        print(f"\n   正在从 OpenML 下载 (data_id={data_id})...")
        X, y = fetch_openml(data_id=data_id, return_X_y=True, as_frame=False)
        
        # 转换为 float32
        X = X.astype(np.float32)
        
        # 处理标签: 确保是 0/1
        y = y.astype(int)
        y = (y == y.max()).astype(np.int32)
        
        print(f"   样本数: {X.shape[0]}, 特征数: {X.shape[1]}")
        
        # 分割
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 标准化
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        # ---- 实验 1: 等特征数比较 (500维) ----
        print(f"\n   ═══════════════════════════════════════")
        print(f"   🔬 实验 A: 等特征比较 (受限500维)")
        print(f"   ═══════════════════════════════════════")
        
        n_feat = min(X.shape[1], 500)
        np.random.seed(42)
        idx = np.random.choice(X.shape[1], n_feat, replace=False)
        
        X_tr_sub = X_train_s[:, idx]
        X_te_sub = X_test_s[:, idx]
        
        # 逻辑回归
        t0 = time.time()
        lr = LogisticRegression(max_iter=5000).fit(X_tr_sub, y_train)
        lr_acc_500 = accuracy_score(y_test, lr.predict(X_te_sub))
        t_lr = time.time() - t0
        
        # 随机森林
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=200).fit(X_tr_sub, y_train)
        rf_acc_500 = accuracy_score(y_test, rf.predict(X_te_sub))
        t_rf = time.time() - t0
        
        print(f"   逻辑回归:  准确率={lr_acc_500:.4f}  {t_lr:.2f}s")
        print(f"   随机森林:  准确率={rf_acc_500:.4f}  {t_rf:.2f}s")
        
        # TabPFN/TabICL
        tab_acc_500 = -1
        t_tab = -1
        if MODEL_NAME == "TabPFN":
            try:
                t0 = time.time()
                clf = TabPFNClassifier(device='cuda', N_ensemble_configurations=2)
                clf.fit(X_tr_sub, y_train)
                tab_acc_500 = accuracy_score(y_test, clf.predict(X_te_sub))
                t_tab = time.time() - t0
                print(f"   TabPFN:    准确率={tab_acc_500:.4f}  {t_tab:.2f}s")
            except Exception as e:
                print(f"   ❌ TabPFN 出错: {e}")
        elif MODEL_NAME == "TabICL":
            try:
                t0 = time.time()
                clf = TabICLClassifier(n_estimators=4, device='cuda')
                clf.fit(X_tr_sub, y_train)
                tab_acc_500 = accuracy_score(y_test, clf.predict(X_te_sub))
                t_tab = time.time() - t0
                print(f"   TabICL:    准确率={tab_acc_500:.4f}  {t_tab:.2f}s")
            except Exception as e:
                print(f"   ❌ TabICL 出错: {e}")
        
        # ---- 实验 2: 传统方法用全部特征 ----
        print(f"\n   ═══════════════════════════════════════")
        print(f"   🔬 实验 B: 传统方法使用全部特征 ({X.shape[1]}维)")
        print(f"   ═══════════════════════════════════════")
        
        # 逻辑回归 (全特征)
        t0 = time.time()
        lr_full = LogisticRegression(max_iter=5000).fit(X_train_s, y_train)
        lr_acc_full = accuracy_score(y_test, lr_full.predict(X_test_s))
        t_lr_full = time.time() - t0
        print(f"   逻辑回归(全):  准确率={lr_acc_full:.4f}  {t_lr_full:.2f}s")
        
        # 随机森林 (全特征)
        t0 = time.time()
        rf_full = RandomForestClassifier(n_estimators=200).fit(X_train_s, y_train)
        rf_acc_full = accuracy_score(y_test, rf_full.predict(X_test_s))
        t_rf_full = time.time() - t0
        print(f"   随机森林(全):  准确率={rf_acc_full:.4f}  {t_rf_full:.2f}s")
        
        # ---- 汇总 ----
        print(f"\n   ═══════════════════════════════════════")
        print(f"   📋 实验结果汇总")
        print(f"   ═══════════════════════════════════════")
        print(f"   {'方法':<28} {'准确率':<10}")
        print(f"   {'-'*38}")
        print(f"   {'逻辑回归 (500维)':<28} {lr_acc_500:<10.4f}")
        print(f"   {'随机森林 (500维)':<28} {rf_acc_500:<10.4f}")
        if tab_acc_500 >= 0:
            print(f"   {f'{MODEL_NAME} (500维)':<28} {tab_acc_500:<10.4f}")
        print(f"   {'逻辑回归 (全特征)':<28} {lr_acc_full:<10.4f}")
        print(f"   {'随机森林 (全特征)':<28} {rf_acc_full:<10.4f}")
        
        # ---- 论文结论验证 ----
        print(f"\n   🔍 论文结论验证:")
        if tab_acc_500 >= 0:
            print(f"     条件 A (等特征500维): {MODEL_NAME} = {tab_acc_500:.4f} vs 随机森林 = {rf_acc_500:.4f}")
            print(f"     条件 B (传统全特征): 随机森林(全{X.shape[1]}维) = {rf_acc_full:.4f}")
            if rf_acc_full > tab_acc_500 and tab_acc_500 > 0:
                print(f"     ✅ 验证论文: 全特征传统方法 > {MODEL_NAME}(受限)")
            elif rf_acc_full <= tab_acc_500:
                print(f"     ⚠️ 本数据集中 {MODEL_NAME}(受限) 仍具竞争力")
            else:
                print(f"     — 无法比较")
        
        results.append({
            'dataset': name, 'n_feat': X.shape[1], 'n_samp': X.shape[0],
            'lr_500': lr_acc_500, 'rf_500': rf_acc_500,
            'tab_500': tab_acc_500, 'lr_full': lr_acc_full, 'rf_full': rf_acc_full
        })
        
    except Exception as e:
        print(f"\n   ❌ 数据集 {name} 加载失败: {e}")

# =============================================
# 总体结论
# =============================================
print(f"\n\n{'='*70}")
print("📋 总体复现结论")
print("="*70)
print(f"{'数据集':<20} {'样本×特征':<16} {f'{MODEL_NAME}(500)':<15} {'随机森林(全)':<15} {'论文验证':<15}")
print("-"*70)
for r in results:
    tab_s = f"{r['tab_500']:.4f}" if r['tab_500'] >= 0 else 'N/A'
    verified = "✅ 验证" if r['rf_full'] > r['tab_500'] and r['tab_500'] > 0 else "—"
    print(f"{r['dataset']:<20} {r['n_samp']}×{r['n_feat']:<10} {tab_s:<15} {r['rf_full']:<15.4f} {verified:<15}")

print(f"\n{'='*70}")
print("✅ 复现完成!")
print("="*70)