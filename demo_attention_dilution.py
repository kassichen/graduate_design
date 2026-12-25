"""
Attention 失焦实验 Demo
=======================
核心问题：当特征维度增加时，TabPFN 的性能如何变化？
这正是你毕设要解决的问题。

实验设计：
- 保持样本数固定（比如 200 个样本）
- 逐步增加特征维度：10, 50, 100, 200, 500
- 观察 TabPFN 性能的下降趋势
"""

import numpy as np
import time
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# =============================================
# 实验设置
# =============================================
np.random.seed(42)
N_SAMPLES = 200
DIMS = [10, 50, 100, 200, 500]  # 逐步增加维度

print("=" * 70)
print("🧪 Attention 失焦实验")
print("=" * 70)
print(f"\n固定样本数: {N_SAMPLES}")
print(f"逐步增加特征维度: {DIMS}")
print(f"观察 TabPFN 准确率随维度增加的变化趋势")
print("-" * 70)

# 尝试导入 TabPFN
try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    print("\n⚠️  TabPFN 未安装，将只跑随机森林作为参考")

results = []

for n_features in DIMS:
    print(f"\n{'='*70}")
    print(f"📊 特征维度: {n_features}")
    print(f"{'='*70}")

    # 生成数据
    # 有效特征比例固定为 50%
    n_info = max(1, int(n_features * 0.3))
    n_redun = max(0, int(n_features * 0.2))
    
    X, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=n_features,
        n_informative=n_info,
        n_redundant=n_redun,
        n_classes=2,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # ----- 随机森林（对比基线） -----
    start = time.time()
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    rf_time = time.time() - start
    print(f"  随机森林: 准确率={rf_acc:.4f}  耗时={rf_time:.4f}s")

    # ----- TabPFN（如果有） -----
    if TABPFN_AVAILABLE:
        try:
            start = time.time()
            classifier = TabPFNClassifier(
                device='cuda',
                N_ensemble_configurations=2
            )
            classifier.fit(X_train, y_train)
            y_pred = classifier.predict(X_test)
            tabpfn_acc = accuracy_score(y_test, y_pred)
            tabpfn_time = time.time() - start
            print(f"  ✅ TabPFN:   准确率={tabpfn_acc:.4f}  耗时={tabpfn_time:.4f}s")
        except Exception as e:
            print(f"  ❌ TabPFN 出错: {e}")
            tabpfn_acc = None
            tabpfn_time = None
    else:
        tabpfn_acc = None
        tabpfn_time = None

    results.append({
        'dim': n_features,
        'rf_acc': rf_acc,
        'tabpfn_acc': tabpfn_acc
    })

# =============================================
# 结果总结
# =============================================
print("\n" + "=" * 70)
print("📋 实验结果汇总")
print("=" * 70)
print(f"\n{'维度':<10} {'随机森林':<15} {'TabPFN':<15} {'差距':<15}")
print("-" * 55)
for r in results:
    dim = r['dim']
    rf = r['rf_acc']
    tp = r['tabpfn_acc']
    if tp is not None:
        gap = tp - rf
        print(f"{dim:<10} {rf:<15.4f} {tp:<15.4f} {gap:<+15.4f}")
    else:
        print(f"{dim:<10} {rf:<15.4f} {'N/A':<15} {'N/A':<15}")

# 分析趋势
if TABPFN_AVAILABLE:
    tp_accs = [r['tabpfn_acc'] for r in results]
    first = tp_accs[0]
    last = tp_accs[-1]
    if first and last:
        drop = (first - last) / first * 100
        print(f"\n📉 TabPFN 准确率下降: 从 {first:.4f} → {last:.4f} ({drop:.1f}%)")
        
        rf_first = results[0]['rf_acc']
        rf_last = results[-1]['rf_acc']
        rf_drop = (rf_first - rf_last) / rf_first * 100
        print(f"📉 随机森林准确率下降: 从 {rf_first:.4f} → {rf_last:.4f} ({rf_drop:.1f}%)")
        print(f"\n🔍 如果 TabPFN 下降比随机森林更明显，就验证了 'Attention 失焦' 的假设！")

print("\n" + "=" * 70)
print("✅ 实验完成！")
print("=" * 70)