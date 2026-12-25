"""
TabICL Demo — 体验"大样本"下的表格基础模型
============================================
TabICL (ICML 2025) 是 TabPFN 的大规模版本：
  - 支持最多 50 万行数据
  - 使用两阶段架构（列注意力 → 行注意力）
  - pip install tabicl 即可使用

本 Demo 展示：
  1. TabICL 在小样本下的表现
  2. TabICL 在大样本下的表现
  3. 特征维度增加时，模型的性能变化
"""

import numpy as np
import time
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# =============================================
# 检查环境
# =============================================
try:
    from tabicl import TabICLClassifier
    print("✅ TabICL 导入成功")
except ImportError:
    print("❌ 请先运行: pip install tabicl")
    exit(1)

# =============================================
# Demo 1: 小样本场景（TabPFN 的舒适区）
# =============================================
print("\n" + "=" * 70)
print("📌 Demo 1: 小样本场景 (200 samples, 10 features)")
print("=" * 70)

# 生成一个低维小样本数据集
X, y = make_classification(
    n_samples=200, n_features=10,
    n_informative=5, n_redundant=2, n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"训练样本: {X_train.shape[0]}, 测试样本: {X_test.shape[0]}, 特征: {X_train.shape[1]}")

# 对比模型：随机森林
start = time.time()
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))
rf_time = time.time() - start
print(f"随机森林:  准确率={rf_acc:.4f}  耗时={rf_time:.4f}s")

# TabICL
start = time.time()
clf = TabICLClassifier(n_estimators=4, device='cuda')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
tabicl_acc = accuracy_score(y_test, y_pred)
tabicl_time = time.time() - start
print(f"TabICL:    准确率={tabicl_acc:.4f}  耗时={tabicl_time:.4f}s")
print(f"  (TabICL 不需要训练，fit 只做预处理，推理在一次前向传播中完成)")

# =============================================
# Demo 2: 大样本场景（TabPFN 的瓶颈区）
# =============================================
print("\n" + "=" * 70)
print("📌 Demo 2: 大样本场景 (5000 samples, 50 features)")
print("=" * 70)
print("  → 这是 TabPFN 开始吃力的大样本场景")

X, y = make_classification(
    n_samples=5000, n_features=50,
    n_informative=15, n_redundant=10, n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"训练样本: {X_train.shape[0]}, 测试样本: {X_test.shape[0]}, 特征: {X_train.shape[1]}")

# 随机森林
start = time.time()
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))
rf_time = time.time() - start
print(f"随机森林:  准确率={rf_acc:.4f}  耗时={rf_time:.4f}s")

# TabICL (大样本模式)
start = time.time()
clf = TabICLClassifier(n_estimators=4, device='cuda')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
tabicl_acc = accuracy_score(y_test, y_pred)
tabicl_time = time.time() - start
print(f"TabICL:    准确率={tabicl_acc:.4f}  耗时={tabicl_time:.4f}s")

# =============================================
# Demo 3: 特征维度对性能的影响
# =============================================
print("\n" + "=" * 70)
print("📌 Demo 3: 特征维度对模型性能的影响")
print("=" * 70)
print("  → 固定样本数，逐步增加特征维度，观察准确率变化")
print("  → 这就是你课题关注的核心现象：Attention 失焦")

N_SAMPLES = 500
DIMS = [10, 50, 100, 200, 500]  # 逐步增加维度

results = []
for n_features in DIMS:
    n_info = max(1, int(n_features * 0.3))
    X, y = make_classification(
        n_samples=N_SAMPLES, n_features=n_features,
        n_informative=n_info, n_classes=2, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 随机森林
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    # TabICL
    try:
        start = time.time()
        clf = TabICLClassifier(n_estimators=2, device='cuda')
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        tabicl_acc = accuracy_score(y_test, y_pred)
        t_time = time.time() - start
        results.append({'dim': n_features, 'rf': rf_acc, 'tabicl': tabicl_acc, 'time': t_time})
        print(f"  维度={n_features:>4}: 随机森林={rf_acc:.4f}  TabICL={tabicl_acc:.4f}  耗时={t_time:.4f}s")
    except Exception as e:
        print(f"  维度={n_features:>4}: 随机森林={rf_acc:.4f}  TabICL=❌({e})")
        results.append({'dim': n_features, 'rf': rf_acc, 'tabicl': None, 'time': None})

# 结果分析
print("\n" + "=" * 70)
print("📋 维度影响总结")
print("=" * 70)
print(f"{'维度':<10} {'随机森林':<15} {'TabICL':<15}")
print("-" * 40)
for r in results:
    tp = r['tabicl']
    if tp is not None:
        print(f"{r['dim']:<10} {r['rf']:<15.4f} {tp:<15.4f}")
    else:
        print(f"{r['dim']:<10} {r['rf']:<15.4f} {'N/A':<15}")

print("\n" + "=" * 70)
print("✅ Demo 完成！")
print("=" * 70)