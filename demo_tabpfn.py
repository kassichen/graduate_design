"""
TabPFN 基础 Demo
================
基于 TabPFN 官方代码库的快速演示。
展示：用 TabPFN 做分类，并与传统模型对比。
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import time

# =============================================
# 第一步：生成合成数据（低维小样本，适合 TabPFN）
# =============================================
print("=" * 60)
print("TabPFN Demo - 表格基础模型快速体验")
print("=" * 60)

# 生成一个 10 特征的分类数据集，200 个样本
X, y = make_classification(
    n_samples=200,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"\n📊 数据信息:")
print(f"   训练样本: {X_train.shape[0]}")
print(f"   测试样本: {X_test.shape[0]}")
print(f"   特征维度: {X_train.shape[1]}")
print(f"   类别数: {len(np.unique(y))}")

# =============================================
# 第二步：训练传统模型作为对比
# =============================================
print("\n" + "=" * 60)
print("传统模型训练中...")
print("=" * 60)

# 逻辑回归
start = time.time()
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_time = time.time() - start
lr_acc = accuracy_score(y_test, lr.predict(X_test))
print(f"   逻辑回归: 准确率={lr_acc:.4f}  耗时={lr_time:.4f}s")

# 随机森林
start = time.time()
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
rf_time = time.time() - start
rf_acc = accuracy_score(y_test, rf.predict(X_test))
print(f"   随机森林: 准确率={rf_acc:.4f}  耗时={rf_time:.4f}s")

# =============================================
# 第三步：TabPFN
# =============================================
print("\n" + "=" * 60)
print("TabPFN 推理中（无需训练，一次前向传播）...")
print("=" * 60)

try:
    from tabpfn import TabPFNClassifier

    start = time.time()
    classifier = TabPFNClassifier(
        device='cuda',                # 用 GPU 加速
        N_ensemble_configurations=4    # 集成数量（越多越准，但越慢）
    )
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    tabpfn_time = time.time() - start
    tabpfn_acc = accuracy_score(y_test, y_pred)

    print(f"\n✅ TabPFN 分类结果:")
    print(f"   准确率: {tabpfn_acc:.4f}")
    print(f"   推理耗时: {tabpfn_time:.4f}s")
    print(f"   (注意：TabPFN 不需要训练，fit 只是缓存数据)")

    print(f"\n📊 性能对比:")
    print(f"   {'模型':<20} {'准确率':<12} {'耗时':<12}")
    print(f"   {'-'*44}")
    print(f"   {'逻辑回归':<20} {lr_acc:<12.4f} {lr_time:<12.4f}s")
    print(f"   {'随机森林':<20} {rf_acc:<12.4f} {rf_time:<12.4f}s")
    print(f"   {'TabPFN':<20} {tabpfn_acc:<12.4f} {tabpfn_time:<12.4f}s")

    # 输出概率（可查看置信度）
    y_prob = classifier.predict_proba(X_test)
    print(f"\n📈 前 5 个测试样本的预测概率:")
    for i in range(5):
        print(f"   样本 {i+1}: 类别0={y_prob[i][0]:.4f}  类别1={y_prob[i][1]:.4f}  → 预测={y_pred[i]}")

except ImportError as e:
    print(f"\n❌ TabPFN 未安装: {e}")
    print("请运行: pip install tabpfn")
except Exception as e:
    print(f"\n❌ TabPFN 运行出错: {e}")
    print("这可能是兼容性问题，尝试使用 CPU 模式...")
    try:
        from tabpfn import TabPFNClassifier
        classifier = TabPFNClassifier(device='cpu', N_ensemble_configurations=2)
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)
        tabpfn_acc = accuracy_score(y_test, y_pred)
        print(f"\n✅ TabPFN (CPU 模式) 分类准确率: {tabpfn_acc:.4f}")
    except Exception as e2:
        print(f"\n❌ CPU 模式也失败了: {e2}")

print("\n" + "=" * 60)
print("✅ Demo 完成！")
print("=" * 60)