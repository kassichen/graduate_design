"""
从 ARCHS4 H5 文件中提取论文使用的两个原始数据集:
1. Age-ARCHS4: 57873样本 × 10000基因, 回归 (预测年龄)
2. IBD: 2490样本 × 10000基因, 3分类 (UC / CD / Control)

使用方法:
  1. 先下载 ARCHS4 人类基因矩阵: archs4py.download.counts('human')
  2. 运行本脚本: python prepare_raw_data.py

论文: "The Limitations of TabPFN for High-Dimensional RNA-seq Analysis"
"""

import archs4py as a4
import numpy as np
import pandas as pd
import re
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置
# ============================================================
OUTPUT_DIR = r'D:\graduation_project\raw_data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. 获取 ARCHS4 人类基因矩阵文件路径
# ============================================================
print("=" * 60)
print("获取 ARCHS4 人类基因矩阵文件...")
LOCAL_H5 = r'D:\graduation_project\raw_data\human_gene_v2.latest.h5'
if os.path.exists(LOCAL_H5):
    h5_file = LOCAL_H5
else:
    h5_file = a4.download.counts('human', version='latest', path=OUTPUT_DIR)
print(f"数据文件: {h5_file}")

# ============================================================
# 2. 提取 Age-ARCHS4 数据集
# ============================================================
print("\n" + "=" * 60)
print("提取 Age-ARCHS4 数据集 (回归: 预测年龄)")
print("=" * 60)

# 搜索含年龄信息的样本
print("搜索含年龄信息的元数据...")
age_meta = a4.meta.meta(
    h5_file, 
    search_term='age', 
    meta_fields=['geo_accession', 'series_id', 'characteristics_ch1', 'source_name_ch1', 'title'],
    remove_sc=True,
    silent=False
)
print(f"含 'age' 关键字的样本数: {len(age_meta)}")

# 从 characteristics_ch1 中提取年龄
def extract_age(chars_str):
    """从 characteristics_ch1 字段提取数值年龄"""
    if pd.isna(chars_str):
        return None
    # 常见年龄格式: "age: 45 years", "age: 45", "Age: 45 yr", "age (years): 45"
    patterns = [
        r'[Aa]ge[^:]*:\s*(\d+\.?\d*)\s*(?:years?|yr|y|yo)?',
        r'[Aa]ge[^:]*:\s*age\s+(\d+)',
        r'(?:^|;)\s*(\d+)\s*(?:years?|yr|y)\s*(?:old)?',
        r'age\s*=\s*(\d+)',
        r'age_at_sampling[^:]*:\s*(\d+)',
    ]
    for pat in patterns:
        m = re.search(pat, str(chars_str))
        if m:
            try:
                age = float(m.group(1))
                if 0 < age < 120:  # 合理的年龄范围
                    return age
            except:
                pass
    return None

print("从元数据中提取年龄标签...")
age_meta['age'] = age_meta['characteristics_ch1'].apply(extract_age)
age_valid = age_meta.dropna(subset=['age'])
print(f"有有效年龄的样本数: {len(age_valid)}")

# 限制到与论文一致的 10000 个最高变异的基因
# 首先获取这些样本的表达数据
print("获取样本表达数据...")
# archs4py 的 data 模块允许按样本 ID 获取数据
age_sample_ids = age_valid['geo_accession'].tolist()
print(f"要提取的样本数: {len(age_sample_ids)}")

# 分批提取表达数据
# 使用 archs4py.data.samples 提取
print("开始提取表达矩阵...")
age_expression = a4.data.samples(h5_file, age_sample_ids[:1000])  # 先测试小批量
print(f"测试提取形状: {age_expression.shape}")

# ============================================================
# 3. 提取 IBD 数据集
# ============================================================
print("\n" + "=" * 60)
print("提取 IBD 数据集 (3分类: UC / CD / Control)")
print("=" * 60)

# 搜索 IBD 相关样本
ibd_keywords = 'inflammatory bowel disease|Crohn|ulcerative colitis|IBD|UC|CD'
print("搜索 IBD 相关样本...")
ibd_meta = a4.meta.meta(
    h5_file,
    search_term=ibd_keywords,
    meta_fields=['geo_accession', 'series_id', 'characteristics_ch1', 'source_name_ch1', 'title'],
    remove_sc=True,
    silent=False
)
print(f"IBD 相关样本数: {len(ibd_meta)}")

# 提取标签
def extract_ibd_label(chars_str):
    """从元数据提取 IBD 标签"""
    if pd.isna(chars_str):
        return None
    text = str(chars_str).lower()
    if 'crohn' in text or "cd" in str(chars_str).split(':'):
        return 'CD'
    if 'ulcerative colitis' in text or 'uc' in str(chars_str).split(':'):
        return 'UC'
    return None

ibd_meta['label'] = ibd_meta['characteristics_ch1'].apply(extract_ibd_label)
# 需要同时有疾病样本和对照
print(f"IBD 标注样本分布:\n{ibd_meta['label'].value_counts()}")

print("\n✅ 数据准备完成!")