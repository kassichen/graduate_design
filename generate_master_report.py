"""
汇总所有 Phase 的基准测试结果，生成一份完整的研究报告 (Markdown)
"""
import json, glob, os, datetime
import numpy as np

RESULTS_DIR = r'D:\graduation_project\benchmark_results'
OUTPUT = r'D:\graduation_project\benchmark_results\综合基准测试报告.md'

PHASES = [
    ('Phase1_标准18个基准', '标准 18 个基准 (OpenML-CC18 精选)'),
    ('Phase2_高维数据集', '高维数据集 (核心实验)'),
    ('Phase3_大规模数据集', '大规模数据集'),
    ('Phase4_TabZilla最难20个', 'TabZilla 最难 20 个数据集 (OpenML Study 379)'),
]


def latest_json(prefix):
    files = glob.glob(os.path.join(RESULTS_DIR, f'benchmark_{prefix}_*.json'))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def fmt_score(results, model):
    vals = [d[model]['score'] for d in results.values()
            if model in d and d[model].get('score', 0) > 0 and 'error' not in d[model]]
    return (np.mean(vals), len(vals)) if vals else (None, 0)


lines = []
lines.append('# 表格基础模型综合基准测试报告')
lines.append('')
lines.append(f'生成时间：{datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}')
lines.append('')
lines.append('## 实验设置')
lines.append('')
lines.append('- **表格基础模型**：TabPFN v2、TabICL v2、TabDPT')
lines.append('- **传统基线模型**：XGBoost、LightGBM、CatBoost、Random Forest、Logistic Regression')
lines.append('- **数据划分**：70% 训练 / 30% 测试，random_state=42，分层抽样；特征标准化')
lines.append('- **基础模型限制**：TabPFN/TabICL/TabDPT 特征数 ≤500、样本数 ≤10000（超出时随机下采样）')
lines.append('- **评估指标**：Accuracy（分类）')
lines.append('')

all_model_scores = {}
phase_summaries = []

for prefix, title in PHASES:
    jf = latest_json(prefix)
    if not jf:
        lines.append(f'## {title}\n\n> 尚未完成\n')
        continue
    with open(jf, encoding='utf-8') as f:
        data = json.load(f)
    models = sorted({k for d in data.values() for k in d
                     if k not in ('n_samples', 'n_features', 'n_classes')})
    lines.append(f'## {title}')
    lines.append('')
    lines.append(f'数据集数：{len(data)}  |  结果文件：`{os.path.basename(jf)}`')
    lines.append('')
    header = '| 数据集 | 维度 | ' + ' | '.join(models) + ' |'
    sep = '|:---|:---|' + '|'.join([':---:'] * len(models)) + '|'
    lines.append(header)
    lines.append(sep)
    model_scores = {m: [] for m in models}
    for ds, d in sorted(data.items()):
        dim = f"{d.get('n_samples','?')}×{d.get('n_features','?')}"
        cells = []
        for m in models:
            if m in d and d[m].get('score', 0) > 0 and 'error' not in d[m]:
                s = d[m]['score']
                model_scores[m].append(s)
                cells.append(f'{s:.4f}')
            else:
                cells.append('—')
        lines.append(f'| {ds} | {dim} | ' + ' | '.join(cells) + ' |')
    # 平均行
    avg_cells = []
    for m in models:
        if model_scores[m]:
            avg_cells.append(f'**{np.mean(model_scores[m]):.4f}**')
        else:
            avg_cells.append('—')
    lines.append('| **平均** | | ' + ' | '.join(avg_cells) + ' |')
    lines.append('')
    # 排名
    rankings = sorted([(np.mean(v), m) for m, v in model_scores.items() if v], reverse=True)
    lines.append('**模型排名**：' + ' > '.join(f'{m} ({s:.4f})' for s, m in rankings))
    lines.append('')
    for m, v in model_scores.items():
        all_model_scores.setdefault(m, []).extend(v)
    phase_summaries.append((title, rankings))

# 总排名
lines.append('## 全局模型平均排名（所有阶段汇总）')
lines.append('')
if all_model_scores:
    total = sorted([(np.mean(v), m, len(v)) for m, v in all_model_scores.items() if v], reverse=True)
    lines.append('| 排名 | 模型 | 平均 Accuracy | 评测次数 |')
    lines.append('|:---:|:---|:---:|:---:|')
    for i, (s, m, n) in enumerate(total, 1):
        lines.append(f'| {i} | {m} | {s:.4f} | {n} |')
lines.append('')

with open(OUTPUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print('报告已生成:', OUTPUT)
