"""
======================================================================
🔬 表格基础模型综合基准测试框架 (v2.0)
======================================================================
模型:
  - 表格基础模型: TabPFN v2, TabICL v2, TabDPT, TabPFN-Wide
  - 传统基线: XGBoost, LightGBM, CatBoost, 随机森林, 逻辑回归

数据集:
  Phase 1: 标准 18 个基准 (OpenML-CC18 精选子集)
  Phase 2: 高维数据集 (Arcene 10000维, Madelon 500维, Isolet 617维)
  Phase 3: 大规模数据集 (大样本)

评估指标: Accuracy (分类), R2 (回归), 运行时间

用法:
  python benchmark_all.py --phase 1    # 标准18个
  python benchmark_all.py --phase 2    # 高维
  python benchmark_all.py --phase 3    # 大规模
  python benchmark_all.py --all        # 全部
  python benchmark_all.py --test       # 快速测试
======================================================================
"""

import argparse, time, warnings, os, sys, json, traceback, datetime
import numpy as np
warnings.filterwarnings('ignore')


# ========== 配置 ==========
OUTPUT_DIR = r'D:\graduation_project\benchmark_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ========== 数据集定义 ==========

# Phase 1: 标准 18 个精选基准 (从 OpenML-CC18 中选取, 覆盖不同维度/样本/类数)
# 格式: data_id: (名称, 任务类型)
STANDARD_BENCHMARKS = {
    3:   ('kr-vs-kp',       'class'),   # 3196×37, 二分类(国际象棋)
    6:   ('letter',          'class'),   # 20000×17, 26类(字母识别)
    12:  ('mfeat-factors',   'class'),   # 2000×217, 10类
    14:  ('mfeat-pixel',     'class'),   # 2000×241, 10类
    16:  ('mfeat-zernike',   'class'),   # 2000×48, 10类
    23:  ('cmc',             'class'),   # 1473×10, 3类(避孕方法)
    28:  ('optdigits',       'class'),   # 5620×65, 10类(手写数字)
    30:  ('page-blocks',     'class'),   # 5473×11, 5类(页面布局)
    32:  ('pendigits',       'class'),   # 10992×17, 10类(手写数字)
    36:  ('segment',         'class'),   # 2310×20, 7类(图像分割)
    37:  ('sonar',           'class'),   # 208×61, 二分类(声纳)
    38:  ('splice',          'class'),   # 3190×61, 3类(DNA剪接)
    44:  ('spambase',        'class'),   # 4601×58, 二分类(垃圾邮件)
    54:  ('vehicle',         'class'),   # 846×19, 4类(车型)
    60:  ('waveform',        'class'),   # 5000×41, 3类(波形)
    151: ('electricity',     'class'),   # 45312×9, 二分类(电力市场)
    182: ('satimage',        'class'),   # 6435×37, 6类(卫星图像)
    300: ('isolet',          'class'),   # 7797×617, 26类(字母识别)
}

# Phase 2: 高维数据集 (核心实验)
HIGH_DIMENSIONAL = {
    1458: ('Arcene',     'class'),   # 200×10000, 质谱癌症
    1485: ('Madelon',    'class'),   # 2600×500,  含噪声高维
    1502: ('isolet',     'class'),   # 7797×617,  字母识别
    1463: ('Gisette',    'class'),   # 7000×5000, 数字识别
}

# Phase 3: 大规模数据集 (大样本)
LARGE_SCALE = {
    151:  ('electricity', 'class'),  # 45312×9
    6:    ('letter',      'class'),  # 20000×17
    42803: ('MiniBooNE',  'class'),  # 130064×50 (粒子识别)
    42805: ('walking',    'class'),  # 149032×4  (走路活动)
    42809: ('Guillermo',  'class'),  # 20000×4296 (基因数据)
}


# ========== 模型工厂 ==========
def get_model_factories(regression=False):
    """返回 {name: factory_fn} 字典"""
    factories = {}
    
    # === 传统模型 ===
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC, SVR
    
    tag = 'reg' if regression else 'clf'
    
    factories['Random Forest'] = (
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) if regression
        else RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    )
    factories['Logistic Reg'] = (
        LogisticRegression(max_iter=5000, random_state=42) if not regression else None
    )
    
    try:
        import xgboost as xgb
        factories['XGBoost'] = (
            xgb.XGBRegressor(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1) if regression
            else xgb.XGBClassifier(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1)
        )
    except:
        pass
    
    try:
        import lightgbm as lgb
        factories['LightGBM'] = (
            lgb.LGBMRegressor(n_estimators=100, verbose=-1, random_state=42, n_jobs=-1) if regression
            else lgb.LGBMClassifier(n_estimators=100, verbose=-1, random_state=42, n_jobs=-1)
        )
    except:
        pass
    
    try:
        import catboost as cb
        factories['CatBoost'] = (
            cb.CatBoostRegressor(n_estimators=100, verbose=0, random_state=42) if regression
            else cb.CatBoostClassifier(n_estimators=100, verbose=0, random_state=42)
        )
    except:
        pass
    
    # === 表格基础模型 ===
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion
        if regression:
            factories['TabPFN v2'] = lambda: TabPFNRegressor.create_default_for_version(
                ModelVersion.V2, device='cuda', n_estimators=2
            )
        else:
            factories['TabPFN v2'] = lambda: TabPFNClassifier.create_default_for_version(
                ModelVersion.V2, device='cuda', n_estimators=2
            )
    except:
        pass
    
    try:
        from tabicl import TabICLClassifier, TabICLRegressor
        if regression:
            factories['TabICL v2'] = lambda: TabICLRegressor(
                n_estimators=4, device='cuda', random_state=42
            )
        else:
            factories['TabICL v2'] = lambda: TabICLClassifier(
                n_estimators=4, device='cuda', random_state=42
            )
    except:
        pass
    
    try:
        from tabdpt import TabDPTClassifier, TabDPTRegressor
        if regression:
            factories['TabDPT'] = lambda: TabDPTRegressor(random_state=42)
        else:
            factories['TabDPT'] = lambda: TabDPTClassifier(random_state=42)
    except:
        pass
    
    # 移除 factory 中为 None 的项
    return {k: v for k, v in factories.items() if v is not None}


# ========== 数据加载 ==========
def load_data(data_id):
    """从 OpenML 加载数据集, 返回 (X, y) numpy 数组"""
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import LabelEncoder
    
    X, y = fetch_openml(data_id=data_id, return_X_y=True, as_frame=False)
    
    # 处理标签
    if y.dtype.kind in ('O', 'U', 'S'):
        y = LabelEncoder().fit_transform(y.astype(str))
    y = np.asarray(y, dtype=np.int32 if y.dtype.kind in ('i', 'u') else np.int32)
    
    # 处理缺失值
    if hasattr(X, 'todense'):
        X = X.todense()
    X = np.asarray(X, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X, y


# ========== 模型评估 ==========
def evaluate_model(factory, X_train, y_train, X_test, y_test, model_name, is_base_model):
    """评估单个模型, 返回 (score, elapsed, error_msg)"""
    from sklearn.metrics import accuracy_score, r2_score
    
    t0 = time.time()
    try:
        # TabPFN/Wide 等基础模型需要限制维度和样本数
        if is_base_model and X_train.shape[1] > 500:
            np.random.seed(42)
            idx = np.random.choice(X_train.shape[1], 500, replace=False)
            X_tr, X_te = X_train[:, idx], X_test[:, idx]
        else:
            X_tr, X_te = X_train, X_test
        
        # 基础模型额外限制样本数
        if is_base_model and X_tr.shape[0] > 10000:
            rng = np.random.RandomState(42)
            idx = rng.choice(X_tr.shape[0], 10000, replace=False)
            X_tr, y_tr = X_tr[idx], y_train[idx]
        else:
            y_tr = y_train
        
        model = factory() if callable(factory) else factory
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        score = accuracy_score(y_test, y_pred)
        return score, time.time() - t0, None
    except Exception as e:
        return 0.0, time.time() - t0, f"{type(e).__name__}: {str(e)[:80]}"


# ========== 运行单阶段基准 ==========
def run_phase(datasets, phase_name):
    """在给定数据集集合上评估所有模型"""
    print(f"\n{'='*70}")
    print(f"📊 Phase: {phase_name}")
    print(f"   数据集: {len(datasets)} 个")
    print(f"{'='*70}")
    
    # 安装 openml
    try:
        import openml
    except ImportError:
        os.system(f'"{sys.executable}" -m pip install openml -q')
        import openml
    
    # 模型列表
    factories = get_model_factories()
    base_models = {'TabPFN v2', 'TabICL v2', 'TabDPT'}
    print(f"   模型: {list(factories.keys())}")
    
    all_results = {}
    loaded_count = 0
    
    for data_id, (name, task_type) in datasets.items():
        print(f"\n  ── {name} (data_id={data_id}) ──")
        
        try:
            X, y = load_data(data_id)
            n_classes = len(np.unique(y))
            print(f"     维度: {X.shape[0]}×{X.shape[1]}, 类别: {n_classes}")
            
            # 样本限制
            max_samp = min(30000, X.shape[0])
            if X.shape[0] > max_samp:
                rng = np.random.RandomState(42)
                idx = rng.choice(X.shape[0], max_samp, replace=False)
                X, y = X[idx], y[idx]
                print(f"     下采样至 {max_samp} 样本")
            
            # 分割
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler
            try:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.3, random_state=42, stratify=y
                )
            except:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.3, random_state=42
                )
            
            # 标准化
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_tr.astype(np.float64))
            X_test = scaler.transform(X_te.astype(np.float64))
            y_train, y_test = y_tr, y_te
            
            loaded_count += 1
            
            # 评估每个模型
            ds_res = {'n_samples': X.shape[0], 'n_features': X.shape[1], 'n_classes': n_classes}
            
            for mname, factory in factories.items():
                is_base = any(b in mname for b in ['TabPFN', 'TabICL', 'TabDPT', 'TabPFN-Wide'])
                score, elapsed, err = evaluate_model(factory, X_train, y_train, X_test, y_test, mname, is_base)
                ds_res[mname] = {'score': round(float(score), 4), 'time': round(elapsed, 3)}
                
                if err:
                    print(f"     {mname:<18} ❌ {err}")
                else:
                    print(f"     {mname:<18} Acc={score:.4f}  ⏱{elapsed:.2f}s")
            
            all_results[name] = ds_res
            
        except Exception as e:
            print(f"     ❌ 加载失败: {type(e).__name__}: {str(e)[:80]}")
    
    # 生成报告
    generate_report(all_results, phase_name)
    return all_results


# ========== 报告生成 ==========
def generate_report(results, phase_name):
    """生成格式化的结果报告"""
    if not results:
        print("\n  ❌ 没有结果生成")
        return
    
    all_models = set()
    for ds_res in results.values():
        all_models.update(k for k in ds_res if k not in ('n_samples', 'n_features', 'n_classes'))
    all_models = sorted(all_models)
    
    # 分数线
    lines = []
    lines.append(f"\n{'='*70}")
    lines.append(f"📋 {phase_name} — 结果汇总")
    lines.append(f"{'='*70}")
    
    header = f"  {'数据集':<22} {'维度':<14}"
    for m in all_models:
        header += f"  {m[:12]:<12}"
    lines.append(header)
    lines.append("  " + "-"*22 + "-"*14 + "".join("-"*14 for _ in all_models))
    
    model_scores = {m: [] for m in all_models}
    for ds_name, ds_res in sorted(results.items()):
        dim = f"{ds_res['n_samples']}×{ds_res['n_features']}"
        row = f"  {ds_name:<22} {dim:<14}"
        for m in all_models:
            if m in ds_res and ds_res[m]['score'] > 0:
                score = ds_res[m]['score']
                model_scores[m].append(score)
                row += f"  {score:<12.4f}"
            else:
                row += f"  {'N/A':<12}"
        lines.append(row)
    
    # 平均
    lines.append("  " + "-"*22 + "-"*14 + "".join("-"*14 for _ in all_models))
    avg_row = f"  {'平均':<22} {'':14}"
    for m in all_models:
        if model_scores[m]:
            avg_row += f"  {np.mean(model_scores[m]):<12.4f}"
        else:
            avg_row += f"  {'N/A':<12}"
    lines.append(avg_row)
    
    # 排名
    lines.append(f"\n  📊 模型排名:")
    rankings = [(np.mean(scores), name) for name, scores in model_scores.items() if scores]
    rankings.sort(reverse=True)
    for i, (score, name) in enumerate(rankings, 1):
        lines.append(f"    #{i}  {name:<18}  {score:.4f}")
    
    report = '\n'.join(lines)
    print(report)
    
    # 保存
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = phase_name.replace(' ', '_').replace('/', '_')
    path = os.path.join(OUTPUT_DIR, f'benchmark_{safe}_{ts}.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n  📁 报告已保存: {path}")
    
    jpath = path.replace('.txt', '.json')
    def convert(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        return str(o)
    with open(jpath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=convert)
    print(f"  📁 JSON已保存: {jpath}")


# ========== 主入口 ==========
def main():
    parser = argparse.ArgumentParser(description='表格基础模型综合基准测试')
    parser.add_argument('--phase', type=int, choices=[1, 2, 3], default=1)
    parser.add_argument('--all', action='store_true', help='运行所有阶段')
    parser.add_argument('--test', action='store_true', help='快速测试')
    args = parser.parse_args()
    
    print("="*70)
    print("🧪 表格基础模型综合基准测试框架 (v2.0)")
    print(f"   时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("="*70)
    
    phases = []
    if args.test:
        # 快速测试: 每个阶段只跑1个
        test_data = {37: ('sonar', 'class')}
        phases = [(test_data, '快速测试(Sonar)')]
    elif args.all:
        phases = [
            (STANDARD_BENCHMARKS, 'Phase1_标准18个基准'),
            (HIGH_DIMENSIONAL,    'Phase2_高维数据集'),
            (LARGE_SCALE,         'Phase3_大规模数据集'),
        ]
    elif args.phase == 1:
        phases = [(STANDARD_BENCHMARKS, 'Phase1_标准18个基准')]
    elif args.phase == 2:
        phases = [(HIGH_DIMENSIONAL, 'Phase2_高维数据集')]
    elif args.phase == 3:
        phases = [(LARGE_SCALE, 'Phase3_大规模数据集')]
    
    for datasets, phase_name in phases:
        run_phase(datasets, phase_name)
    
    print(f"\n{'='*70}")
    print("✅ 所有基准测试完成！")
    print(f"   结果目录: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()