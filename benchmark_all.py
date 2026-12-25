"""
======================================================================
🔬 表格基础模型综合基准测试框架 (v2.0)
======================================================================
模型:
  - 表格基础模型: TabPFN v2, TabICL v2, TabDPT, TabPFN-Wide
  - 传统基线: XGBoost, LightGBM, CatBoost, 随机森林, 逻辑回归

数据集:
  Phase 1: 标准 18 个基准 (OpenML-CC18 精选子集)
  Phase 2: 高维数据集 (Arcene 10000维, Madelon 500维, Gisette 5000维)
  Phase 3: 大规模数据集 (MiniBooNE, Higgs, Guillermo 等)
  Phase 4: TabZilla 最难 20 个数据集 (OpenML Study 379)

评估指标: Accuracy (分类), R2 (回归), 运行时间

用法:
  python benchmark_all.py --phase 1    # 标准18个
  python benchmark_all.py --phase 2    # 高维
  python benchmark_all.py --phase 3    # 大规模
  python benchmark_all.py --phase 4    # TabZilla最难20个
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

# HuggingFace 镜像 (TabDPT/TabPFN 权重下载)
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')


# ========== 数据集定义 ==========

# Phase 1: 标准 18 个精选基准 (从 OpenML-CC18 中选取, 覆盖不同维度/样本/类数)
# 格式: data_id: (名称, 任务类型)
STANDARD_BENCHMARKS = {
    3:    ('kr-vs-kp',       'class'),   # 3196×36, 二分类(国际象棋)
    6:    ('letter',          'class'),  # 20000×16, 26类(字母识别)
    12:   ('mfeat-factors',   'class'),  # 2000×216, 10类
    20:   ('mfeat-pixel',     'class'),  # 2000×240, 10类
    22:   ('mfeat-zernike',   'class'),  # 2000×47, 10类
    23:   ('cmc',             'class'),  # 1473×9, 3类(避孕方法)
    28:   ('optdigits',       'class'),  # 5620×64, 10类(手写数字)
    30:   ('page-blocks',     'class'),  # 5473×10, 5类(页面布局)
    32:   ('pendigits',       'class'),  # 10992×16, 10类(手写数字)
    36:   ('segment',         'class'),  # 2310×19, 7类(图像分割)
    40:   ('sonar',           'class'),  # 208×60, 二分类(声纳)
    44:   ('spambase',        'class'),  # 4601×57, 二分类(垃圾邮件)
    46:   ('splice',          'class'),  # 3190×60, 3类(DNA剪接)
    54:   ('vehicle',         'class'),  # 846×18, 4类(车型)
    60:   ('waveform-5000',   'class'),  # 5000×40, 3类(波形)
    151:  ('electricity',     'class'),  # 45312×8, 二分类(电力市场)
    182:  ('satimage',        'class'),  # 6430×36, 6类(卫星图像)
    300:  ('isolet',          'class'),  # 7797×617, 26类(字母识别)
}

# Phase 2: 高维数据集 (核心实验)
HIGH_DIMENSIONAL = {
    1458:  ('Arcene',     'class'),   # 200×10000, 质谱癌症
    1485:  ('Madelon',    'class'),   # 2600×500,  含噪声高维
    300:   ('isolet',     'class'),   # 7797×617,  字母识别
    41026: ('Gisette',    'class'),   # 7000×5000, 数字识别
}

# Phase 3: 大规模数据集 (大样本)
LARGE_SCALE = {
    151:   ('electricity', 'class'),  # 45312×8
    6:     ('letter',      'class'),  # 20000×16
    41150: ('MiniBooNE',   'class'),  # 130064×50 (粒子识别)
    4532:  ('higgs',       'class'),  # 98050×28  (希格斯玻色子)
    41159: ('guillermo',   'class'),  # 20000×4296 (基因数据)
}

# Phase 4: TabZilla 最难 20 个数据集 (OpenML Study 379, 从36个 hardest 中精选)
# 覆盖: 高维、类别极多、强噪声、小样本、不规则分布等挑战
HARDEST_20 = {
    7:     ('audiology',        'class'),  # 226×70,  24类
    10:    ('lymph',            'class'),  # 148×19,  4类
    25:    ('colic',            'class'),  # 368×27,  2类
    29:    ('credit-approval',  'class'),  # 690×16,  2类
    31:    ('credit-g',         'class'),  # 1000×21, 2类
    46:    ('splice',           'class'),  # 3190×60, 3类
    470:   ('profb',            'class'),  # 672×10,  2类
    846:   ('elevators',        'class'),  # 16599×19, 2类
    934:   ('socmob',           'class'),  # 1156×6,  2类
    1043:  ('ada_agnostic',     'class'),  # 4562×49, 2类
    1067:  ('kc1',              'class'),  # 2109×22, 2类
    4134:  ('Bioresponse',      'class'),  # 3751×1777, 2类(高维)
    1489:  ('phoneme',          'class'),  # 5404×6,  2类
    1493:  ('one-hundred-plants-texture', 'class'),  # 1599×65, 100类
    1494:  ('qsar-biodeg',      'class'),  # 1055×42, 2类
    1486:  ('nomao',            'class'),  # 34465×119, 2类
    1468:  ('cnae-9',           'class'),  # 1080×857, 9类(高维)
    4538:  ('GesturePhaseSegmentationProcessed', 'class'),  # 9873×33, 5类
    40536: ('SpeedDating',      'class'),  # 8378×121, 2类
    41143: ('jasmine',          'class'),  # 2984×145, 2类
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
        (lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)) if regression
        else (lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    )
    factories['Logistic Reg'] = (
        (lambda: LogisticRegression(max_iter=5000, random_state=42)) if not regression else None
    )
    
    try:
        import xgboost as xgb
        factories['XGBoost'] = (
            (lambda: xgb.XGBRegressor(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1)) if regression
            else (lambda: xgb.XGBClassifier(n_estimators=100, verbosity=0, random_state=42, n_jobs=-1))
        )
    except:
        pass
    
    try:
        import lightgbm as lgb
        factories['LightGBM'] = (
            (lambda: lgb.LGBMRegressor(n_estimators=100, verbose=-1, random_state=42, n_jobs=-1)) if regression
            else (lambda: lgb.LGBMClassifier(n_estimators=100, verbose=-1, random_state=42, n_jobs=-1))
        )
    except:
        pass
    
    try:
        import catboost as cb
        factories['CatBoost'] = (
            (lambda: cb.CatBoostRegressor(n_estimators=100, verbose=0, random_state=42)) if regression
            else (lambda: cb.CatBoostClassifier(n_estimators=100, verbose=0, random_state=42))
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
            factories['TabDPT'] = lambda: TabDPTRegressor(compile=False, use_flash=False, verbose=False)
        else:
            factories['TabDPT'] = lambda: TabDPTClassifier(compile=False, use_flash=False, verbose=False)
    except:
        pass
    
    # 移除 factory 中为 None 的项
    return {k: v for k, v in factories.items() if v is not None}


# ========== 数据加载 ==========
def load_data(data_id):
    """从 OpenML 加载数据集, 返回 (X, y) numpy 数组"""
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import LabelEncoder

    # 本地 npz 缓存 (用于稀疏 ARFF 等慢加载数据集)
    npz_cache = os.path.join(OUTPUT_DIR, '..', 'raw_data', f'dataset_{data_id}.npz')
    npz_cache = os.path.normpath(npz_cache)
    if os.path.exists(npz_cache):
        d = np.load(npz_cache)
        return d['X'].astype(np.float64), d['y'].astype(np.int32)
    
    # 用 as_frame=True 来保持数据类型信息; 稀疏 ARFF 需回退到 as_frame=False
    try:
        X, y = fetch_openml(data_id=data_id, return_X_y=True, as_frame=True)
    except ValueError as e:
        if 'Sparse ARFF' in str(e):
            X, y = fetch_openml(data_id=data_id, return_X_y=True, as_frame=False)
            if hasattr(X, 'toarray'):
                X = X.toarray()
            X = np.asarray(X, dtype=np.float64)
            if hasattr(y, 'dtype') and y.dtype.kind in ('O', 'U', 'S'):
                y = LabelEncoder().fit_transform(y.astype(str))
            y = np.asarray(y, dtype=np.int32)
            return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), y
        raise
    
    # 处理标签
    if hasattr(y, 'dtype') and y.dtype.kind in ('O', 'U', 'S'):
        y = LabelEncoder().fit_transform(y.astype(str))
    y = np.asarray(y, dtype=np.int32)
    
    # 处理特征: 只保留数值列, 类别列用 LabelEncoder 编码
    if hasattr(X, 'select_dtypes'):
        num_cols = X.select_dtypes(include=[np.number]).columns
        cat_cols = X.select_dtypes(include=['object', 'category']).columns
        
        if len(num_cols) == 0 and len(cat_cols) > 0:
            # 全类别特征: 全部编码
            X_encoded = X.apply(LabelEncoder().fit_transform)
            X = X_encoded.values.astype(np.float64)
        elif len(cat_cols) > 0:
            # 混合: 只保留数值列
            X = X[num_cols].values.astype(np.float64)
        else:
            X = X.values.astype(np.float64)
    else:
        X = np.asarray(X, dtype=np.float64)
    
    # 处理缺失值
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
                    ds_res[mname]['error'] = err
                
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
    parser.add_argument('--phase', type=int, choices=[1, 2, 3, 4], default=1)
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
        test_data = {40: ('sonar', 'class')}
        phases = [(test_data, '快速测试(Sonar)')]
    elif args.all:
        phases = [
            (STANDARD_BENCHMARKS, 'Phase1_标准18个基准'),
            (HIGH_DIMENSIONAL,    'Phase2_高维数据集'),
            (LARGE_SCALE,         'Phase3_大规模数据集'),
            (HARDEST_20,          'Phase4_TabZilla最难20个'),
        ]
    elif args.phase == 1:
        phases = [(STANDARD_BENCHMARKS, 'Phase1_标准18个基准')]
    elif args.phase == 2:
        phases = [(HIGH_DIMENSIONAL, 'Phase2_高维数据集')]
    elif args.phase == 3:
        phases = [(LARGE_SCALE, 'Phase3_大规模数据集')]
    elif args.phase == 4:
        phases = [(HARDEST_20, 'Phase4_TabZilla最难20个')]
    
    for datasets, phase_name in phases:
        run_phase(datasets, phase_name)
    
    print(f"\n{'='*70}")
    print("✅ 所有基准测试完成！")
    print(f"   结果目录: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()