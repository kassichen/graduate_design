import openml, json

study = openml.study.get_study(379)
print('study 379 tasks:', len(study.tasks), flush=True)
datasets = []
for tid in study.tasks:
    try:
        t = openml.tasks.get_task(tid)
        d = openml.datasets.get_dataset(t.dataset_id)
        q = d.qualities
        info = {
            'data_id': t.dataset_id,
            'name': d.name,
            'instances': q.get('NumberOfInstances'),
            'features': q.get('NumberOfFeatures'),
            'classes': q.get('NumberOfClasses'),
        }
        datasets.append(info)
        print(f"  {t.dataset_id:6d}  {d.name:30s}  {info['instances']}x{info['features']}  c={info['classes']}", flush=True)
    except Exception as e:
        print(f'  FAIL task {tid}: {str(e)[:80]}', flush=True)

with open('hard_datasets.json', 'w', encoding='utf-8') as f:
    json.dump(datasets, f, indent=2, ensure_ascii=False)
print('Saved hard_datasets.json', len(datasets), flush=True)
