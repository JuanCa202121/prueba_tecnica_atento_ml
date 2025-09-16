import json
from pathlib import Path

path = 'prueba_tecnica_atento_ml.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)
ns = {}
for cell in nb['cells']:
    if cell.get('cell_type') != 'code':
        continue
    code = ''.join(cell.get('source', []))
    if 'Quickstart' in code:
        break
    exec(compile(code, '<nb>', 'exec'), ns)

results = ns['train_and_evaluate'](ns['DATA_PATH'], ns['SHEET_NAME'])
ns['compute_feature_importance'](ns['DATA_PATH'], ns['SHEET_NAME'], n_repeats=5)
ns['predict_file'](Path(ns['DATA_PATH']), Path(ns['ARTIFACTS_DIR']) / 'predicciones_demo.xlsx', ns['SHEET_NAME'])
print(results)

