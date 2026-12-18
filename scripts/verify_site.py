from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from app import app, study, train, test, features, groups, best

expected = {'Naive Bayes', 'Decision Tree', 'Random Forest', 'XGBoost', 'SVM'}
assert set(study['models']) == expected
assert (len(train), len(test), len(features)) == (58946, 25263, 31)
assert best == max(study['models'], key=lambda name: study['models'][name]['combined'])
assert study['importance']
client = app.test_client()
for page in ('/', '/dataset', '/training', '/evaluation', '/prediction', '/importance', '/about', '/health'):
    response = client.get(page)
    assert response.status_code == 200, (page, response.status_code)
for key in study['figures']:
    response = client.get('/figures/' + key + '.png')
    assert response.status_code == 200 and response.data.startswith(b'\x89PNG')
X = test[features]
y = test.is_canceled
sample = test.iloc[0]
for name, row in study['models'].items():
    filename = name.replace('Naive Bayes', 'Gaussian NB').replace(' ', '_') + '.joblib'
    model = joblib.load(Path('models') / filename)
    if name == 'Random Forest':
        assert type(model.named_steps['model']).__name__ == 'RandomForestClassifier'
    labels = model.predict(X)
    scores = model.decision_function(X) if name == 'SVM' else model.predict_proba(X)[:, 1]
    measured = {
        'test_accuracy': accuracy_score(y, labels),
        'test_precision': precision_score(y, labels),
        'test_recall': recall_score(y, labels),
        'test_f1': f1_score(y, labels),
        'test_auc': roc_auc_score(y, scores),
    }
    for key, value in measured.items():
        assert np.isclose(value, row[key], atol=1e-9), (name, key, value, row[key])
    assert dict(zip(['TN','FP','FN','TP'], confusion_matrix(y, labels).ravel().tolist())) == row['counts']
    del model
    for page in ('/training', '/evaluation', '/prediction'):
        assert client.get(page, query_string={'model': name}).status_code == 200
    form = {'model': name, 'source': 'saved', 'sample': '1'}
    for fields in groups.values():
        for field in fields:
            value = sample[field]
            if field == 'children':
                value = '' if np.isnan(value) else str(int(value))
            elif field == 'country' and not isinstance(value, str):
                value = 'Unknown'
            form[field] = str(value)
    response = client.post('/prediction', data=form)
    assert response.status_code == 200 and b'predicts' in response.data and b'class="error"' not in response.data, name
    print(name, measured)
print('Verified all saved classifiers, metrics, figures and website pages. Best:', best)
