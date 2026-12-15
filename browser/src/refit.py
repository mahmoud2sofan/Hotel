from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC

def fit_from_rows():
    schema=json.loads(schema_json)
    data=np.fromfile('/training',dtype='<i2').reshape(-1,20)
    if group!='all':
        hotel=schema['cats']['hotel'].index('City Hotel' if group=='city' else 'Resort Hotel')
        data=data[data[:,11]==hotel]
    labels=data[:,-1]
    imp=SimpleImputer(missing_values=-1,strategy='median')
    values=imp.fit_transform(data[:,:11])
    info=dict(numeric=schema['numeric'],medians=imp.statistics_.tolist())
    if classifier in ('Gaussian NB','SVM'):
        scaler=StandardScaler().fit(values)
        values=scaler.transform(values)
        info.update(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
    enc=OneHotEncoder(sparse_output=False,dtype=np.float32)
    onehot=enc.fit_transform(data[:,11:-1])
    info['cats']={name:[v[i] for i in ids] for (name,v),ids in zip(schema['cats'].items(),enc.categories_)}
    matrix=np.concatenate([values,onehot],axis=1,dtype=np.float32 if classifier not in ('SVM','Gaussian NB') else np.float64)
    del onehot
    if classifier=='XGBoost':
        from xgboost import XGBClassifier
        model=XGBClassifier(n_jobs=1,random_state=42,learning_rate=0.15,max_depth=9,n_estimators=300,eval_metric='logloss')
    else:
        model={'Decision Tree':DecisionTreeClassifier(class_weight='balanced',random_state=42),
               'Random Forest':RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=42),
               'SVM':LinearSVC(dual=False,C=1,max_iter=5000,random_state=42),
               'Gaussian NB':GaussianNB(var_smoothing=1)}[classifier]
    model.fit(matrix,labels)
    return export_model(classifier,model,info)

with open('/pipeline','wb') as f:
    f.write(fit_from_rows())
