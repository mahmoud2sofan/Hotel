import sys,os,json,gzip
from pathlib import Path
out=Path('browser/dist').resolve()
import shutil
shutil.copytree("browser/src", out, dirs_exist_ok=True)
sys.path[:0]=[str(out),str(Path('.').resolve())]
from packing import export_model
import app,numpy as np,pandas as pd
def save(file,b):
    z=gzip.compress(b,compresslevel=5,mtime=0)
    print(file,len(b),len(z))
    (out/file).write_bytes(z)
for name in app.scores.index:
    p=app.load_model(name)
    prep=p['prepare']
    (_,num,names),(_,cat,columns),*_=prep.transformers_
    cats={k:a.tolist() for k,a in zip(columns,cat['encode'].categories_)}
    desc=dict(numeric=names,medians=num['fill'].statistics_.tolist(),cats=cats)
    if 'scale' in num.named_steps:desc.update(mean=num['scale'].mean_.tolist(),scale=num['scale'].scale_.tolist())
    save(name.replace(' ','_')+'.dat',export_model(name,p['model'],desc))
tr=app.train
desc=dict(numeric=names,cats=cats)
(out/'schema.json').write_text(json.dumps(desc))
nums=tr[names].fillna(-1).values.astype('<i2')
categorical=np.array([pd.Categorical(tr[k].fillna('Unknown'),categories=v).codes for k,v in cats.items()]).T
assert categorical.min()>=0
save('train.dat',np.column_stack([nums,categorical,tr.is_canceled.values]).astype('<i2').tobytes())
fields=sum(app.groups.values(),[])
data=app.test[fields].copy()
data['country']=data.country.fillna('Unknown')
save('samples.dat',data.to_json(orient='split',index=False).encode())
