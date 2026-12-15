import json
import numpy as np

def export_model(name,model,desc):
    meta=dict(desc,model=name)
    parts=[]
    if name in ('Random Forest','Decision Tree'):
        trees=model.estimators_ if name=='Random Forest' else [model]
        meta['roots']=[]
        offset=0
        for tr in trees:
            t=tr.tree_
            meta['roots'].append(offset)
            offset+=t.node_count
            split=t.feature>=0
            assert (t.children_left[split]==np.flatnonzero(split)+1).all()
            assert t.feature.max()<255 and t.node_count<65536
            a=np.zeros(t.node_count,dtype=[('feature','u1'),('right','<u2'),('value','<f8')])
            a['feature']=np.where(split,t.feature,255)
            a['right'][split]=t.children_right[split]
            a['value']=np.where(split,t.threshold,t.value[:,0,1])
            parts.append(a.tobytes())
    elif name=='SVM':
        meta.update(weights=model.coef_[0].tolist(),bias=float(model.intercept_[0]))
    elif name=='Gaussian NB':
        meta.update(theta=model.theta_.tolist(),var=model.var_.tolist(),prior=model.class_prior_.tolist())
    else:
        learner=json.loads(model.get_booster().save_raw(raw_format='json'))['learner']
        base=float(learner['learner_model_param']['base_score'].strip('[]'))
        meta['bias']=float(np.log(np.float32(base)/(1-np.float32(base))))
        meta['trees']=[[t[k] for k in ['left_children','right_children','split_indices','split_conditions']] for t in learner['gradient_booster']['model']['trees']]
    header=json.dumps(meta,separators=(',',':')).encode()
    return len(header).to_bytes(4,'little')+header+b''.join(parts)
