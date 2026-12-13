"""B0 and deterministic LightGBM mean/quantile model primitives."""
import ctypes
from pathlib import Path
import numpy as np
from .data import dump

_runtime=Path(__file__).resolve().parents[1]/'.venv/native/libomp.dylib'
if _runtime.exists(): ctypes.CDLL(str(_runtime),mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb


def empirical_quantile(values,q):
    a=np.asarray(values,dtype=float)
    if not len(a) or not np.isfinite(a).all():raise ValueError('Empty/nonfinite quantile values')
    return float(np.quantile(a,q,method='inverted_cdf'))


def promise(kind,elapsed,pred,upper=None,epsilon=1e-6):
    e=np.asarray(elapsed,float);p=np.asarray(pred,float)
    if kind=='B0':t=p
    elif kind=='B1':t=e+np.maximum(0,p)
    elif kind=='B2':
        lo=np.maximum(0,p);hi=np.maximum(lo,np.maximum(0,np.asarray(upper,float)))
        t=e+np.maximum(lo,hi-24)
    else: raise ValueError('Unknown model kind')
    t=np.maximum(t,e+epsilon)
    if not np.isfinite(t).all() or (t<=0).any():raise ValueError('Invalid promises')
    return t

class FixedQuantiles:
    def __init__(self,min_count=100): self.min_count=min_count
    @staticmethod
    def value(y):return max(empirical_quantile(y,.9),empirical_quantile(y,.97)-24)
    def fit(self,g,y):
        g=np.asarray(g,str);y=np.asarray(y,float);self.global_value=self.value(y)
        self.groups={k:self.value(y[g==k]) for k in sorted(set(g)) if (g==k).sum()>=self.min_count}
        return self
    def predict(self,g,elapsed):
        return promise('B0',elapsed,[self.groups.get(str(k),self.global_value) for k in g])
    def save(self,path):dump(path,dict(min_count=self.min_count,global_value=self.global_value,groups=self.groups))
    @classmethod
    def load(cls,path):
        import json
        d=json.loads(Path(path).read_text());obj=cls(d['min_count']);obj.global_value=d['global_value'];obj.groups=d['groups'];return obj


def fit_booster(x,y,categorical,candidate,cfg,objective,alpha=None,valid=None,rounds=None):
    params=dict(objective=objective,metric='l2' if objective=='regression' else 'quantile',verbosity=-1,
                learning_rate=cfg['learning_rate'],max_bin=cfg['max_bin'],num_threads=cfg['num_threads'],
                seed=cfg['seed'],deterministic=True,force_col_wise=True,feature_fraction=1.,bagging_fraction=1.,bagging_freq=0,**candidate)
    if alpha is not None:params['alpha']=alpha
    train=lgb.Dataset(x,label=y,categorical_feature=categorical,free_raw_data=True)
    kwargs={}
    if valid is not None:
        vx,vy=valid
        kwargs=dict(valid_sets=[lgb.Dataset(vx,label=vy,reference=train,categorical_feature=categorical)],
                    callbacks=[lgb.early_stopping(cfg['early_stopping_rounds'],verbose=False)])
    return lgb.train(params,train,num_boost_round=rounds or cfg['max_rounds'],**kwargs)


def load_booster(path):return lgb.Booster(model_file=str(path))
