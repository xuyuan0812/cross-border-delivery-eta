"""Joint provider calibration, with exact global-ME sufficient statistics."""
import importlib.util
import numpy as np
from .scoring import OFFICIAL
from .models import empirical_quantile

if OFFICIAL.exists():
    _spec=importlib.util.spec_from_file_location('official_baseline_score',OFFICIAL)
    _official=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_official)
else:
    _official=None


def official_metrics(g,y,t):
    g=np.asarray(g,str);y=np.asarray(y,float);t=np.asarray(t,float)
    if _official is not None:
        r={k:float(v) for k,v in _official.score(g,y,t).items()}
    else:
        me=float(abs(t.mean()-y.mean()))
        pen_on=sum(500.0*max(0.0,0.90-float((y[g==k]<=t[g==k]).mean())) for k in sorted(set(g)))
        pen_sev=sum(500.0*max(0.0,float((y[g==k]-t[g==k]>24).mean())-0.03) for k in sorted(set(g)))
        b_score=me+pen_on
        r={'ME':me,'pen_ontime':float(pen_on),'pen_severe':float(pen_sev),'B':float(b_score),'A':float(b_score+pen_sev)}
    r.update(n=len(y),pred_mean=float(t.mean()),true_mean=float(y.mean()),MAE=float(np.abs(y-t).mean()))
    r['groups']={k:dict(n=int((g==k).sum()),ontime_rate=float((y[g==k]<=t[g==k]).mean()),
                        severe_rate=float((y[g==k]-t[g==k]>24).mean())) for k in sorted(set(g))}
    return r

class ExactObjective:
    def __init__(self,g,y,b,e,epsilon=1e-6):
        g=np.asarray(g,str);y=np.asarray(y,float);b=np.asarray(b,float);floor=np.asarray(e,float)+epsilon
        if not len(y) or not all(np.isfinite(v).all() for v in [y,b,floor]):raise ValueError('Invalid calibration data')
        self.n=len(y);self.y_sum=float(y.sum());self.groups={}
        for k in sorted(set(g)):
            mask=g==k;yi=y[mask];bi=b[mask];li=floor[mask];h=np.sort(li-bi)
            # For floor-inactive rows the residual thresholds determine rates.
            a=dict(n=int(mask.sum()),bsum=float(bi.sum()),h=h,prefix=np.r_[0.,np.cumsum(h)],
                always=int((yi<=li).sum()),scale=float(max(np.abs(yi).max(),np.abs(bi).max(),np.abs(li).max(),24.)))
            for name,eligible,shift in [('on',yi>li,0),('sev',yi-li>24,24)]:
                thresholds=(yi-bi-shift)[eligible];order=np.argsort(thresholds)
                a[name]=thresholds[order]
                a[name+'_values']=(yi[eligible][order],bi[eligible][order],li[eligible][order])
            self.groups[k]=a
    def stats(self,k,d):
        a=self.groups[k];j=np.searchsorted(a['h'],d,side='right')
        tsum=a['bsum']+a['n']*d+(a['prefix'][-1]-a['prefix'][j])-(a['n']-j)*d
        counts={}
        # Residual subtraction/rearrangement is not bitwise equivalent to the
        # official y <= max(b+d,L), y-max(b+d,L)>24 at exact float boundaries.
        # Correct only a conservative rounding-error band around each threshold.
        tolerance=16*np.finfo(float).eps*(a['scale']+abs(d)+24)
        for name in ['on','sev']:
            thresholds=a[name]
            left=np.searchsorted(thresholds,d-tolerance,side='left')
            right=np.searchsorted(thresholds,d+tolerance,side='right')
            yy,bb,ll=(v[left:right] for v in a[name+'_values'])
            tt=np.maximum(bb+d,ll)
            if name=='on':counts[name]=left+int((yy<=tt).sum())
            else:counts[name]=len(thresholds)-right+int((yy-tt>24).sum())
        r=(a['always']+counts['on'])/a['n']
        s=counts['sev']/a['n']
        return tsum,500*max(.9-r,0),500*max(s-.03,0)
    def score(self,offsets):
        stats=[self.stats(k,offsets[k]) for k in self.groups]
        return abs((sum(x[0] for x in stats)-self.y_sum)/self.n)+sum(x[1]+x[2] for x in stats)

class JointCalibrator:
    def __init__(self,config,epsilon=1e-6):self.config=config;self.epsilon=epsilon
    @staticmethod
    def start(z):return max(empirical_quantile(z,.9),empirical_quantile(z,.97)-24)
    def fit(self,g,y,b,e):
        g=np.asarray(g,str);y=np.asarray(y,float);b=np.asarray(b,float);e=np.asarray(e,float)
        cfg=self.config;z=y-b;self.fallback=self.start(z);obj=ExactObjective(g,y,b,e,self.epsilon)
        keys=sorted(obj.groups);counts={k:int((g==k).sum()) for k in keys}
        eligible=[k for k in keys if counts[k]>=cfg['min_count']]
        starts={k:(counts[k]*self.start(z[g==k])+cfg['shrink_strength']*self.fallback)/(counts[k]+cfg['shrink_strength']) if k in eligible else self.fallback for k in keys}
        trials=[]
        for name in cfg['starts']:
            initial={k:starts[k] if name=='shrunk_quantile' else (0. if k in eligible else self.fallback) for k in keys}
            ds=initial.copy();calls=0;history=[]
            stages=[(cfg['coarse_radius'],cfg['coarse_step'],cfg['coarse_passes'],True),
                    (cfg['fine_radius'],cfg['fine_step'],cfg['fine_passes'],False),
                    (cfg['final_radius'],cfg['final_step'],1,False)]
            for radius,step,passes,coarse in stages:
                for _ in range(passes):
                    for k in eligible:
                        center=initial[k] if coarse else ds[k]
                        vals=sorted(set(np.arange(center-radius,center+radius+step/2,step).tolist()+[ds[k]]+([0.,initial[k]] if coarse else [])))
                        candidates=[]
                        for v in vals:
                            trial=dict(ds);trial[k]=v;candidates.append((obj.score(trial),v));calls+=1
                        _,ds[k]=min(candidates)
                    history.append(float(obj.score(ds)))
            trials.append(dict(name=name,initial=initial,offsets=ds,score=float(obj.score(ds)),evaluations=calls,history=history,
                coarse_boundary_hits=[k for k in eligible if abs(ds[k]-initial[k])>=cfg['coarse_radius']]))
        best=min(trials,key=lambda t:(t['score'],t['name']));self.offsets=best['offsets']
        full=official_metrics(g,y,self.predict(g,b,e))
        if not np.isclose(full['A'],best['score'],rtol=0,atol=1e-7):raise AssertionError('Accelerated/official calibration score mismatch')
        self.diagnostics=dict(config=cfg,fallback=self.fallback,counts=counts,shrunk_start=starts,trials=trials,
            selected_start=best['name'],offsets=self.offsets,optimization_only=full)
        return self
    def predict(self,g,b,e):
        return np.maximum(np.asarray(b)+np.array([self.offsets.get(str(k),self.fallback) for k in g]),np.asarray(e)+self.epsilon)
