"""Fit-only categorical vocabularies and decision-time feature allowlist."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .schema import STATIC

NUMERIC=['pkg_goods_cnt','weight','elapsed_hours']
CATEGORICAL=[c for c in STATIC if c not in ['pkg_no','shpp_post_no','pay_time','issue_time','pkg_goods_cnt','weight']]

class FeatureEncoder:
    categorical=CATEGORICAL
    def _check(self,d):
        extra=set(d.columns)-set(STATIC+['elapsed_hours'])
        if extra: raise ValueError('Forbidden prediction columns: '+str(sorted(extra)))
        missing=set(STATIC+['elapsed_hours'])-set(d.columns)
        if missing: raise ValueError('Missing prediction columns: '+str(sorted(missing)))
    @staticmethod
    def strings(s): return s.fillna('__MISSING__').astype(str)
    def fit(self,d):
        self._check(d)
        self.vocab={c:sorted(self.strings(d[c]).unique().tolist()) for c in CATEGORICAL}
        return self
    def transform(self,d):
        self._check(d)
        out={c:pd.to_numeric(d[c],errors='raise').astype('float64') for c in NUMERIC}
        for c in CATEGORICAL:
            out[c]=pd.Categorical(self.strings(d[c]),categories=self.vocab[c]).codes.astype('int32')
        for c in ['pay_time','issue_time']:
            t=pd.to_datetime(d[c]);out[c+'_weekday']=t.dt.dayofweek.astype('int32')
            out[c+'_hour']=t.dt.hour.astype('int32');out[c+'_day']=t.dt.day.astype('int32')
            out[c+'_days_since_aug1']=(t-pd.Timestamp('2026-08-01')).dt.total_seconds()/86400
        return pd.DataFrame(out,index=d.index)
    def save(self,path): Path(path).write_text(json.dumps(self.vocab,ensure_ascii=False,sort_keys=True))
    @classmethod
    def load(cls,path):
        obj=cls();obj.vocab=json.loads(Path(path).read_text());return obj
