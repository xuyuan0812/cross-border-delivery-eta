"""Goal 4: preregistered development-only calibration and retraining experiments."""
import argparse,gc,json,shutil,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from .data import open_cache,dump,sha256_file
from .splits import load_config,predicates,summarize
from .scoring import guard_fold,OFFICIAL
from .baselines import load_inputs,load_labels,save_predictions,score_frame,id_hash,validate_supervision
from .calibration import JointCalibrator,official_metrics
from .models import empirical_quantile
ROOT=Path(__file__).resolve().parents[1]

def refit_rounds(strategy,requested,actual):
 return list(requested if strategy.startswith("fixed") else actual)

def mature_mask(d,cutoff,days):
 c=pd.Timestamp(cutoff)
 return (d.sign_time<c)&(d.issue_time<c-pd.Timedelta(days=days))

def check_oos(d,model_cutoff,label_cutoff,fit_ids):
 if not (d.issue_time>=pd.Timestamp(model_cutoff)).all():raise ValueError('prediction precedes model cutoff')
 if not (d.sign_time<pd.Timestamp(label_cutoff)).all():raise ValueError('future calibration label')
 if set(d.pkg_no)&set(fit_ids):raise ValueError('in-sample calibration')

def h(z):return max(empirical_quantile(z,.9),empirical_quantile(z,.97)-24)

def transfer_offsets(g,y,old,new,offsets,cfg):
 g=np.asarray(g,str);zo=np.asarray(y)-np.asarray(old);zn=np.asarray(y)-np.asarray(new)
 glob=h(zn)-h(zo);correction={};counts={};tails={}
 for k in sorted(offsets):
  m=g==k;n=int(m.sum());counts[k]=n
  if n>=cfg['min_count']:
   local=h(zn[m])-h(zo[m]);w=n/(n+cfg['shrink']);delta=w*local+(1-w)*glob
   tails[k]=dict(old=h(zo[m]),new=h(zn[m]))
  else:delta=glob
  correction[k]=float(np.clip(delta,-cfg['clip_hours'],cfg['clip_hours']))
 return dict(offsets={k:float(v+correction[k]) for k,v in offsets.items()},correction=correction,counts=counts,global_correction=float(np.clip(glob,-cfg['clip_hours'],cfg['clip_hours'])),tails=tails)

class RiskAdjustment:
 def __init__(self,dimension,cfg):self.dimension=dimension;self.cfg=cfg
 def fit(self,d,z):
  m=d.lgs_company_nm.to_numpy()==self.cfg['provider'];values=d.loc[m,self.dimension].fillna('__MISSING__').astype(str)
  self._seen=values.unique().tolist();counts=values.value_counts();self.top=sorted(counts.index,key=lambda k:(-counts[k],k))[:self.cfg['top_k']]
  keys=values.where(values.isin(self.top),'__OTHER__').to_numpy();z=np.asarray(z)[m];parent=h(z);self.effects={};self.counts={}
  for k in sorted(set(keys)):
   n=int((keys==k).sum());self.counts[k]=n
   self.effects[k]=float(np.clip(n/(n+self.cfg['shrink'])*(h(z[keys==k])-parent),-self.cfg['clip_hours'],self.cfg['clip_hours'])) if n>=self.cfg['min_count'] else 0.
  return self
 def predict(self,d):
  values=d[self.dimension].fillna('__MISSING__').astype(str);keys=values.where(values.isin(self.top),'__OTHER__')
  # Unseen values must fall back to the provider, even if OTHER had support.
  return np.array([self.effects.get(k,0.) if g==self.cfg['provider'] and (v in self.top or v in self.seen) else 0. for g,v,k in zip(d.lgs_company_nm,values,keys)])
 @property
 def seen(self):return getattr(self,'_seen',[])
 def metadata(self):return dict(dimension=self.dimension,top=self.top,seen=list(self.seen),counts=self.counts,effects=self.effects,config=self.cfg)
 @classmethod
 def from_metadata(cls,data):
  obj=cls(data["dimension"],data["config"]);obj.top=data["top"];obj._seen=data["seen"];obj.counts=data["counts"];obj.effects=data["effects"];return obj

def offset_predict(d,b,offsets,fallback=0):
 return np.maximum(np.asarray(b)+np.array([offsets.get(str(g),fallback) for g in d.lgs_company_nm]),d.elapsed_hours.to_numpy()+1e-6)

def read_prediction(path,d):
 p=pd.read_csv(path,dtype={'pkg_no':str},float_precision='round_trip')
 if p.pkg_no.duplicated().any() or not set(d.pkg_no)<=set(p.pkg_no):raise ValueError('prediction IDs mismatch')
 return p.set_index('pkg_no').loc[d.pkg_no].pred_hours.to_numpy()

def run(fold,run_id,smoke=False):
 config=load_config();guard_fold(fold,config)
 if Path(run_id).name!=run_id:raise ValueError('unsafe run id')
 from .models4 import fit_predict
 out=ROOT/'runs'/run_id;out.mkdir(parents=True,exist_ok=False)
 cfg=json.loads((ROOT/'config/research4.json').read_text());bc=json.loads((ROOT/'config/baselines.json').read_text());f=config['folds'][fold];p=predicates(f)
 base=ROOT/'runs'/cfg['base_runs'][fold];bm=json.loads((base/'manifest.json').read_text())
 manifest=dict(run_id=run_id,fold=fold,status='running',smoke=smoke,config=cfg,base_config=bc,times=f,base_run=str(base),started=time.time(),f3='sealed',models={},strategies={},memberships={})
 def persist():dump(out/'manifest.json',manifest)
 def log(s):
  print(time.strftime('%H:%M:%S')+' '+s,flush=True)
  with (out/'run.log').open('a') as fp:fp.write(time.strftime('%H:%M:%S')+' '+s+'\n')
 persist();con=None
 try:
  paths=list((ROOT/'f4').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'config').glob('*.json'))+[ROOT/'docs/04_实验协议.md',ROOT/'docs/01_实验切分与信息边界.md',ROOT/'requirements.lock.txt',OFFICIAL]
  manifest['fingerprints']={}
  for path in paths:
   rel=path.relative_to(ROOT);dest=out/'snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);manifest['fingerprints'][str(rel)]=sha256_file(path)
  for name,hash_value in bm['artifacts'].items():
   if sha256_file(base/name)!=hash_value:raise ValueError('base artifact changed: '+name)
  manifest['base_manifest_sha256']=sha256_file(base/'manifest.json');persist()
  log('Verifying data sources');con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True);con.execute('SET threads=4');con.execute("SET memory_limit='6GB'")
  manifest['source_metadata']=json.loads(con.execute('SELECT document FROM metadata').fetchone()[0])
  sample="pkg_no IN (SELECT pkg_no FROM train QUALIFY row_number() OVER(PARTITION BY CAST(issue_time AS DATE),lgs_company_nm ORDER BY pkg_no)<=30)" if smoke else 'TRUE'
  def sampled(where):return '('+where+') AND '+sample
  def members(name,where):
   manifest['memberships'][name]=summarize(con,where);return where
  for k in ['inner_fit','inner_candidates','inner_known','base_fit','calibration_candidates','calibration_known','calibration_14','outer','pool_I','pool_B','pool_C']:
   members(k,sampled(p[k]))
  q=load_inputs(con,sampled(p['calibration_candidates']));v=load_inputs(con,sampled(p['outer']))
  ql=load_labels(con,sampled(p['calibration_known']));qidx=pd.Index(q.pkg_no).get_indexer(ql.pkg_no);qk=q.iloc[qidx].reset_index(drop=True)
  qkfull=qk[['pkg_no','issue_time']].merge(ql,on='pkg_no',validate='one_to_one')
  check_oos(qkfull,f['B'],f['C'],set())
  q14mask=mature_mask(qkfull,f['C'],14).to_numpy();calibrations={};predictions={};metadata={}
  def record(name,kind,t,info):
   save_predictions(out/(name+'_V.csv.gz'),v,t);predictions[name]=t;metadata[name]=dict(kind=kind,**info);manifest['strategies'][name]=metadata[name];persist()
  def calibrate(name,kind,qbase,vbase,mask,extra=None):
   cal=JointCalibrator(bc['calibration']).fit(qk.lgs_company_nm.to_numpy()[mask],ql.y_total_hours.to_numpy()[mask],qbase[qidx][mask],qk.elapsed_hours.to_numpy()[mask])
   dump(out/(name+'_calibration.json'),cal.diagnostics)
   info=dict(model_cutoff=f['B'],calibration_cutoff=f['C'],calibration_n=int(mask.sum()),calibration_id_sha256=id_hash(qk.pkg_no[mask]),counts=cal.diagnostics['counts'],offsets=cal.offsets,source_pool='pool_B for Q; pool_C for V; no history features',extra=extra)
   record(name,kind,cal.predict(v.lgs_company_nm,vbase,v.elapsed_hours),info)
   save_predictions(out/(name+'_Q.csv.gz'),q,cal.predict(q.lgs_company_nm,qbase,q.elapsed_hours))
  log('Maturity and risk calibration')
  for kind in cfg['baselines']:
   qb=read_prediction(base/f'{kind}_Q_raw.csv.gz',q);vb=read_prediction(base/f'{kind}_V_raw.csv.gz',v)
   old=json.loads((base/f'{kind}_calibration_14.json').read_text());calibrations[kind]=old
   for strategy in ['raw','all','14']:
    t=read_prediction(base/f'{kind}_V_{strategy}.csv.gz',v)
    record(f'{kind}_R0_{strategy}',kind,t,dict(model_cutoff=f['B'],calibration_cutoff=f['C'],reference=True,offsets=(json.loads((base/f'{kind}_calibration_{strategy}.json').read_text())['offsets'] if strategy!='raw' else {}),calibration_n=0 if strategy=='raw' else bm['memberships']['calibration_14' if strategy=='14' else 'calibration_known']['count']))
   for days in cfg['maturity_days']:
    mask=mature_mask(qkfull,f['C'],days).to_numpy();calibrate(f'{kind}_m{days}',kind,qb,vb,mask)
   for dim in cfg['risk']['dimensions']:
    risk=RiskAdjustment(dim,cfg['risk']).fit(qk[q14mask],ql.y_total_hours.to_numpy()[q14mask]-qb[qidx][q14mask])
    risk._seen=qk.loc[q14mask & (qk.lgs_company_nm==cfg['risk']['provider']),dim].fillna('__MISSING__').astype(str).unique().tolist()
    rq=np.maximum(qb+risk.predict(q),q.elapsed_hours+1e-6);rv=np.maximum(vb+risk.predict(v),v.elapsed_hours+1e-6)
    calibrate(f'{kind}_risk_{dim}',kind,np.asarray(rq),np.asarray(rv),q14mask,risk.metadata())
  log('R1/R2/R3 paired migration models')
  C=pd.Timestamp(f['C']);mc=cfg['migration'];A=C-pd.Timedelta(days=mc['old_days_before_C']);D=C-pd.Timedelta(days=mc['new_days_before_C']);Wend=D+pd.Timedelta(days=mc['block_days'])
  wp=f"issue_time >= TIMESTAMP '{D}' AND issue_time < TIMESTAMP '{Wend}'";w=load_inputs(con,members('W',sampled(wp)))
  wkwhere=sampled(wp+f" AND sign_time < TIMESTAMP '{C}'");members('W_known',wkwhere)
  for kind in cfg['baselines']:
   sel=bm['selection'].get(kind,dict(params=mc['candidate'],rounds=[1,1]));sel=json.loads(json.dumps(sel))
   if smoke:sel['rounds']=[min(cfg['smoke']['round_cap'],r) for r in sel['rounds']]
   delta=calibrations[kind]['offsets'];fb=calibrations[kind]['fallback'];pair={}
   for tag,cut in [('A',A),('D',D)]:
    fitwhere=sampled(f"issue_time < TIMESTAMP '{cut}' AND sign_time < TIMESTAMP '{cut}'")
    members(kind+'_'+tag+'_fit',fitwhere)
    pairsel=dict(params=mc['candidate'],rounds=[min(mc['rounds'],cfg['smoke']['round_cap']) if smoke else mc['rounds']]*2)
    pp,mm=fit_predict(con,fitwhere,{'W':w},kind,pairsel,bc,out,kind+'_'+tag,str(cut));pair[tag]=pp['W'];manifest['models'][kind+'_'+tag]=mm;persist()
   wl=load_labels(con,wkwhere);wi=pd.Index(w.pkg_no).get_indexer(wl.pkg_no)
   check_oos(w.iloc[wi][['pkg_no','issue_time']].merge(wl,on='pkg_no'),D,C,set())
   tr=transfer_offsets(w.lgs_company_nm.to_numpy()[wi],wl.y_total_hours,pair['A'][wi],pair['D'][wi],delta,mc)
   tr.update(model_cutoffs=[str(A),str(D)],prediction_block=[str(D),str(Wend)],label_cutoff=f['C'],known_n=len(wl),candidate_n=len(w),known_id_sha256=id_hash(wl.pkg_no))
   dump(out/(kind+'_transfer.json'),tr)
   for regime,offline in [('R1',False),('R3',True)]:
    fitwhere=sampled(f"issue_time < TIMESTAMP '{C}'"+(f" AND sign_time < TIMESTAMP '{C}'" if not offline else ''))
    members(kind+'_'+regime+'_fit',fitwhere)
    pp,mm=fit_predict(con,fitwhere,{'V':v},kind,sel,bc,out,kind+'_'+regime,str(C),offline=offline);manifest['models'][kind+'_'+regime]=mm
    info=dict(model_cutoff=f['C'],calibration_cutoff=f['C'],offline=offline,source_pool='issue<C (pool_C), no history features',calibration_n=bm['memberships']['calibration_14']['count'])
    record(kind+'_'+regime+'_raw',kind,pp['V'],dict(info,offsets={}))
    record(kind+'_'+regime+'_old',kind,offset_predict(v,pp['V'],delta,fb),dict(info,offsets=delta))
    record(kind+('_R2' if regime=='R1' else '_R3_transfer'),kind,offset_predict(v,pp['V'],tr['offsets'],fb+tr['global_correction']),dict(info,offsets=tr['offsets'],transfer=tr))
    log(kind+' '+regime+' complete')
  log('Inner selection sensitivity')
  u=load_inputs(con,sampled(p['inner_candidates']));ul=load_labels(con,sampled(p['inner_known']));ui=pd.Index(u.pkg_no).get_indexer(ul.pkg_no)
  validate_supervision(ul,f['B'],set())
  for strategy in ['fixed30','fixed100','age6']:
   selection=dict(params=bm['selection']['B2']['params'],rounds=[int(strategy[5:])]*2 if strategy.startswith('fixed') else [bc['max_rounds']]*2)
   valid=None
   if strategy=='age6':
    age_mask=(u.iloc[ui].issue_time<pd.Timestamp(f['B'])-pd.Timedelta(days=6)).to_numpy();valid=(u.iloc[ui[age_mask]].reset_index(drop=True),ul[age_mask].reset_index(drop=True))
   if smoke:selection['rounds']=[min(r,3) for r in selection['rounds']]
   icfg=dict(bc)
   if smoke:icfg['max_rounds']=3
   ip,im=fit_predict(con,sampled(p['inner_fit']),{'U':u},'B2',selection,icfg,out,'B2_I_'+strategy,f['I'],valid=valid)
   selection['rounds']=refit_rounds(strategy,selection['rounds'],im['rounds']);im['selection_coverage']=dict(candidate_n=len(u),known_n=len(ul),used_n=len(valid[1]) if valid else len(ul),known_by_provider=u.iloc[ui].lgs_company_nm.value_counts().to_dict(),candidate_by_provider=u.lgs_company_nm.value_counts().to_dict(),used_by_provider=(valid[0] if valid else u.iloc[ui]).lgs_company_nm.value_counts().to_dict(),used_id_sha256=id_hash((valid[0] if valid else u.iloc[ui]).pkg_no))
   im['U_known_score']=official_metrics(u.iloc[ui].lgs_company_nm,ul.y_total_hours,ip['U'][ui]);manifest['models']['B2_I_'+strategy]=im
   bp,bmeta=fit_predict(con,sampled(p['base_fit']),{'Q':q,'V':v},'B2',selection,bc,out,'B2_B_'+strategy,f['B']);manifest['models']['B2_B_'+strategy]=bmeta
   record('B2_'+strategy+'_raw','B2',bp['V'],dict(model_cutoff=f['B'],calibration_cutoff=None,offsets={}))
   calibrate('B2_'+strategy+'_14','B2',bp['Q'],bp['V'],q14mask,dict(rounds=selection['rounds']))
   log('B2 '+strategy+' rounds='+str(selection['rounds']))
  manifest['predictions_saved_before_scoring']=True;persist()
  truth=load_labels(con,sampled(p['outer']),v.pkg_no);results={};checks={}
  for name,t in predictions.items():
   results[name]=score_frame(v,truth,t,metadata[name].get('offsets'));z=truth.y_total_hours.to_numpy()-t
   results[name]['residual']=dict(mean=float(z.mean()),q90=empirical_quantile(z,.9),q97=empirical_quantile(z,.97))
   kind=metadata[name]['kind'];rawname=kind+'_R0_raw'
   if '_R1_' in name or name.endswith('_R2'):rawname=kind+'_R1_raw'
   elif '_R3_' in name:rawname=kind+'_R3_raw'
   elif any(x in name for x in ['fixed30','fixed100','age6']):rawname=name.rsplit('_',1)[0]+'_raw'
   effective=t-predictions[rawname]
   for group,stats in results[name]['groups'].items():
    mask=v.lgs_company_nm.to_numpy()==group
    stats.update(offset_mean=float(effective[mask].mean()),offset_min=float(effective[mask].min()),offset_max=float(effective[mask].max()),residual_q90=empirical_quantile(z[mask],.9),residual_q97=empirical_quantile(z[mask],.97),pen_ontime=500*max(.9-stats['ontime_rate'],0),pen_severe=500*max(stats['severe_rate']-.03,0))
   loaded=read_prediction(out/(name+'_V.csv.gz'),v);np.testing.assert_array_equal(t,loaded)
   actual=official_metrics(v.lgs_company_nm,truth.y_total_hours,loaded)
   checks[name]=max(abs(actual[k]-results[name][k]) for k in ['A','B','ME','pen_ontime','pen_severe']);assert checks[name]<1e-8
  dump(out/'results.json',results);dump(out/'score_recheck.json',checks)
  manifest.update(status='success',elapsed_seconds=time.time()-manifest['started'],artifacts={x.name:sha256_file(x) for x in out.iterdir() if x.is_file() and x.name not in ['manifest.json','run.log']});persist();log('SUCCESS '+run_id)
 except BaseException as ex:
  manifest.update(status='failed',error=str(ex),traceback=traceback.format_exc());persist();log('FAILED '+str(ex));raise
 finally:
  if con is not None:con.close()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run(a.fold,a.run_id,a.smoke)
if __name__=='__main__':main()
