import argparse,csv,json,sys
from pathlib import Path
from .data import build_cache,open_cache,dump,sha256_file
from .splits import load_config,build_manifest,predicates
from .scoring import evaluate,guard_fold,validate_predictions
from .trace import trace_samples
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(description='F4 read-only data infrastructure; F3 scoring sealed')
    ap.add_argument('--cache',type=Path,default=ROOT/'cache/data.duckdb')
    ap.add_argument('--config',type=Path,default=ROOT/'config/experiment.json')
    sub=ap.add_subparsers(dest='command',required=True)
    a=sub.add_parser('audit');a.add_argument('--rebuild',action='store_true')
    sub.add_parser('manifest');sub.add_parser('trace');sub.add_parser('verify-sources')
    s=sub.add_parser('score');s.add_argument('--fold',required=True,choices=['F1','F2','F3']);s.add_argument('--pred',type=Path,required=True)
    v=sub.add_parser('validate-submission');v.add_argument('--pred',type=Path,required=True)
    args=ap.parse_args();config=load_config(args.config)
    if args.command=='score':guard_fold(args.fold,config) # before touching cache/truth/predictions
    if args.command=='audit':
        if args.cache.exists() and not args.rebuild:
            con=open_cache(args.cache)
            try:r=json.loads(con.execute('select document from metadata').fetchone()[0])
            finally:con.close()
            dump(ROOT/'reports/data_quality.json',r)
            print('Reused valid cache; no CSV rescan');return
        source=ROOT/'F4_包裹何时到_资料包/data'
        r=build_cache(source/'train_202608_0920.csv',source/'test_202609.csv',args.cache,ROOT/'reports/data_quality.json',config['expected_rows'])
        print(json.dumps(dict(passed=r['passed'],rows={k:v['rows'] for k,v in r['tables'].items()})))
        if not r['passed']:raise ValueError('quality gate failed; inspect reports/data_quality.json')
        return
    con=open_cache(args.cache,verify_sources=args.command=='verify-sources')
    try:
        if args.command=='verify-sources':
            dump(ROOT/'reports/source_verification.json',dict(passed=True,source_sha256_checked=True))
            print('Source SHA256 verified');return
        if args.command=='manifest':
            r=build_manifest(con,config)
            r['config_sha256']=sha256_file(args.config);r['spec_sha256']=sha256_file(ROOT/config['spec'])
            r['source_metadata']=json.loads(con.execute('select document from metadata').fetchone()[0])['sources']
            dump(ROOT/'reports/split_manifest.json',r)
            print('count differences:',r['count_differences'])
            if r['count_differences']:raise ValueError('specification count mismatch')
        elif args.command=='trace':
            r=trace_samples(con,config);dump(ROOT/'reports/history_trace.json',r)
            print('SQL/reference agreement:',[v['sql_match'] for v in r['traces']])
        else:
            with args.pred.open(newline='') as f:
                reader=csv.DictReader(f)
                if reader.fieldnames!=['pkg_no','pred_hours']:raise ValueError('expected exactly pkg_no,pred_hours columns')
                pred=list(reader)
            if args.command=='validate-submission':
                ids=[r[0] for r in con.execute('SELECT pkg_no FROM test').fetchall()]
                validate_predictions(ids,pred);print('valid submission IDs/values:',len(ids))
            elif args.command=='score':
                where=predicates(config['folds'][args.fold])['outer']
                rows=con.execute('SELECT pkg_no,lgs_company_nm,y_total_hours FROM train WHERE '+where).fetchall()
                truth=[dict(zip(['pkg_no','lgs_company_nm','y_total_hours'],r)) for r in rows]
                result=evaluate(truth,pred);dump(ROOT/f'reports/score_{args.fold}.json',result);print(json.dumps(result,ensure_ascii=False))
    finally:con.close()

if __name__=='__main__':
    try:main()
    except (ValueError,PermissionError) as e:
        print(str(e),file=sys.stderr);sys.exit(2)
