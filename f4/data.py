"""Read-only source ingestion. DuckDB scans CSV in bounded vector batches."""
import csv,hashlib,json,os,platform
from pathlib import Path
import duckdb
from .schema import TRAIN,STATIC,TIMES,NUMERIC,NODES

VERSION=1

def fingerprint(path):
    p=Path(path).resolve();s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def dump(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n')

def build_cache(train_path,test_path,db_path,report_path,expected=None):
    db=Path(db_path);db.parent.mkdir(parents=True,exist_ok=True)
    tmp=db.with_suffix('.building.duckdb')
    if tmp.exists():raise ValueError('incomplete build exists: inspect/remove derived building DB first')
    report=dict(version=VERSION,python=platform.python_version(),duckdb=duckdb.__version__,tables={},sources={},passed=False)
    paths={'train':Path(train_path),'test':Path(test_path)}
    for name,p in paths.items():
        with p.open(newline='') as f:header=next(csv.reader(f))
        if header != (TRAIN if name=='train' else STATIC):
            report['fatal']=f'{name}: unexpected columns/order';dump(report_path,report)
            raise ValueError(report['fatal'])
        report['sources'][name]=dict(**fingerprint(p),sha256=sha256_file(p))
    con=duckdb.connect(str(tmp));con.execute("SET memory_limit='1GB'");con.execute('SET threads=4')
    try:
        for name,path in paths.items():
            print('ingest',name,flush=True)
            cols=TRAIN if name=='train' else STATIC
            con.execute('CREATE TABLE raw AS SELECT * FROM read_csv(?, header=true, all_varchar=true, nullstr=\'\', strict_mode=true)',[str(path)])
            expr=[]
            for c in cols:
                if c in TIMES:
                    value=f"CASE WHEN regexp_full_match(\"{c}\", '[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}} [0-9]{{2}}:[0-9]{{2}}:[0-9]{{2}}') THEN try_strptime(\"{c}\", '%Y-%m-%d %H:%M:%S') END"
                elif c=='pkg_goods_cnt':
                    value=f"CASE WHEN regexp_full_match({c}, '[0-9]+') THEN try_cast({c} AS BIGINT) END"
                elif c in NUMERIC:value=f'try_cast("{c}" AS DOUBLE)'
                else:value=f'"{c}"'
                expr.append(value+f' AS "{c}"')
            con.execute(f'CREATE TABLE {name} AS SELECT '+','.join(expr)+' FROM raw')
            parsed=[c for c in cols if c in TIMES or c in NUMERIC]
            # Row-preserving join by physical position is only for parse diagnostics.
            checks=','.join(f'count(*) FILTER (WHERE r."{c}" IS NOT NULL AND t."{c}" IS NULL)' for c in parsed)
            failures=dict(zip(parsed,con.execute(f'SELECT {checks} FROM raw r POSITIONAL JOIN {name} t').fetchone()))
            missing=dict(zip(cols,con.execute('SELECT '+','.join(f'count(*) FILTER (WHERE "{c}" IS NULL)' for c in cols)+f' FROM {name}').fetchone()))
            con.execute(f'ALTER TABLE {name} ADD COLUMN elapsed_hours DOUBLE')
            con.execute(f'UPDATE {name} SET elapsed_hours=(epoch(issue_time)-epoch(pay_time))/3600')
            anomaly={'issue_before_pay':'issue_time < pay_time',
                     'goods_negative':'pkg_goods_cnt < 0',
                     'weight_invalid':'weight IS NOT NULL AND (NOT isfinite(weight) OR weight < 0)'}
            if name=='train':
                con.execute('ALTER TABLE train ADD COLUMN remaining_hours DOUBLE')
                con.execute('UPDATE train SET remaining_hours=y_total_hours-elapsed_hours')
                anomaly.update(label_invalid='y_total_hours IS NULL OR NOT isfinite(y_total_hours) OR y_total_hours<=0 OR y_total_hours>=2160',
                  sign_before_issue='sign_time < issue_time',
                  label_mismatch='abs(y_total_hours*3600-(epoch(sign_time)-epoch(pay_time))) > 1',
                  remaining_negative='remaining_hours < 0')
            counts=dict(zip(anomaly,con.execute('SELECT '+','.join(f'count(*) FILTER (WHERE {v})' for v in anomaly.values())+f' FROM {name}').fetchone()))
            n,dup=con.execute(f'SELECT count(*),count(pkg_no)-count(distinct pkg_no) FROM {name}').fetchone()
            samples={key:[r[0] for r in con.execute(f'SELECT pkg_no FROM {name} WHERE {cond} LIMIT 10').fetchall()] for key,cond in anomaly.items() if counts[key]}
            parse_examples={c:con.execute(f'SELECT r.pkg_no,r."{c}" FROM raw r POSITIONAL JOIN {name} t WHERE r."{c}" IS NOT NULL AND t."{c}" IS NULL LIMIT 10').fetchall() for c in parsed if failures[c]}
            critical=['pkg_no','pay_time','issue_time','lgs_company_nm']+(['sign_time','y_total_hours'] if name=='train' else [])
            bad=any(failures.values()) or any(counts.values()) or any(missing[c] for c in critical) or dup>0
            mismatch=expected is not None and n!=expected[name]
            r=dict(rows=n,duplicate_ids=dup,parse_failures=failures,missing=missing,anomalies=counts,anomaly_examples=samples,parse_examples=parse_examples,row_count_mismatch=mismatch,passed=not(bad or mismatch))
            r['issue_range']=con.execute(f'SELECT min(issue_time),max(issue_time) FROM {name}').fetchone()
            if name=='test':r['issue_on_sep30']=con.execute("SELECT count(*) FROM test WHERE issue_time>='2026-09-30' AND issue_time<'2026-10-01'").fetchone()[0]
            else:
                r['node_before_issue']=dict(zip(NODES,con.execute('SELECT '+','.join(f'count(*) FILTER (WHERE "{c}"<issue_time)' for c in NODES)+' FROM train').fetchone()))
            report['tables'][name]=r
            con.execute('DROP TABLE raw');con.execute('CHECKPOINT')
        report['id_overlap']=con.execute('SELECT count(*) FROM (SELECT DISTINCT pkg_no FROM train INTERSECT SELECT DISTINCT pkg_no FROM test)').fetchone()[0]
        report['passed']=all(v['passed'] for v in report['tables'].values()) and report['id_overlap']==0
        for name,p in paths.items():
            if fingerprint(p)!={k:report['sources'][name][k] for k in ['path','size','mtime_ns']}:
                raise ValueError('source changed during ingestion')
        con.execute('CREATE TABLE metadata(document VARCHAR)')
        con.execute('INSERT INTO metadata VALUES (?)',[json.dumps(report,default=str)])
        con.execute('CHECKPOINT')
    except Exception as e:
        report['fatal']=str(e);dump(report_path,report);raise
    finally:con.close()
    os.replace(tmp,db);dump(report_path,report)
    return report

def open_cache(db_path, verify_sources=False):
    con=duckdb.connect(str(db_path),read_only=True)
    try:
        r=json.loads(con.execute('SELECT document FROM metadata').fetchone()[0])
        if r['version']!=VERSION or not r['passed']:raise ValueError('cache failed quality gate')
        for source in r['sources'].values():
            if fingerprint(source['path'])!={k:source[k] for k in ['path','size','mtime_ns']}:raise ValueError('stale source; rebuild cache explicitly')
            if verify_sources and sha256_file(source['path']) != source['sha256']:
                raise ValueError('source content digest changed; rebuild cache explicitly')
        return con
    except Exception:
        con.close();raise

def prediction_inputs(con,table='test',where='TRUE'):
    if table not in ('train','test'):raise ValueError('invalid table')
    # where is an internal SQL predicate, not an untrusted user string.
    return con.execute('SELECT '+','.join(STATIC)+',elapsed_hours FROM '+table+' WHERE '+where)
