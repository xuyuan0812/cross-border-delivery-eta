"""Bounded real-data provenance samples, not production full-history features."""
from .history import query_history,reference_mean
from .splits import predicates
from .schema import STATIC

def trace_samples(con,config):
    output=[]
    for name,fold in config['folds'].items():
        p=predicates(fold)
        cur=con.execute('SELECT '+','.join(STATIC)+' FROM train WHERE '+p['outer']+' ORDER BY hash(pkg_no) LIMIT 1')
        names=[x[0] for x in cur.description];target=dict(zip(names,cur.fetchone()))
        # Deliberately include past and future candidates; only 160 are traced.
        cur=con.execute('SELECT *, ('+p['pool_C']+') AS in_pool, ('+p['outer']+") AS in_batch FROM train WHERE lgs_company_nm=? ORDER BY abs(epoch(sign_time)-epoch(?::TIMESTAMP)),pkg_no LIMIT 160",[target['lgs_company_nm'],target['issue_time']])
        names=[x[0] for x in cur.description];rows=[dict(zip(names,r)) for r in cur.fetchall()]
        pool={r['pkg_no'] for r in rows if r['in_pool']};batch={r['pkg_no'] for r in rows if r['in_batch']}
        q=query_history(target,rows,pool,batch,14,('goods_send_time','sign_time'))
        # Independent SQL oracle on exactly the sampled rows, not full population.
        ids=[r['pkg_no'] for r in rows]
        sql='''SELECT pkg_no FROM train WHERE pkg_no IN (SELECT unnest(?)) AND '''+p['pool_C']+''' AND NOT ('''+p['outer']+''') AND pkg_no<>? AND issue_time<? AND pay_time<? AND sign_time<? AND sign_time>=?::TIMESTAMP-INTERVAL 14 DAY AND goods_send_time IS NOT NULL AND goods_send_time<? AND sign_time>=goods_send_time AND isfinite(y_total_hours) AND y_total_hours>0 AND y_total_hours<2160'''
        t=target['issue_time'];expected={r[0] for r in con.execute(sql,[ids,target['pkg_no'],t,t,t,t,t]).fetchall()}
        if expected!=set(q['eligible_ids']):raise AssertionError('trace SQL/reference mismatch')
        output.append(dict(fold=name,target={k:target[k] for k in ['pkg_no','issue_time','lgs_company_nm']},sample_only=True,candidate_count=len(rows),pool_ids=sorted(pool),forbidden_ids=sorted(batch),
           candidates=[{k:r[k] for k in ['pkg_no','pay_time','issue_time','sign_time','goods_send_time']} for r in rows],
           eligible_ids=q['eligible_ids'],excluded=q['excluded'],reference_aggregate=reference_mean(q),sql_match=True))
    return dict(reference_only=True,models_run=False,traces=output)
