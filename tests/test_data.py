import unittest,tempfile,csv,json
from pathlib import Path
from f4.schema import TRAIN,STATIC
from f4.data import build_cache,open_cache,prediction_inputs

def write_file(p,cols,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def sample(id='a'):
    return dict(pkg_no=id,pkg_goods_cnt='1',weight='20',lgs_company_nm='G',pay_time='2026-08-01 00:00:00',issue_time='2026-08-01 01:00:00',sign_time='2026-08-02 00:00:00',y_total_hours='24')

class DataTests(unittest.TestCase):
    def run_cache(self,rows,test=None):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(tmp.name)
        write_file(p/'train.csv',TRAIN,rows)
        write_file(p/'test.csv',STATIC,test or [{k:v for k,v in sample('test').items() if k in STATIC}])
        report=build_cache(p/'train.csv',p/'test.csv',p/'data.duckdb',p/'audit.json',expected={'train':len(rows),'test':len(test or [1])})
        return p,report
    def test_roundtrip_no_truth_in_inputs(self):
        p,r=self.run_cache([sample()]);self.assertTrue(r['passed'])
        con=open_cache(p/'data.duckdb');self.addCleanup(con.close)
        data=prediction_inputs(con,'train').fetchall();names=[x[0] for x in con.description]
        self.assertNotIn('sign_time',names);self.assertNotIn('y_total_hours',names)
        self.assertEqual(data[0][0],'a')
        self.assertEqual(con.execute('select elapsed_hours,remaining_hours,pack_time from train').fetchone(),(1.,23.,None))
    def test_duplicate_and_overlap_fail_closed(self):
        p,r=self.run_cache([sample(),sample()], [{k:v for k,v in sample().items() if k in STATIC}])
        self.assertFalse(r['passed']);self.assertGreater(r['tables']['train']['duplicate_ids'],0)
        self.assertEqual(r['id_overlap'],1)
        with self.assertRaises(ValueError):open_cache(p/'data.duckdb')
    def test_parse_label_order_gate_and_preserve_rows(self):
        r=sample();r.update(weight='oops',issue_time='bad',y_total_hours='inf',pack_time='not-time')
        p,a=self.run_cache([r]);self.assertFalse(a['passed'])
        self.assertEqual(a['tables']['train']['rows'],1)
        self.assertEqual(a['tables']['train']['parse_failures']['pack_time'],1)
    def test_stale_source_rejected(self):
        p,r=self.run_cache([sample()])
        with (p/'train.csv').open('a') as f:f.write('\n')
        with self.assertRaises(ValueError):open_cache(p/'data.duckdb')
    def test_schema_error(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_file(p/'train.csv',['pkg_no'],[{'pkg_no':'a'}]);write_file(p/'test.csv',STATIC,[])
            with self.assertRaises(ValueError):build_cache(p/'train.csv',p/'test.csv',p/'cache',p/'audit')

class DataAnomalyTests(unittest.TestCase):
    run_cache = DataTests.run_cache
    def test_label_mismatch_and_negative_remaining(self):
        row=sample();row['y_total_hours']='0.5'
        p,r=self.run_cache([row])
        self.assertFalse(r['passed'])
        self.assertEqual(r['tables']['train']['anomalies']['label_mismatch'],1)
        self.assertEqual(r['tables']['train']['anomalies']['remaining_negative'],1)
    def test_temporal_order_and_missing_key(self):
        row=sample();row['issue_time']='2026-07-31 23:59:59';row['lgs_company_nm']=''
        p,r=self.run_cache([row]);self.assertFalse(r['passed'])
        self.assertEqual(r['tables']['train']['anomalies']['issue_before_pay'],1)
        self.assertEqual(r['tables']['train']['missing']['lgs_company_nm'],1)
    def test_preserved_metadata_content_verification(self):
        import os
        p,r=self.run_cache([sample()]);source=p/'train.csv';stat=source.stat()
        b=source.read_bytes();source.write_bytes(b.replace(b',20,',b',21,'))
        os.utime(source,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        with self.assertRaises(ValueError):open_cache(p/'data.duckdb',verify_sources=True)
    def test_codes_and_leading_zero_roundtrip(self):
        r=sample('0000123');r['shpp_post_no']='PC_000001';r['combine_type']=''
        p,a=self.run_cache([r]);con=open_cache(p/'data.duckdb');self.addCleanup(con.close)
        self.assertEqual(con.execute('select pkg_no,shpp_post_no,combine_type from train').fetchone(),('0000123','PC_000001',None))
