import unittest
from datetime import datetime as DT
from f4.history import query_history, reference_mean
from f4.splits import predicates, load_config
from f4.scoring import evaluate, guard_fold
import duckdb

def row(id, issue='2026-08-28 00:00:00', sign='2026-09-02 00:00:00', **kw):
    r=dict(pkg_no=id,pay_time=DT(2026,8,27),issue_time=DT.fromisoformat(issue),sign_time=DT.fromisoformat(sign),y_total_hours=144.,lgs_company_nm='G',u=DT(2026,9,1),v=DT(2026,9,2))
    r.update(kw);return r

class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.target=row('target','2026-09-03 12:00:00')
        self.rows=[row('ok'),row('batch'),row('equal',sign='2026-09-03 12:00:00'),row('future_node',v=DT(2026,9,4)),row('empty',u=None),row('negative',u=DT(2026,9,2),v=DT(2026,9,1)),row('target')]
        self.pool={r['pkg_no'] for r in self.rows}
    def test_pool_batch_self_node_missing_and_negative(self):
        r=query_history(self.target,self.rows,self.pool,{'batch'},7,('u','v'))
        self.assertEqual(r['eligible_ids'],['ok'])
        for id,why in [('target','self'),('batch','batch'),('equal','sign_not_before'),('future_node','node_not_before'),('empty','missing_node'),('negative','negative_interval')]:
            self.assertIn(why,r['excluded'][id])
    def test_seconds_and_window_lower_inclusive(self):
        rows=[row('before',sign='2026-09-03 11:59:59'),row('equal',sign='2026-09-03 12:00:00'),row('lower',sign='2026-08-27 12:00:00'),row('old',sign='2026-08-27 11:59:59')]
        self.assertEqual(query_history(self.target,rows,{x['pkg_no'] for x in rows},set(),7)['eligible_ids'],['before','lower'])
    def test_future_mutation_has_no_effect(self):
        original=query_history(self.target,self.rows,self.pool,{'batch'},7,('u','v'))['eligible_ids']
        self.rows[1].update(sign_time=DT(2026,8,29),y_total_hours=999.)
        self.assertEqual(original,query_history(self.target,self.rows,self.pool,{'batch'},7,('u','v'))['eligible_ids'])
    def test_empty_unknown_and_pool(self):
        q=query_history(self.target,self.rows,set(),set(),7)
        self.assertEqual(q['eligible_ids'],[])
        self.assertIsNone(reference_mean(q)['mean'])
        q=query_history(self.target,self.rows,self.pool,set(),7,group={'lgs_company_nm':'NEW'})
        self.assertEqual(q['eligible_ids'],[])
    def test_issue_and_pay_equal_excluded(self):
        r=row('late',issue='2026-09-03 12:00:00',pay_time=DT(2026,9,3,12))
        q=query_history(self.target,[r],{'late'},set(),7)
        self.assertIn('issue_not_before',q['excluded']['late'])
        self.assertIn('pay_not_before',q['excluded']['late'])
    def test_reference_average(self):
        q=query_history(self.target,[row('a'),row('b',y_total_hours=100.)],{'a','b'},set(),7)
        self.assertEqual(reference_mean(q),{'count':2,'mean':122.})

class SplitTests(unittest.TestCase):
    def test_strict_maturity_and_empty21(self):
        p=predicates(load_config()['folds']['F1'])
        con=duckdb.connect()
        con.execute('create table train(pkg_no varchar, issue_time timestamp, sign_time timestamp, pay_time timestamp)')
        con.execute("insert into train values ('before','2026-08-17 23:59:59','2026-08-30','2026-08-17'),('equal','2026-08-18','2026-08-30','2026-08-18'),('unknown','2026-08-17','2026-09-01','2026-08-17'),('outer','2026-09-01','2026-11-01','2026-09-01')")
        ids=lambda name: [r[0] for r in con.execute('select pkg_no from train where '+p[name]).fetchall()]
        self.assertEqual(ids('calibration_14'),['before'])
        self.assertEqual(ids('calibration_21'),[])
        self.assertEqual(ids('outer'),['outer'])
        self.assertNotIn('outer',ids('pool_C'))
        con.close()

class ScoreTests(unittest.TestCase):
    def test_hand_calculated_and_24_boundary(self):
        truth=[dict(pkg_no=str(i),lgs_company_nm='G',y_total_hours=y) for i,y in enumerate([100,124,125,100])]
        pred=[dict(pkg_no=str(i),pred_hours=100) for i in range(4)]
        r=evaluate(truth,pred)
        self.assertAlmostEqual(r['ME'],12.25)
        self.assertAlmostEqual(r['pen_ontime'],200)
        self.assertAlmostEqual(r['pen_severe'],110)
        self.assertAlmostEqual(r['A'],322.25)
        self.assertEqual(r['groups']['G']['severe_rate'],.25)
    def test_invalid_predictions(self):
        t=[dict(pkg_no='a',lgs_company_nm='G',y_total_hours=100)]
        for p in [[],[dict(pkg_no='a',pred_hours=1)]*2,[dict(pkg_no='b',pred_hours=1)]]+[[dict(pkg_no='a',pred_hours=v)] for v in [0,-1,float('inf'),float('nan'),'bad']]:
            with self.subTest(p=p),self.assertRaises(ValueError):evaluate(t,p)
    def test_duplicate_truth_and_empty(self):
        t=[dict(pkg_no='a',lgs_company_nm='G',y_total_hours=100)]*2
        with self.assertRaises(ValueError):evaluate(t,[dict(pkg_no='a',pred_hours=100)])
        with self.assertRaises(ValueError):evaluate([],[])
    def test_f3_locked(self):
        with self.assertRaises(PermissionError):guard_fold('F3')
        guard_fold('F1')

class ExtraBoundaryTests(unittest.TestCase):
    def test_missing_sign_future_outside_pool_and_waiting(self):
        target=row('t','2026-09-03 12:00:00')
        rows=[row('outside'),row('missing',sign_time=None),row('at_node',v=DT(2026,9,3,12)),row('wait',u=DT(2026,9,2),v=DT(2026,9,1))]
        pool={'missing','at_node','wait'}
        q=query_history(target,rows,pool,set(),7,('u','v'),waiting=True)
        self.assertEqual(q['eligible_ids'],['wait']);self.assertEqual(q['values'],[0.])
        self.assertIn('node_not_before',q['excluded']['at_node'])
        self.assertIn('missing_sign',q['excluded']['missing'])
        rows[0].update(sign_time=DT(2026,11,1),y_total_hours=2000.)
        self.assertEqual(query_history(target,rows,pool,set(),7,('u','v'),waiting=True)['eligible_ids'],['wait'])
    def test_duplicate_history_rejected(self):
        with self.assertRaises(ValueError):query_history(row('t'),[row('x'),row('x')],{'x'},set(),7)
    def test_each_cutoff_strict_and_outer_end(self):
        con=duckdb.connect();self.addCleanup(con.close)
        con.execute('create table train(pkg_no varchar,issue_time timestamp,sign_time timestamp,pay_time timestamp)')
        con.execute("insert into train values ('Ieq','2026-08-07','2026-08-08','2026-08-07'),('Beq','2026-08-09','2026-08-16','2026-08-09'),('Ceq','2026-08-20','2026-09-01','2026-08-20'),('Eeq','2026-09-06','2026-09-09','2026-09-06')")
        p=predicates(load_config()['folds']['F1'])
        for key in ['inner_fit','inner_known','calibration_known','outer']:
            self.assertEqual(con.execute('select count(*) from train where '+p[key]).fetchone()[0],0)
    def test_multiple_providers_unweighted_penalty(self):
        truth=[dict(pkg_no='a',lgs_company_nm='small',y_total_hours=125)]+[dict(pkg_no=str(i),lgs_company_nm='large',y_total_hours=100) for i in range(99)]
        pred=[dict(pkg_no=r['pkg_no'],pred_hours=100) for r in truth]
        r=evaluate(truth,pred)
        self.assertAlmostEqual(r['A'],935.25)
        self.assertAlmostEqual(r['B'],450.25)
    def test_waiting_preserves_signed_duration(self):
        q=query_history(row('t','2026-09-03 12:00:00'),[row('w',u=DT(2026,9,2),v=DT(2026,9,1))],{'w'},set(),7,('u','v'),waiting=True)
        self.assertEqual(q['signed_values']['w'],-24.)
        self.assertEqual(q['values'],[0.])
