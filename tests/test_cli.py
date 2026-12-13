import unittest,subprocess,sys
class CLITests(unittest.TestCase):
    def test_f3_denied_before_file_access(self):
        r=subprocess.run([sys.executable,'-m','f4','score','--fold','F3','--pred','missing.csv'],capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('F3 sealed',r.stderr)
    def test_help(self):
        r=subprocess.run([sys.executable,'-m','f4','--help'],capture_output=True,text=True)
        self.assertEqual(r.returncode,0)
        self.assertIn('audit',r.stdout)
    def test_custom_config_cannot_alias_f3_as_f1(self):
        import json,tempfile
        from pathlib import Path
        config=json.loads(Path('config/experiment.json').read_text())
        config['folds']['F1']['C']='2026-09-11 00:00:00'
        config['folds']['F1']['E']='2026-09-21 00:00:00'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';p.write_text(json.dumps(config))
            r=subprocess.run([sys.executable,'-m','f4','--config',str(p),'--cache',str(Path(d)/'missing.duckdb'),'score','--fold','F1','--pred','missing.csv'],capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
            self.assertIn('F3 sealed',r.stderr)
