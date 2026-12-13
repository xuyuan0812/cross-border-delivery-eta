"""Reproduce diagnostic-only goal-4 reports; new output folders required."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import open_cache
from f4.scoring import guard_fold
from f4.diagnostics4 import generate_diagnostics
ap=argparse.ArgumentParser();ap.add_argument('--fold',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();guard_fold(a.fold)
con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True)
try:
 generate_diagnostics(con,a.fold,ROOT/'runs'/({'F1':'full-F1-v2','F2':'full-F2-v1'}[a.fold]),Path(a.out))
finally:con.close()
