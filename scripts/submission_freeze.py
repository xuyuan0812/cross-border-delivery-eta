"""Write and independently validate the two-column competition CSV."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.baselines import id_hash
from f4.data import open_cache, sha256_file


def validate_csv(path, source):
    predictions = pd.read_csv(path, dtype={"pkg_no": str}, keep_default_na=False, float_precision="round_trip")
    if list(predictions.columns) != ["pkg_no", "pred_hours"]:
        raise ValueError("Expected exactly pkg_no,pred_hours")
    if len(source) != len(predictions) or predictions.pkg_no.duplicated().any() or not predictions.pkg_no.isin(source.pkg_no).all():
        raise ValueError("Prediction IDs must match all source IDs exactly once")
    frame = source.merge(predictions, on="pkg_no", validate="one_to_one")
    if len(frame) != len(source):
        raise ValueError("Missing source IDs")
    hours = pd.to_numeric(frame.pred_hours, errors="raise").to_numpy(dtype=float)
    elapsed = frame.elapsed_hours.to_numpy(dtype=float)
    if not np.isfinite(hours).all() or not np.isfinite(elapsed).all() or (hours <= elapsed).any() or (hours <= 0).any():
        raise ValueError("Promises must be finite, positive, and strictly above true elapsed")
    return dict(n=len(frame), id_sha256=id_hash(frame.pkg_no), csv_sha256=sha256_file(path),
                min_margin_hours=float((hours - elapsed).min()))


def write_csv(path, source, hours):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    values = np.asarray(hours, dtype=float)
    if values.shape != (len(source),) or not np.isfinite(values).all():
        raise ValueError("Invalid model prediction array")
    frame = pd.DataFrame({"pkg_no": source.pkg_no, "pred_hours": values})
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp") as handle:
        frame.to_csv(handle.name, index=False, float_format="%.17g")
        receipt = validate_csv(handle.name, source)
        os.link(handle.name, path)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    args = parser.parse_args()
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        source = con.execute("SELECT pkg_no,elapsed_hours FROM test").fetchdf()
    if len(source) != 911415 or source.pkg_no.duplicated().any():
        raise ValueError("Unexpected official test members")
    print(validate_csv(args.csv_path, source))


if __name__ == "__main__":
    main()
