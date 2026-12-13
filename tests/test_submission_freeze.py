import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts.submission_freeze import validate_csv, write_csv


class FrozenSubmissionTests(unittest.TestCase):
    def test_validate_written_floor_and_all_ids(self):
        source = pd.DataFrame({"pkg_no": ["0003", "0001"], "elapsed_hours": [10.12344, 1.0]})
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "submission.csv"
            receipt = write_csv(path, source, [10.123441, 3.0])
            self.assertEqual(receipt["n"], 2)
            self.assertEqual(validate_csv(path, source), receipt)
            path.write_text("pkg_no,pred_hours\n0003,10.1234\n0001,3\n")
            with self.assertRaises(ValueError):
                validate_csv(path, source)
            path.write_text("pkg_no,pred_hours\n0003,11\n0003,12\n")
            with self.assertRaises(ValueError):
                validate_csv(path, source)

    def test_writer_refuses_to_overwrite(self):
        source = pd.DataFrame({"pkg_no": ["1"], "elapsed_hours": [1.0]})
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "submission.csv"
            path.write_text("old")
            with self.assertRaises(FileExistsError):
                write_csv(path, source, [2.0])
            self.assertEqual(path.read_text(), "old")
