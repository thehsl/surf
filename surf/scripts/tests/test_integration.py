from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ACCURACY_SCRIPT = Path(__file__).resolve().parents[1] / "accuracy.py"


class TestAccuracyIntegration(unittest.TestCase):
    def _write_fixture(self, root: Path) -> tuple[Path, Path, Path]:
        fasta = root / "genome.fa"
        ref = root / "ref.gff3"
        query = root / "pred.gff3"
        fasta.write_text(
            ">c1\nAAAAGTCCCCCCAGAAAAGCCCCCCAGTTT\n",
            encoding="utf-8",
        )
        ref.write_text(
            "##gff-version 3\n"
            "c1\tsrc\texon\t1\t4\t.\t+\t.\tParent=t1\n"
            "c1\tsrc\texon\t15\t18\t.\t+\t.\tParent=t1\n"
            "c1\tsrc\texon\t28\t30\t.\t+\t.\tParent=t1\n",
            encoding="utf-8",
        )
        query.write_text(
            "##gff-version 3\n"
            "c1\tsurf\tfive_prime_cis_splice_site\t5\t6\t0.950000\t+\t.\tID=ss1\n"
            "c1\tsurf\tthree_prime_cis_splice_site\t13\t14\t0.900000\t+\t.\tID=ss2\n"
            "c1\tsurf\tfive_prime_cis_splice_site\t19\t20\t0.850000\t+\t.\tID=ss3\n"
            "c1\tsurf\tthree_prime_cis_splice_site\t26\t27\t0.800000\t+\t.\tID=ss4\n",
            encoding="utf-8",
        )
        return fasta, ref, query

    def test_cli_json_with_canonical_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fasta, ref, query = self._write_fixture(Path(tmp))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ACCURACY_SCRIPT),
                    "-r",
                    str(ref),
                    "-q",
                    str(query),
                    "-f",
                    str(fasta),
                    "--format",
                    "json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["settings"]["canonical_breakdown"])
            self.assertEqual(payload["reference"]["donors"], 2)
            self.assertEqual(payload["reference"]["acceptors"], 2)
            self.assertAlmostEqual(payload["metrics"]["overall"]["f1"], 1.0, places=12)
            self.assertAlmostEqual(
                payload["metrics"]["overall"]["pr_auc"], 1.0, places=12
            )
            self.assertEqual(payload["metrics"]["donor-canonical"]["tp"], 1)
            self.assertEqual(payload["metrics"]["donor-non-canonical"]["tp"], 1)
            self.assertEqual(payload["metrics"]["acceptor-canonical"]["tp"], 2)

    def test_cli_text_and_tsv_without_fasta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ref, query = self._write_fixture(Path(tmp))
            text_proc = subprocess.run(
                [
                    sys.executable,
                    str(ACCURACY_SCRIPT),
                    "-r",
                    str(ref),
                    "-q",
                    str(query),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("PR-AUC", text_proc.stdout)
            self.assertIn("donor", text_proc.stdout)
            self.assertIn("acceptor", text_proc.stdout)
            self.assertIn("overall", text_proc.stdout)
            self.assertNotIn("donor-canonical", text_proc.stdout)

            tsv_proc = subprocess.run(
                [
                    sys.executable,
                    str(ACCURACY_SCRIPT),
                    "-r",
                    str(ref),
                    "-q",
                    str(query),
                    "--format",
                    "tsv",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lines = tsv_proc.stdout.strip().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertTrue(
                lines[0].startswith("metric\tf1\tprecision\trecall\tpr_auc")
            )


if __name__ == "__main__":
    unittest.main()
