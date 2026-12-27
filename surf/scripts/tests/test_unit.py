from __future__ import annotations

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import accuracy


class TestAccuracyUnit(unittest.TestCase):
    def test_merge_spans(self) -> None:
        self.assertEqual(accuracy.merge_spans([]), [])
        self.assertEqual(
            accuracy.merge_spans([(10, 15), (1, 4), (5, 8), (20, 22)]),
            [(1, 8), (10, 15), (20, 22)],
        )

    def test_parse_attributes(self) -> None:
        attrs = accuracy.parse_attributes("12ID=t%201;Parent=g1,g2;empty")
        self.assertEqual(attrs["ID"], "t 1")
        self.assertEqual(attrs["Parent"], "g1,g2")

    def test_parse_score(self) -> None:
        self.assertIsNone(accuracy.parse_score("."))
        self.assertIsNone(accuracy.parse_score(""))
        self.assertIsNone(accuracy.parse_score("nan"))
        self.assertIsNone(accuracy.parse_score("inf"))
        self.assertIsNone(accuracy.parse_score("abc"))
        self.assertAlmostEqual(accuracy.parse_score("0.875") or 0.0, 0.875, places=12)

    def test_extract_intron_sites_plus_and_minus(self) -> None:
        plus = accuracy.extract_intron_sites("c1", "+", [(1, 10), (21, 30)])
        self.assertEqual(
            plus,
            [
                ("c1", "+", "donor", 11, 12),
                ("c1", "+", "acceptor", 19, 20),
            ],
        )

        minus = accuracy.extract_intron_sites("c1", "-", [(1, 10), (21, 30)])
        self.assertEqual(
            minus,
            [
                ("c1", "-", "donor", 19, 20),
                ("c1", "-", "acceptor", 11, 12),
            ],
        )

        self.assertEqual(accuracy.extract_intron_sites("c1", "+", [(1, 10)]), [])
        self.assertEqual(
            accuracy.extract_intron_sites("c1", "+", [(1, 10), (12, 20)]), []
        )
        self.assertEqual(
            accuracy.extract_intron_sites("c1", ".", [(1, 10), (21, 30)]), []
        )

    def test_parse_splice_sites_transcript_and_direct(self) -> None:
        gff_text = (
            "##gff-version 3\n"
            "c1\tsrc\tgene\t1\t120\t.\t+\t.\tID=g1\n"
            "c1\tsrc\tpseudogene\t1\t120\t.\t+\t.\tID=pg1\n"
            "c1\tsrc\texon\t1\t10\t.\t+\t.\tParent=t1\n"
            "c1\tsrc\texon\t2\t8\t.\t+\t.\tParent=t1\n"
            "c1\tsrc\texon\t21\t30\t.\t+\t.\tParent=t1\n"
            "c1\tsrc\texon\t5\t12\t.\t+\t.\tParent=g1\n"
            "c1\tsrc\texon\t25\t35\t.\t+\t.\tParent=g1\n"
            "c1\tsrc\texon\t5\t12\t.\t+\t.\tParent=pg1\n"
            "c1\tsrc\texon\t25\t35\t.\t+\t.\tParent=pg1\n"
            "c1\tsrc\texon\t40\t50\t.\t-\t.\tParent=t2\n"
            "c1\tsrc\texon\t61\t70\t.\t-\t.\tParent=t2\n"
            "c1\tsrc\tCDS\t200\t210\t.\t+\t0\tParent=t3\n"
            "c1\tsrc\tCDS\t221\t230\t.\t+\t0\tParent=t3\n"
            "c2\tsrc\texon\t100\t110\t.\t+\t.\tParent=t1\n"
            "c1\tsurf\tfive_prime_cis_splice_site\t11\t12\t0.4\t+\t.\tID=s1\n"
            "c1\tsurf\tfive_prime_cis_splice_site\t11\t12\t0.9\t+\t.\tID=s2\n"
            "c1\tsurf\tthree_prime_cis_splice_site\t19\t20\t0.8\t+\t.\tID=s3\n"
            "##FASTA\n"
            ">c1\nACGT\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sites.gff3"
            path.write_text(gff_text, encoding="utf-8")

            sites_all, meta_all = accuracy.parse_splice_sites(path)
            self.assertEqual(meta_all["donors"], 2)
            self.assertEqual(meta_all["acceptors"], 2)
            self.assertEqual(sites_all[("c1", "+", "donor", 11, 12)], 0.9)
            self.assertEqual(sites_all[("c1", "+", "acceptor", 19, 20)], 0.8)
            self.assertIn(("c1", "-", "donor", 59, 60), sites_all)
            self.assertIn(("c1", "-", "acceptor", 51, 52), sites_all)
            self.assertNotIn(("c1", "+", "donor", 211, 212), sites_all)

    def test_parse_splice_sites_bed6(self) -> None:
        bed_text = (
            "c1\t10\t12\tdonor\t0.400000\t+\n"
            "c1\t10\t12\tdonor\t0.900000\t+\n"
            "c1\t18\t20\tacceptor\t0.800000\t+\n"
            "c1\t50\t52\tacceptor\t0.700000\t-\n"
            "c1\t58\t60\tdonor\t.\t-\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sites.bed"
            path.write_text(bed_text, encoding="utf-8")
            sites, meta = accuracy.parse_splice_sites(path)
            self.assertEqual(meta["donors"], 2)
            self.assertEqual(meta["acceptors"], 2)
            self.assertEqual(sites[("c1", "+", "donor", 11, 12)], 0.9)
            self.assertEqual(sites[("c1", "+", "acceptor", 19, 20)], 0.8)
            self.assertEqual(sites[("c1", "-", "acceptor", 51, 52)], 0.7)
            self.assertIsNone(sites[("c1", "-", "donor", 59, 60)])

    def test_read_fasta_seqs_and_is_canonical_site(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fa_gz = Path(tmp) / "tiny.fa.gz"
            with gzip.open(fa_gz, "wt", encoding="utf-8") as h:
                h.write(">c1 desc\nGTAGACCT\nGCAT\n")
            seqs = accuracy.read_fasta_seqs(fa_gz)
            self.assertEqual(seqs, {"c1": "GTAGACCTGCAT"})

        self.assertIs(
            accuracy.is_canonical_site(seqs, ("c1", "+", "donor", 1, 2)), True
        )
        self.assertIs(
            accuracy.is_canonical_site(seqs, ("c1", "+", "acceptor", 3, 4)), True
        )
        self.assertIs(
            accuracy.is_canonical_site(seqs, ("c1", "-", "donor", 5, 6)), True
        )
        self.assertIs(
            accuracy.is_canonical_site(seqs, ("c1", "-", "acceptor", 7, 8)), True
        )
        self.assertIs(
            accuracy.is_canonical_site(seqs, ("c1", "+", "donor", 9, 10)), False
        )
        self.assertIsNone(
            accuracy.is_canonical_site(seqs, ("missing", "+", "donor", 1, 2))
        )
        self.assertIsNone(accuracy.is_canonical_site(seqs, ("c1", "+", "donor", 1, 3)))

    def test_compute_pr_auc_hand_calculated(self) -> None:
        s1 = ("c1", "+", "donor", 1, 2)
        s2 = ("c1", "+", "donor", 10, 11)
        fp = ("c1", "+", "donor", 20, 21)

        self.assertIsNone(accuracy.compute_pr_auc(set(), {s1: 0.9}))
        self.assertEqual(accuracy.compute_pr_auc({s1, s2}, {}), 0.0)
        self.assertIsNone(accuracy.compute_pr_auc({s1}, {s1: None}))

        ap = accuracy.compute_pr_auc({s1, s2}, {s1: 0.9, fp: 0.8, s2: 0.7})
        self.assertAlmostEqual(ap or 0.0, 5.0 / 6.0, places=12)

        ap_partial = accuracy.compute_pr_auc({s1, s2}, {s1: 0.9, fp: 0.8})
        self.assertAlmostEqual(ap_partial or 0.0, 0.5, places=12)

        ap_tied = accuracy.compute_pr_auc({s1, s2}, {s1: 0.8, fp: 0.8})
        self.assertAlmostEqual(ap_tied or 0.0, 0.25, places=12)

    def test_score_sites_and_evaluate(self) -> None:
        d_can = ("c1", "+", "donor", 1, 2)
        d_non = ("c1", "+", "donor", 9, 10)
        a_can = ("c1", "+", "acceptor", 3, 4)
        fp_d = ("c1", "+", "donor", 5, 6)
        ref = {d_can, d_non, a_can}
        pred: dict[accuracy.SiteKey, float | None] = {
            d_can: 0.95,
            fp_d: 0.80,
            a_can: 0.90,
        }
        seqs = {"c1": "GTAGACCTGCAT"}
        metrics = accuracy.evaluate(ref, pred, seqs=seqs)

        donor = metrics["donor"]
        self.assertEqual((donor.tp, donor.fp, donor.fn), (1, 1, 1))
        self.assertAlmostEqual(donor.precision or 0.0, 0.5, places=12)
        self.assertAlmostEqual(donor.recall or 0.0, 0.5, places=12)
        self.assertAlmostEqual(donor.f1 or 0.0, 0.5, places=12)
        self.assertAlmostEqual(donor.pr_auc or 0.0, 0.5, places=12)

        acc = metrics["acceptor"]
        self.assertEqual((acc.tp, acc.fp, acc.fn), (1, 0, 0))
        self.assertAlmostEqual(acc.f1 or 0.0, 1.0, places=12)
        self.assertAlmostEqual(acc.pr_auc or 0.0, 1.0, places=12)

        self.assertEqual(metrics["donor-canonical"].tp, 1)
        self.assertEqual(metrics["donor-non-canonical"].fn, 1)
        self.assertEqual(metrics["donor-non-canonical"].tp, 0)
        self.assertEqual(metrics["acceptor-canonical"].tp, 1)
        self.assertIsNone(metrics["acceptor-non-canonical"].f1)

    def test_format_value(self) -> None:
        self.assertEqual(accuracy.format_value(None, True), "NA")
        self.assertEqual(accuracy.format_value(0.5, True), "50.00%")
        self.assertEqual(accuracy.format_value(7, False), "7")


if __name__ == "__main__":
    unittest.main()
