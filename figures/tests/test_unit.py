from __future__ import annotations

import argparse
import gzip
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = Path(__file__).resolve().parents[1]
if str(FIGURES_DIR) not in sys.path:
    sys.path.insert(0, str(FIGURES_DIR))

import _plot
import ablation_ss_plots
import lda_ss_loadings_plots
import wavelet_signal


class TestWaveletSignalUnit(unittest.TestCase):
    def test_normalize_mapping(self) -> None:
        self.assertIsNone(wavelet_signal.normalize_mapping(None))
        self.assertIsNone(wavelet_signal.normalize_mapping("ortho"))
        self.assertEqual(wavelet_signal.normalize_mapping("mk"), "MK")
        self.assertEqual(wavelet_signal.normalize_mapping("WS"), "WS")
        self.assertEqual(wavelet_signal.normalize_mapping("ry"), "RY")
        with self.assertRaises(ValueError):
            wavelet_signal.normalize_mapping("invalid")

    def test_parse_scales_and_cycles(self) -> None:
        self.assertEqual(wavelet_signal.parse_scales("4, 8, 16"), (4, 8, 16))
        with self.assertRaises(ValueError):
            wavelet_signal.parse_scales("")
        with self.assertRaises(ValueError):
            wavelet_signal.parse_scales("4,,8")

        self.assertEqual(wavelet_signal.parse_cycles("0, 1, 2"), (0, 1, 2))
        with self.assertRaises(ValueError):
            wavelet_signal.parse_cycles("")
        with self.assertRaises(ValueError):
            wavelet_signal.parse_cycles("1,,2")

    def test_map_table_and_map_signal(self) -> None:
        clean, sig = wavelet_signal.map_signal("acgtn", mapping="MK")
        self.assertEqual(clean, "ACGTN")
        np.testing.assert_allclose(sig, np.array([1.0, -1.0, 1.0j, -1.0j, 0.0]))
        _, sig_ws = wavelet_signal.map_signal("ACGT", mapping="WS")
        np.testing.assert_allclose(sig_ws, np.array([1.0, -1.0j, 1.0j, -1.0]))
        _, sig_ry = wavelet_signal.map_signal("ACGT", mapping="RY")
        np.testing.assert_allclose(sig_ry, np.array([1.0, 1.0j, -1.0, -1.0j]))
        with self.assertRaises(ValueError):
            wavelet_signal.map_table(cast(Any, "BAD"))

    def test_encode_dna_and_revcomp(self) -> None:
        clean, codes = wavelet_signal.encode_dna(" AcGtN ")
        self.assertEqual(clean, "ACGTN")
        np.testing.assert_array_equal(codes, np.array([0, 1, 2, 3, 4], dtype=np.uint8))
        np.testing.assert_array_equal(
            wavelet_signal.revcomp(codes), np.array([4, 0, 1, 2, 3], dtype=np.uint8)
        )
        with self.assertRaises(ValueError):
            wavelet_signal.encode_dna("")
        with self.assertRaises(ValueError):
            wavelet_signal.encode_dna("ACX")

    def test_cycle_wavelet_hand_calculated(self) -> None:
        psi0 = wavelet_signal.cycle_wavelet(4, 0)
        np.testing.assert_allclose(psi0, np.full(4, 0.5 + 0.0j), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(psi0)), 1.0, places=12)

        psi1 = wavelet_signal.cycle_wavelet(4, 1)
        q = 1.0 / (2.0 * math.sqrt(2.0))
        expected1 = np.array([-q + q * 1j, q + q * 1j, q - q * 1j, -q - q * 1j])
        np.testing.assert_allclose(psi1, expected1, atol=1e-12)
        self.assertAlmostEqual(abs(complex(np.sum(psi1))), 0.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(psi1)), 1.0, places=12)

        psi2 = wavelet_signal.cycle_wavelet(4, 2)
        expected2 = np.array([-0.5j, 0.5j, -0.5j, 0.5j])
        np.testing.assert_allclose(psi2, expected2, atol=1e-12)
        self.assertAlmostEqual(abs(complex(np.sum(psi2))), 0.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(psi2)), 1.0, places=12)

        with self.assertRaises(ValueError):
            wavelet_signal.cycle_wavelet(1, 1)
        with self.assertRaises(ValueError):
            wavelet_signal.cycle_wavelet(4, -1)
        with self.assertRaises(ValueError):
            wavelet_signal.cycle_wavelet(4, 3)

    def test_wavelet_spec_properties(self) -> None:
        spec_def = wavelet_signal.WaveletSpec()
        self.assertEqual(spec_def.scales, wavelet_signal.DEFAULT_SCALES)
        self.assertEqual(spec_def.cycles, wavelet_signal.DEFAULT_CYCLES)
        self.assertEqual(spec_def.max_window(), max(wavelet_signal.DEFAULT_SCALES))
        self.assertEqual(spec_def.n_channels(), 3)
        expected_pairs = sum(
            1
            for w in wavelet_signal.DEFAULT_SCALES
            for m in wavelet_signal.DEFAULT_CYCLES
            if 0 <= m <= w // 2
        )
        self.assertEqual(
            spec_def.feature_dim(),
            expected_pairs * 6,
        )

        spec_mk = wavelet_signal.WaveletSpec(
            scales=(3, 4), cycles=(0, 1, 2), mapping="MK"
        )
        self.assertEqual(spec_mk.max_window(), 4)
        self.assertEqual(spec_mk.n_channels(), 1)
        self.assertEqual(
            spec_mk.valid_pairs(), ((3, 0), (3, 1), (4, 0), (4, 1), (4, 2))
        )
        self.assertEqual(spec_mk.feature_dim(), 10)

        with self.assertRaises(ValueError):
            wavelet_signal.WaveletSpec(scales=()).validate()
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletSpec(scales=(2,)).validate()
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletSpec(cycles=()).validate()
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletSpec(cycles=(-1,)).validate()
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletSpec(scales=(4,), cycles=(3,)).validate()

    def test_extract_centered_windows(self) -> None:
        _, codes = wavelet_signal.encode_dna("AACCGGTT")
        w_mid = wavelet_signal.extract_centered_windows(codes, [2], window_len=4)
        np.testing.assert_array_equal(w_mid, np.array([[0, 1, 1, 2]], dtype=np.uint8))

        w_edge = wavelet_signal.extract_centered_windows(codes, [0], window_len=4)
        np.testing.assert_array_equal(w_edge, np.array([[4, 0, 0, 1]], dtype=np.uint8))

        with self.assertRaises(ValueError):
            wavelet_signal.extract_centered_windows(codes, [0], window_len=2)

    def test_wavelet_features_hand_calculated(self) -> None:
        inv_s2 = 1.0 / math.sqrt(2.0)
        _, acgt = wavelet_signal.encode_dna("ACGT")
        spec_mk = wavelet_signal.WaveletSpec(
            scales=(4,),
            cycles=(1,),
            mapping="MK",
        )
        feat = wavelet_signal.wavelet_features(acgt, [1], spec=spec_mk)
        self.assertEqual(feat.shape, (1, 2))
        np.testing.assert_allclose(
            feat[0], np.array([-inv_s2, inv_s2], dtype=np.float32), atol=1e-6
        )

        spec_multi = wavelet_signal.WaveletSpec(
            scales=(4,),
            cycles=(0, 1, 2),
            mapping="MK",
        )
        feat_multi = wavelet_signal.wavelet_features(acgt, [1], spec=spec_multi)
        self.assertEqual(feat_multi.shape, (1, 6))
        np.testing.assert_allclose(
            feat_multi[0],
            np.array([0.0, 0.0, -inv_s2, inv_s2, -1.0, 1.0], dtype=np.float32),
            atol=1e-6,
        )

        _, aacg = wavelet_signal.encode_dna("AACG")
        spec_dc = wavelet_signal.WaveletSpec(
            scales=(4,),
            cycles=(0,),
            mapping="MK",
        )
        feat_dc = wavelet_signal.wavelet_features(aacg, [1], spec=spec_dc)
        np.testing.assert_allclose(
            feat_dc[0], np.array([0.5, 0.5], dtype=np.float32), atol=1e-6
        )

        _, agtc = wavelet_signal.encode_dna("AGTC")
        feat_agtc = wavelet_signal.wavelet_features(agtc, [1], spec=spec_mk)
        self.assertFalse(np.allclose(feat[0], feat_agtc[0], atol=1e-6))

        spec_ortho = wavelet_signal.WaveletSpec(
            scales=(4,),
            cycles=(1,),
            mapping=None,
        )
        feat_o = wavelet_signal.wavelet_features(acgt, [1], spec=spec_ortho)
        self.assertEqual(feat_o.shape, (1, 6))
        expected_o = np.array([0.0, -0.5, 0.0, -0.5, -inv_s2, 0.0], dtype=np.float32)
        np.testing.assert_allclose(feat_o[0], expected_o, atol=1e-6)

        empty = wavelet_signal.wavelet_features(acgt, [], spec=spec_mk)
        self.assertEqual(empty.shape, (0, 2))

    def test_component_layout(self) -> None:
        spec_o = wavelet_signal.WaveletSpec(scales=(4, 8), cycles=(1,), mapping=None)
        s_idx, c_idx, p_idx = spec_o.component_layout()
        np.testing.assert_array_equal(
            s_idx, np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        )
        np.testing.assert_array_equal(
            c_idx, np.array([0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2])
        )
        np.testing.assert_array_equal(
            p_idx, np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        )

        spec_m = wavelet_signal.WaveletSpec(scales=(4, 8), cycles=(0, 1), mapping="MK")
        s_m, c_m, p_m = spec_m.component_layout()
        np.testing.assert_array_equal(s_m, np.array([0, 0, 0, 0, 1, 1, 1, 1]))
        np.testing.assert_array_equal(c_m, np.array([0, 0, 0, 0, 0, 0, 0, 0]))
        np.testing.assert_array_equal(p_m, np.array([0, 1, 0, 1, 0, 1, 0, 1]))

    def test_open_text_and_read_fasta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "tiny.fa.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as h:
                h.write(">s1\nACGT\n>s2\nTT\n")
            genome = wavelet_signal.read_fasta(gz_path)
            np.testing.assert_array_equal(
                genome["s1"], np.array([0, 1, 2, 3], dtype=np.uint8)
            )
            np.testing.assert_array_equal(
                genome["s2"], np.array([3, 3], dtype=np.uint8)
            )

    def test_parse_attrs_and_cds_transcripts(self) -> None:
        attrs = wavelet_signal.parse_attrs("12ID=t%201;Parent=g1")
        self.assertEqual(attrs["ID"], "t 1")
        self.assertEqual(attrs["Parent"], "g1")

        with tempfile.TemporaryDirectory() as tmp:
            gff = Path(tmp) / "tiny.gff3"
            gff.write_text(
                "##gff-version 3\n"
                "c1\tsrc\tCDS\t1\t4\t.\t+\t0\tParent=t1\n"
                "c1\tsrc\tCDS\t11\t14\t.\t+\t0\tParent=t1\n",
                encoding="utf-8",
            )
            by_contig = wavelet_signal.parse_cds_transcripts(gff)
            self.assertEqual(by_contig["c1"], [(0, [(0, 4), (10, 14)])])

    def test_merge_spans_and_shuffle_spans(self) -> None:
        self.assertEqual(
            wavelet_signal.merge_spans([(5, 8), (1, 3), (3, 6), (10, 12)]),
            [(1, 8), (10, 12)],
        )
        self.assertEqual(wavelet_signal.merge_spans([]), [])

        arr = np.array([0, 1, 2, 3, 4, 0], dtype=np.uint8)
        rng = np.random.default_rng(0)
        wavelet_signal.shuffle_spans(arr, [(0, 5)], rng)
        self.assertEqual(int(arr[4]), 4)
        self.assertEqual(int(arr[5]), 0)
        self.assertEqual(sorted(arr[:4].tolist()), [0, 1, 2, 3])

    def test_collect_cds_sites_non_canonical_and_background_sampling(self) -> None:
        _, seq = wavelet_signal.encode_dna("CCCCGCTTCCATCCCC")
        genome = {"c1": seq}
        by_contig = {
            "c1": [
                (0, [(0, 4), (12, 16)]),
                (1, [(0, 4), (12, 16)]),
            ]
        }
        pd, pa, md, ma = wavelet_signal.collect_cds_sites(["c1"], genome, by_contig)
        self.assertEqual(pd, [(0, 0, 4)])
        self.assertEqual(pa, [(0, 0, 10)])
        self.assertEqual(md, [(0, 1, 4)])
        self.assertEqual(ma, [(0, 1, 10)])

        rng = np.random.default_rng(0)
        bg = wavelet_signal.sample_background_sites(
            ["c1"], genome, set(pd) | set(pa), 0, 5, rng
        )
        self.assertEqual(len(bg), 5)
        self.assertEqual(len(set(bg)), 5)
        for item in bg:
            self.assertEqual(item[1], 0)
            self.assertNotIn(item, set(pd) | set(pa))

        fi, ei = wavelet_signal.split_indices(5, 3, 2, rng)
        self.assertEqual(len(fi), 3)
        self.assertEqual(len(ei), 2)
        self.assertEqual(sorted(np.concatenate([fi, ei]).tolist()), [0, 1, 2, 3, 4])

    def test_extract_site_requests_and_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fa = Path(tmp) / "g.fa"
            gff = Path(tmp) / "g.gff3"
            fa.write_text(">c1\nAAAAGCTTCCATTTTTCCCCCTTTTTACGGGG\n", encoding="utf-8")
            gff.write_text(
                "##gff-version 3\n"
                "c1\tsrc\tCDS\t1\t4\t.\t+\t0\tParent=t1\n"
                "c1\tsrc\tCDS\t13\t16\t.\t+\t0\tParent=t1\n"
                "c1\tsrc\tCDS\t17\t20\t.\t-\t0\tParent=t2\n"
                "c1\tsrc\tCDS\t29\t32\t.\t-\t0\tParent=t2\n",
                encoding="utf-8",
            )
            spec = wavelet_signal.WaveletSpec(scales=(4, 8), mapping="MK")
            genome = wavelet_signal.read_fasta(fa)
            x, y = wavelet_signal.extract_site_requests(
                ["c1"], genome, [(0, 0, 4, 1)], spec
            )
            self.assertEqual(x.shape, (1, spec.feature_dim()))
            np.testing.assert_array_equal(y, np.array([1], dtype=np.int8))

            s3 = wavelet_signal.load_ss_3class(
                fa, gff, fit_samples=1, eval_samples=1, seed=0, spec=spec
            )
            self.assertEqual(s3.x_fit.shape, (3, spec.feature_dim()))
            self.assertEqual(sorted(s3.y_fit.tolist()), [0, 1, 2])
            self.assertEqual(s3.x_eval.shape, (3, spec.feature_dim()))
            self.assertEqual(sorted(s3.y_eval.tolist()), [0, 1, 2])

            sb = wavelet_signal.load_ss_binary(
                fa, gff, fit_samples=1, eval_samples=1, seed=0, spec=spec
            )
            self.assertEqual(sb.donor.x_fit.shape, (2, spec.feature_dim()))
            self.assertEqual(sb.donor.x_eval.shape, (2, spec.feature_dim()))
            self.assertEqual(sb.acceptor.x_fit.shape, (2, spec.feature_dim()))
            self.assertEqual(sb.acceptor.x_eval.shape, (2, spec.feature_dim()))

    def test_plot_helpers_unit(self) -> None:
        parser = argparse.ArgumentParser()
        _plot.add_wavelet_args(parser, default_scales=(4, 8, 16))
        ns = parser.parse_args(["--scales", "8,16", "--cycles", "0,1", "-m", "MK"])
        spec = _plot.spec_from_args(ns)
        self.assertEqual(spec.scales, (8, 16))
        self.assertEqual(spec.cycles, (0, 1))
        self.assertEqual(spec.mapping, "MK")

        ns_default = parser.parse_args([])
        spec_default = _plot.spec_from_args(ns_default)
        self.assertEqual(spec_default.scales, (4, 8, 16))
        self.assertEqual(spec_default.cycles, wavelet_signal.DEFAULT_CYCLES)
        self.assertIsNone(spec_default.mapping)

        labels = lda_ss_loadings_plots.format_scale_labels((4, 8, 16))
        self.assertEqual(labels, ["4", "8", "16"])

        groups = ablation_ss_plots.ablation_column_groups(
            wavelet_signal.WaveletSpec(scales=(4, 8), cycles=(1,), mapping="MK")
        )
        self.assertEqual(
            groups,
            (
                ("-Re", [1, 3]),
                ("-Im", [0, 2]),
                ("+", [0, 1, 2, 3]),
            ),
        )

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        clean, sig = wavelet_signal.map_signal("ACGT", mapping="MK")
        x = np.arange(4, dtype=float) - 1.5
        _plot.draw_genome_ribbon(ax, clean, sig, x, 2.0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.svg"
            _plot.save_fig(fig, out)
            self.assertTrue(out.exists())
            self.assertTrue(out.with_suffix(".png").exists())


if __name__ == "__main__":
    unittest.main()
