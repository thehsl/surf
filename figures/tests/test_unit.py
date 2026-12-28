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
import barcodes
import genome_signal_plot
import roc_ss_plots
import stacked_plots
import wavelet_signal


class TestWaveletSignalUnit(unittest.TestCase):
    def test_parse_ints_and_mapping(self) -> None:
        self.assertEqual(wavelet_signal.parse_ints("4, 8, 16"), (4, 8, 16))
        with self.assertRaises(ValueError):
            wavelet_signal.parse_ints("")
        with self.assertRaises(ValueError):
            wavelet_signal.parse_ints("4,,8")
        self.assertEqual(wavelet_signal.normalize_mapping("mk"), "MK")
        self.assertEqual(wavelet_signal.normalize_mapping("WS"), "WS")
        self.assertEqual(wavelet_signal.normalize_mapping("ry"), "RY")
        with self.assertRaises(ValueError):
            wavelet_signal.normalize_mapping("invalid")
        with self.assertRaises(ValueError):
            wavelet_signal.map_table(cast(Any, "BAD"))

    def test_encode_map_revcomp(self) -> None:
        clean, sig = wavelet_signal.map_signal("acgtn", mapping="MK")
        self.assertEqual(clean, "ACGTN")
        np.testing.assert_allclose(sig, np.array([1.0, 1.0j, -1.0, -1.0j, 0.0]))
        _, sig_ws = wavelet_signal.map_signal("acgtn", mapping="WS")
        np.testing.assert_allclose(sig_ws, np.array([1.0, -1.0j, -1.0, 1.0j, 0.0]))
        _, sig_ry = wavelet_signal.map_signal("acgtn", mapping="RY")
        np.testing.assert_allclose(sig_ry, np.array([1.0, -1.0, 1.0j, -1.0j, 0.0]))
        _, codes = wavelet_signal.encode_dna(" AcGtN ")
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
        q = 1.0 / (2.0 * math.sqrt(2.0))
        psi1 = wavelet_signal.cycle_wavelet(4, 1)
        np.testing.assert_allclose(
            psi1,
            np.array([-q + q * 1j, q + q * 1j, q - q * 1j, -q - q * 1j]),
            atol=1e-12,
        )
        psi2 = wavelet_signal.cycle_wavelet(4, 2)
        np.testing.assert_allclose(
            psi2, np.array([-0.5j, 0.5j, -0.5j, 0.5j]), atol=1e-12
        )
        for bad_w, bad_m in ((2, 1), (4, -1), (4, 3)):
            with self.assertRaises(ValueError):
                wavelet_signal.cycle_wavelet(bad_w, bad_m)

    def test_wavelet_config_and_layout(self) -> None:
        cfg = wavelet_signal.WaveletConfig(scales=(3, 4), cycles=(0, 1, 2))
        self.assertEqual(cfg.max_window(), 4)
        self.assertEqual(cfg.valid_pairs(), ((3, 0), (3, 1), (4, 0), (4, 1), (4, 2)))
        self.assertEqual(cfg.dim(), 30)
        s_idx, c_idx, p_idx = cfg.component_layout()
        self.assertEqual(len(s_idx), 30)
        np.testing.assert_array_equal(c_idx[:10], np.zeros(10, dtype=np.int64))
        np.testing.assert_array_equal(p_idx[:4], np.array([0, 1, 0, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletConfig(scales=()).validate()
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletConfig(scales=(4, 4)).validate()
        with self.assertRaises(ValueError):
            wavelet_signal.WaveletConfig(cycles=(1, 1)).validate()

    def test_extract_windows_and_wavelet_features(self) -> None:
        _, codes = wavelet_signal.encode_dna("ACGT")
        win = wavelet_signal.extract_centered_windows(codes, [0, 1], 4)
        np.testing.assert_array_equal(
            win, np.array([[4, 0, 1, 2], [0, 1, 2, 3]], dtype=np.uint8)
        )
        cfg = wavelet_signal.WaveletConfig(scales=(4,), cycles=(0, 1))
        got = wavelet_signal.wavelet_features(codes, [1], cfg=cfg)
        self.assertEqual(got.shape, (1, 12))
        psi0 = wavelet_signal.cycle_wavelet(4, 0).conj()
        psi1 = wavelet_signal.cycle_wavelet(4, 1).conj()
        expected = []
        for mapping in wavelet_signal.ALL_MAPPINGS:
            sig = wavelet_signal.map_table(mapping)[codes]
            for k in (psi0, psi1):
                c = complex(sig @ k)
                expected.extend([c.real, c.imag])
        np.testing.assert_allclose(
            got[0], np.asarray(expected, dtype=np.float32), atol=1e-6
        )
        f3 = wavelet_signal.wavelet_features(
            codes, [1], cfg=wavelet_signal.WaveletConfig(scales=(3,), cycles=(0,))
        )
        f34 = wavelet_signal.wavelet_features(
            codes, [1], cfg=wavelet_signal.WaveletConfig(scales=(3, 4), cycles=(0,))
        )
        np.testing.assert_allclose(f3[0, :2], f34[0, :2], atol=1e-6)

    def test_io_and_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gz = root / "seq.fa.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as h:
                h.write(">c1\nACGTACGTACGTACGTACGT\n")
            genome = wavelet_signal.read_fasta(gz)
            self.assertEqual(len(genome["c1"]), 20)
            self.assertEqual(
                wavelet_signal.parse_attrs("ID=m1;Parent=t1%20a;01ID=x"),
                {"ID": "x", "Parent": "t1 a"},
            )
            gff = root / "a.gff3"
            gff.write_text(
                "##gff-version 3\n"
                "c1\tsrc\tgene\t1\t20\t.\t+\t.\tID=g1\n"
                "c1\tsrc\texon\t1\t4\t.\t+\t.\tParent=t1\n"
                "c1\tsrc\texon\t2\t3\t.\t+\t.\tParent=t1\n"
                "c1\tsrc\texon\t11\t14\t.\t+\t.\tParent=t1\n"
                "c1\tsrc\texon\t3\t6\t.\t+\t.\tParent=g1\n"
                "c1\tsrc\texon\t12\t15\t.\t+\t.\tParent=g1\n"
                "c1\tsrc\texon\t2\t5\t.\t-\t.\tParent=t2\n"
                "c1\tsrc\texon\t12\t15\t.\t-\t.\tParent=t2\n",
                encoding="utf-8",
            )
            exons, txs, reps = wavelet_signal.read_gff_exons(
                gff, {"c1": 0}, [20], ("repeat_region",)
            )
            self.assertEqual(len(exons), 5)
            self.assertEqual(txs[(0, "t1", 0)], [(1, 4), (11, 14)])
            self.assertNotIn((0, "g1", 0), txs)
            self.assertEqual(reps, [])

            pd, pa, md, ma = wavelet_signal.read_splice_sites(gff, ["c1"], genome)
            self.assertEqual(pd, [(0, 0, 4)])
            self.assertEqual(pa, [(0, 0, 8)])
            self.assertEqual(md, [(0, 1, 9)])
            self.assertEqual(ma, [(0, 1, 13)])
            d_lens, a_lens = barcodes.read_sites_with_intron_len(gff, ["c1"], genome)
            self.assertEqual(d_lens[(0, 0, 4)], 6)
            self.assertEqual(a_lens[(0, 0, 8)], 6)

            cfg = wavelet_signal.WaveletConfig(scales=(4,), cycles=(1,))
            s3 = wavelet_signal.load_ss_3class(
                gz, gff, fit_samples=1, eval_samples=1, seed=0, cfg=cfg
            )
            self.assertEqual(s3.x_fit.shape, (3, cfg.dim()))
            self.assertEqual(sorted(s3.y_eval.tolist()), [0, 1, 2])
            sb = wavelet_signal.load_ss_binary(
                gz, gff, fit_samples=1, eval_samples=1, seed=0, cfg=cfg
            )
            self.assertEqual(sb.donor.x_fit.shape, (2, cfg.dim()))
            self.assertEqual(sb.acceptor.x_eval.shape, (2, cfg.dim()))
            d_mat, a_mat = barcodes.extract_species_barcodes(
                gz, gff, cfg, n_sites=2, seed=0
            )
            self.assertEqual(d_mat.shape, (cfg.dim(), 2))
            self.assertEqual(a_mat.shape, (cfg.dim(), 2))
            self.assertEqual(wavelet_signal.DEFAULT_WAVELET_CONFIG.dim(), 198)

    def test_plot_helpers(self) -> None:
        p = argparse.ArgumentParser()
        _plot.add_wavelet_args(p, default_scales=(4, 8))
        cfg = _plot.config_from_args(
            p.parse_args(["--scales", "8,16", "--cycles", "0,1"])
        )
        self.assertEqual(
            cfg, wavelet_signal.WaveletConfig(scales=(8, 16), cycles=(0, 1))
        )
        np.testing.assert_allclose(
            barcodes.minmax_columns(
                np.array(
                    [[-2.0, 5.0], [0.0, 5.0], [2.0, 5.0]],
                    dtype=np.float32,
                )
            ),
            np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]], dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            barcodes.minmax_columns(np.zeros(3, dtype=np.float32))
        self.assertEqual(
            len(
                barcodes.sample_splice_sites(
                    [(0, 0, 10)], [(0, 1, 20)], 2, np.random.default_rng(0)
                )
            ),
            2,
        )
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        clean, sig = wavelet_signal.map_signal("ACGT", mapping="MK")
        genome_signal_plot.draw_genome_ribbon(
            ax, clean, sig, np.arange(4, dtype=float) - 1.5, 2.0
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.svg"
            _plot.save_fig(fig, out)
            self.assertTrue(out.exists() and out.with_suffix(".png").exists())

    def test_mlp_unit(self) -> None:
        z = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        np.testing.assert_allclose(roc_ss_plots.sigmoid(np.array([0.0])), [0.5])
        np.testing.assert_allclose(
            roc_ss_plots.gelu(np.array([0.0])), [0.0], atol=1e-12
        )
        eps = 1e-6
        fd = (roc_ss_plots.gelu(z + eps) - roc_ss_plots.gelu(z - eps)) / (2.0 * eps)
        np.testing.assert_allclose(roc_ss_plots.gelu_grad(z), fd, atol=1e-5)

        _, codes = wavelet_signal.encode_dna("CCGCCGGTAAGTTTTTTTTTTTCAGCCGCCG")
        cfg = wavelet_signal.WaveletConfig(scales=(4, 6), cycles=(0, 1, 2))
        strips, valid = roc_ss_plots.extract_wavelet_strips(codes, [0, 6, 23], cfg=cfg)
        self.assertEqual(strips.shape, (3, roc_ss_plots.FIR_LEN, cfg.dim()))
        self.assertFalse(bool(valid[0, 0]))
        self.assertTrue(bool(valid[0, roc_ss_plots.FIR_RADIUS]))
        ref = wavelet_signal.wavelet_features(codes, [6], cfg=cfg)[0]
        np.testing.assert_allclose(strips[1, roc_ss_plots.FIR_RADIUS], ref, atol=1e-6)

        n_s = len(codes) - 1
        x_all, v_all = roc_ss_plots.extract_wavelet_strips(
            codes, np.arange(n_s), cfg=cfg
        )
        y_all = np.zeros((n_s, 2), dtype=np.int8)
        y_all[6, 0] = 1
        y_all[23, 1] = 1
        params = roc_ss_plots.fit_fir_mlp(x_all, v_all, y_all, seed=42)
        probs = roc_ss_plots.predict_fir_mlp(params, x_all, v_all)
        self.assertEqual(int(np.argmax(probs[:, 0])), 6)
        self.assertEqual(int(np.argmax(probs[:, 1])), 23)

        y_degen = np.zeros((n_s, 2), dtype=np.int8)
        y_degen[6, 0] = 1
        p_degen = roc_ss_plots.fit_fir_mlp(x_all, v_all, y_degen, seed=42)
        np.testing.assert_array_equal(p_degen.w2[:, 1], np.zeros(roc_ss_plots.HIDDEN))
        self.assertEqual(float(p_degen.b2[1]), -roc_ss_plots.DEGEN_LOGIT)


class TestStackedPlotsUnit(unittest.TestCase):
    def test_sort_intervals_and_merge_closed(self) -> None:
        self.assertEqual(
            stacked_plots.sort_intervals([(0, 10, 20, 0), (0, 1, 5, 1), (0, 2, 6, 0)]),
            [(0, 1, 5, 1), (0, 2, 6, 0), (0, 10, 20, 0)],
        )
        es, ee = stacked_plots.merge_closed([(10, 12), (1, 3), (4, 6), (2, 5)])
        np.testing.assert_array_equal(es, np.array([1, 10], dtype=np.int64))
        np.testing.assert_array_equal(ee, np.array([6, 12], dtype=np.int64))

    def test_parse_spliced_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gff = Path(tmp) / "t.gff3"
            gff.write_text(
                "##gff-version 3\n"
                "c1\tsrc\texon\t5\t10\t.\t+\t.\tParent=t1\n"
                "c1\tsrc\texon\t20\t24\t.\t+\t.\tParent=t1\n"
                "c1\tsrc\texon\t30\t33\t.\t-\t.\tParent=t2\n"
                "c1\tsrc\texon\t40\t46\t.\t-\t.\tParent=t2\n"
                "c1\tsrc\texon\t48\t49\t.\t+\t.\tParent=single\n",
                encoding="utf-8",
            )
            exons, introns = stacked_plots.parse_spliced_features(gff, {"c1": 0}, [60])
            self.assertEqual(
                exons, [(0, 30, 33, 1), (0, 20, 24, 0), (0, 5, 10, 0), (0, 40, 46, 1)]
            )
            self.assertEqual(introns, [(0, 34, 39, 1), (0, 11, 19, 0)])

    def test_sample_motif_controls_hand_calculated(self) -> None:
        _, codes = wavelet_signal.encode_dna("AAAAAGTAACAAAGAAAAAGGAGAAAAGTAAAA")
        es, ee = stacked_plots.merge_closed([])
        g_iv = stacked_plots.sample_motif_controls(
            [9], es, ee, [len(codes)], [0], [codes], gtag=True, seed=0
        )[0]
        sub = codes[g_iv[1] - 1 : g_iv[2]]
        if g_iv[3] == 1:
            sub = wavelet_signal.revcomp(sub)
        np.testing.assert_array_equal(sub[:2], np.array([2, 3], dtype=np.uint8))
        np.testing.assert_array_equal(sub[-2:], np.array([0, 2], dtype=np.uint8))

        a_iv = stacked_plots.sample_motif_controls(
            [4], es, ee, [len(codes)], [0], [codes], gtag=False, seed=0
        )[0]
        flk = codes[a_iv[1] - 3 : a_iv[2] + 2]
        if a_iv[3] == 1:
            flk = wavelet_signal.revcomp(flk)
        np.testing.assert_array_equal(flk[:2], np.array([0, 2], dtype=np.uint8))
        np.testing.assert_array_equal(flk[-2:], np.array([2, 3], dtype=np.uint8))

    def test_energy_scalogram_and_render(self) -> None:
        _, codes = wavelet_signal.encode_dna("ACGTACGTTTGCAACG")
        cfg = wavelet_signal.WaveletConfig(scales=(3, 4, 8), cycles=(1,))
        feats = wavelet_signal.wavelet_features(codes, np.arange(len(codes)), cfg=cfg)
        exp_re = np.column_stack([feats[:, 0], feats[:, 2], feats[:, 4]])
        exp_im = np.column_stack([feats[:, 1], feats[:, 3], feats[:, 5]])
        np.testing.assert_allclose(
            stacked_plots.energy_scalogram(codes, (3, 4, 8), 1, "MK"),
            exp_re * exp_re + exp_im * exp_im,
            atol=1e-5,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "start.png"
            stacked_plots.render_stacked(
                np.zeros((4, 2, 5), np.float32), 4, (4, 8), 2, "start", out, 72
            )
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
