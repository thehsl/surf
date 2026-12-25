from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parents[1]
if str(FIGURES_DIR) not in sys.path:
    sys.path.insert(0, str(FIGURES_DIR))

import _plot
import ablation_ss_plots
import genome_signal_plot
import lda_ss_loadings_plots
import roc_ss_plots
import wavelet_signal


def build_synthetic_dataset(root: Path) -> tuple[str, str, str, str, str]:
    fa = root / "synth.fa"
    gff = root / "synth.gff3"
    seq_parts: list[str] = []
    gff_lines: list[str] = ["##gff-version 3"]
    pos = 0
    for idx in range(16):
        flank = "GCGCGCGCGCGCGCGC"
        ex1 = "GCCGCCGCCGCCGCCGCCGCCGCC"
        donor = "GCAAGT" if idx % 4 == 0 else "GTAAGT"
        intron = (
            donor
            + ("ATATATATATATATATAT" if idx % 2 == 0 else "TTTTTTATATTTTTTTAT")
            + "TTTTTTTCAG"
        )
        ex2 = "CGGCGGCGGCGGCGGCGGCGGCGG"
        block = flank + ex1 + intron + ex2 + flank
        strand = "+" if idx < 8 else "-"
        if strand == "-":
            _, codes = wavelet_signal.encode_dna(block)
            rc_codes = wavelet_signal.revcomp(codes)
            alphabet = "ACGTN"
            block = "".join(alphabet[int(c)] for c in rc_codes)
        e1_s = pos + len(flank) + 1
        e1_e = e1_s + len(ex1) - 1
        e2_s = e1_e + len(intron) + 1
        e2_e = e2_s + len(ex2) - 1
        gff_lines.append(f"c1\tsrc\tCDS\t{e1_s}\t{e1_e}\t.\t{strand}\t0\tParent=t{idx}")
        gff_lines.append(f"c1\tsrc\tCDS\t{e2_s}\t{e2_e}\t.\t{strand}\t0\tParent=t{idx}")
        seq_parts.append(block)
        pos += len(block)
    fa.write_text(">c1\n" + "".join(seq_parts) + "\n", encoding="utf-8")
    gff.write_text("\n".join(gff_lines) + "\n", encoding="utf-8")
    return ("synth", "Sy", str(fa), str(gff), "#de600f")


class TestFiguresIntegration(unittest.TestCase):
    def test_genome_signal_plot_renders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "genome_signal.svg"
            genome_signal_plot.plot_genome_signal("ACGTACCGGTTAGCTA", out, mapping="MK")
            self.assertTrue(out.exists())
            self.assertTrue(out.with_suffix(".png").exists())

    def test_wavelet_splice_site_figures_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = (build_synthetic_dataset(root),)
            spec = wavelet_signal.WaveletSpec(scales=(4, 8, 16))

            lda_out = root / "lda.svg"
            _plot.plot_3class_lda(
                ds, lda_out, fit_samples=8, eval_samples=8, seed=0, spec=spec
            )
            self.assertTrue(lda_out.exists())

            shuf_out = root / "lda_shuf.svg"
            _plot.plot_3class_lda(
                ds,
                shuf_out,
                fit_samples=8,
                eval_samples=8,
                seed=0,
                spec=spec,
                shuffle_introns=True,
            )
            self.assertTrue(shuf_out.exists())

            rows = lda_ss_loadings_plots.compute_loading_rows(
                ds, spec, fit_samples=8, seed=0
            )
            self.assertTrue(len(rows) > 0)
            load_out = root / "loadings.svg"
            lda_ss_loadings_plots.plot_loadings(rows, ds, spec, load_out)
            self.assertTrue(load_out.exists())

            roc_out = root / "roc.svg"
            roc_ss_plots.plot_roc(
                roc_out, datasets=ds, spec=spec, fit_samples=8, eval_samples=8, seed=0
            )
            self.assertTrue(roc_out.exists())

            abl_out = root / "ablation.svg"
            ablation_ss_plots.plot_ablation(
                abl_out, datasets=ds, spec=spec, fit_samples=8, eval_samples=8, seed=0
            )
            self.assertTrue(abl_out.exists())


if __name__ == "__main__":
    unittest.main()
