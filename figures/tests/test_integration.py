from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parents[1]
if str(FIGURES_DIR) not in sys.path:
    sys.path.insert(0, str(FIGURES_DIR))

import barcodes
import genome_signal_plot
import lda_ss_loadings_plots
import lda_ss_plots
import roc_ss_plots
import stacked_plots
import wavelet_signal


def build_synthetic_dataset(root: Path) -> tuple[str, str, str, str, str]:
    fa, gff = root / "synth.fa", root / "synth.gff3"
    seq_parts: list[str] = []
    gff_lines = ["##gff-version 3"]
    pos = 0
    bases = "ACGT"
    for idx in range(64):
        flank = "".join(bases[(idx + j * 3) % 4] for j in range(16))
        ex1 = "".join(bases[(idx + j) % 2 + 1] for j in range(24))
        donor = "GCAAGT" if idx % 4 == 0 else "GTAAGT"
        mid = "".join(bases[(idx * 5 + j * 7) % 4] for j in range(18))
        intron = donor + mid + "TTTTTTTCAG"
        ex2 = "".join(bases[(idx + j + 1) % 2 + 1] for j in range(24))
        block = flank + ex1 + intron + ex2 + flank
        strand = "+" if idx < 32 else "-"
        if strand == "-":
            _, codes = wavelet_signal.encode_dna(block)
            block = "".join("ACGTN"[int(c)] for c in wavelet_signal.revcomp(codes))
        e1_s = pos + len(flank) + 1
        e1_e = e1_s + len(ex1) - 1
        e2_s = e1_e + len(intron) + 1
        e2_e = e2_s + len(ex2) - 1
        gff_lines.append(
            f"c1\tsrc\texon\t{e1_s}\t{e1_e}\t.\t{strand}\t.\tParent=t{idx}"
        )
        gff_lines.append(
            f"c1\tsrc\texon\t{e2_s}\t{e2_e}\t.\t{strand}\t.\tParent=t{idx}"
        )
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
            self.assertTrue(out.exists() and out.with_suffix(".png").exists())

    def test_wavelet_splice_site_figures_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = (build_synthetic_dataset(root),)
            cfg = wavelet_signal.WaveletConfig(scales=(4, 8, 16))

            lda_out = root / "lda.svg"
            lda_ss_plots.plot_3class_lda(
                ds, lda_out, fit_samples=32, eval_samples=32, seed=0, cfg=cfg
            )
            self.assertTrue(lda_out.exists())

            rows = lda_ss_loadings_plots.compute_loading_rows(
                ds, cfg, fit_samples=32, seed=0
            )
            self.assertTrue(len(rows) > 0)
            load_out = root / "loadings.svg"
            lda_ss_loadings_plots.plot_loadings(rows, ds, cfg, load_out)
            self.assertTrue(load_out.exists())

            roc_out = root / "roc.svg"
            roc_ss_plots.plot_roc(
                roc_out, datasets=ds, cfg=cfg, fit_samples=32, eval_samples=32, seed=0
            )
            self.assertTrue(roc_out.exists())

            bc_paths = barcodes.plot_barcodes(
                root / "bc", datasets=ds, cfg=cfg, n_sites=4, seed=0
            )
            self.assertEqual(len(bc_paths), 2)
            for p in bc_paths:
                self.assertTrue(p.exists() and p.with_suffix(".png").exists())

    def test_stacked_plots_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fa, gff = root / "stacked.fa", root / "stacked.gff3"
            intergenic = "AAAAAGTAAAAAAAAAAAGAGAAAAAAAAAAAAGTAAAA" * 4
            exon1, intron, exon2 = "GCCGCCGCCGCC", "GTAAGTAAAAACAG", "CGGCGGCGGCGG"
            seq = intergenic + exon1 + intron + exon2 + intergenic
            e1_s = len(intergenic) + 1
            e1_e = e1_s + len(exon1) - 1
            e2_s = e1_e + len(intron) + 1
            e2_e = e2_s + len(exon2) - 1
            fa.write_text(f">c1\n{seq}\n", encoding="utf-8")
            gff.write_text(
                f"##gff-version 3\nc1\tsrc\texon\t{e1_s}\t{e1_e}\t.\t+\t.\tParent=t1\n"
                f"c1\tsrc\texon\t{e2_s}\t{e2_e}\t.\t+\t.\tParent=t1\n",
                encoding="utf-8",
            )
            written = stacked_plots.plot_stacked(
                fa,
                gff,
                root / "stacked",
                plots=("introns", "exons", "controls-gtag", "controls-aggt"),
                components=("re", "im"),
                scales=(4, 8),
                rows=4,
                radius=6,
                seed=0,
                dpi=72,
            )
            self.assertEqual(len(written), 16)
            for path in written:
                self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
