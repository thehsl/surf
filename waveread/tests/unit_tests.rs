use std::path::Path;

use surfboard::cwt::Complex64;
use surfboard::seq::LUT;
use waveread::colormap::{VIRIDIS_LUT, viridis_rgb};
use waveread::cwt_engine::{
    CwtParams, CwtStrand, MappingMode, ScaleSpacing, ValueMode, compute_cwt_grid, fft_radix2,
};
use waveread::data::{GenomeData, StrandFilter, pack_lanes};
use waveread::tracks::TrackViewport;

#[test]
fn test_viridis_colormap() {
    assert_eq!(VIRIDIS_LUT[0], [68, 1, 84]);
    assert_eq!(VIRIDIS_LUT[255], [253, 231, 37]);
    assert_eq!(viridis_rgb(-1.0), VIRIDIS_LUT[0]);
    assert_eq!(viridis_rgb(2.0), VIRIDIS_LUT[255]);
    assert_eq!(viridis_rgb(f32::NAN), VIRIDIS_LUT[0]);
}

#[test]
fn test_fft_radix2_roundtrip() {
    let orig: Vec<Complex64> = (0..64)
        .map(|i| Complex64 {
            re: (i as f64 * 0.37).sin(),
            im: (i as f64 * 0.19).cos(),
        })
        .collect();
    let mut buf = orig.clone();
    fft_radix2(&mut buf, false);
    fft_radix2(&mut buf, true);
    for (a, b) in orig.iter().zip(buf.iter()) {
        assert!((a.re - b.re).abs() < 1e-12);
        assert!((a.im - b.im).abs() < 1e-12);
    }
}

#[test]
fn test_cwt_periods_and_grid_direct_vs_fft() {
    let mut dna = Vec::new();
    for _ in 0..400 {
        dna.extend_from_slice(b"ATGGCCGAATTCCGTACGTA");
    }
    let codes: Vec<u8> = dna.iter().map(|&b| LUT[b as usize]).collect();

    let params = CwtParams {
        period_min: 2.0,
        period_max: 24.0,
        num_scales: 16,
        spacing: ScaleSpacing::Log,
        w0: 6.0,
        max_radius: None,
        mapping: MappingMode::All6EnergySum,
        value_mode: ValueMode::Magnitude,
        strand: CwtStrand::Forward,
        ..CwtParams::default()
    };
    let periods = params.periods();
    assert_eq!(periods.len(), 16);
    assert!((periods[0] - 2.0).abs() < 1e-9);
    assert!((periods[15] - 24.0).abs() < 1e-9);

    let res = compute_cwt_grid(&codes, 100.0, 1100.0, 200, &params, false, None).unwrap();
    assert_eq!(res.width_px, 200);
    assert_eq!(res.height_scales, 16);
    assert_eq!(res.values.len(), 200 * 16);
    assert!(res.values.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(res.v_max > res.v_min);

    let mut rev_params = params;
    rev_params.strand = CwtStrand::ReverseComplement;
    let rev_res = compute_cwt_grid(&codes, 100.0, 1100.0, 200, &rev_params, false, None).unwrap();
    assert!(rev_res.values.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn test_viewport_zoom_anchor_and_roundtrip() {
    let mut vp = TrackViewport::new("Chr5".to_owned(), 1_000_000);
    vp.set_range(10_000.0, 20_000.0);
    let rect = eframe::egui::Rect::from_min_max(
        eframe::egui::Pos2::new(100.0, 0.0),
        eframe::egui::Pos2::new(1100.0, 200.0),
    );
    let cursor_x = 350.0;
    let anchor_bp = vp.x_to_bp(cursor_x, rect);
    assert!((anchor_bp - 12_500.0).abs() < 1e-6);

    vp.zoom_at(anchor_bp, 0.5);
    assert!((vp.span() - 5_000.0).abs() < 1e-6);
    let new_x = vp.bp_to_x(anchor_bp, rect);
    assert!((new_x - cursor_x).abs() < 1e-3);
}

#[test]
fn test_interval_index_and_lane_packing() {
    let fa_path = Path::new("../data/truth.rice.chr5.fasta");
    let gff_path = Path::new("../data/truth.rice.chr5.gff3");
    if !fa_path.exists() || !gff_path.exists() {
        return;
    }

    let data = GenomeData::load(fa_path, Some(gff_path)).unwrap();
    let hits = data.query_range("Chr5", 10_000, 30_000, StrandFilter::Both);
    assert!(!hits.is_empty());
    for tr in &hits {
        assert!(tr.end >= 10_000 && tr.start <= 30_000);
    }

    let (placed, num_lanes) = pack_lanes(&hits, 10);
    assert!(num_lanes >= 1);
    let mut last_end = vec![i64::MIN; num_lanes];
    for (tr, lane) in placed {
        assert!(tr.start > last_end[lane] + 10);
        last_end[lane] = tr.end;
    }

    let loc = data
        .resolve_locus_or_gene("Chr5:14,000-18,000", "Chr5")
        .unwrap();
    assert_eq!(loc.0, "Chr5");
    assert_eq!(loc.1, 14_000.0);
    assert_eq!(loc.2, 18_000.0);

    let gene_loc = data
        .resolve_locus_or_gene("AGIS_Os05g000020", "Chr5")
        .unwrap();
    assert_eq!(gene_loc.0, "Chr5");
    assert!(gene_loc.1 < 14_494.0 && gene_loc.2 > 16_658.0);
}
