use std::path::Path;

use surfboard::haar::{HaarComponent, HaarMode, MAPPINGS, haar_dwt_scalogram};
use surfboard::seq::LUT;
use waveread::colormap::{VIRIDIS_LUT, viridis_rgb};
use waveread::data::{GenomeData, StrandFilter, pack_lanes};
use waveread::haar_engine::{HaarParams, HaarStrand, MappingMode, ValueMode, compute_haar_grid};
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
fn test_haar_grid_matches_scalogram() {
    let mut dna = Vec::new();
    for _ in 0..16 {
        dna.extend_from_slice(b"ATGGCCGAATTCCGTACGTA");
    }
    let codes: Vec<u8> = dna.iter().map(|&b| LUT[b as usize]).collect();
    let n = codes.len();

    for component in [HaarComponent::Detail, HaarComponent::Approx] {
        let params = HaarParams {
            levels: 5,
            component,
            mapping: MappingMode::Canonical(0),
            value_mode: ValueMode::Energy,
            strand: HaarStrand::Forward,
            ..HaarParams::default()
        };
        let periods = params.periods();
        assert_eq!(periods, vec![2.0, 4.0, 8.0, 16.0, 32.0]);

        let res = compute_haar_grid(&codes, 1.0, (n + 1) as f64, n, &params, false, None).unwrap();
        assert_eq!(res.width_px, n);
        assert_eq!(res.height_scales, 5);

        let sig: Vec<_> = codes.iter().map(|&c| MAPPINGS[c as usize][0]).collect();
        let ref_sc = haar_dwt_scalogram(&sig, &params.half_widths(), component, HaarMode::Energy);
        for level in 0..5 {
            for pos in 0..n {
                let got = res.values[level * n + pos];
                let expected = ref_sc[pos * 5 + level];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "component={component:?} level={level} pos={pos}: got={got} expected={expected}"
                );
            }
        }
    }

    let rev_params = HaarParams {
        levels: 6,
        component: HaarComponent::Detail,
        mapping: MappingMode::All6EnergySum,
        value_mode: ValueMode::Energy,
        strand: HaarStrand::ReverseComplement,
        ..HaarParams::default()
    };
    let rev_res =
        compute_haar_grid(&codes, 1.0, (n + 1) as f64, 160, &rev_params, false, None).unwrap();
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
