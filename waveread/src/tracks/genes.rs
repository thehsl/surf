use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};

use crate::data::{GenomeData, IndexedTranscript, StrandFilter, pack_lanes};
use crate::tracks::{
    TrackViewport, draw_overlays, format_bp, format_coord_commas, split_track_rect,
};

pub struct GeneTrackOutput {
    pub plot_rect: Rect,
    pub response: egui::Response,
    pub visible_count: usize,
    pub clicked_zoom: Option<(f64, f64)>,
}

fn strand_colors(strand: char) -> (Color32, Color32, Color32) {
    match strand {
        '+' => (
            Color32::from_rgb(76, 201, 240),
            Color32::from_rgb(45, 122, 168),
            Color32::from_rgb(115, 195, 225),
        ),
        '-' => (
            Color32::from_rgb(244, 140, 66),
            Color32::from_rgb(168, 86, 42),
            Color32::from_rgb(230, 155, 95),
        ),
        _ => (
            Color32::from_rgb(155, 165, 180),
            Color32::from_rgb(100, 110, 125),
            Color32::from_rgb(130, 140, 155),
        ),
    }
}

pub fn draw_gene_track(
    ui: &mut egui::Ui,
    vp: &TrackViewport,
    data: &GenomeData,
    strand_filter: StrandFilter,
    track_height: f32,
    scroll_lane_offset: &mut f32,
) -> GeneTrackOutput {
    let v_start = (vp.start.floor() as i64).max(1);
    let v_end = (vp.end.ceil() as i64).max(v_start);
    let visible = data.query_range(&vp.seqid, v_start, v_end, strand_filter);
    let visible_count = visible.len();

    let (full_rect, response) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), track_height),
        egui::Sense::click_and_drag(),
    );
    let (left_rect, plot_rect, right_rect) = split_track_rect(full_rect);
    let painter = ui.painter_at(full_rect);

    painter.rect_filled(full_rect, 0.0, Color32::from_rgb(18, 21, 28));
    painter.line_segment(
        [
            Pos2::new(full_rect.left(), full_rect.bottom()),
            Pos2::new(full_rect.right(), full_rect.bottom()),
        ],
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 68)),
    );
    painter.line_segment(
        [
            Pos2::new(plot_rect.left(), plot_rect.top()),
            Pos2::new(plot_rect.left(), plot_rect.bottom()),
        ],
        Stroke::new(1.0_f32, Color32::from_rgb(38, 43, 56)),
    );
    painter.line_segment(
        [
            Pos2::new(plot_rect.right(), plot_rect.top()),
            Pos2::new(plot_rect.right(), plot_rect.bottom()),
        ],
        Stroke::new(1.0_f32, Color32::from_rgb(38, 43, 56)),
    );

    painter.text(
        Pos2::new(left_rect.left() + 8.0, left_rect.top() + 14.0),
        Align2::LEFT_CENTER,
        "Genes",
        FontId::proportional(12.0),
        Color32::from_rgb(205, 214, 230),
    );
    painter.text(
        Pos2::new(left_rect.left() + 8.0, left_rect.top() + 30.0),
        Align2::LEFT_CENTER,
        format!("{visible_count} tx"),
        FontId::monospace(10.0),
        Color32::from_rgb(130, 142, 164),
    );

    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(right_rect.left() + 8.0, right_rect.top() + 10.0),
            Vec2::new(10.0, 8.0),
        ),
        1.5,
        strand_colors('+').0,
    );
    painter.text(
        Pos2::new(right_rect.left() + 22.0, right_rect.top() + 14.0),
        Align2::LEFT_CENTER,
        "+ strand",
        FontId::monospace(9.5),
        Color32::from_rgb(160, 172, 192),
    );
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(right_rect.left() + 8.0, right_rect.top() + 24.0),
            Vec2::new(10.0, 8.0),
        ),
        1.5,
        strand_colors('-').0,
    );
    painter.text(
        Pos2::new(right_rect.left() + 22.0, right_rect.top() + 28.0),
        Align2::LEFT_CENTER,
        "- strand",
        FontId::monospace(9.5),
        Color32::from_rgb(160, 172, 192),
    );

    let plot_painter = ui.painter_at(plot_rect);

    if visible.is_empty() {
        let msg = if data.gff3_label.is_some() {
            "No gene annotations in this region"
        } else {
            "No GFF3 loaded (drop a .gff3 file or pass --gff3)"
        };
        plot_painter.text(
            plot_rect.center(),
            Align2::CENTER_CENTER,
            msg,
            FontId::proportional(12.0),
            Color32::from_rgb(110, 120, 140),
        );
        draw_overlays(&plot_painter, plot_rect, vp);
        return GeneTrackOutput {
            plot_rect,
            response,
            visible_count: 0,
            clicked_zoom: None,
        };
    }

    let max_render = 1500usize;
    let slice = if visible.len() > max_render {
        &visible[..max_render]
    } else {
        visible.as_slice()
    };

    let bp_per_px = vp.span() / plot_rect.width().max(1.0) as f64;
    let min_gap_bp = (8.0 * bp_per_px).ceil() as i64;
    let (placed, num_lanes) = pack_lanes(slice, min_gap_bp);

    let lane_h = 26.0f32;
    let top_pad = 6.0f32;
    let content_h = top_pad + num_lanes as f32 * lane_h + 6.0;
    let max_scroll = (content_h - plot_rect.height()).max(0.0);

    if response.hovered() && ui.input(|i| i.modifiers.alt) {
        let dy = ui.input(|i| i.smooth_scroll_delta.y);
        *scroll_lane_offset = (*scroll_lane_offset - dy).clamp(0.0, max_scroll);
    } else {
        *scroll_lane_offset = scroll_lane_offset.clamp(0.0, max_scroll);
    }

    let hover_pos = response.hover_pos();
    let mut hovered_tr: Option<&IndexedTranscript> = None;
    let mut clicked_zoom: Option<(f64, f64)> = None;

    for &(tr, lane) in &placed {
        let lane_top = plot_rect.top() + top_pad + lane as f32 * lane_h - *scroll_lane_offset;
        let lane_bottom = lane_top + lane_h;
        if lane_bottom < plot_rect.top() || lane_top > plot_rect.bottom() {
            continue;
        }

        let x_start = vp.bp_to_x(tr.start as f64, plot_rect);
        let x_end = vp.bp_to_x((tr.end + 1) as f64, plot_rect);
        let draw_x0 = x_start.clamp(plot_rect.left(), plot_rect.right());
        let draw_x1 = x_end
            .clamp(plot_rect.left(), plot_rect.right())
            .max(draw_x0 + 1.5);
        let cy = lane_top + 15.0;

        let hit_rect = Rect::from_min_max(
            Pos2::new(draw_x0 - 2.0, lane_top),
            Pos2::new(draw_x1 + 2.0, lane_bottom - 2.0),
        );
        let is_hovered = hover_pos.map(|p| hit_rect.contains(p)).unwrap_or(false);
        if is_hovered {
            hovered_tr = Some(tr);
            if response.double_clicked() {
                let span = (tr.end - tr.start + 1).max(60) as f64;
                let pad = (span * 0.15).max(40.0);
                clicked_zoom = Some(((tr.start as f64 - pad).max(1.0), tr.end as f64 + pad));
            }
        }

        let (mut cds_col, mut exon_col, intron_col) = strand_colors(tr.strand);
        if is_hovered {
            cds_col = Color32::from_rgb(255, 240, 140);
            exon_col = Color32::from_rgb(210, 195, 110);
        }

        plot_painter.line_segment(
            [Pos2::new(draw_x0, cy), Pos2::new(draw_x1, cy)],
            Stroke::new(1.3_f32, intron_col),
        );

        if tr.strand == '+' || tr.strand == '-' {
            let dir = if tr.strand == '+' { 1.0f32 } else { -1.0f32 };
            let arrow_step = 20.0f32;
            let mut ax = (draw_x0 / arrow_step).ceil() * arrow_step;
            while ax < draw_x1 - 4.0 {
                if ax > draw_x0 + 4.0 {
                    plot_painter.line_segment(
                        [Pos2::new(ax - dir * 3.5, cy - 3.0), Pos2::new(ax, cy)],
                        Stroke::new(1.0_f32, intron_col),
                    );
                    plot_painter.line_segment(
                        [Pos2::new(ax - dir * 3.5, cy + 3.0), Pos2::new(ax, cy)],
                        Stroke::new(1.0_f32, intron_col),
                    );
                }
                ax += arrow_step;
            }
        }

        for &(es, ee) in &tr.exons {
            let ex0 = vp.bp_to_x(es as f64, plot_rect);
            let ex1 = vp.bp_to_x((ee + 1) as f64, plot_rect);
            if ex1 < plot_rect.left() || ex0 > plot_rect.right() {
                continue;
            }
            let rx0 = ex0.max(plot_rect.left());
            let rx1 = ex1.min(plot_rect.right()).max(rx0 + 1.0);
            let r = Rect::from_min_max(Pos2::new(rx0, cy - 3.5), Pos2::new(rx1, cy + 3.5));
            plot_painter.rect_filled(r, 1.0, exon_col);
        }

        for &(cs, ce) in &tr.cds {
            let cx0 = vp.bp_to_x(cs as f64, plot_rect);
            let cx1 = vp.bp_to_x((ce + 1) as f64, plot_rect);
            if cx1 < plot_rect.left() || cx0 > plot_rect.right() {
                continue;
            }
            let rx0 = cx0.max(plot_rect.left());
            let rx1 = cx1.min(plot_rect.right()).max(rx0 + 1.2);
            let r = Rect::from_min_max(Pos2::new(rx0, cy - 6.0), Pos2::new(rx1, cy + 6.0));
            plot_painter.rect_filled(r, 1.5, cds_col);
        }

        if draw_x1 - draw_x0 >= 28.0 {
            let label = if tr.tid.len() > 28 {
                format!("{}…", &tr.tid[..27])
            } else {
                tr.tid.clone()
            };
            plot_painter.text(
                Pos2::new(draw_x0 + 2.0, lane_top + 4.5),
                Align2::LEFT_CENTER,
                label,
                FontId::monospace(9.5),
                if is_hovered {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(185, 196, 214)
                },
            );
        }
    }

    if visible.len() > max_render {
        plot_painter.text(
            Pos2::new(plot_rect.right() - 8.0, plot_rect.bottom() - 8.0),
            Align2::RIGHT_BOTTOM,
            format!(
                "Showing {max_render} / {} transcripts (zoom in for all)",
                visible.len()
            ),
            FontId::monospace(9.5),
            Color32::from_rgb(230, 180, 90),
        );
    }

    if max_scroll > 0.0 {
        let frac = *scroll_lane_offset / max_scroll;
        let thumb_h =
            (plot_rect.height() * (plot_rect.height() / content_h)).clamp(16.0, plot_rect.height());
        let thumb_y = plot_rect.top() + frac * (plot_rect.height() - thumb_h);
        plot_painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(plot_rect.right() - 5.0, thumb_y),
                Vec2::new(4.0, thumb_h),
            ),
            2.0,
            Color32::from_rgba_unmultiplied(160, 175, 200, 110),
        );
    }

    if let Some(tr) = hovered_tr {
        egui::show_tooltip_at_pointer(
            ui.ctx(),
            ui.layer_id(),
            egui::Id::new("gene_tooltip"),
            |ui| {
                ui.strong(&tr.tid);
                if tr.gid != tr.tid {
                    ui.label(format!("Gene: {}", tr.gid));
                }
                ui.monospace(format!(
                    "{}:{}-{} ({})",
                    tr.seqid,
                    format_coord_commas(tr.start),
                    format_coord_commas(tr.end),
                    tr.strand
                ));
                ui.label(format!(
                    "Span: {} | Exons: {} | CDS: {}",
                    format_bp((tr.end - tr.start + 1) as f64),
                    tr.exons.len(),
                    tr.cds.len()
                ));
                ui.small("Double-click to zoom to transcript");
            },
        );
    }

    draw_overlays(&plot_painter, plot_rect, vp);

    GeneTrackOutput {
        plot_rect,
        response,
        visible_count,
        clicked_zoom,
    }
}
