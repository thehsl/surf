use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};

use crate::tracks::{
    TrackViewport, draw_overlays, format_bp, format_coord_commas, split_track_rect,
};

fn nice_tick_step(span_bp: f64, plot_width_px: f32) -> f64 {
    let target_ticks = (plot_width_px / 110.0).clamp(3.0, 14.0) as f64;
    let raw = (span_bp / target_ticks).max(1.0);
    let exp = raw.log10().floor();
    let base = 10f64.powf(exp);
    let mantissa = raw / base;
    let nice = if mantissa <= 1.0 {
        1.0
    } else if mantissa <= 2.0 {
        2.0
    } else if mantissa <= 5.0 {
        5.0
    } else {
        10.0
    };
    (nice * base).max(1.0)
}

fn base_style(code: u8) -> (char, Color32) {
    match code {
        0 => ('A', Color32::from_rgb(46, 178, 92)),
        1 => ('C', Color32::from_rgb(56, 132, 232)),
        2 => ('G', Color32::from_rgb(230, 159, 0)),
        3 => ('T', Color32::from_rgb(218, 68, 83)),
        _ => ('N', Color32::from_rgb(120, 125, 135)),
    }
}

pub fn draw_ruler_track(
    ui: &mut egui::Ui,
    vp: &TrackViewport,
    seq: &[u8],
) -> (Rect, egui::Response) {
    let bp_per_px_est = vp.span() / (ui.available_width().max(200.0) as f64);
    let show_seq_strip = bp_per_px_est <= 2.5;
    let total_h = if show_seq_strip { 52.0 } else { 32.0 };

    let (full_rect, response) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), total_h),
        egui::Sense::click_and_drag(),
    );
    let (left_rect, plot_rect, right_rect) = split_track_rect(full_rect);
    let painter = ui.painter_at(full_rect);

    painter.rect_filled(full_rect, 0.0, Color32::from_rgb(22, 25, 32));
    painter.line_segment(
        [
            Pos2::new(full_rect.left(), full_rect.bottom()),
            Pos2::new(full_rect.right(), full_rect.bottom()),
        ],
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 68)),
    );

    painter.text(
        Pos2::new(left_rect.left() + 8.0, left_rect.top() + 15.0),
        Align2::LEFT_CENTER,
        &vp.seqid,
        FontId::monospace(11.5),
        Color32::from_rgb(195, 206, 224),
    );
    if show_seq_strip {
        painter.text(
            Pos2::new(left_rect.left() + 8.0, left_rect.bottom() - 11.0),
            Align2::LEFT_CENTER,
            "DNA",
            FontId::monospace(10.0),
            Color32::from_rgb(130, 142, 162),
        );
    }

    painter.text(
        Pos2::new(right_rect.center().x, right_rect.top() + 15.0),
        Align2::CENTER_CENTER,
        format_bp(vp.span()),
        FontId::monospace(10.5),
        Color32::from_rgb(155, 168, 190),
    );

    let ruler_bottom = if show_seq_strip {
        plot_rect.top() + 30.0
    } else {
        plot_rect.bottom()
    };
    let step = nice_tick_step(vp.span(), plot_rect.width());
    let first_tick = (vp.start / step).ceil() * step;
    let mut tick = first_tick;
    let plot_painter = ui.painter_at(plot_rect);

    while tick <= vp.end {
        let x = vp.bp_to_x(tick, plot_rect);
        if x >= plot_rect.left() && x <= plot_rect.right() {
            plot_painter.line_segment(
                [Pos2::new(x, ruler_bottom - 7.0), Pos2::new(x, ruler_bottom)],
                Stroke::new(1.0_f32, Color32::from_rgb(125, 138, 160)),
            );
            let label = if step >= 1000.0 && (tick % 1000.0).abs() < 1e-3 {
                format_coord_commas(tick.round() as i64)
            } else {
                format_coord_commas(tick.round() as i64)
            };
            plot_painter.text(
                Pos2::new(x + 3.0, plot_rect.top() + 11.0),
                Align2::LEFT_CENTER,
                label,
                FontId::monospace(10.0),
                Color32::from_rgb(168, 179, 198),
            );
        }
        tick += step;
    }

    if show_seq_strip && !seq.is_empty() {
        let strip_top = ruler_bottom + 2.0;
        let strip_bottom = plot_rect.bottom() - 2.0;
        let px_per_bp = plot_rect.width() / vp.span() as f32;
        let first_bp = (vp.start.floor() as i64).max(1);
        let last_bp = (vp.end.ceil() as i64).min(seq.len() as i64);
        let draw_letters = px_per_bp >= 8.0;

        for bp in first_bp..=last_bp {
            let x0 = vp.bp_to_x(bp as f64, plot_rect);
            let x1 = vp.bp_to_x((bp + 1) as f64, plot_rect);
            if x1 < plot_rect.left() || x0 > plot_rect.right() {
                continue;
            }
            let (ch, col) = base_style(seq[(bp - 1) as usize]);
            let cell = Rect::from_min_max(
                Pos2::new(x0, strip_top),
                Pos2::new((x1 - 0.5).max(x0 + 0.8), strip_bottom),
            );
            plot_painter.rect_filled(cell, 0.0, col);
            if draw_letters {
                plot_painter.text(
                    cell.center(),
                    Align2::CENTER_CENTER,
                    ch.to_string(),
                    FontId::monospace((px_per_bp * 0.72).clamp(8.5, 13.0)),
                    Color32::from_rgb(15, 18, 24),
                );
            }
        }
    }

    if let Some((a, b)) = vp.rubber_band {
        let mid_x = vp.bp_to_x((a + b) * 0.5, plot_rect);
        plot_painter.text(
            Pos2::new(mid_x, plot_rect.center().y),
            Align2::CENTER_CENTER,
            format!("Zoom: {}", format_bp((b - a).abs())),
            FontId::monospace(10.5),
            Color32::from_rgb(180, 242, 255),
        );
    }

    draw_overlays(&plot_painter, plot_rect, vp);
    (plot_rect, response)
}
