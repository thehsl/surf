use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, Stroke, TextureHandle, TextureOptions,
    Vec2,
};

use crate::colormap::{viridis_color32, viridis_rgb};
use crate::cwt_engine::RenderResult;
use crate::tracks::{TrackViewport, draw_overlays, format_coord_commas, split_track_rect};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorScaleMode {
    AutoPercentile,
    AutoMinMax,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureFilterMode {
    Linear,
    Nearest,
}

pub struct CwtDisplayOptions {
    pub scale_mode: ColorScaleMode,
    pub manual_min: f32,
    pub manual_max: f32,
    pub short_period_at_bottom: bool,
    pub filter_mode: TextureFilterMode,
}

impl Default for CwtDisplayOptions {
    fn default() -> Self {
        Self {
            scale_mode: ColorScaleMode::AutoPercentile,
            manual_min: 0.0,
            manual_max: 2.0,
            short_period_at_bottom: true,
            filter_mode: TextureFilterMode::Linear,
        }
    }
}

pub fn effective_color_bounds(res: &RenderResult, opts: &CwtDisplayOptions) -> (f32, f32) {
    let (lo, hi) = match opts.scale_mode {
        ColorScaleMode::AutoPercentile => (res.p01, res.p99),
        ColorScaleMode::AutoMinMax => (res.v_min, res.v_max),
        ColorScaleMode::Manual => (opts.manual_min, opts.manual_max),
    };
    if (hi - lo).abs() < 1e-8 || hi <= lo {
        (lo, lo + 1.0)
    } else {
        (lo, hi)
    }
}

pub fn build_viridis_image(res: &RenderResult, opts: &CwtDisplayOptions) -> ColorImage {
    let w = res.width_px.max(1);
    let h = res.height_scales.max(1);
    let (lo, hi) = effective_color_bounds(res, opts);
    let inv_range = 1.0 / (hi - lo);

    let mut pixels = vec![Color32::BLACK; w * h];
    for img_y in 0..h {
        let scale_idx = if opts.short_period_at_bottom {
            h - 1 - img_y
        } else {
            img_y
        };
        let src_row = &res.values[scale_idx * w..(scale_idx + 1) * w];
        let dst_row = &mut pixels[img_y * w..(img_y + 1) * w];
        for col in 0..w {
            let t = (src_row[col] - lo) * inv_range;
            let [r, g, b] = viridis_rgb(t);
            dst_row[col] = Color32::from_rgb(r, g, b);
        }
    }

    ColorImage {
        size: [w, h],
        pixels,
    }
}

pub fn texture_options(filter: TextureFilterMode) -> TextureOptions {
    match filter {
        TextureFilterMode::Linear => TextureOptions::LINEAR,
        TextureFilterMode::Nearest => TextureOptions::NEAREST,
    }
}

fn decode_base_char(seq: &[u8], bp_1based: i64) -> char {
    if bp_1based < 1 {
        return '-';
    }
    match seq.get((bp_1based - 1) as usize).copied() {
        Some(0) => 'A',
        Some(1) => 'C',
        Some(2) => 'G',
        Some(3) => 'T',
        Some(_) => 'N',
        None => '-',
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_cwt_track(
    ui: &mut egui::Ui,
    vp: &TrackViewport,
    seq: &[u8],
    result: Option<&RenderResult>,
    texture: Option<&TextureHandle>,
    opts: &CwtDisplayOptions,
    track_height: f32,
    is_rendering: bool,
) -> (Rect, egui::Response) {
    let (full_rect, response) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), track_height),
        egui::Sense::click_and_drag(),
    );
    let (left_rect, plot_rect, right_rect) = split_track_rect(full_rect);
    let painter = ui.painter_at(full_rect);

    painter.rect_filled(full_rect, 0.0, Color32::from_rgb(16, 18, 24));
    painter.line_segment(
        [
            Pos2::new(plot_rect.left(), plot_rect.top()),
            Pos2::new(plot_rect.left(), plot_rect.bottom()),
        ],
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 68)),
    );
    painter.line_segment(
        [
            Pos2::new(plot_rect.right(), plot_rect.top()),
            Pos2::new(plot_rect.right(), plot_rect.bottom()),
        ],
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 68)),
    );

    painter.text(
        Pos2::new(left_rect.left() + 6.0, left_rect.top() + 10.0),
        Align2::LEFT_CENTER,
        "Period (bp)",
        FontId::monospace(9.5),
        Color32::from_rgb(150, 162, 184),
    );

    let plot_painter = ui.painter_at(plot_rect);

    if let (Some(res), Some(tex)) = (result, texture) {
        if res.seqid == vp.seqid {
            let tx0 = vp.bp_to_x(res.view_start, plot_rect);
            let tx1 = vp.bp_to_x(res.view_end, plot_rect);
            let img_rect = Rect::from_min_max(
                Pos2::new(tx0, plot_rect.top()),
                Pos2::new(tx1, plot_rect.bottom()),
            );
            let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
            plot_painter.image(tex.id(), img_rect, uv, Color32::WHITE);
        }

        let h = res.height_scales;
        if h > 0 {
            let max_ticks = (plot_rect.height() / 36.0).clamp(2.0, 9.0) as usize;
            let tick_count = max_ticks.min(h);
            for t_i in 0..tick_count {
                let scale_idx = if tick_count == 1 {
                    0
                } else {
                    (t_i * (h - 1)) / (tick_count - 1)
                };
                let row_y = if opts.short_period_at_bottom {
                    h - 1 - scale_idx
                } else {
                    scale_idx
                };
                let y = plot_rect.top() + ((row_y as f32 + 0.5) / h as f32) * plot_rect.height();
                let period = res.periods[scale_idx];
                painter.line_segment(
                    [
                        Pos2::new(plot_rect.left() - 4.0, y),
                        Pos2::new(plot_rect.left(), y),
                    ],
                    Stroke::new(1.0_f32, Color32::from_rgb(130, 142, 164)),
                );
                let label = if period >= 100.0 {
                    format!("{period:.0}")
                } else if period >= 10.0 {
                    format!("{period:.1}")
                } else {
                    format!("{period:.2}")
                };
                painter.text(
                    Pos2::new(plot_rect.left() - 7.0, y),
                    Align2::RIGHT_CENTER,
                    label,
                    FontId::monospace(10.0),
                    Color32::from_rgb(175, 188, 208),
                );
            }
        }

        let (c_min, c_max) = effective_color_bounds(res, opts);
        let bar_top = right_rect.top() + 14.0;
        let bar_bottom = (right_rect.bottom() - 14.0).max(bar_top + 20.0);
        let bar_left = right_rect.left() + 8.0;
        let bar_w = 12.0f32;
        let steps = 48usize;
        let step_h = (bar_bottom - bar_top) / steps as f32;
        for s in 0..steps {
            let t = 1.0 - (s as f32 + 0.5) / steps as f32;
            let y0 = bar_top + s as f32 * step_h;
            let r = Rect::from_min_max(
                Pos2::new(bar_left, y0),
                Pos2::new(bar_left + bar_w, y0 + step_h + 0.6),
            );
            painter.rect_filled(r, 0.0, viridis_color32(t));
        }
        painter.rect_stroke(
            Rect::from_min_max(
                Pos2::new(bar_left, bar_top),
                Pos2::new(bar_left + bar_w, bar_bottom),
            ),
            0.0,
            Stroke::new(1.0_f32, Color32::from_rgb(80, 90, 110)),
            egui::StrokeKind::Inside,
        );
        let text_x = bar_left + bar_w + 5.0;
        painter.text(
            Pos2::new(text_x, bar_top),
            Align2::LEFT_TOP,
            format!("{c_max:.2}"),
            FontId::monospace(9.5),
            Color32::from_rgb(185, 198, 218),
        );
        painter.text(
            Pos2::new(text_x, (bar_top + bar_bottom) * 0.5),
            Align2::LEFT_CENTER,
            format!("{:.2}", 0.5 * (c_min + c_max)),
            FontId::monospace(9.5),
            Color32::from_rgb(155, 168, 188),
        );
        painter.text(
            Pos2::new(text_x, bar_bottom),
            Align2::LEFT_BOTTOM,
            format!("{c_min:.2}"),
            FontId::monospace(9.5),
            Color32::from_rgb(185, 198, 218),
        );

        if let Some(pos) = response.hover_pos()
            && plot_rect.contains(pos) && res.seqid == vp.seqid {
                let bp = vp.x_to_bp(pos.x, plot_rect);
                let bp_i = bp.floor() as i64;
                let base = decode_base_char(seq, bp_i);
                let y_frac =
                    ((pos.y - plot_rect.top()) / plot_rect.height().max(1.0)).clamp(0.0, 0.9999);
                let img_y = (y_frac * res.height_scales as f32) as usize;
                let scale_idx = if opts.short_period_at_bottom {
                    res.height_scales - 1 - img_y
                } else {
                    img_y
                };
                let period = res.periods[scale_idx];
                let x_frac =
                    ((bp - res.view_start) / (res.view_end - res.view_start).max(1.0)) as f32;
                let val_str = if (0.0..1.0).contains(&x_frac) {
                    let col = (x_frac * res.width_px as f32) as usize;
                    let val = res.values[scale_idx * res.width_px + col.min(res.width_px - 1)];
                    format!("{val:.4}")
                } else {
                    "-".to_owned()
                };

                plot_painter.line_segment(
                    [
                        Pos2::new(plot_rect.left(), pos.y),
                        Pos2::new(plot_rect.right(), pos.y),
                    ],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 70)),
                );

                let hud = format!(
                    "{}:{} ({})  |  Period: {:.2} bp  |  CWT: {}",
                    vp.seqid,
                    format_coord_commas(bp_i),
                    base,
                    period,
                    val_str
                );
                let hud_rect = Rect::from_min_size(
                    Pos2::new(plot_rect.left() + 8.0, plot_rect.top() + 8.0),
                    Vec2::new(hud.len() as f32 * 6.4 + 14.0, 20.0),
                );
                plot_painter.rect_filled(
                    hud_rect,
                    3.0,
                    Color32::from_rgba_unmultiplied(12, 15, 22, 210),
                );
                plot_painter.text(
                    Pos2::new(hud_rect.left() + 7.0, hud_rect.center().y),
                    Align2::LEFT_CENTER,
                    hud,
                    FontId::monospace(10.5),
                    Color32::from_rgb(235, 242, 255),
                );
            }
    } else {
        plot_painter.text(
            plot_rect.center(),
            Align2::CENTER_CENTER,
            if is_rendering {
                "Computing Genomic CWT..."
            } else {
                "Load a FASTA file to render CWT scalogram"
            },
            FontId::proportional(13.0),
            Color32::from_rgb(130, 145, 170),
        );
    }

    if is_rendering {
        let badge = Rect::from_min_size(
            Pos2::new(plot_rect.right() - 88.0, plot_rect.top() + 8.0),
            Vec2::new(80.0, 18.0),
        );
        plot_painter.rect_filled(badge, 3.0, Color32::from_rgba_unmultiplied(20, 26, 38, 210));
        plot_painter.text(
            badge.center(),
            Align2::CENTER_CENTER,
            "Rendering...",
            FontId::monospace(9.5),
            Color32::from_rgb(130, 220, 255),
        );
    }

    draw_overlays(&plot_painter, plot_rect, vp);
    (plot_rect, response)
}
