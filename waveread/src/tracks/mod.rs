pub mod genes;
pub mod haar;
pub mod ruler;

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

pub const LEFT_GUTTER: f32 = 76.0;
pub const RIGHT_GUTTER: f32 = 70.0;
pub const MIN_SPAN_BP: f64 = 20.0;

#[derive(Clone, Debug)]
pub struct TrackViewport {
    pub seqid: String,
    pub seq_len: i64,

    pub start: f64,

    pub end: f64,
    pub hover_bp: Option<f64>,
    pub rubber_band: Option<(f64, f64)>,
}

impl TrackViewport {
    pub fn new(seqid: String, seq_len: i64) -> Self {
        let initial_end = (seq_len as f64).clamp(100.0, 20_000.0);
        Self {
            seqid,
            seq_len,
            start: 1.0,
            end: initial_end,
            hover_bp: None,
            rubber_band: None,
        }
    }

    #[inline]
    pub fn span(&self) -> f64 {
        (self.end - self.start).max(1.0)
    }

    pub fn clamp(&mut self) {
        let max_len = (self.seq_len.max(1)) as f64;
        let mut span = (self.end - self.start).clamp(MIN_SPAN_BP.min(max_len), max_len);
        if span < 1.0 {
            span = 1.0;
        }
        let mut start = self.start;
        if start < 1.0 {
            start = 1.0;
        }
        if start + span > max_len + 1.0 {
            start = (max_len + 1.0 - span).max(1.0);
        }
        self.start = start;
        self.end = (start + span).min(max_len + 1.0);
        if self.end <= self.start {
            self.end = self.start + 1.0;
        }
    }

    pub fn set_range(&mut self, start: f64, end: f64) {
        self.start = start.min(end);
        self.end = start.max(end);
        self.clamp();
    }

    pub fn zoom_at(&mut self, anchor_bp: f64, factor: f64) {
        let max_len = (self.seq_len.max(1)) as f64;
        let old_span = self.span();
        let new_span = (old_span * factor).clamp(MIN_SPAN_BP.min(max_len), max_len);
        let frac = ((anchor_bp - self.start) / old_span).clamp(0.0, 1.0);
        self.start = anchor_bp - frac * new_span;
        self.end = self.start + new_span;
        self.clamp();
    }

    pub fn pan_bp(&mut self, delta_bp: f64) {
        let span = self.span();
        let max_len = (self.seq_len.max(1)) as f64;
        let new_start = (self.start + delta_bp).clamp(1.0, (max_len + 1.0 - span).max(1.0));
        self.start = new_start;
        self.end = new_start + span;
    }

    #[inline]
    pub fn bp_to_x(&self, bp: f64, plot_rect: Rect) -> f32 {
        let frac = (bp - self.start) / self.span();
        plot_rect.left() + frac as f32 * plot_rect.width()
    }

    #[inline]
    pub fn x_to_bp(&self, x: f32, plot_rect: Rect) -> f64 {
        let frac = ((x - plot_rect.left()) / plot_rect.width().max(1.0)) as f64;
        self.start + frac * self.span()
    }
}

pub fn split_track_rect(full: Rect) -> (Rect, Rect, Rect) {
    let left_w = LEFT_GUTTER.min(full.width() * 0.25);
    let right_w = RIGHT_GUTTER.min(full.width() * 0.25);
    let left = Rect::from_min_max(full.min, Pos2::new(full.left() + left_w, full.bottom()));
    let plot = Rect::from_min_max(
        Pos2::new(full.left() + left_w, full.top()),
        Pos2::new(
            (full.right() - right_w).max(full.left() + left_w + 1.0),
            full.bottom(),
        ),
    );
    let right = Rect::from_min_max(Pos2::new(plot.right(), full.top()), full.max);
    (left, plot, right)
}

pub fn format_bp(bp: f64) -> String {
    let abs = bp.abs();
    if abs >= 1_000_000.0 {
        format!("{:.2} Mb", bp / 1_000_000.0)
    } else if abs >= 10_000.0 {
        format!("{:.1} kb", bp / 1_000.0)
    } else if abs >= 1_000.0 {
        format!("{:.2} kb", bp / 1_000.0)
    } else {
        format!("{} bp", bp.round() as i64)
    }
}

pub fn format_coord_commas(pos: i64) -> String {
    let s = pos.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) && b != b'-' {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn draw_overlays(painter: &egui::Painter, plot_rect: Rect, vp: &TrackViewport) {
    if let Some((a, b)) = vp.rubber_band {
        let x0 = vp
            .bp_to_x(a.min(b), plot_rect)
            .clamp(plot_rect.left(), plot_rect.right());
        let x1 = vp
            .bp_to_x(a.max(b), plot_rect)
            .clamp(plot_rect.left(), plot_rect.right());
        let sel = Rect::from_min_max(
            Pos2::new(x0, plot_rect.top()),
            Pos2::new(x1, plot_rect.bottom()),
        );
        painter.rect_filled(sel, 0.0, Color32::from_rgba_unmultiplied(76, 201, 240, 45));
        painter.rect_stroke(
            sel,
            0.0,
            Stroke::new(1.0_f32, Color32::from_rgb(76, 201, 240)),
            egui::StrokeKind::Inside,
        );
    }

    if let Some(bp) = vp.hover_bp {
        let x = vp.bp_to_x(bp, plot_rect);
        if x >= plot_rect.left() && x <= plot_rect.right() {
            painter.line_segment(
                [
                    Pos2::new(x, plot_rect.top()),
                    Pos2::new(x, plot_rect.bottom()),
                ],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 115)),
            );
        }
    }
}
