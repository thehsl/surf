use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Key, Rect, TextureHandle};

use crate::cwt_engine::{
    CwtParams, CwtStrand, CwtWorker, MappingMode, PoolMode, RenderRequest, RenderResult,
    ScaleSpacing, ValueMode,
};
use crate::data::{GenomeData, StrandFilter};
use crate::tracks::cwt::{
    ColorScaleMode, CwtDisplayOptions, TextureFilterMode, build_viridis_image, draw_cwt_track,
    texture_options,
};
use crate::tracks::genes::draw_gene_track;
use crate::tracks::ruler::draw_ruler_track;
use crate::tracks::{TrackViewport, format_bp, format_coord_commas};

pub struct LaunchConfig {
    pub fasta: Option<PathBuf>,
    pub gff3: Option<PathBuf>,
    pub locus: Option<String>,
}

pub struct WaveReadApp {
    data: Option<GenomeData>,
    seq_arcs: HashMap<String, Arc<Vec<u8>>>,
    viewport: Option<TrackViewport>,
    cwt_params: CwtParams,
    display_opts: CwtDisplayOptions,
    strand_filter: StrandFilter,

    show_sidebar: bool,
    show_loader_bar: bool,
    show_gene_track: bool,
    gene_track_height: f32,
    gene_scroll_offset: f32,
    last_plot_width_px: usize,

    fasta_input: String,
    gff3_input: String,
    locus_input: String,
    status_msg: String,
    error_msg: Option<String>,

    worker: CwtWorker,
    current_result: Option<RenderResult>,
    cwt_texture: Option<TextureHandle>,
    texture_dirty: bool,
    needs_preview: bool,
    needs_full_render: bool,
    last_interaction_at: Instant,
    in_flight_gen: u64,
    completed_gen: u64,

    rubber_anchor_bp: Option<f64>,
}

impl WaveReadApp {
    pub fn new(cc: &eframe::CreationContext<'_>, cfg: LaunchConfig) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let worker = CwtWorker::spawn(cc.egui_ctx.clone());

        let fasta_input = cfg
            .fasta
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let gff3_input = cfg
            .gff3
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();

        let mut app = Self {
            data: None,
            seq_arcs: HashMap::new(),
            viewport: None,
            cwt_params: CwtParams::default(),
            display_opts: CwtDisplayOptions::default(),
            strand_filter: StrandFilter::Both,
            show_sidebar: true,
            show_loader_bar: cfg.fasta.is_none(),
            show_gene_track: true,
            gene_track_height: 150.0,
            gene_scroll_offset: 0.0,
            last_plot_width_px: 1000,
            fasta_input,
            gff3_input,
            locus_input: String::new(),
            status_msg: "Ready".to_owned(),
            error_msg: None,
            worker,
            current_result: None,
            cwt_texture: None,
            texture_dirty: false,
            needs_preview: false,
            needs_full_render: false,
            last_interaction_at: Instant::now(),
            in_flight_gen: 0,
            completed_gen: 0,
            rubber_anchor_bp: None,
        };

        if let Some(fasta) = cfg.fasta {
            app.load_files(&fasta, cfg.gff3.as_deref());
            if let Some(locus) = cfg.locus {
                app.jump_to_locus(&locus);
            }
        }
        app
    }

    fn load_files(&mut self, fasta: &Path, gff3: Option<&Path>) {
        match GenomeData::load(fasta, gff3) {
            Ok(gdata) => {
                let mut arcs = HashMap::with_capacity(gdata.genome.order.len());
                for seqid in &gdata.genome.order {
                    arcs.insert(seqid.clone(), Arc::new(gdata.genome.seqs[seqid].clone()));
                }
                let first_seq = gdata
                    .genome
                    .order
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "chr1".to_owned());
                let seq_len = gdata.seq_len(&first_seq);
                let mut vp = TrackViewport::new(first_seq.clone(), seq_len);

                if let Some(first_tr) = gdata
                    .transcripts_by_seq
                    .get(&first_seq)
                    .and_then(|v| v.first())
                {
                    let center = 0.5 * (first_tr.start + first_tr.end) as f64;
                    let half =
                        ((first_tr.end - first_tr.start) as f64 * 1.5).clamp(2_000.0, 12_000.0);
                    vp.set_range((center - half).max(1.0), center + half);
                }

                self.fasta_input = fasta.display().to_string();
                self.gff3_input = gff3.map(|p| p.display().to_string()).unwrap_or_default();
                self.locus_input = format!(
                    "{}:{}-{}",
                    vp.seqid,
                    vp.start.round() as i64,
                    vp.end.round() as i64
                );
                self.status_msg = format!(
                    "Loaded {} ({} seqs){}",
                    gdata.fasta_label,
                    gdata.genome.order.len(),
                    gdata
                        .gff3_label
                        .as_ref()
                        .map(|g| format!(" + {g}"))
                        .unwrap_or_default()
                );
                self.error_msg = None;
                self.data = Some(gdata);
                self.seq_arcs = arcs;
                self.viewport = Some(vp);
                self.current_result = None;
                self.cwt_texture = None;
                self.show_loader_bar = false;
                self.schedule_render(false);
            }
            Err(e) => {
                self.error_msg = Some(e);
            }
        }
    }

    fn load_gff3_only(&mut self, gff3: &Path) {
        if let Some(data) = &mut self.data {
            match data.load_gff3(gff3) {
                Ok(()) => {
                    self.gff3_input = gff3.display().to_string();
                    self.error_msg = None;
                    self.status_msg = format!("Loaded GFF3: {}", gff3.display());
                }
                Err(e) => self.error_msg = Some(e),
            }
        } else {
            self.gff3_input = gff3.display().to_string();
            self.error_msg = Some("Load a FASTA file first before loading GFF3.".to_owned());
        }
    }

    fn switch_chromosome(&mut self, seqid: &str) {
        let Some(data) = &self.data else { return };
        if !data.genome.contains(seqid) {
            return;
        }
        let seq_len = data.seq_len(seqid);
        let mut vp = TrackViewport::new(seqid.to_owned(), seq_len);
        if let Some(first_tr) = data.transcripts_by_seq.get(seqid).and_then(|v| v.first()) {
            let center = 0.5 * (first_tr.start + first_tr.end) as f64;
            let half = ((first_tr.end - first_tr.start) as f64 * 1.5).clamp(2_000.0, 12_000.0);
            vp.set_range((center - half).max(1.0), center + half);
        }
        self.viewport = Some(vp);
        self.gene_scroll_offset = 0.0;
        self.sync_locus_box();
        self.schedule_render(false);
    }

    fn jump_to_locus(&mut self, query: &str) {
        let (Some(data), Some(vp)) = (&self.data, &mut self.viewport) else {
            return;
        };
        if let Some((seqid, start, end)) = data.resolve_locus_or_gene(query, &vp.seqid) {
            let seq_len = data.seq_len(&seqid);
            vp.seqid = seqid;
            vp.seq_len = seq_len;
            vp.set_range(start, end);
            self.error_msg = None;
            self.sync_locus_box();
            self.schedule_render(false);
        } else {
            self.error_msg = Some(format!("Locus or gene not found: '{query}'"));
        }
    }

    fn sync_locus_box(&mut self) {
        if let Some(vp) = &self.viewport {
            self.locus_input = format!(
                "{}:{}-{}",
                vp.seqid,
                vp.start.round() as i64,
                vp.end.round() as i64
            );
        }
    }

    fn schedule_render(&mut self, interactive_preview: bool) {
        self.last_interaction_at = Instant::now();
        if interactive_preview {
            self.needs_preview = true;
            self.needs_full_render = true;
        } else {
            self.needs_preview = false;
            self.needs_full_render = true;
        }
    }

    fn dispatch_render_if_needed(&mut self, ctx: &egui::Context) {
        let Some(vp) = &self.viewport else { return };
        let Some(codes) = self.seq_arcs.get(&vp.seqid) else {
            return;
        };

        let plot_w = self.last_plot_width_px.clamp(256, 2048);

        if self.needs_preview {
            self.needs_preview = false;
            let preview_w = (plot_w / 4).clamp(160, 420);
            self.in_flight_gen = self.worker.submit(RenderRequest {
                generation: 0,
                seqid: vp.seqid.clone(),
                codes: Arc::clone(codes),
                view_start: vp.start,
                view_end: vp.end,
                width_px: preview_w,
                params: self.cwt_params.clone(),
                is_preview: true,
            });

            ctx.request_repaint_after(Duration::from_millis(95));
            return;
        }

        if self.needs_full_render {
            let elapsed = self.last_interaction_at.elapsed();
            let debounce = Duration::from_millis(85);
            if elapsed < debounce {
                ctx.request_repaint_after(debounce - elapsed);
                return;
            }
            self.needs_full_render = false;
            self.in_flight_gen = self.worker.submit(RenderRequest {
                generation: 0,
                seqid: vp.seqid.clone(),
                codes: Arc::clone(codes),
                view_start: vp.start,
                view_end: vp.end,
                width_px: plot_w,
                params: self.cwt_params.clone(),
                is_preview: false,
            });
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        let mut fasta: Option<PathBuf> = None;
        let mut gff3: Option<PathBuf> = None;
        for p in dropped {
            let lower = p.to_string_lossy().to_ascii_lowercase();
            if lower.ends_with(".fa")
                || lower.ends_with(".fasta")
                || lower.ends_with(".fna")
                || lower.ends_with(".fa.gz")
                || lower.ends_with(".fasta.gz")
            {
                fasta = Some(p);
            } else if lower.ends_with(".gff3")
                || lower.ends_with(".gff")
                || lower.ends_with(".gff3.gz")
                || lower.ends_with(".gff.gz")
            {
                gff3 = Some(p);
            }
        }
        match (fasta, gff3) {
            (Some(fa), gff) => self.load_files(&fa, gff.as_deref()),
            (None, Some(gff)) => self.load_gff3_only(&gff),
            (None, None) => {}
        }
    }

    fn handle_track_interaction(
        &mut self,
        ctx: &egui::Context,
        plot_rect: Rect,
        response: &egui::Response,
    ) {
        let shift_held = ctx.input(|i| i.modifiers.shift);
        let alt_held = ctx.input(|i| i.modifiers.alt);
        let (scroll_y, zoom_delta, pointer_pos) = ctx.input(|i| {
            (
                i.smooth_scroll_delta.y,
                i.zoom_delta(),
                i.pointer.hover_pos(),
            )
        });

        let mut render_preview: Option<bool> = None;

        if let Some(vp) = &mut self.viewport {
            if let Some(pos) = response.hover_pos() {
                if plot_rect.contains(pos) {
                    vp.hover_bp = Some(vp.x_to_bp(pos.x, plot_rect));
                }
            }

            if response.drag_started() && shift_held {
                if let Some(pos) = response.interact_pointer_pos() {
                    let bp = vp.x_to_bp(pos.x, plot_rect);
                    self.rubber_anchor_bp = Some(bp);
                    vp.rubber_band = Some((bp, bp));
                }
            } else if response.dragged() && self.rubber_anchor_bp.is_some() {
                if let Some(pos) = response.interact_pointer_pos() {
                    let bp = vp.x_to_bp(pos.x, plot_rect);
                    if let Some(anchor) = self.rubber_anchor_bp {
                        vp.rubber_band = Some((anchor, bp));
                    }
                }
            } else if response.drag_stopped() && self.rubber_anchor_bp.is_some() {
                if let Some((a, b)) = vp.rubber_band.take() {
                    if (b - a).abs() >= 5.0 {
                        vp.set_range(a, b);
                        render_preview = Some(false);
                    }
                }
                self.rubber_anchor_bp = None;
            } else if response.dragged_by(egui::PointerButton::Primary) {
                let dx = response.drag_delta().x;
                if dx.abs() > 0.0 {
                    let bp_per_px = vp.span() / plot_rect.width().max(1.0) as f64;
                    vp.pan_bp(-(dx as f64) * bp_per_px);
                    render_preview = Some(true);
                }
            }

            if response.hovered() && !alt_held {
                let mut factor = 1.0f64;
                if (zoom_delta - 1.0).abs() > 1e-4 {
                    factor *= (1.0 / zoom_delta) as f64;
                } else if scroll_y.abs() > 0.1 {
                    factor *= (-scroll_y as f64 * 0.0025).exp();
                }
                if (factor - 1.0).abs() > 1e-4 {
                    let anchor_bp = pointer_pos
                        .map(|p| vp.x_to_bp(p.x, plot_rect))
                        .unwrap_or_else(|| 0.5 * (vp.start + vp.end));
                    vp.zoom_at(anchor_bp, factor);
                    render_preview = Some(true);
                }
            }
        }

        if let Some(preview) = render_preview {
            self.sync_locus_box();
            self.schedule_render(preview);
        }
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let Some(vp) = &mut self.viewport else { return };
        let mut changed = false;

        ctx.input(|i| {
            if i.key_pressed(Key::ArrowLeft) {
                let delta = -vp.span() * 0.25;
                vp.pan_bp(delta);
                changed = true;
            }
            if i.key_pressed(Key::ArrowRight) {
                let delta = vp.span() * 0.25;
                vp.pan_bp(delta);
                changed = true;
            }
            if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                let mid = 0.5 * (vp.start + vp.end);
                vp.zoom_at(mid, 0.5);
                changed = true;
            }
            if i.key_pressed(Key::Minus) {
                let mid = 0.5 * (vp.start + vp.end);
                vp.zoom_at(mid, 2.0);
                changed = true;
            }
            if i.key_pressed(Key::Num0) {
                let max_len = vp.seq_len as f64;
                vp.set_range(1.0, max_len);
                changed = true;
            }
        });

        if changed {
            self.sync_locus_box();
            self.schedule_render(false);
        }
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_nav").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(if self.show_sidebar {
                        "◧ Controls"
                    } else {
                        "◨ Controls"
                    })
                    .clicked()
                {
                    self.show_sidebar = !self.show_sidebar;
                }
                if ui.button("Open Files").clicked() {
                    self.show_loader_bar = !self.show_loader_bar;
                }
                ui.separator();

                let mut selected_seq: Option<String> = None;
                if let (Some(data), Some(vp)) = (&self.data, &self.viewport) {
                    egui::ComboBox::from_id_salt("seq_selector")
                        .selected_text(&vp.seqid)
                        .width(100.0)
                        .show_ui(ui, |ui| {
                            for seqid in &data.genome.order {
                                let len = data.seq_len(seqid);
                                let label = format!("{seqid} ({})", format_bp(len as f64));
                                if ui.selectable_label(*seqid == vp.seqid, label).clicked() {
                                    selected_seq = Some(seqid.clone());
                                }
                            }
                        });
                }
                if let Some(seq) = selected_seq {
                    self.switch_chromosome(&seq);
                }

                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.locus_input)
                        .desired_width(220.0)
                        .hint_text("Chr5:14000-18000 or Gene ID"),
                );
                let go_clicked = ui.button("Go").clicked();
                if go_clicked || (edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))) {
                    let q = self.locus_input.clone();
                    self.jump_to_locus(&q);
                }

                ui.separator();

                let mut zoom_req: Option<f64> = None;
                let mut reset_full = false;
                if ui.button("Zoom In 2×").clicked() {
                    zoom_req = Some(0.5);
                }
                if ui.button("Zoom Out 2×").clicked() {
                    zoom_req = Some(2.0);
                }
                if ui.button("10× Out").clicked() {
                    zoom_req = Some(10.0);
                }
                if ui.button("Full").clicked() {
                    reset_full = true;
                }

                if let Some(factor) = zoom_req {
                    if let Some(vp) = &mut self.viewport {
                        let mid = 0.5 * (vp.start + vp.end);
                        vp.zoom_at(mid, factor);
                    }
                    self.sync_locus_box();
                    self.schedule_render(false);
                }
                if reset_full {
                    if let Some(vp) = &mut self.viewport {
                        let len = vp.seq_len as f64;
                        vp.set_range(1.0, len);
                    }
                    self.sync_locus_box();
                    self.schedule_render(false);
                }

                ui.separator();

                let mut nav_gene: Option<(f64, f64)> = None;
                if let (Some(data), Some(vp)) = (&self.data, &self.viewport) {
                    if ui.button("◀ Prev Gene").clicked() {
                        if let Some(tr) = data.prev_transcript(&vp.seqid, vp.start.round() as i64) {
                            let span = (tr.end - tr.start + 1).max(100) as f64;
                            let pad = (span * 0.25).max(200.0);
                            nav_gene =
                                Some(((tr.start as f64 - pad).max(1.0), tr.end as f64 + pad));
                        }
                    }
                    if ui.button("Next Gene ▶").clicked() {
                        if let Some(tr) = data.next_transcript(&vp.seqid, vp.start.round() as i64) {
                            let span = (tr.end - tr.start + 1).max(100) as f64;
                            let pad = (span * 0.25).max(200.0);
                            nav_gene =
                                Some(((tr.start as f64 - pad).max(1.0), tr.end as f64 + pad));
                        }
                    }
                }
                if let Some((s, e)) = nav_gene {
                    if let Some(vp) = &mut self.viewport {
                        vp.set_range(s, e);
                    }
                    self.sync_locus_box();
                    self.schedule_render(false);
                }

                if let Some(vp) = &self.viewport {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.monospace(format!("Span: {}", format_bp(vp.span())));
                    });
                }
            });

            if self.show_loader_bar {
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.label("FASTA:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.fasta_input)
                            .desired_width(280.0)
                            .hint_text("path/to/genome.fasta(.gz)"),
                    );
                    ui.label("GFF3:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.gff3_input)
                            .desired_width(280.0)
                            .hint_text("path/to/annotation.gff3(.gz) (optional)"),
                    );
                    if ui.button("Load").clicked() {
                        let fa = PathBuf::from(self.fasta_input.trim());
                        let gff = if self.gff3_input.trim().is_empty() {
                            None
                        } else {
                            Some(PathBuf::from(self.gff3_input.trim()))
                        };
                        self.load_files(&fa, gff.as_deref());
                    }

                    for (label, sp) in [
                        ("Rice chr5", "rice"),
                        ("Arabidopsis chr5", "arabidopsis"),
                        ("Tomato chr5", "tomato"),
                    ] {
                        let fa_rel = PathBuf::from(format!("data/truth.{sp}.chr5.fasta"));
                        let fa_parent = PathBuf::from(format!("../data/truth.{sp}.chr5.fasta"));
                        let (fa_p, gff_p) = if fa_rel.exists() {
                            (fa_rel, PathBuf::from(format!("data/truth.{sp}.chr5.gff3")))
                        } else if fa_parent.exists() {
                            (
                                fa_parent,
                                PathBuf::from(format!("../data/truth.{sp}.chr5.gff3")),
                            )
                        } else {
                            continue;
                        };
                        if ui.small_button(label).clicked() {
                            let gff_opt = gff_p.exists().then_some(gff_p);
                            self.load_files(&fa_p, gff_opt.as_deref());
                        }
                    }
                });
            }

            if let Some(err) = &self.error_msg {
                ui.colored_label(Color32::from_rgb(255, 110, 110), format!("Error: {err}"));
            }
        });
    }

    fn draw_sidebar(&mut self, ctx: &egui::Context) {
        if !self.show_sidebar {
            return;
        }
        egui::SidePanel::left("cwt_controls")
            .default_width(265.0)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let mut cwt_changed = false;
                    let mut color_changed = false;

                    ui.heading("Wavelet (CWT)");
                    ui.add_space(4.0);

                    ui.label("Period Min (bp)");
                    cwt_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cwt_params.period_min, 1.5..=256.0)
                                .logarithmic(true)
                                .max_decimals(2),
                        )
                        .changed();

                    ui.label("Period Max (bp)");
                    cwt_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cwt_params.period_max, 2.0..=1024.0)
                                .logarithmic(true)
                                .max_decimals(1),
                        )
                        .changed();

                    if self.cwt_params.period_max < self.cwt_params.period_min {
                        self.cwt_params.period_max = self.cwt_params.period_min;
                    }

                    ui.label("Wavelet Count (scales)");
                    cwt_changed |= ui
                        .add(egui::Slider::new(&mut self.cwt_params.num_scales, 1..=128))
                        .changed();

                    ui.horizontal(|ui| {
                        ui.label("Scale Spacing:");
                        cwt_changed |= ui
                            .selectable_value(
                                &mut self.cwt_params.spacing,
                                ScaleSpacing::Log,
                                "Log",
                            )
                            .changed();
                        cwt_changed |= ui
                            .selectable_value(
                                &mut self.cwt_params.spacing,
                                ScaleSpacing::Linear,
                                "Linear",
                            )
                            .changed();
                    });

                    ui.label("Morlet ω₀");
                    cwt_changed |= ui
                        .add(egui::Slider::new(&mut self.cwt_params.w0, 2.0..=14.0).max_decimals(2))
                        .changed();

                    let mut has_cap = self.cwt_params.max_radius.is_some();
                    if ui.checkbox(&mut has_cap, "Cap kernel radius").changed() {
                        self.cwt_params.max_radius = if has_cap { Some(512) } else { None };
                        cwt_changed = true;
                    }
                    if let Some(ref mut cap) = self.cwt_params.max_radius {
                        cwt_changed |= ui
                            .add(
                                egui::Slider::new(cap, 16..=4096)
                                    .logarithmic(true)
                                    .text("bp"),
                            )
                            .changed();
                    }

                    ui.separator();
                    ui.heading("Signal & Mapping");
                    ui.add_space(4.0);

                    egui::ComboBox::from_label("Mapping")
                        .selected_text(self.cwt_params.mapping.label())
                        .show_ui(ui, |ui| {
                            for m in MappingMode::ALL {
                                cwt_changed |= ui
                                    .selectable_value(&mut self.cwt_params.mapping, m, m.label())
                                    .changed();
                            }
                        });

                    egui::ComboBox::from_label("Value")
                        .selected_text(self.cwt_params.value_mode.label())
                        .show_ui(ui, |ui| {
                            for v in [ValueMode::Magnitude, ValueMode::Power, ValueMode::LogPower] {
                                cwt_changed |= ui
                                    .selectable_value(&mut self.cwt_params.value_mode, v, v.label())
                                    .changed();
                            }
                        });

                    ui.horizontal(|ui| {
                        ui.label("Strand:");
                        cwt_changed |= ui
                            .selectable_value(&mut self.cwt_params.strand, CwtStrand::Forward, "+")
                            .changed();
                        cwt_changed |= ui
                            .selectable_value(
                                &mut self.cwt_params.strand,
                                CwtStrand::ReverseComplement,
                                "- (revcomp)",
                            )
                            .changed();
                    });

                    ui.horizontal(|ui| {
                        ui.label("Binning:");
                        cwt_changed |= ui
                            .selectable_value(&mut self.cwt_params.pooling, PoolMode::Mean, "Mean")
                            .changed();
                        cwt_changed |= ui
                            .selectable_value(&mut self.cwt_params.pooling, PoolMode::Max, "Max")
                            .changed();
                    });

                    ui.separator();
                    ui.heading("Viridis Display");
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        color_changed |= ui
                            .selectable_value(
                                &mut self.display_opts.scale_mode,
                                ColorScaleMode::AutoPercentile,
                                "p1–p99",
                            )
                            .changed();
                        color_changed |= ui
                            .selectable_value(
                                &mut self.display_opts.scale_mode,
                                ColorScaleMode::AutoMinMax,
                                "Min–Max",
                            )
                            .changed();
                        color_changed |= ui
                            .selectable_value(
                                &mut self.display_opts.scale_mode,
                                ColorScaleMode::Manual,
                                "Manual",
                            )
                            .changed();
                    });

                    if self.display_opts.scale_mode == ColorScaleMode::Manual {
                        color_changed |= ui
                            .add(
                                egui::DragValue::new(&mut self.display_opts.manual_min)
                                    .speed(0.05)
                                    .prefix("Min: "),
                            )
                            .changed();
                        color_changed |= ui
                            .add(
                                egui::DragValue::new(&mut self.display_opts.manual_max)
                                    .speed(0.05)
                                    .prefix("Max: "),
                            )
                            .changed();
                    }

                    color_changed |= ui
                        .checkbox(
                            &mut self.display_opts.short_period_at_bottom,
                            "Short period at bottom",
                        )
                        .changed();

                    ui.horizontal(|ui| {
                        ui.label("Sampling:");
                        color_changed |= ui
                            .selectable_value(
                                &mut self.display_opts.filter_mode,
                                TextureFilterMode::Linear,
                                "Smooth",
                            )
                            .changed();
                        color_changed |= ui
                            .selectable_value(
                                &mut self.display_opts.filter_mode,
                                TextureFilterMode::Nearest,
                                "Crisp",
                            )
                            .changed();
                    });

                    ui.separator();
                    ui.heading("Tracks");
                    ui.add_space(4.0);

                    ui.checkbox(&mut self.show_gene_track, "Show Gene Annotation Track");
                    if self.show_gene_track {
                        ui.add(
                            egui::Slider::new(&mut self.gene_track_height, 70.0..=360.0)
                                .text("Gene H"),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Genes:");
                            ui.selectable_value(
                                &mut self.strand_filter,
                                StrandFilter::Both,
                                "Both",
                            );
                            ui.selectable_value(&mut self.strand_filter, StrandFilter::Plus, "+");
                            ui.selectable_value(&mut self.strand_filter, StrandFilter::Minus, "-");
                        });
                    }

                    ui.separator();
                    ui.small("Controls:");
                    ui.small("• Wheel / Pinch: Zoom at cursor");
                    ui.small("• Drag: Pan left / right");
                    ui.small("• Shift + Drag: Region zoom");
                    ui.small("• Alt + Wheel: Scroll gene lanes");
                    ui.small("• Double-click gene: Zoom to gene");
                    ui.small("• Keys: ←/→ pan, +/- zoom, 0 full");

                    if cwt_changed {
                        self.schedule_render(true);
                    }
                    if color_changed {
                        self.texture_dirty = true;
                    }
                });
            });
    }

    fn draw_status_bar(&self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.separator();
                if let Some(vp) = &self.viewport {
                    ui.monospace(format!(
                        "{}:{}-{}",
                        vp.seqid,
                        format_coord_commas(vp.start.round() as i64),
                        format_coord_commas(vp.end.round() as i64)
                    ));
                }
                if let Some(res) = &self.current_result {
                    ui.separator();
                    ui.monospace(format!(
                        "CWT {}×{} {} ({:.1} ms)",
                        res.width_px,
                        res.height_scales,
                        if res.is_preview { "preview" } else { "full" },
                        res.compute_ms
                    ));
                }
            });
        });
    }
}

impl eframe::App for WaveReadApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_dropped_files(ctx);
        self.handle_keyboard_shortcuts(ctx);

        if let Some(res) = self.worker.try_recv_latest() {
            self.completed_gen = res.generation;
            self.current_result = Some(res);
            self.texture_dirty = true;
        }

        if self.texture_dirty {
            if let Some(res) = &self.current_result {
                let image = build_viridis_image(res, &self.display_opts);
                let opts = texture_options(self.display_opts.filter_mode);
                match &mut self.cwt_texture {
                    Some(tex) => tex.set(image, opts),
                    None => {
                        self.cwt_texture = Some(ctx.load_texture("cwt_scalogram", image, opts));
                    }
                }
            }
            self.texture_dirty = false;
        }

        self.draw_top_bar(ctx);
        self.draw_sidebar(ctx);
        self.draw_status_bar(ctx);

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(16, 18, 24)))
            .show(ctx, |ui| {
                if self.data.is_none() || self.viewport.is_none() {
                    ui.centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.heading("WaveRead — Genomic CWT Viewer");
                            ui.add_space(8.0);
                            ui.label("Drop a FASTA (.fasta/.fa/.gz) and GFF3 (.gff3/.gz) onto this window,");
                            ui.label("or use the file bar above / CLI flags (--fasta, --gff3).");
                        });
                    });
                    return;
                }

                let avail = ui.available_rect_before_wrap();
                let (_, approx_plot, _) = crate::tracks::split_track_rect(avail);
                if let Some(vp) = &mut self.viewport {
                    vp.hover_bp = ctx.input(|i| i.pointer.hover_pos()).and_then(|pos| {
                        if approx_plot.contains(pos) {
                            Some(vp.x_to_bp(pos.x, approx_plot))
                        } else {
                            None
                        }
                    });
                }

                let vp_snapshot = self.viewport.clone().unwrap();
                let seq_slice: Vec<u8> = Vec::new();
                let seq_ref: &[u8] = self
                    .data
                    .as_ref()
                    .and_then(|d| d.genome.get(&vp_snapshot.seqid))
                    .unwrap_or(&seq_slice);

                let (ruler_plot, ruler_resp) = draw_ruler_track(ui, &vp_snapshot, seq_ref);

                let mut gene_out = None;
                if self.show_gene_track {
                    if let Some(data) = &self.data {
                        let out = draw_gene_track(
                            ui,
                            &vp_snapshot,
                            data,
                            self.strand_filter,
                            self.gene_track_height,
                            &mut self.gene_scroll_offset,
                        );
                        gene_out = Some(out);
                    }
                }

                let cwt_h = ui.available_height().max(180.0);
                let is_rendering = self.in_flight_gen > self.completed_gen
                    || self.needs_preview
                    || self.needs_full_render;
                let (cwt_plot, cwt_resp) = draw_cwt_track(
                    ui,
                    &vp_snapshot,
                    seq_ref,
                    self.current_result.as_ref(),
                    self.cwt_texture.as_ref(),
                    &self.display_opts,
                    cwt_h,
                    is_rendering,
                );

                let new_w = (cwt_plot.width().round() as usize).clamp(256, 2048);
                if (new_w as isize - self.last_plot_width_px as isize).abs() >= 16 {
                    self.last_plot_width_px = new_w;
                    self.schedule_render(false);
                }

                self.handle_track_interaction(ctx, ruler_plot, &ruler_resp);
                if let Some(gout) = gene_out {
                    if let Some((s, e)) = gout.clicked_zoom {
                        if let Some(vp) = &mut self.viewport {
                            vp.set_range(s, e);
                        }
                        self.sync_locus_box();
                        self.schedule_render(false);
                    } else {
                        self.handle_track_interaction(ctx, gout.plot_rect, &gout.response);
                    }
                }
                self.handle_track_interaction(ctx, cwt_plot, &cwt_resp);
            });

        self.dispatch_render_if_needed(ctx);
    }
}
