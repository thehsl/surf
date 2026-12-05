const VIRIDIS_ANCHORS: [[f32; 3]; 17] = [
    [0.267004, 0.004874, 0.329415],
    [0.282623, 0.140926, 0.457517],
    [0.253935, 0.265254, 0.529983],
    [0.206756, 0.371758, 0.553117],
    [0.163625, 0.471133, 0.558148],
    [0.127568, 0.566949, 0.550556],
    [0.134692, 0.658636, 0.517649],
    [0.266941, 0.748751, 0.440573],
    [0.477504, 0.821444, 0.318195],
    [0.741388, 0.873449, 0.149561],
    [0.993248, 0.906157, 0.143936],
    [0.993248, 0.906157, 0.143936],
    [0.993248, 0.906157, 0.143936],
    [0.993248, 0.906157, 0.143936],
    [0.993248, 0.906157, 0.143936],
    [0.993248, 0.906157, 0.143936],
    [0.993248, 0.906157, 0.143936],
];

const VIRIDIS_STOPS: usize = 11;

pub const VIRIDIS_LUT: [[u8; 3]; 256] = {
    let mut lut = [[0u8; 3]; 256];
    let mut i = 0usize;
    while i < 256 {
        let t = i as f32 / 255.0;
        let scaled = t * (VIRIDIS_STOPS - 1) as f32;
        let idx = scaled as usize;
        let idx = if idx >= VIRIDIS_STOPS - 1 {
            VIRIDIS_STOPS - 2
        } else {
            idx
        };
        let frac = scaled - idx as f32;
        let a = VIRIDIS_ANCHORS[idx];
        let b = VIRIDIS_ANCHORS[idx + 1];
        let r = a[0] + (b[0] - a[0]) * frac;
        let g = a[1] + (b[1] - a[1]) * frac;
        let bl = a[2] + (b[2] - a[2]) * frac;
        lut[i] = [
            (r * 255.0 + 0.5) as u8,
            (g * 255.0 + 0.5) as u8,
            (bl * 255.0 + 0.5) as u8,
        ];
        i += 1;
    }
    lut
};

#[inline]
pub fn viridis_rgb(t: f32) -> [u8; 3] {
    if !t.is_finite() {
        return VIRIDIS_LUT[0];
    }
    let clamped = t.clamp(0.0, 1.0);
    let idx = (clamped * 255.0 + 0.5) as usize;
    VIRIDIS_LUT[idx.min(255)]
}

#[inline]
pub fn viridis_color32(t: f32) -> eframe::egui::Color32 {
    let [r, g, b] = viridis_rgb(t);
    eframe::egui::Color32::from_rgb(r, g, b)
}
