#![forbid(unsafe_code)]

use crate::math::arena::TILE_SIZE;
use crate::math::color::{LinearRgba16, LinearRgbaF32, mul_u16};
use crate::math::float::{abs_f32, clamp_finite_f32, round_ties_even_f32, sqrt_f32};
use crate::raster::simd::{
    TileBuffer16, TileBufferF32, blend_cov_span_src_over_f32, blend_cov_span_src_over_u16,
    blend_span_src_over_f32, blend_span_src_over_u16, fill_cov_span_src_over_f32,
    fill_cov_span_src_over_u16, fill_solid_span_src_over_f32, fill_solid_span_src_over_u16,
    fill_solid_tile_src_over_f32, fill_solid_tile_src_over_u16,
};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    // 12 Porter-Duff operators
    Clear = 0,
    Src = 1,
    Dst = 2,
    #[default]
    SrcOver = 3,
    DstOver = 4,
    SrcIn = 5,
    DstIn = 6,
    SrcOut = 7,
    DstOut = 8,
    SrcAtop = 9,
    DstAtop = 10,
    Xor = 11,
    // 11 Separable W3C / PDF 1.7 blend modes
    Multiply = 12,
    Screen = 13,
    Overlay = 14,
    Darken = 15,
    Lighten = 16,
    ColorDodge = 17,
    ColorBurn = 18,
    HardLight = 19,
    SoftLight = 20,
    Difference = 21,
    Exclusion = 22,
    // 4 Non-separable HSL W3C / PDF 1.7 blend modes
    Hue = 23,
    Saturation = 24,
    Color = 25,
    Luminosity = 26,
}

impl BlendMode {
    pub const ALL: [Self; 27] = [
        Self::Clear,
        Self::Src,
        Self::Dst,
        Self::SrcOver,
        Self::DstOver,
        Self::SrcIn,
        Self::DstIn,
        Self::SrcOut,
        Self::DstOut,
        Self::SrcAtop,
        Self::DstAtop,
        Self::Xor,
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::Darken,
        Self::Lighten,
        Self::ColorDodge,
        Self::ColorBurn,
        Self::HardLight,
        Self::SoftLight,
        Self::Difference,
        Self::Exclusion,
        Self::Hue,
        Self::Saturation,
        Self::Color,
        Self::Luminosity,
    ];

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < Self::ALL.len() {
            Some(Self::ALL[v as usize])
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_porter_duff(self) -> bool {
        (self as u8) <= (Self::Xor as u8)
    }

    #[inline]
    pub const fn is_dst_noop(self) -> bool {
        matches!(self, Self::Dst)
    }

    /// True if compositing a fully transparent source (`src = 0`) leaves `dst` unchanged.
    #[inline]
    pub const fn is_noop_when_src_transparent(self) -> bool {
        !matches!(
            self,
            Self::Clear
                | Self::Src
                | Self::SrcIn
                | Self::DstIn
                | Self::SrcOut
                | Self::DstAtop
        )
    }

    /// True if an opaque source completely overwrites `dst` without reading `dst`.
    #[inline]
    pub const fn overwrites_dst_when_src_opaque(self) -> bool {
        matches!(self, Self::Clear | Self::Src | Self::SrcOver)
    }
}

// Exact div-by-65535 for t in 0..=65535*65535 (single rounding, zero overflow).
#[inline]
const fn div65535_u32(t: u32) -> u16 {
    let u = t + 0x8000;
    ((u + (u >> 16)) >> 16) as u16
}

// Exact single-rounding linear interpolation: round((a * (65535 - t) + b * t) / 65535).
#[inline]
pub const fn lerp_rgba16(a: LinearRgba16, b: LinearRgba16, t: u16) -> LinearRgba16 {
    if t == 0 {
        return a;
    }
    if t == 65535 {
        return b;
    }
    let inv = (65535 - t) as u32;
    let tf = t as u32;
    LinearRgba16::new(
        div65535_u32((a.r as u32) * inv + (b.r as u32) * tf),
        div65535_u32((a.g as u32) * inv + (b.g as u32) * tf),
        div65535_u32((a.b as u32) * inv + (b.b as u32) * tf),
        div65535_u32((a.a as u32) * inv + (b.a as u32) * tf),
    )
}

#[inline]
pub fn lerp_rgba_f32(a: LinearRgbaF32, b: LinearRgbaF32, t: f32) -> LinearRgbaF32 {
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let inv = 1.0 - t;
    LinearRgbaF32::new(
        a.r * inv + b.r * t,
        a.g * inv + b.g * t,
        a.b * inv + b.b * t,
        a.a * inv + b.a * t,
    )
}

// --- W3C Compositing & Blending Level 1 / PDF 1.7 Channel Blend Functions ---

#[inline]
fn blend_hard_light_ch(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        2.0 * cb * cs
    } else {
        1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
    }
}

#[inline]
fn blend_overlay_ch(cb: f32, cs: f32) -> f32 {
    blend_hard_light_ch(cs, cb)
}

#[inline]
fn blend_color_dodge_ch(cb: f32, cs: f32) -> f32 {
    if cb <= 0.0 {
        0.0
    } else if cs >= 1.0 {
        1.0
    } else {
        let denom = 1.0 - cs;
        let q = cb / denom;
        if q >= 1.0 { 1.0 } else { q }
    }
}

#[inline]
fn blend_color_burn_ch(cb: f32, cs: f32) -> f32 {
    if cb >= 1.0 {
        1.0
    } else if cs <= 0.0 {
        0.0
    } else {
        let q = (1.0 - cb) / cs;
        if q >= 1.0 { 0.0 } else { 1.0 - q }
    }
}

#[inline]
fn blend_soft_light_ch(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
    } else {
        let d = if cb <= 0.25 {
            ((16.0 * cb - 12.0) * cb + 4.0) * cb
        } else {
            sqrt_f32(cb)
        };
        cb + (2.0 * cs - 1.0) * (d - cb)
    }
}

// --- W3C Non-Separable HSL Helpers (Exact Spec §10.2) ---

#[inline]
fn w3c_lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn w3c_sat(c: [f32; 3]) -> f32 {
    let max_c = c[0].max(c[1]).max(c[2]);
    let min_c = c[0].min(c[1]).min(c[2]);
    max_c - min_c
}

#[inline]
fn w3c_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = w3c_lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let denom = l - n;
        if denom > 1e-12 {
            let scale = l / denom;
            c[0] = l + (c[0] - l) * scale;
            c[1] = l + (c[1] - l) * scale;
            c[2] = l + (c[2] - l) * scale;
        } else {
            c = [l, l, l];
        }
    }
    if x > 1.0 {
        let denom = x - l;
        if denom > 1e-12 {
            let scale = (1.0 - l) / denom;
            c[0] = l + (c[0] - l) * scale;
            c[1] = l + (c[1] - l) * scale;
            c[2] = l + (c[2] - l) * scale;
        } else {
            c = [l, l, l];
        }
    }
    [
        clamp_finite_f32(c[0], 0.0, 1.0),
        clamp_finite_f32(c[1], 0.0, 1.0),
        clamp_finite_f32(c[2], 0.0, 1.0),
    ]
}

#[inline]
fn w3c_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - w3c_lum(c);
    w3c_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn w3c_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let min_i = idx[0];
    let mid_i = idx[1];
    let max_i = idx[2];

    let mut out = [0.0f32; 3];
    let span = c[max_i] - c[min_i];
    if span > 1e-12 {
        out[mid_i] = ((c[mid_i] - c[min_i]) * s) / span;
        out[max_i] = s;
    }
    out[min_i] = 0.0;
    out
}

#[inline]
fn eval_w3c_blend_rgb(cb: [f32; 3], cs: [f32; 3], mode: BlendMode) -> [f32; 3] {
    match mode {
        BlendMode::Overlay => [
            blend_overlay_ch(cb[0], cs[0]),
            blend_overlay_ch(cb[1], cs[1]),
            blend_overlay_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorDodge => [
            blend_color_dodge_ch(cb[0], cs[0]),
            blend_color_dodge_ch(cb[1], cs[1]),
            blend_color_dodge_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorBurn => [
            blend_color_burn_ch(cb[0], cs[0]),
            blend_color_burn_ch(cb[1], cs[1]),
            blend_color_burn_ch(cb[2], cs[2]),
        ],
        BlendMode::HardLight => [
            blend_hard_light_ch(cb[0], cs[0]),
            blend_hard_light_ch(cb[1], cs[1]),
            blend_hard_light_ch(cb[2], cs[2]),
        ],
        BlendMode::SoftLight => [
            blend_soft_light_ch(cb[0], cs[0]),
            blend_soft_light_ch(cb[1], cs[1]),
            blend_soft_light_ch(cb[2], cs[2]),
        ],
        BlendMode::Hue => w3c_set_lum(w3c_set_sat(cs, w3c_sat(cb)), w3c_lum(cb)),
        BlendMode::Saturation => w3c_set_lum(w3c_set_sat(cb, w3c_sat(cs)), w3c_lum(cb)),
        BlendMode::Color => w3c_set_lum(cs, w3c_lum(cb)),
        BlendMode::Luminosity => w3c_set_lum(cb, w3c_lum(cs)),
        _ => cs,
    }
}

// --- Core Premultiplied Linear u16 Pixel Blend ---

#[inline]
pub fn blend_pixel_u16(s: LinearRgba16, d: LinearRgba16, mode: BlendMode) -> LinearRgba16 {
    let sa = s.a;
    let da = d.a;
    let inv_sa = 65535 - sa;
    let inv_da = 65535 - da;

    match mode {
        BlendMode::Clear => LinearRgba16::TRANSPARENT,
        BlendMode::Src => s,
        BlendMode::Dst => d,
        BlendMode::SrcOver => s.src_over(d),
        BlendMode::DstOver => LinearRgba16::new(
            d.r.saturating_add(mul_u16(s.r, inv_da)),
            d.g.saturating_add(mul_u16(s.g, inv_da)),
            d.b.saturating_add(mul_u16(s.b, inv_da)),
            da.saturating_add(mul_u16(sa, inv_da)),
        ),
        BlendMode::SrcIn => LinearRgba16::new(
            mul_u16(s.r, da),
            mul_u16(s.g, da),
            mul_u16(s.b, da),
            mul_u16(sa, da),
        ),
        BlendMode::DstIn => LinearRgba16::new(
            mul_u16(d.r, sa),
            mul_u16(d.g, sa),
            mul_u16(d.b, sa),
            mul_u16(da, sa),
        ),
        BlendMode::SrcOut => LinearRgba16::new(
            mul_u16(s.r, inv_da),
            mul_u16(s.g, inv_da),
            mul_u16(s.b, inv_da),
            mul_u16(sa, inv_da),
        ),
        BlendMode::DstOut => LinearRgba16::new(
            mul_u16(d.r, inv_sa),
            mul_u16(d.g, inv_sa),
            mul_u16(d.b, inv_sa),
            mul_u16(da, inv_sa),
        ),
        BlendMode::SrcAtop => {
            let da32 = da as u32;
            let inv_sa32 = inv_sa as u32;
            LinearRgba16::new(
                div65535_u32((s.r.min(sa) as u32) * da32 + (d.r.min(da) as u32) * inv_sa32),
                div65535_u32((s.g.min(sa) as u32) * da32 + (d.g.min(da) as u32) * inv_sa32),
                div65535_u32((s.b.min(sa) as u32) * da32 + (d.b.min(da) as u32) * inv_sa32),
                da,
            )
        }
        BlendMode::DstAtop => {
            let inv_da32 = inv_da as u32;
            let sa32 = sa as u32;
            LinearRgba16::new(
                div65535_u32((s.r.min(sa) as u32) * inv_da32 + (d.r.min(da) as u32) * sa32),
                div65535_u32((s.g.min(sa) as u32) * inv_da32 + (d.g.min(da) as u32) * sa32),
                div65535_u32((s.b.min(sa) as u32) * inv_da32 + (d.b.min(da) as u32) * sa32),
                sa,
            )
        }
        BlendMode::Xor => {
            let inv_da32 = inv_da as u32;
            let inv_sa32 = inv_sa as u32;
            LinearRgba16::new(
                div65535_u32((s.r.min(sa) as u32) * inv_da32 + (d.r.min(da) as u32) * inv_sa32),
                div65535_u32((s.g.min(sa) as u32) * inv_da32 + (d.g.min(da) as u32) * inv_sa32),
                div65535_u32((s.b.min(sa) as u32) * inv_da32 + (d.b.min(da) as u32) * inv_sa32),
                div65535_u32((sa as u32) * inv_da32 + (da as u32) * inv_sa32),
            )
        }
        // Fast exact integer W3C modes requiring zero unpremultiplication division:
        BlendMode::Multiply => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let inv_da32 = inv_da as u32;
            let inv_sa32 = inv_sa as u32;
            let sr = s.r.min(sa) as u32;
            let sg = s.g.min(sa) as u32;
            let sb = s.b.min(sa) as u32;
            let dr = d.r.min(da) as u32;
            let dg = d.g.min(da) as u32;
            let db = d.b.min(da) as u32;
            let r = div65535_u32(sr * inv_da32 + dr * inv_sa32 + sr * dr).min(oa);
            let g = div65535_u32(sg * inv_da32 + dg * inv_sa32 + sg * dg).min(oa);
            let b = div65535_u32(sb * inv_da32 + db * inv_sa32 + sb * db).min(oa);
            LinearRgba16::new(r, g, b, oa)
        }
        BlendMode::Screen => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let r = ((s.r as u32) + (d.r as u32) - (mul_u16(s.r, d.r) as u32)).min(oa as u32) as u16;
            let g = ((s.g as u32) + (d.g as u32) - (mul_u16(s.g, d.g) as u32)).min(oa as u32) as u16;
            let b = ((s.b as u32) + (d.b as u32) - (mul_u16(s.b, d.b) as u32)).min(oa as u32) as u16;
            LinearRgba16::new(r, g, b, oa)
        }
        BlendMode::Darken => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let ch = |sc: u16, dc: u16| -> u16 {
                let m = ((sa as u32) * (dc as u32)).max((da as u32) * (sc as u32));
                let sub = div65535_u32(m) as u32;
                ((sc as u32) + (dc as u32)).saturating_sub(sub).min(oa as u32) as u16
            };
            LinearRgba16::new(ch(s.r, d.r), ch(s.g, d.g), ch(s.b, d.b), oa)
        }
        BlendMode::Lighten => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let ch = |sc: u16, dc: u16| -> u16 {
                let m = ((sa as u32) * (dc as u32)).min((da as u32) * (sc as u32));
                let sub = div65535_u32(m) as u32;
                ((sc as u32) + (dc as u32)).saturating_sub(sub).min(oa as u32) as u16
            };
            LinearRgba16::new(ch(s.r, d.r), ch(s.g, d.g), ch(s.b, d.b), oa)
        }
        BlendMode::Difference => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let ch = |sc: u16, dc: u16| -> u16 {
                let m = ((sa as u32) * (dc as u32)).min((da as u32) * (sc as u32));
                let sub = (div65535_u32(m) as u32) << 1;
                ((sc as u32) + (dc as u32)).saturating_sub(sub).min(oa as u32) as u16
            };
            LinearRgba16::new(ch(s.r, d.r), ch(s.g, d.g), ch(s.b, d.b), oa)
        }
        BlendMode::Exclusion => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let ch = |sc: u16, dc: u16| -> u16 {
                let sub = (mul_u16(sc, dc) as u32) << 1;
                ((sc as u32) + (dc as u32)).saturating_sub(sub).min(oa as u32) as u16
            };
            LinearRgba16::new(ch(s.r, d.r), ch(s.g, d.g), ch(s.b, d.b), oa)
        }
        // General W3C modes requiring unpremultiplied channels (safe for sa == 0 || da == 0):
        BlendMode::Overlay
        | BlendMode::ColorDodge
        | BlendMode::ColorBurn
        | BlendMode::HardLight
        | BlendMode::SoftLight
        | BlendMode::Hue
        | BlendMode::Saturation
        | BlendMode::Color
        | BlendMode::Luminosity => {
            if sa == 0 {
                return d;
            }
            if da == 0 {
                return s;
            }
            const INV65535: f32 = 1.0 / 65535.0;
            let saf = (sa as f32) * INV65535;
            let daf = (da as f32) * INV65535;
            let inv_saf = 1.0 / (sa as f32);
            let inv_daf = 1.0 / (da as f32);
            let cs = [
                ((s.r as f32) * inv_saf).clamp(0.0, 1.0),
                ((s.g as f32) * inv_saf).clamp(0.0, 1.0),
                ((s.b as f32) * inv_saf).clamp(0.0, 1.0),
            ];
            let cb = [
                ((d.r as f32) * inv_daf).clamp(0.0, 1.0),
                ((d.g as f32) * inv_daf).clamp(0.0, 1.0),
                ((d.b as f32) * inv_daf).clamp(0.0, 1.0),
            ];
            let b_rgb = eval_w3c_blend_rgb(cb, cs, mode);
            let oa = sa.saturating_add(mul_u16(da, inv_sa));
            let max_c = oa as f32;
            let sa_da_scale = saf * daf * 65535.0;
            let one_m_da = 1.0 - daf;
            let one_m_sa = 1.0 - saf;
            let r = round_ties_even_f32(clamp_finite_f32(
                one_m_da * (s.r as f32) + one_m_sa * (d.r as f32) + sa_da_scale * b_rgb[0],
                0.0,
                max_c,
            )) as u16;
            let g = round_ties_even_f32(clamp_finite_f32(
                one_m_da * (s.g as f32) + one_m_sa * (d.g as f32) + sa_da_scale * b_rgb[1],
                0.0,
                max_c,
            )) as u16;
            let b = round_ties_even_f32(clamp_finite_f32(
                one_m_da * (s.b as f32) + one_m_sa * (d.b as f32) + sa_da_scale * b_rgb[2],
                0.0,
                max_c,
            )) as u16;
            LinearRgba16::new(r, g, b, oa)
        }
    }
}

// --- Core Premultiplied Linear f32 (HDR-Safe) Pixel Blend ---

#[inline]
pub fn blend_pixel_f32(s: LinearRgbaF32, d: LinearRgbaF32, mode: BlendMode) -> LinearRgbaF32 {
    let sa = clamp_finite_f32(s.a, 0.0, 1.0);
    let da = clamp_finite_f32(d.a, 0.0, 1.0);
    let inv_sa = 1.0 - sa;
    let inv_da = 1.0 - da;

    match mode {
        BlendMode::Clear => LinearRgbaF32::TRANSPARENT,
        BlendMode::Src => s,
        BlendMode::Dst => d,
        BlendMode::SrcOver => LinearRgbaF32::new(
            s.r + d.r * inv_sa,
            s.g + d.g * inv_sa,
            s.b + d.b * inv_sa,
            sa + da * inv_sa,
        ),
        BlendMode::DstOver => LinearRgbaF32::new(
            d.r + s.r * inv_da,
            d.g + s.g * inv_da,
            d.b + s.b * inv_da,
            da + sa * inv_da,
        ),
        BlendMode::SrcIn => LinearRgbaF32::new(s.r * da, s.g * da, s.b * da, sa * da),
        BlendMode::DstIn => LinearRgbaF32::new(d.r * sa, d.g * sa, d.b * sa, da * sa),
        BlendMode::SrcOut => {
            LinearRgbaF32::new(s.r * inv_da, s.g * inv_da, s.b * inv_da, sa * inv_da)
        }
        BlendMode::DstOut => {
            LinearRgbaF32::new(d.r * inv_sa, d.g * inv_sa, d.b * inv_sa, da * inv_sa)
        }
        BlendMode::SrcAtop => LinearRgbaF32::new(
            s.r * da + d.r * inv_sa,
            s.g * da + d.g * inv_sa,
            s.b * da + d.b * inv_sa,
            da,
        ),
        BlendMode::DstAtop => LinearRgbaF32::new(
            s.r * inv_da + d.r * sa,
            s.g * inv_da + d.g * sa,
            s.b * inv_da + d.b * sa,
            sa,
        ),
        BlendMode::Xor => LinearRgbaF32::new(
            s.r * inv_da + d.r * inv_sa,
            s.g * inv_da + d.g * inv_sa,
            s.b * inv_da + d.b * inv_sa,
            sa * inv_da + da * inv_sa,
        ),
        BlendMode::Multiply => {
            if sa <= 0.0 {
                return d;
            }
            if da <= 0.0 {
                return s;
            }
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            LinearRgbaF32::new(
                clamp_finite_f32(s.r * inv_da + d.r * inv_sa + s.r * d.r, 0.0, oa),
                clamp_finite_f32(s.g * inv_da + d.g * inv_sa + s.g * d.g, 0.0, oa),
                clamp_finite_f32(s.b * inv_da + d.b * inv_sa + s.b * d.b, 0.0, oa),
                oa,
            )
        }
        BlendMode::Screen => {
            if sa <= 0.0 {
                return d;
            }
            if da <= 0.0 {
                return s;
            }
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            LinearRgbaF32::new(
                clamp_finite_f32(s.r + d.r * (1.0 - s.r), 0.0, oa),
                clamp_finite_f32(s.g + d.g * (1.0 - s.g), 0.0, oa),
                clamp_finite_f32(s.b + d.b * (1.0 - s.b), 0.0, oa),
                oa,
            )
        }
        BlendMode::Darken => {
            if sa <= 0.0 {
                return d;
            }
            if da <= 0.0 {
                return s;
            }
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            LinearRgbaF32::new(
                clamp_finite_f32(s.r + d.r - (sa * d.r).max(da * s.r), 0.0, oa),
                clamp_finite_f32(s.g + d.g - (sa * d.g).max(da * s.g), 0.0, oa),
                clamp_finite_f32(s.b + d.b - (sa * d.b).max(da * s.b), 0.0, oa),
                oa,
            )
        }
        BlendMode::Lighten => {
            if sa <= 0.0 {
                return d;
            }
            if da <= 0.0 {
                return s;
            }
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            LinearRgbaF32::new(
                clamp_finite_f32(s.r + d.r - (sa * d.r).min(da * s.r), 0.0, oa),
                clamp_finite_f32(s.g + d.g - (sa * d.g).min(da * s.g), 0.0, oa),
                clamp_finite_f32(s.b + d.b - (sa * d.b).min(da * s.b), 0.0, oa),
                oa,
            )
        }
        BlendMode::Difference => {
            if sa <= 0.0 {
                return d;
            }
            if da <= 0.0 {
                return s;
            }
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            LinearRgbaF32::new(
                clamp_finite_f32(s.r * inv_da + d.r * inv_sa + abs_f32(sa * d.r - da * s.r), 0.0, oa),
                clamp_finite_f32(s.g * inv_da + d.g * inv_sa + abs_f32(sa * d.g - da * s.g), 0.0, oa),
                clamp_finite_f32(s.b * inv_da + d.b * inv_sa + abs_f32(sa * d.b - da * s.b), 0.0, oa),
                oa,
            )
        }
        BlendMode::Exclusion => {
            if sa <= 0.0 {
                return d;
            }
            if da <= 0.0 {
                return s;
            }
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            LinearRgbaF32::new(
                clamp_finite_f32(s.r + d.r - 2.0 * s.r * d.r, 0.0, oa),
                clamp_finite_f32(s.g + d.g - 2.0 * s.g * d.g, 0.0, oa),
                clamp_finite_f32(s.b + d.b - 2.0 * s.b * d.b, 0.0, oa),
                oa,
            )
        }
        BlendMode::Overlay
        | BlendMode::ColorDodge
        | BlendMode::ColorBurn
        | BlendMode::HardLight
        | BlendMode::SoftLight
        | BlendMode::Hue
        | BlendMode::Saturation
        | BlendMode::Color
        | BlendMode::Luminosity => {
            if sa <= 1e-7 {
                return d;
            }
            if da <= 1e-7 {
                return s;
            }
            let inv_saf = 1.0 / sa;
            let inv_daf = 1.0 / da;
            let cs = [
                clamp_finite_f32(s.r * inv_saf, 0.0, 1.0),
                clamp_finite_f32(s.g * inv_saf, 0.0, 1.0),
                clamp_finite_f32(s.b * inv_saf, 0.0, 1.0),
            ];
            let cb = [
                clamp_finite_f32(d.r * inv_daf, 0.0, 1.0),
                clamp_finite_f32(d.g * inv_daf, 0.0, 1.0),
                clamp_finite_f32(d.b * inv_daf, 0.0, 1.0),
            ];
            let b_rgb = eval_w3c_blend_rgb(cb, cs, mode);
            let oa = clamp_finite_f32(sa + da * inv_sa, 0.0, 1.0);
            let sa_da = sa * da;
            let r = clamp_finite_f32(inv_da * s.r + inv_sa * d.r + sa_da * b_rgb[0], 0.0, oa);
            let g = clamp_finite_f32(inv_da * s.g + inv_sa * d.g + sa_da * b_rgb[1], 0.0, oa);
            let b = clamp_finite_f32(inv_da * s.b + inv_sa * d.b + sa_da * b_rgb[2], 0.0, oa);
            LinearRgbaF32::new(r, g, b, oa)
        }
    }
}

#[inline]
pub fn blend_pixel_cov_u16(
    s: LinearRgba16,
    d: LinearRgba16,
    cov: u16,
    mode: BlendMode,
) -> LinearRgba16 {
    if cov == 0 || mode == BlendMode::Dst {
        return d;
    }
    if mode == BlendMode::SrcOver {
        return s.scale_coverage(cov).src_over(d);
    }
    let blended = blend_pixel_u16(s, d, mode);
    if cov == 65535 {
        blended
    } else {
        lerp_rgba16(d, blended, cov)
    }
}

#[inline]
pub fn blend_pixel_cov_f32(
    s: LinearRgbaF32,
    d: LinearRgbaF32,
    cov: u16,
    mode: BlendMode,
) -> LinearRgbaF32 {
    if cov == 0 || mode == BlendMode::Dst {
        return d;
    }
    const INV65535: f32 = 1.0 / 65535.0;
    let cf = (cov as f32) * INV65535;
    if mode == BlendMode::SrcOver {
        if cov == 65535 {
            return s.src_over(d);
        }
        let sc = LinearRgbaF32::new(s.r * cf, s.g * cf, s.b * cf, s.a * cf);
        return sc.src_over(d);
    }
    let blended = blend_pixel_f32(s, d, mode);
    if cov == 65535 {
        blended
    } else {
        lerp_rgba_f32(d, blended, cf)
    }
}

// --- Span & Tile Blitting Helpers (Fast-Path SrcOver + General 27-Mode Dispatch) ---

#[inline]
pub fn fill_solid_span_blend_u16(dst: &mut [LinearRgba16], src: LinearRgba16, mode: BlendMode) {
    match mode {
        BlendMode::SrcOver => fill_solid_span_src_over_u16(dst, src),
        BlendMode::Dst => {}
        BlendMode::Clear => dst.fill(LinearRgba16::TRANSPARENT),
        BlendMode::Src => dst.fill(src),
        _ => {
            for px in dst.iter_mut() {
                *px = blend_pixel_u16(src, *px, mode);
            }
        }
    }
}

#[inline]
pub fn fill_solid_tile_blend_u16(
    tile_buf: &mut TileBuffer16,
    tw: usize,
    th: usize,
    src: LinearRgba16,
    mode: BlendMode,
) {
    if mode == BlendMode::SrcOver {
        fill_solid_tile_src_over_u16(tile_buf, tw, th, src);
        return;
    }
    if mode == BlendMode::Dst {
        return;
    }
    let w = tw.min(TILE_SIZE);
    let h = th.min(TILE_SIZE);
    if w == TILE_SIZE {
        fill_solid_span_blend_u16(&mut tile_buf.pixels[..h * TILE_SIZE], src, mode);
    } else {
        for py in 0..h {
            fill_solid_span_blend_u16(&mut tile_buf.row_mut(py)[..w], src, mode);
        }
    }
}

#[inline]
pub fn fill_cov_span_blend_u16(
    dst: &mut [LinearRgba16],
    cov: &[u16],
    src: LinearRgba16,
    mode: BlendMode,
) {
    match mode {
        BlendMode::SrcOver => fill_cov_span_src_over_u16(dst, cov, src),
        BlendMode::Dst => {}
        _ => {
            let len = dst.len().min(cov.len());
            for (d, &c) in dst[..len].iter_mut().zip(cov[..len].iter()) {
                *d = blend_pixel_cov_u16(src, *d, c, mode);
            }
        }
    }
}

#[inline]
pub fn blend_span_mode_u16(dst: &mut [LinearRgba16], src: &[LinearRgba16], mode: BlendMode) {
    match mode {
        BlendMode::SrcOver => blend_span_src_over_u16(dst, src),
        BlendMode::Dst => {}
        BlendMode::Clear => {
            let len = dst.len().min(src.len());
            dst[..len].fill(LinearRgba16::TRANSPARENT);
        }
        BlendMode::Src => {
            let len = dst.len().min(src.len());
            dst[..len].copy_from_slice(&src[..len]);
        }
        _ => {
            let len = dst.len().min(src.len());
            for (d, &s) in dst[..len].iter_mut().zip(src[..len].iter()) {
                *d = blend_pixel_u16(s, *d, mode);
            }
        }
    }
}

#[inline]
pub fn blend_cov_span_mode_u16(
    dst: &mut [LinearRgba16],
    cov: &[u16],
    src: &[LinearRgba16],
    mode: BlendMode,
) {
    match mode {
        BlendMode::SrcOver => blend_cov_span_src_over_u16(dst, cov, src),
        BlendMode::Dst => {}
        _ => {
            let len = dst.len().min(cov.len()).min(src.len());
            for ((d, &c), &s) in dst[..len]
                .iter_mut()
                .zip(cov[..len].iter())
                .zip(src[..len].iter())
            {
                *d = blend_pixel_cov_u16(s, *d, c, mode);
            }
        }
    }
}

#[inline]
pub fn fill_solid_span_blend_f32(dst: &mut [LinearRgbaF32], src: LinearRgbaF32, mode: BlendMode) {
    match mode {
        BlendMode::SrcOver => fill_solid_span_src_over_f32(dst, src),
        BlendMode::Dst => {}
        BlendMode::Clear => dst.fill(LinearRgbaF32::TRANSPARENT),
        BlendMode::Src => dst.fill(src),
        _ => {
            for px in dst.iter_mut() {
                *px = blend_pixel_f32(src, *px, mode);
            }
        }
    }
}

#[inline]
pub fn fill_solid_tile_blend_f32(
    tile_buf: &mut TileBufferF32,
    tw: usize,
    th: usize,
    src: LinearRgbaF32,
    mode: BlendMode,
) {
    if mode == BlendMode::SrcOver {
        fill_solid_tile_src_over_f32(tile_buf, tw, th, src);
        return;
    }
    if mode == BlendMode::Dst {
        return;
    }
    let w = tw.min(TILE_SIZE);
    let h = th.min(TILE_SIZE);
    if w == TILE_SIZE {
        fill_solid_span_blend_f32(&mut tile_buf.pixels[..h * TILE_SIZE], src, mode);
    } else {
        for py in 0..h {
            fill_solid_span_blend_f32(&mut tile_buf.row_mut(py)[..w], src, mode);
        }
    }
}

#[inline]
pub fn fill_cov_span_blend_f32(
    dst: &mut [LinearRgbaF32],
    cov: &[u16],
    src: LinearRgbaF32,
    mode: BlendMode,
) {
    match mode {
        BlendMode::SrcOver => fill_cov_span_src_over_f32(dst, cov, src),
        BlendMode::Dst => {}
        _ => {
            let len = dst.len().min(cov.len());
            for (d, &c) in dst[..len].iter_mut().zip(cov[..len].iter()) {
                *d = blend_pixel_cov_f32(src, *d, c, mode);
            }
        }
    }
}

#[inline]
pub fn blend_span_mode_f32(dst: &mut [LinearRgbaF32], src: &[LinearRgbaF32], mode: BlendMode) {
    match mode {
        BlendMode::SrcOver => blend_span_src_over_f32(dst, src),
        BlendMode::Dst => {}
        BlendMode::Clear => {
            let len = dst.len().min(src.len());
            dst[..len].fill(LinearRgbaF32::TRANSPARENT);
        }
        BlendMode::Src => {
            let len = dst.len().min(src.len());
            dst[..len].copy_from_slice(&src[..len]);
        }
        _ => {
            let len = dst.len().min(src.len());
            for (d, &s) in dst[..len].iter_mut().zip(src[..len].iter()) {
                *d = blend_pixel_f32(s, *d, mode);
            }
        }
    }
}

#[inline]
pub fn blend_cov_span_mode_f32(
    dst: &mut [LinearRgbaF32],
    cov: &[u16],
    src: &[LinearRgbaF32],
    mode: BlendMode,
) {
    match mode {
        BlendMode::SrcOver => blend_cov_span_src_over_f32(dst, cov, src),
        BlendMode::Dst => {}
        _ => {
            let len = dst.len().min(cov.len()).min(src.len());
            for ((d, &c), &s) in dst[..len]
                .iter_mut()
                .zip(cov[..len].iter())
                .zip(src[..len].iter())
            {
                *d = blend_pixel_cov_f32(s, *d, c, mode);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{FillRule, PathBuilder};
    use crate::math::affine::{Point, Rect};
    use crate::math::color::{Color, ColorSpace};
    use crate::math::dither::DitherMode;
    use crate::paint::{LinearGradient, MeshGradient, MeshPatch, PatternScene, ScenePattern};
    use crate::scene::Context;
    use crate::surface::{PixelFormat, Surface};

    fn premul_f32(r: f32, g: f32, b: f32, a: f32) -> LinearRgbaF32 {
        LinearRgbaF32::new(r * a, g * a, b * a, a)
    }

    #[test]
    fn blend_mode_enum_roundtrip_and_properties() {
        assert_eq!(BlendMode::ALL.len(), 27);
        for (i, &m) in BlendMode::ALL.iter().enumerate() {
            assert_eq!(m as u8, i as u8);
            assert_eq!(BlendMode::from_u8(i as u8), Some(m));
        }
        assert_eq!(BlendMode::from_u8(27), None);
        assert_eq!(BlendMode::from_u8(255), None);
        assert!(BlendMode::Clear.is_porter_duff());
        assert!(BlendMode::Xor.is_porter_duff());
        assert!(!BlendMode::Multiply.is_porter_duff());
        assert!(!BlendMode::Luminosity.is_porter_duff());
    }

    #[test]
    fn exhaustive_corner_case_matrix_all_27_modes_u16_and_f32() {
        let alphas = [0.0f32, 0.25, 0.5, 0.75, 1.0];
        let rgbs = [
            [0.0f32, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.5, 0.0],
            [0.15, 0.65, 0.85],
            [0.5, 0.5, 0.5],
        ];
        let covs = [0u16, 1, 16384, 32768, 49152, 65534, 65535];

        for &mode in &BlendMode::ALL {
            for &sa in &alphas {
                for &da in &alphas {
                    for &sc in &rgbs {
                        for &dc in &rgbs {
                            let sf = premul_f32(sc[0], sc[1], sc[2], sa);
                            let df = premul_f32(dc[0], dc[1], dc[2], da);
                            let s16 = sf.to_linear_rgba16();
                            let d16 = df.to_linear_rgba16();

                            let rf = blend_pixel_f32(sf, df, mode);
                            let r16 = blend_pixel_u16(s16, d16, mode);

                            // Strict premultiplied invariant: 0 <= r,g,b <= a <= 1 (f32) and <= a (u16)
                            assert!(
                                rf.a >= 0.0
                                    && rf.a <= 1.0 + 1e-6
                                    && rf.r >= 0.0
                                    && rf.g >= 0.0
                                    && rf.b >= 0.0
                                    && rf.r <= rf.a + 1e-5
                                    && rf.g <= rf.a + 1e-5
                                    && rf.b <= rf.a + 1e-5,
                                "f32 invariant broken: mode={mode:?} sf={sf:?} df={df:?} rf={rf:?}"
                            );
                            assert!(
                                r16.r <= r16.a && r16.g <= r16.a && r16.b <= r16.a,
                                "u16 invariant broken: mode={mode:?} s16={s16:?} d16={d16:?} r16={r16:?}"
                            );

                            // Tight u16 vs f32 parity across all 27 modes
                            let rf_as_u16 = rf.to_linear_rgba16();
                            assert!(
                                r16.r.abs_diff(rf_as_u16.r) <= 3
                                    && r16.g.abs_diff(rf_as_u16.g) <= 3
                                    && r16.b.abs_diff(rf_as_u16.b) <= 3
                                    && r16.a.abs_diff(rf_as_u16.a) <= 2,
                                "u16/f32 parity drift: mode={mode:?} sf={sf:?} df={df:?} r16={r16:?} rf_u16={rf_as_u16:?}"
                            );
                        }
                    }
                }
            }

            // Coverage interpolation invariant across all 27 modes
            let sf = premul_f32(0.8, 0.3, 0.1, 0.75);
            let df = premul_f32(0.1, 0.6, 0.9, 0.5);
            let s16 = sf.to_linear_rgba16();
            let d16 = df.to_linear_rgba16();
            assert_eq!(blend_pixel_cov_u16(s16, d16, 0, mode), d16);
            assert_eq!(
                blend_pixel_cov_u16(s16, d16, 65535, mode),
                blend_pixel_u16(s16, d16, mode)
            );
            for &cov in &covs {
                let c16 = blend_pixel_cov_u16(s16, d16, cov, mode);
                assert!(c16.r <= c16.a && c16.g <= c16.a && c16.b <= c16.a);
                let cf = blend_pixel_cov_f32(sf, df, cov, mode);
                assert!(
                    cf.r >= 0.0
                        && cf.g >= 0.0
                        && cf.b >= 0.0
                        && cf.r <= cf.a + 1e-5
                        && cf.g <= cf.a + 1e-5
                        && cf.b <= cf.a + 1e-5
                );
            }
        }
    }

    #[test]
    fn porter_duff_12_exact_algebraic_identities() {
        let s = premul_f32(0.85, 0.25, 0.15, 0.6);
        let d = premul_f32(0.10, 0.75, 0.90, 0.8);
        let s16 = s.to_linear_rgba16();
        let d16 = d.to_linear_rgba16();

        assert_eq!(blend_pixel_u16(s16, d16, BlendMode::Clear), LinearRgba16::TRANSPARENT);
        assert_eq!(blend_pixel_u16(s16, d16, BlendMode::Src), s16);
        assert_eq!(blend_pixel_u16(s16, d16, BlendMode::Dst), d16);

        // Exact dualities: SrcOver(s,d)==DstOver(d,s), SrcIn(s,d)==DstIn(d,s),
        // SrcOut(s,d)==DstOut(d,s), SrcAtop(s,d)==DstAtop(d,s), Xor(s,d)==Xor(d,s)
        assert_eq!(
            blend_pixel_u16(s16, d16, BlendMode::SrcOver),
            blend_pixel_u16(d16, s16, BlendMode::DstOver)
        );
        assert_eq!(
            blend_pixel_u16(s16, d16, BlendMode::SrcIn),
            blend_pixel_u16(d16, s16, BlendMode::DstIn)
        );
        assert_eq!(
            blend_pixel_u16(s16, d16, BlendMode::SrcOut),
            blend_pixel_u16(d16, s16, BlendMode::DstOut)
        );
        assert_eq!(
            blend_pixel_u16(s16, d16, BlendMode::SrcAtop),
            blend_pixel_u16(d16, s16, BlendMode::DstAtop)
        );
        assert_eq!(
            blend_pixel_u16(s16, d16, BlendMode::Xor),
            blend_pixel_u16(d16, s16, BlendMode::Xor)
        );

        // Exact alpha preservation: SrcAtop.a == d.a, DstAtop.a == s.a
        assert_eq!(blend_pixel_u16(s16, d16, BlendMode::SrcAtop).a, d16.a);
        assert_eq!(blend_pixel_u16(s16, d16, BlendMode::DstAtop).a, s16.a);

        // Partition identities in f32: SrcIn + SrcOut == Src, DstIn + DstOut == Dst
        let sin = blend_pixel_f32(s, d, BlendMode::SrcIn);
        let sout = blend_pixel_f32(s, d, BlendMode::SrcOut);
        assert!(abs_f32((sin.r + sout.r) - s.r) < 1e-5);
        assert!(abs_f32((sin.a + sout.a) - s.a) < 1e-5);

        let din = blend_pixel_f32(s, d, BlendMode::DstIn);
        let dout = blend_pixel_f32(s, d, BlendMode::DstOut);
        assert!(abs_f32((din.g + dout.g) - d.g) < 1e-5);
        assert!(abs_f32((din.a + dout.a) - d.a) < 1e-5);

        // Xor of two fully opaque colors is fully transparent
        let op1 = LinearRgba16::new(65535, 0, 0, 65535);
        let op2 = LinearRgba16::new(0, 65535, 0, 65535);
        assert_eq!(blend_pixel_u16(op1, op2, BlendMode::Xor), LinearRgba16::TRANSPARENT);
    }

    #[test]
    fn w3c_15_blend_modes_exact_spec_formulas_and_edge_cases() {
        let white = LinearRgbaF32::new(1.0, 1.0, 1.0, 1.0);
        let black = LinearRgbaF32::new(0.0, 0.0, 0.0, 1.0);
        let mid_gray = LinearRgbaF32::new(0.5, 0.5, 0.5, 1.0);
        let c1 = LinearRgbaF32::new(0.8, 0.3, 0.2, 1.0);
        let c2 = LinearRgbaF32::new(0.25, 0.7, 0.9, 1.0);

        // Multiply & Screen
        assert_eq!(blend_pixel_f32(white, c1, BlendMode::Multiply), c1);
        assert_eq!(blend_pixel_f32(black, c1, BlendMode::Multiply), black);
        assert_eq!(blend_pixel_f32(black, c1, BlendMode::Screen), c1);
        assert_eq!(blend_pixel_f32(white, c1, BlendMode::Screen), white);

        // Overlay(cb, cs) == HardLight(cs, cb)
        let ov = blend_pixel_f32(c1, c2, BlendMode::Overlay);
        let hl = blend_pixel_f32(c2, c1, BlendMode::HardLight);
        assert!(
            abs_f32(ov.r - hl.r) < 1e-6 && abs_f32(ov.g - hl.g) < 1e-6 && abs_f32(ov.b - hl.b) < 1e-6
        );
        // HardLight with 0.5 source is identity
        let hl_id = blend_pixel_f32(mid_gray, c1, BlendMode::HardLight);
        assert!(abs_f32(hl_id.r - c1.r) < 1e-6 && abs_f32(hl_id.g - c1.g) < 1e-6);

        // Darken & Lighten
        let dk = blend_pixel_f32(c1, c2, BlendMode::Darken);
        let lt = blend_pixel_f32(c1, c2, BlendMode::Lighten);
        assert!(abs_f32(dk.r - 0.25) < 1e-6 && abs_f32(dk.g - 0.3) < 1e-6 && abs_f32(dk.b - 0.2) < 1e-6);
        assert!(abs_f32(lt.r - 0.8) < 1e-6 && abs_f32(lt.g - 0.7) < 1e-6 && abs_f32(lt.b - 0.9) < 1e-6);

        // ColorDodge W3C §10.1.6 edge cases: (cb=0, cs=1) -> 0, (cb=0.25, cs=0.5) -> 0.5
        assert_eq!(blend_pixel_f32(white, black, BlendMode::ColorDodge), black);
        let cd = blend_pixel_f32(mid_gray, LinearRgbaF32::new(0.25, 0.5, 0.75, 1.0), BlendMode::ColorDodge);
        assert!(abs_f32(cd.r - 0.5) < 1e-6 && abs_f32(cd.g - 1.0) < 1e-6 && abs_f32(cd.b - 1.0) < 1e-6);

        // ColorBurn W3C §10.1.7 edge cases: (cb=1, cs=0) -> 1, (cb=0.75, cs=0.5) -> 0.5
        assert_eq!(blend_pixel_f32(black, white, BlendMode::ColorBurn), white);
        let cb = blend_pixel_f32(mid_gray, LinearRgbaF32::new(0.75, 0.5, 0.25, 1.0), BlendMode::ColorBurn);
        assert!(abs_f32(cb.r - 0.5) < 1e-6 && abs_f32(cb.g - 0.0) < 1e-6 && abs_f32(cb.b - 0.0) < 1e-6);

        // SoftLight W3C §10.1.9: cs=0.5 is identity; verify both cb <= 0.25 and cb > 0.25 with cs = 1.0
        let sl_id = blend_pixel_f32(mid_gray, c1, BlendMode::SoftLight);
        assert!(
            abs_f32(sl_id.r - c1.r) < 1e-6
                && abs_f32(sl_id.g - c1.g) < 1e-6
                && abs_f32(sl_id.b - c1.b) < 1e-6
        );
        // At cb = 0.25, cs = 1.0: D(0.25) = ((4 - 12)*0.25 + 4)*0.25 = 0.5 == sqrt(0.25)!
        let sl_q = blend_pixel_f32(white, LinearRgbaF32::new(0.25, 0.16, 0.64, 1.0), BlendMode::SoftLight);
        assert!(abs_f32(sl_q.r - 0.5) < 1e-6);
        assert!(abs_f32(sl_q.b - 0.8) < 1e-6); // sqrt(0.64) = 0.8

        // Difference & Exclusion
        assert_eq!(blend_pixel_f32(c1, c1, BlendMode::Difference), black);
        let ex_mid = blend_pixel_f32(mid_gray, c1, BlendMode::Exclusion);
        assert!(abs_f32(ex_mid.r - 0.5) < 1e-6 && abs_f32(ex_mid.g - 0.5) < 1e-6);

        // Non-separable HSL modes: luminance & identity invariants
        let lum_c1 = w3c_lum([c1.r, c1.g, c1.b]);
        let lum_c2 = w3c_lum([c2.r, c2.g, c2.b]);

        let hue = blend_pixel_f32(c1, c2, BlendMode::Hue);
        let sat = blend_pixel_f32(c1, c2, BlendMode::Saturation);
        let col = blend_pixel_f32(c1, c2, BlendMode::Color);
        let lum = blend_pixel_f32(c1, c2, BlendMode::Luminosity);

        assert!(abs_f32(w3c_lum([hue.r, hue.g, hue.b]) - lum_c2) < 1e-5);
        assert!(abs_f32(w3c_lum([sat.r, sat.g, sat.b]) - lum_c2) < 1e-5);
        assert!(abs_f32(w3c_lum([col.r, col.g, col.b]) - lum_c2) < 1e-5);
        assert!(abs_f32(w3c_lum([lum.r, lum.g, lum.b]) - lum_c1) < 1e-5);

        for mode in [
            BlendMode::Hue,
            BlendMode::Saturation,
            BlendMode::Color,
            BlendMode::Luminosity,
        ] {
            let same = blend_pixel_f32(c1, c1, mode);
            assert!(
                abs_f32(same.r - c1.r) < 1e-5
                    && abs_f32(same.g - c1.g) < 1e-5
                    && abs_f32(same.b - c1.b) < 1e-5,
                "HSL identity failed for {mode:?}: {same:?} vs {c1:?}"
            );
        }
    }

    #[test]
    fn render_27_cell_visual_blend_mode_matrix_sheet_u16_and_hdr_f32() {
        // 9x3 grid of 32x32 cells = 288x96 covering all 27 blend modes via Context
        let render_sheet = |surf: &mut Surface| {
            let mut ctx = Context::new(surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::TRANSPARENT);

            for (idx, &mode) in BlendMode::ALL.iter().enumerate() {
                let gx = ((idx % 9) * 32) as f32;
                let gy = ((idx / 9) * 32) as f32;

                ctx.save();
                // Backdrop circle (left-biased, semi-transparent teal/blue)
                ctx.set_blend_mode(BlendMode::SrcOver);
                ctx.set_paint(Color::new(0.15, 0.65, 0.90, 0.80));
                let mut pb_dst = PathBuilder::new();
                pb_dst.push_circle(gx + 12.0, gy + 16.0, 10.0);
                ctx.fill(&pb_dst.finish(), FillRule::NonZero);

                // Source circle (right-biased, semi-transparent warm orange) with active blend mode
                ctx.set_blend_mode(mode);
                assert_eq!(ctx.blend_mode(), mode);
                ctx.set_paint(Color::new(0.95, 0.45, 0.10, 0.80));
                let mut pb_src = PathBuilder::new();
                pb_src.push_circle(gx + 20.0, gy + 16.0, 10.0);
                ctx.fill(&pb_src.finish(), FillRule::NonZero);
                ctx.restore();
                assert_eq!(ctx.blend_mode(), BlendMode::SrcOver);
            }
        };

        let mut s_u16 = Surface::new_rgba8(288, 96).unwrap();
        render_sheet(&mut s_u16);

        let mut s_f32 =
            Surface::try_new(288, 96, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        render_sheet(&mut s_f32);

        // Verify key cells at overlap center (gx + 16, gy + 16):
        // Cell 0 (Clear): overlap center must be erased to transparent!
        let clear_px = s_f32.pixel_at_f32(16, 16).unwrap();
        assert!(clear_px.a < 1e-4, "Clear cell not erased: {clear_px:?}");
        // Non-overlapping backdrop part of Clear cell at (6, 16) remains intact!
        let clear_dst = s_f32.pixel_at_f32(6, 16).unwrap();
        assert!(clear_dst.a > 0.75, "Clear cell damaged outside shape: {clear_dst:?}");

        // Cell 2 (Dst): overlap center equals untouched backdrop!
        let dst_px = s_f32.pixel_at_f32(2 * 32 + 16, 16).unwrap();
        let expected_dst = Color::new(0.15, 0.65, 0.90, 0.80).to_linear_f32();
        assert!(abs_f32(dst_px.r - expected_dst.r) < 1e-3 && abs_f32(dst_px.b - expected_dst.b) < 1e-3);

        // Cell 12 (Multiply, row 1 col 3): darker than SrcOver (cell 3) at overlap center
        let src_over_px = s_f32.pixel_at_f32(3 * 32 + 16, 16).unwrap();
        let mult_px = s_f32.pixel_at_f32(3 * 32 + 16, 32 + 16).unwrap();
        assert!(mult_px.r < src_over_px.r && mult_px.g < src_over_px.g);

        // Cell 13 (Screen, row 1 col 4): brighter than Multiply at overlap center
        let screen_px = s_f32.pixel_at_f32(4 * 32 + 16, 32 + 16).unwrap();
        assert!(screen_px.r > mult_px.r && screen_px.g > mult_px.g && screen_px.b > mult_px.b);

        // PNG round-trip of the full 27-cell visual matrix sheet
        #[cfg(feature = "codec-png")]
        {
            let png = crate::codec::png::encode_png(s_u16.as_ref()).unwrap();
            let decoded = crate::codec::png::decode_png(&png).unwrap();
            assert_eq!(decoded.data(), s_u16.data());
        }
    }

    #[test]
    fn context_blend_modes_with_gradients_mesh_scene_pattern_and_hdr() {
        // 1. BlendMode::Multiply with opaque LinearGradient must NOT clear underlying content!
        let mut s = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::GREEN);
            ctx.set_blend_mode(BlendMode::Multiply);
            let grad = LinearGradient::new(Point::new(0.0, 0.0), Point::new(64.0, 0.0))
                .add_stop(0.0, Color::RED)
                .add_stop(1.0, Color::WHITE);
            ctx.set_paint(grad);
            ctx.paint();
        }
        // Left (x=2, t=2.5/64 -> linear g=0.039 -> sRGB ~56; R=0, B=0), Right (WHITE * GREEN = GREEN)
        let left = &s.row(32).unwrap()[2 * 4..2 * 4 + 4];
        let right = &s.row(32).unwrap()[62 * 4..62 * 4 + 4];
        assert!(left[0] == 0 && left[1] < 64 && left[2] == 0, "left={left:?}");
        assert!(right[0] == 0 && right[1] > 240 && right[2] == 0, "right={right:?}");

        // 2. BlendMode::Src with MeshGradient & ScenePattern clears pixels outside pattern to transparent!
        let mut s_mesh = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_mesh);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::RED);
            ctx.set_blend_mode(BlendMode::Src);
            let small_mesh = MeshGradient::new().add_patch(MeshPatch::bilinear(
                Point::new(0.0, 0.0),
                Point::new(24.0, 0.0),
                Point::new(24.0, 24.0),
                Point::new(0.0, 24.0),
                [Color::BLUE; 4],
            ));
            ctx.set_paint(small_mesh);
            ctx.paint();
        }
        // Inside mesh (12, 12): blue; outside mesh in another tile (48, 48): cleared to transparent!
        assert_eq!(&s_mesh.row(12).unwrap()[12 * 4..12 * 4 + 4], &[0, 0, 255, 255]);
        assert_eq!(&s_mesh.row(48).unwrap()[48 * 4..48 * 4 + 4], &[0, 0, 0, 0]);

        let mut s_pat = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_pat);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::RED);
            ctx.set_blend_mode(BlendMode::Src);
            let mut ps = PatternScene::new();
            let mut pb = PathBuilder::new();
            pb.push_rect(Rect::from_xywh(0.0, 0.0, 16.0, 16.0));
            ps.fill(pb.finish(), FillRule::NonZero, Color::GREEN);
            ctx.set_paint(
                ScenePattern::new(ps, Rect::from_xywh(0.0, 0.0, 16.0, 16.0))
                    .with_extend(crate::paint::ExtendMode::Transparent),
            );
            ctx.paint();
        }
        assert_eq!(&s_pat.row(8).unwrap()[8 * 4..8 * 4 + 4], &[0, 255, 0, 255]);
        assert_eq!(&s_pat.row(48).unwrap()[48 * 4..48 * 4 + 4], &[0, 0, 0, 0]);

        // 3. HDR f32 Porter-Duff SrcOver/Src preserves emissive super-white > 1.0
        let hdr_s = LinearRgbaF32::new(3.0, 1.5, 0.5, 0.5);
        let hdr_d = LinearRgbaF32::new(2.0, 0.0, 1.0, 1.0);
        let out = blend_pixel_f32(hdr_s, hdr_d, BlendMode::SrcOver);
        assert!(abs_f32(out.r - 4.0) < 1e-5 && abs_f32(out.g - 1.5) < 1e-5 && abs_f32(out.b - 1.0) < 1e-5);
    }
}
