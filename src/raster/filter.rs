#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::math::affine::IRect;
use crate::math::arena::TILE_SIZE;
use crate::math::color::{Color, LinearRgba16, LinearRgbaF32, unpremultiply_u16};
use crate::math::float::{
    abs_f32, ceil_f32, clamp_finite_f32, exp_f32, floor_f32, floor_f64, round_ties_even_f32,
    sincos_f32, sqrt_f64,
};
use crate::raster::simd::{
    TileBuffer16, TileBufferF32, load_tile_f32, load_tile_u16, store_tile_f32, store_tile_u16,
    surface_uses_f32_pipeline,
};
use crate::surface::Surface;

const MAX_FILTER_SIGMA: f32 = 1024.0;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlurMethod {
    #[default]
    Box3 = 0,
    Iir = 1,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FilterEdgeMode {
    #[default]
    Transparent = 0,
    Clamp = 1,
}

/// 4x5 row-major affine RGBA color matrix (SVG `<feColorMatrix>` order), evaluated in straight-alpha linear light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorMatrix(pub [f32; 20]);

impl Default for ColorMatrix {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl ColorMatrix {
    #[inline]
    pub const fn identity() -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub const fn grayscale() -> Self {
        const LR: f32 = 0.2126;
        const LG: f32 = 0.7152;
        const LB: f32 = 0.0722;
        Self([
            LR, LG, LB, 0.0, 0.0,
            LR, LG, LB, 0.0, 0.0,
            LR, LG, LB, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub fn saturate(s: f32) -> Self {
        let s = if s.is_finite() { s } else { 1.0 };
        let inv = 1.0 - s;
        const LR: f32 = 0.2126;
        const LG: f32 = 0.7152;
        const LB: f32 = 0.0722;
        Self([
            LR * inv + s, LG * inv, LB * inv, 0.0, 0.0,
            LR * inv, LG * inv + s, LB * inv, 0.0, 0.0,
            LR * inv, LG * inv, LB * inv + s, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub fn sepia(amount: f32) -> Self {
        let t = clamp_finite_f32(amount, 0.0, 1.0);
        let u = 1.0 - t;
        Self([
            u + 0.393 * t, 0.769 * t, 0.189 * t, 0.0, 0.0,
            0.349 * t, u + 0.686 * t, 0.168 * t, 0.0, 0.0,
            0.272 * t, 0.534 * t, u + 0.131 * t, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub fn hue_rotate(radians: f32) -> Self {
        let rad = if radians.is_finite() { radians } else { 0.0 };
        let (sin_a, cos_a) = sincos_f32(rad);
        Self([
            0.213 + cos_a * 0.787 - sin_a * 0.213,
            0.715 - cos_a * 0.715 - sin_a * 0.715,
            0.072 - cos_a * 0.072 + sin_a * 0.928,
            0.0,
            0.0,
            0.213 - cos_a * 0.213 + sin_a * 0.143,
            0.715 + cos_a * 0.285 + sin_a * 0.140,
            0.072 - cos_a * 0.072 - sin_a * 0.283,
            0.0,
            0.0,
            0.213 - cos_a * 0.213 - sin_a * 0.787,
            0.715 - cos_a * 0.715 + sin_a * 0.715,
            0.072 + cos_a * 0.928 + sin_a * 0.072,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ])
    }

    #[inline]
    pub fn contrast(c: f32) -> Self {
        let c = if c.is_finite() { c.max(0.0) } else { 1.0 };
        let t = 0.5 * (1.0 - c);
        Self([
            c, 0.0, 0.0, 0.0, t,
            0.0, c, 0.0, 0.0, t,
            0.0, 0.0, c, 0.0, t,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub fn brightness(b: f32) -> Self {
        let b = if b.is_finite() { b.max(0.0) } else { 1.0 };
        Self([
            b, 0.0, 0.0, 0.0, 0.0,
            0.0, b, 0.0, 0.0, 0.0,
            0.0, 0.0, b, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub fn invert(amount: f32) -> Self {
        let t = clamp_finite_f32(amount, 0.0, 1.0);
        let s = 1.0 - 2.0 * t;
        Self([
            s, 0.0, 0.0, 0.0, t,
            0.0, s, 0.0, 0.0, t,
            0.0, 0.0, s, 0.0, t,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ])
    }

    #[inline]
    pub fn opacity(alpha_scale: f32) -> Self {
        let a = clamp_finite_f32(alpha_scale, 0.0, 1.0);
        Self([
            1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, a, 0.0,
        ])
    }

    /// Returns `self * other` (applies `other` first, then `self`).
    pub fn concat(&self, other: &Self) -> Self {
        let a = &self.0;
        let b = &other.0;
        let mut out = [0.0f32; 20];
        for row in 0..4 {
            let r = row * 5;
            for col in 0..4 {
                out[r + col] = a[r] * b[col]
                    + a[r + 1] * b[5 + col]
                    + a[r + 2] * b[10 + col]
                    + a[r + 3] * b[15 + col];
            }
            out[r + 4] = a[r] * b[4]
                + a[r + 1] * b[9]
                + a[r + 2] * b[14]
                + a[r + 3] * b[19]
                + a[r + 4];
        }
        Self(out)
    }

    #[inline]
    pub fn apply_pixel_f32(&self, px: LinearRgbaF32) -> LinearRgbaF32 {
        let m = &self.0;
        if px.a <= 0.0 && m[19] <= 0.0 {
            return LinearRgbaF32::TRANSPARENT;
        }
        let (sr, sg, sb, sa) = if px.a <= 0.0 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let inv_a = 1.0 / px.a;
            (px.r * inv_a, px.g * inv_a, px.b * inv_a, clamp_finite_f32(px.a, 0.0, 1.0))
        };
        let nr = clamp_finite_f32(m[0] * sr + m[1] * sg + m[2] * sb + m[3] * sa + m[4], 0.0, 1.0);
        let ng = clamp_finite_f32(m[5] * sr + m[6] * sg + m[7] * sb + m[8] * sa + m[9], 0.0, 1.0);
        let nb = clamp_finite_f32(
            m[10] * sr + m[11] * sg + m[12] * sb + m[13] * sa + m[14],
            0.0,
            1.0,
        );
        let na = clamp_finite_f32(
            m[15] * sr + m[16] * sg + m[17] * sb + m[18] * sa + m[19],
            0.0,
            1.0,
        );
        LinearRgbaF32::new(nr * na, ng * na, nb * na, na)
    }

    #[inline]
    pub fn apply_pixel_u16(&self, px: LinearRgba16) -> LinearRgba16 {
        let m = &self.0;
        if px.a == 0 && m[19] <= 0.0 {
            return LinearRgba16::TRANSPARENT;
        }
        const INV65535: f32 = 1.0 / 65535.0;
        let (sr, sg, sb, sa) = if px.a == 0 {
            (0.0, 0.0, 0.0, 0.0)
        } else if px.a == 65535 {
            (
                (px.r as f32) * INV65535,
                (px.g as f32) * INV65535,
                (px.b as f32) * INV65535,
                1.0,
            )
        } else {
            (
                (unpremultiply_u16(px.r, px.a) as f32) * INV65535,
                (unpremultiply_u16(px.g, px.a) as f32) * INV65535,
                (unpremultiply_u16(px.b, px.a) as f32) * INV65535,
                (px.a as f32) * INV65535,
            )
        };
        let nr = clamp_finite_f32(m[0] * sr + m[1] * sg + m[2] * sb + m[3] * sa + m[4], 0.0, 1.0);
        let ng = clamp_finite_f32(m[5] * sr + m[6] * sg + m[7] * sb + m[8] * sa + m[9], 0.0, 1.0);
        let nb = clamp_finite_f32(
            m[10] * sr + m[11] * sg + m[12] * sb + m[13] * sa + m[14],
            0.0,
            1.0,
        );
        let na = clamp_finite_f32(
            m[15] * sr + m[16] * sg + m[17] * sb + m[18] * sa + m[19],
            0.0,
            1.0,
        );
        LinearRgbaF32::new(nr * na, ng * na, nb * na, na).to_linear_rgba16()
    }

    pub fn apply_tile_u16(&self, tile: &mut TileBuffer16, tw: usize, th: usize) {
        let w = tw.min(TILE_SIZE);
        let h = th.min(TILE_SIZE);
        for py in 0..h {
            let row = &mut tile.row_mut(py)[..w];
            for px in row.iter_mut() {
                *px = self.apply_pixel_u16(*px);
            }
        }
    }

    pub fn apply_tile_f32(&self, tile: &mut TileBufferF32, tw: usize, th: usize) {
        let w = tw.min(TILE_SIZE);
        let h = th.min(TILE_SIZE);
        for py in 0..h {
            let row = &mut tile.row_mut(py)[..w];
            for px in row.iter_mut() {
                *px = self.apply_pixel_f32(*px);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImageFilter {
    GaussianBlur {
        sigma_x: f32,
        sigma_y: f32,
        method: BlurMethod,
    },
    DropShadow {
        dx: f32,
        dy: f32,
        sigma_x: f32,
        sigma_y: f32,
        color: Color,
        method: BlurMethod,
        shadow_only: bool,
    },
    ColorMatrix(ColorMatrix),
}

impl ImageFilter {
    #[inline]
    pub fn gaussian_blur(sigma_x: f32, sigma_y: f32) -> Self {
        Self::GaussianBlur {
            sigma_x,
            sigma_y,
            method: BlurMethod::Box3,
        }
    }

    #[inline]
    pub fn gaussian_blur_with_method(sigma_x: f32, sigma_y: f32, method: BlurMethod) -> Self {
        Self::GaussianBlur {
            sigma_x,
            sigma_y,
            method,
        }
    }

    #[inline]
    pub fn drop_shadow(dx: f32, dy: f32, sigma_x: f32, sigma_y: f32, color: Color) -> Self {
        Self::DropShadow {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            method: BlurMethod::Box3,
            shadow_only: false,
        }
    }

    #[inline]
    pub fn drop_shadow_only(dx: f32, dy: f32, sigma_x: f32, sigma_y: f32, color: Color) -> Self {
        Self::DropShadow {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            method: BlurMethod::Box3,
            shadow_only: true,
        }
    }

    #[inline]
    pub const fn color_matrix(matrix: ColorMatrix) -> Self {
        Self::ColorMatrix(matrix)
    }

    #[inline]
    pub fn blur_radius(sigma: f32) -> u32 {
        let s = sanitize_sigma(sigma);
        if s <= 0.0 {
            0
        } else {
            ceil_f32(3.0 * s) as u32
        }
    }

    #[inline]
    pub fn halo_padding(&self) -> (u32, u32) {
        match *self {
            Self::GaussianBlur {
                sigma_x, sigma_y, ..
            } => (Self::blur_radius(sigma_x), Self::blur_radius(sigma_y)),
            Self::DropShadow {
                dx,
                dy,
                sigma_x,
                sigma_y,
                ..
            } => {
                let sdx = if dx.is_finite() { abs_f32(dx).min(MAX_FILTER_SIGMA * 4.0) } else { 0.0 };
                let sdy = if dy.is_finite() { abs_f32(dy).min(MAX_FILTER_SIGMA * 4.0) } else { 0.0 };
                (
                    Self::blur_radius(sigma_x) + ceil_f32(sdx) as u32,
                    Self::blur_radius(sigma_y) + ceil_f32(sdy) as u32,
                )
            }
            Self::ColorMatrix(_) => (0, 0),
        }
    }

    #[inline]
    pub fn needs_halo(&self) -> bool {
        let (rx, ry) = self.halo_padding();
        rx > 0 || ry > 0
    }

    pub fn expand_dirty_rect(&self, rect: IRect) -> IRect {
        if rect.is_empty() {
            return IRect::EMPTY;
        }
        match *self {
            Self::GaussianBlur {
                sigma_x, sigma_y, ..
            } => {
                let rx = Self::blur_radius(sigma_x) as i32;
                let ry = Self::blur_radius(sigma_y) as i32;
                IRect::new(
                    rect.min_x.saturating_sub(rx),
                    rect.min_y.saturating_sub(ry),
                    rect.max_x.saturating_add(rx),
                    rect.max_y.saturating_add(ry),
                )
            }
            Self::DropShadow {
                dx,
                dy,
                sigma_x,
                sigma_y,
                shadow_only,
                ..
            } => {
                let rx = Self::blur_radius(sigma_x) as i32;
                let ry = Self::blur_radius(sigma_y) as i32;
                let dx_lo = if dx.is_finite() { floor_f32(dx) as i32 } else { 0 };
                let dx_hi = if dx.is_finite() { ceil_f32(dx) as i32 } else { 0 };
                let dy_lo = if dy.is_finite() { floor_f32(dy) as i32 } else { 0 };
                let dy_hi = if dy.is_finite() { ceil_f32(dy) as i32 } else { 0 };
                let shadow_rect = IRect::new(
                    rect.min_x.saturating_add(dx_lo).saturating_sub(rx),
                    rect.min_y.saturating_add(dy_lo).saturating_sub(ry),
                    rect.max_x.saturating_add(dx_hi).saturating_add(rx),
                    rect.max_y.saturating_add(dy_hi).saturating_add(ry),
                );
                if shadow_only {
                    shadow_rect
                } else {
                    rect.union(shadow_rect)
                }
            }
            Self::ColorMatrix(_) => rect,
        }
    }

    pub fn expanded_tile_rect(&self, tx: usize, ty: usize, surface_w: u32, surface_h: u32) -> IRect {
        let ox = (tx * TILE_SIZE) as i32;
        let oy = (ty * TILE_SIZE) as i32;
        let sw = surface_w as i32;
        let sh = surface_h as i32;
        if ox >= sw || oy >= sh {
            return IRect::EMPTY;
        }
        let tw = (sw - ox).min(TILE_SIZE as i32);
        let th = (sh - oy).min(TILE_SIZE as i32);
        let tile = IRect::new(ox, oy, ox + tw, oy + th);
        let (rx, ry) = self.halo_padding();
        IRect::new(
            (tile.min_x - (rx as i32)).max(0),
            (tile.min_y - (ry as i32)).max(0),
            (tile.max_x + (rx as i32)).min(sw),
            (tile.max_y + (ry as i32)).min(sh),
        )
    }
}

#[inline]
fn sanitize_sigma(sigma: f32) -> f32 {
    if !sigma.is_finite() || sigma <= 0.0 {
        0.0
    } else if sigma > MAX_FILTER_SIGMA {
        MAX_FILTER_SIGMA
    } else {
        sigma
    }
}

/// Exact Kovesi (2010) ideal box widths `[w0, w1, w2]` for a 3-pass sliding box approximation to `sigma`.
#[inline]
pub fn kovesi_box_widths(sigma: f32) -> [usize; 3] {
    let s = sanitize_sigma(sigma) as f64;
    if s <= 0.0 {
        return [1, 1, 1];
    }
    let w_ideal = sqrt_f64(4.0 * s * s + 1.0);
    let mut wl = floor_f64(w_ideal) as usize;
    if (wl & 1) == 0 {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let wu = wl + 2;

    let wf = wl as f64;
    let n = 3.0;
    let m_ideal = (12.0 * s * s - n * wf * wf - 4.0 * n * wf - 3.0 * n) / (-4.0 * wf - 4.0);
    let m = clamp_finite_f32(round_ties_even_f32(m_ideal as f32), 0.0, 3.0) as usize;

    [
        if 0 < m { wl } else { wu },
        if 1 < m { wl } else { wu },
        if 2 < m { wl } else { wu },
    ]
}

#[derive(Debug, Clone, Copy)]
struct YvvCoeffs {
    b_gain: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    m: [[f64; 3]; 3],
}

impl YvvCoeffs {
    fn from_sigma(sigma: f64) -> Self {
        let q = if sigma >= 2.5 {
            0.98711 * sigma - 0.96330
        } else {
            3.97156 - 4.14554 * sqrt_f64((1.0 - 0.26891 * sigma).max(0.0))
        };
        let q2 = q * q;
        let q3 = q2 * q;
        let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
        let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
        let b2 = -(1.4281 * q2 + 1.26661 * q3);
        let b3 = 0.422205 * q3;

        let a1 = b1 / b0;
        let a2 = b2 / b0;
        let a3 = b3 / b0;
        let b_gain = 1.0 - (a1 + a2 + a3);

        // Exact Triggs-Sdika (2006) Eq. (14) 3x3 right-boundary operator for positive feedback coefficients a1, a2, a3.
        let a1_2 = a1 * a1;
        let a2_2 = a2 * a2;
        let a3_2 = a3 * a3;
        let a3_3 = a3_2 * a3;
        let scale =
            1.0 / ((1.0 + a1 - a2 + a3) * (1.0 - a1 - a2 - a3) * (1.0 + a2 + (a1 - a3) * a3));
        let factor = scale * b_gain;

        let m = [
            [
                factor * (-a3 * a1 + 1.0 - a3_2 - a2),
                factor * (a3 + a1) * (a2 + a3 * a1),
                factor * a3 * (a1 + a3 * a2),
            ],
            [
                factor * (a1 + a3 * a2),
                factor * (-(a2 - 1.0) * (a2 + a3 * a1)),
                factor * (-(a3 * a1 + a3_2 + a2 - 1.0) * a3),
            ],
            [
                factor * (a3 * a1 + a2 + a1_2 - a2_2),
                factor * (a1 * a2 + a3 * a2_2 - a1 * a3_2 - a3_3 - a3 * a2 + a3),
                factor * a3 * (a1 + a3 * a2),
            ],
        ];

        Self {
            b_gain,
            a1,
            a2,
            a3,
            m,
        }
    }

    #[inline]
    fn filter_1d_f32(&self, src: &[f32], dst: &mut [f32], work: &mut [f64], edge: FilterEdgeMode) {
        let len = src.len();
        if len == 0 {
            return;
        }
        let b = self.b_gain;
        let a1 = self.a1;
        let a2 = self.a2;
        let a3 = self.a3;

        let w_init = match edge {
            FilterEdgeMode::Transparent => 0.0f64,
            FilterEdgeMode::Clamp => src[0] as f64,
        };
        let mut w1 = w_init;
        let mut w2 = w_init;
        let mut w3 = w_init;

        for i in 0..len {
            let wi = b * (src[i] as f64) + a1 * w1 + a2 * w2 + a3 * w3;
            work[i] = wi;
            w3 = w2;
            w2 = w1;
            w1 = wi;
        }

        let v_plus = match edge {
            FilterEdgeMode::Transparent => 0.0f64,
            FilterEdgeMode::Clamp => src[len - 1] as f64,
        };
        let u0 = work[len - 1] - v_plus;
        let u1 = (if len >= 2 { work[len - 2] } else { w_init }) - v_plus;
        let u2 = (if len >= 3 { work[len - 3] } else { w_init }) - v_plus;

        let m = &self.m;
        let y_nm1 = v_plus + m[0][0] * u0 + m[0][1] * u1 + m[0][2] * u2;
        let y_n = v_plus + m[1][0] * u0 + m[1][1] * u1 + m[1][2] * u2;
        let y_np1 = v_plus + m[2][0] * u0 + m[2][1] * u1 + m[2][2] * u2;

        dst[len - 1] = y_nm1 as f32;
        let mut y1 = y_nm1;
        let mut y2 = y_n;
        let mut y3 = y_np1;

        for i in (0..len - 1).rev() {
            let yi = b * work[i] + a1 * y1 + a2 * y2 + a3 * y3;
            dst[i] = yi as f32;
            y3 = y2;
            y2 = y1;
            y1 = yi;
        }
    }
}

fn small_gaussian_weights(sigma: f64, weights: &mut [f64; 8]) -> usize {
    let r = (ceil_f32((3.0 * sigma) as f32) as usize).min(5);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    weights[0] = 1.0;
    let mut sum = 1.0;
    for (k, slot) in weights.iter_mut().enumerate().take(r + 1).skip(1) {
        let kf = k as f64;
        let w = exp_f32((-(kf * kf) * inv_2s2) as f32) as f64;
        *slot = w;
        sum += 2.0 * w;
    }
    let inv_sum = 1.0 / sum;
    for slot in weights.iter_mut().take(r + 1) {
        *slot *= inv_sum;
    }
    r
}

// Prefix-sum O(1) per-pixel 1D box pass for RGBA u16 (exact, zero cancellation drift, O(len) regardless of width).
fn box_pass_u16_rgba(
    src: &[LinearRgba16],
    dst: &mut [LinearRgba16],
    prefix: &mut Vec<[u64; 4]>,
    width: usize,
    edge: FilterEdgeMode,
) {
    let len = src.len();
    if len == 0 || width <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    prefix.clear();
    prefix.reserve(len + 1);
    prefix.push([0u64; 4]);
    let mut acc = [0u64; 4];
    for p in src {
        acc[0] += p.r as u64;
        acc[1] += p.g as u64;
        acc[2] += p.b as u64;
        acc[3] += p.a as u64;
        prefix.push(acc);
    }

    let r = (width - 1) / 2;
    let w64 = width as u64;
    let half = w64 >> 1;
    let first = [src[0].r as u64, src[0].g as u64, src[0].b as u64, src[0].a as u64];
    let last = [
        src[len - 1].r as u64,
        src[len - 1].g as u64,
        src[len - 1].b as u64,
        src[len - 1].a as u64,
    ];

    for (x, out) in dst.iter_mut().enumerate() {
        let lo = x.saturating_sub(r);
        let hi = (x + r + 1).min(len);
        let mut sr = prefix[hi][0] - prefix[lo][0];
        let mut sg = prefix[hi][1] - prefix[lo][1];
        let mut sb = prefix[hi][2] - prefix[lo][2];
        let mut sa = prefix[hi][3] - prefix[lo][3];

        if edge == FilterEdgeMode::Clamp {
            let lpad = r.saturating_sub(x) as u64;
            let rpad = (x + r + 1).saturating_sub(len) as u64;
            if lpad > 0 {
                sr += lpad * first[0];
                sg += lpad * first[1];
                sb += lpad * first[2];
                sa += lpad * first[3];
            }
            if rpad > 0 {
                sr += rpad * last[0];
                sg += rpad * last[1];
                sb += rpad * last[2];
                sa += rpad * last[3];
            }
        }

        let oa = ((sa + half) / w64).min(65535) as u16;
        let or = ((sr + half) / w64).min(oa as u64) as u16;
        let og = ((sg + half) / w64).min(oa as u64) as u16;
        let ob = ((sb + half) / w64).min(oa as u64) as u16;
        *out = LinearRgba16::new(or, og, ob, oa);
    }
}

fn box_pass_f32_rgba(
    src: &[LinearRgbaF32],
    dst: &mut [LinearRgbaF32],
    prefix: &mut Vec<[f64; 4]>,
    width: usize,
    edge: FilterEdgeMode,
) {
    let len = src.len();
    if len == 0 || width <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    prefix.clear();
    prefix.reserve(len + 1);
    prefix.push([0.0f64; 4]);
    let mut acc = [0.0f64; 4];
    for p in src {
        acc[0] += p.r as f64;
        acc[1] += p.g as f64;
        acc[2] += p.b as f64;
        acc[3] += p.a as f64;
        prefix.push(acc);
    }

    let r = (width - 1) / 2;
    let inv_w = 1.0 / (width as f64);
    let first = [src[0].r as f64, src[0].g as f64, src[0].b as f64, src[0].a as f64];
    let last = [
        src[len - 1].r as f64,
        src[len - 1].g as f64,
        src[len - 1].b as f64,
        src[len - 1].a as f64,
    ];

    for (x, out) in dst.iter_mut().enumerate() {
        let lo = x.saturating_sub(r);
        let hi = (x + r + 1).min(len);
        let mut sr = prefix[hi][0] - prefix[lo][0];
        let mut sg = prefix[hi][1] - prefix[lo][1];
        let mut sb = prefix[hi][2] - prefix[lo][2];
        let mut sa = prefix[hi][3] - prefix[lo][3];

        if edge == FilterEdgeMode::Clamp {
            let lpad = r.saturating_sub(x) as f64;
            let rpad = (x + r + 1).saturating_sub(len) as f64;
            if lpad > 0.0 {
                sr += lpad * first[0];
                sg += lpad * first[1];
                sb += lpad * first[2];
                sa += lpad * first[3];
            }
            if rpad > 0.0 {
                sr += rpad * last[0];
                sg += rpad * last[1];
                sb += rpad * last[2];
                sa += rpad * last[3];
            }
        }

        *out = LinearRgbaF32::new(
            (sr * inv_w) as f32,
            (sg * inv_w) as f32,
            (sb * inv_w) as f32,
            (sa * inv_w) as f32,
        );
    }
}

fn box_pass_u16_alpha(
    src: &[u16],
    dst: &mut [u16],
    prefix: &mut Vec<u64>,
    width: usize,
    edge: FilterEdgeMode,
) {
    let len = src.len();
    if len == 0 || width <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    prefix.clear();
    prefix.reserve(len + 1);
    prefix.push(0u64);
    let mut acc = 0u64;
    for &v in src {
        acc += v as u64;
        prefix.push(acc);
    }

    let r = (width - 1) / 2;
    let w64 = width as u64;
    let half = w64 >> 1;
    let first = src[0] as u64;
    let last = src[len - 1] as u64;

    for (x, out) in dst.iter_mut().enumerate() {
        let lo = x.saturating_sub(r);
        let hi = (x + r + 1).min(len);
        let mut s = prefix[hi] - prefix[lo];
        if edge == FilterEdgeMode::Clamp {
            let lpad = r.saturating_sub(x) as u64;
            let rpad = (x + r + 1).saturating_sub(len) as u64;
            if lpad > 0 {
                s += lpad * first;
            }
            if rpad > 0 {
                s += rpad * last;
            }
        }
        *out = ((s + half) / w64).min(65535) as u16;
    }
}

fn box_pass_f32_alpha(
    src: &[f32],
    dst: &mut [f32],
    prefix: &mut Vec<f64>,
    width: usize,
    edge: FilterEdgeMode,
) {
    let len = src.len();
    if len == 0 || width <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    prefix.clear();
    prefix.reserve(len + 1);
    prefix.push(0.0f64);
    let mut acc = 0.0f64;
    for &v in src {
        acc += v as f64;
        prefix.push(acc);
    }

    let r = (width - 1) / 2;
    let inv_w = 1.0 / (width as f64);
    let first = src[0] as f64;
    let last = src[len - 1] as f64;

    for (x, out) in dst.iter_mut().enumerate() {
        let lo = x.saturating_sub(r);
        let hi = (x + r + 1).min(len);
        let mut s = prefix[hi] - prefix[lo];
        if edge == FilterEdgeMode::Clamp {
            let lpad = r.saturating_sub(x) as f64;
            let rpad = (x + r + 1).saturating_sub(len) as f64;
            if lpad > 0.0 {
                s += lpad * first;
            }
            if rpad > 0.0 {
                s += rpad * last;
            }
        }
        *out = (s * inv_w) as f32;
    }
}

#[derive(Default)]
struct BlurScratch {
    line_u16_a: Vec<LinearRgba16>,
    line_u16_b: Vec<LinearRgba16>,
    line_f32_a: Vec<LinearRgbaF32>,
    line_f32_b: Vec<LinearRgbaF32>,
    alpha_u16_a: Vec<u16>,
    alpha_u16_b: Vec<u16>,
    chan_a: Vec<f32>,
    chan_b: Vec<f32>,
    work64: Vec<f64>,
    prefix_u64x4: Vec<[u64; 4]>,
    prefix_f64x4: Vec<[f64; 4]>,
    prefix_u64: Vec<u64>,
    prefix_f64: Vec<f64>,
    temp_rgba_u16: Vec<LinearRgba16>,
    temp_rgba_f32: Vec<LinearRgbaF32>,
    temp_alpha_u16: Vec<u16>,
    temp_alpha_f32: Vec<f32>,
}

impl BlurScratch {
    fn prepare_len(&mut self, len: usize) {
        if self.line_u16_a.len() < len {
            self.line_u16_a.resize(len, LinearRgba16::TRANSPARENT);
            self.line_u16_b.resize(len, LinearRgba16::TRANSPARENT);
            self.line_f32_a.resize(len, LinearRgbaF32::TRANSPARENT);
            self.line_f32_b.resize(len, LinearRgbaF32::TRANSPARENT);
            self.alpha_u16_a.resize(len, 0);
            self.alpha_u16_b.resize(len, 0);
            self.chan_a.resize(len, 0.0);
            self.chan_b.resize(len, 0.0);
            self.work64.resize(len, 0.0);
        }
    }

    fn blur_1d_u16_rgba(
        &mut self,
        len: usize,
        sigma: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let s = sanitize_sigma(sigma);
        if len == 0 || s <= 0.0 {
            return;
        }
        self.prepare_len(len);

        let exact_threshold = match method {
            BlurMethod::Box3 => 1.5,
            BlurMethod::Iir => 0.5,
        };
        if s < exact_threshold {
            let mut weights = [0.0f64; 8];
            let r = small_gaussian_weights(s as f64, &mut weights);
            for x in 0..len {
                let p0 = self.line_u16_a[x];
                let w0 = weights[0];
                let mut sr = (p0.r as f64) * w0;
                let mut sg = (p0.g as f64) * w0;
                let mut sb = (p0.b as f64) * w0;
                let mut sa = (p0.a as f64) * w0;
                for (k, &wk) in weights.iter().enumerate().take(r + 1).skip(1) {
                    let pl = if x >= k {
                        self.line_u16_a[x - k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.line_u16_a[0]
                    } else {
                        LinearRgba16::TRANSPARENT
                    };
                    let pr = if x + k < len {
                        self.line_u16_a[x + k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.line_u16_a[len - 1]
                    } else {
                        LinearRgba16::TRANSPARENT
                    };
                    sr += ((pl.r as f64) + (pr.r as f64)) * wk;
                    sg += ((pl.g as f64) + (pr.g as f64)) * wk;
                    sb += ((pl.b as f64) + (pr.b as f64)) * wk;
                    sa += ((pl.a as f64) + (pr.a as f64)) * wk;
                }
                let oa = round_ties_even_f32(clamp_finite_f32(sa as f32, 0.0, 65535.0)) as u16;
                let max_c = oa as f32;
                let or = round_ties_even_f32(clamp_finite_f32(sr as f32, 0.0, max_c)) as u16;
                let og = round_ties_even_f32(clamp_finite_f32(sg as f32, 0.0, max_c)) as u16;
                let ob = round_ties_even_f32(clamp_finite_f32(sb as f32, 0.0, max_c)) as u16;
                self.line_u16_b[x] = LinearRgba16::new(or, og, ob, oa);
            }
            self.line_u16_a[..len].copy_from_slice(&self.line_u16_b[..len]);
            return;
        }

        match method {
            BlurMethod::Box3 => {
                let widths = kovesi_box_widths(s);
                box_pass_u16_rgba(
                    &self.line_u16_a[..len],
                    &mut self.line_u16_b[..len],
                    &mut self.prefix_u64x4,
                    widths[0],
                    edge,
                );
                box_pass_u16_rgba(
                    &self.line_u16_b[..len],
                    &mut self.line_u16_a[..len],
                    &mut self.prefix_u64x4,
                    widths[1],
                    edge,
                );
                box_pass_u16_rgba(
                    &self.line_u16_a[..len],
                    &mut self.line_u16_b[..len],
                    &mut self.prefix_u64x4,
                    widths[2],
                    edge,
                );
                self.line_u16_a[..len].copy_from_slice(&self.line_u16_b[..len]);
            }
            BlurMethod::Iir => {
                let yvv = YvvCoeffs::from_sigma(s as f64);
                const INV65535: f32 = 1.0 / 65535.0;
                for ch in 0..4 {
                    for (i, &p) in self.line_u16_a[..len].iter().enumerate() {
                        let v = match ch {
                            0 => p.r,
                            1 => p.g,
                            2 => p.b,
                            _ => p.a,
                        };
                        self.chan_a[i] = (v as f32) * INV65535;
                    }
                    yvv.filter_1d_f32(
                        &self.chan_a[..len],
                        &mut self.chan_b[..len],
                        &mut self.work64[..len],
                        edge,
                    );
                    for i in 0..len {
                        let v = self.chan_b[i];
                        let clamped = if v > 0.0 {
                            if v < 1.0 { v } else { 1.0 }
                        } else {
                            0.0
                        };
                        let q = (clamped * 65535.0 + 0.5) as u16;
                        match ch {
                            0 => self.line_u16_a[i].r = q,
                            1 => self.line_u16_a[i].g = q,
                            2 => self.line_u16_a[i].b = q,
                            _ => self.line_u16_a[i].a = q,
                        }
                    }
                }
                for p in &mut self.line_u16_a[..len] {
                    p.r = p.r.min(p.a);
                    p.g = p.g.min(p.a);
                    p.b = p.b.min(p.a);
                }
            }
        }
    }

    fn blur_1d_f32_rgba(
        &mut self,
        len: usize,
        sigma: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let s = sanitize_sigma(sigma);
        if len == 0 || s <= 0.0 {
            return;
        }
        self.prepare_len(len);

        let exact_threshold = match method {
            BlurMethod::Box3 => 1.5,
            BlurMethod::Iir => 0.5,
        };
        if s < exact_threshold {
            let mut weights = [0.0f64; 8];
            let r = small_gaussian_weights(s as f64, &mut weights);
            for x in 0..len {
                let p0 = self.line_f32_a[x];
                let w0 = weights[0];
                let mut sr = (p0.r as f64) * w0;
                let mut sg = (p0.g as f64) * w0;
                let mut sb = (p0.b as f64) * w0;
                let mut sa = (p0.a as f64) * w0;
                for (k, &wk) in weights.iter().enumerate().take(r + 1).skip(1) {
                    let pl = if x >= k {
                        self.line_f32_a[x - k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.line_f32_a[0]
                    } else {
                        LinearRgbaF32::TRANSPARENT
                    };
                    let pr = if x + k < len {
                        self.line_f32_a[x + k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.line_f32_a[len - 1]
                    } else {
                        LinearRgbaF32::TRANSPARENT
                    };
                    sr += ((pl.r as f64) + (pr.r as f64)) * wk;
                    sg += ((pl.g as f64) + (pr.g as f64)) * wk;
                    sb += ((pl.b as f64) + (pr.b as f64)) * wk;
                    sa += ((pl.a as f64) + (pr.a as f64)) * wk;
                }
                self.line_f32_b[x] = LinearRgbaF32::new(sr as f32, sg as f32, sb as f32, sa as f32);
            }
            self.line_f32_a[..len].copy_from_slice(&self.line_f32_b[..len]);
            return;
        }

        match method {
            BlurMethod::Box3 => {
                let widths = kovesi_box_widths(s);
                box_pass_f32_rgba(
                    &self.line_f32_a[..len],
                    &mut self.line_f32_b[..len],
                    &mut self.prefix_f64x4,
                    widths[0],
                    edge,
                );
                box_pass_f32_rgba(
                    &self.line_f32_b[..len],
                    &mut self.line_f32_a[..len],
                    &mut self.prefix_f64x4,
                    widths[1],
                    edge,
                );
                box_pass_f32_rgba(
                    &self.line_f32_a[..len],
                    &mut self.line_f32_b[..len],
                    &mut self.prefix_f64x4,
                    widths[2],
                    edge,
                );
                self.line_f32_a[..len].copy_from_slice(&self.line_f32_b[..len]);
            }
            BlurMethod::Iir => {
                let yvv = YvvCoeffs::from_sigma(s as f64);
                for ch in 0..4 {
                    for (i, &p) in self.line_f32_a[..len].iter().enumerate() {
                        self.chan_a[i] = match ch {
                            0 => p.r,
                            1 => p.g,
                            2 => p.b,
                            _ => p.a,
                        };
                    }
                    yvv.filter_1d_f32(
                        &self.chan_a[..len],
                        &mut self.chan_b[..len],
                        &mut self.work64[..len],
                        edge,
                    );
                    for i in 0..len {
                        let v = self.chan_b[i].max(0.0);
                        match ch {
                            0 => self.line_f32_a[i].r = v,
                            1 => self.line_f32_a[i].g = v,
                            2 => self.line_f32_a[i].b = v,
                            _ => self.line_f32_a[i].a = clamp_finite_f32(v, 0.0, 1.0),
                        }
                    }
                }
            }
        }
    }

    fn blur_1d_u16_alpha(
        &mut self,
        len: usize,
        sigma: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let s = sanitize_sigma(sigma);
        if len == 0 || s <= 0.0 {
            return;
        }
        self.prepare_len(len);

        let exact_threshold = match method {
            BlurMethod::Box3 => 1.5,
            BlurMethod::Iir => 0.5,
        };
        if s < exact_threshold {
            let mut weights = [0.0f64; 8];
            let r = small_gaussian_weights(s as f64, &mut weights);
            for x in 0..len {
                let mut sa = (self.alpha_u16_a[x] as f64) * weights[0];
                for (k, &wk) in weights.iter().enumerate().take(r + 1).skip(1) {
                    let pl = if x >= k {
                        self.alpha_u16_a[x - k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.alpha_u16_a[0]
                    } else {
                        0
                    };
                    let pr = if x + k < len {
                        self.alpha_u16_a[x + k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.alpha_u16_a[len - 1]
                    } else {
                        0
                    };
                    sa += ((pl as f64) + (pr as f64)) * wk;
                }
                self.alpha_u16_b[x] =
                    round_ties_even_f32(clamp_finite_f32(sa as f32, 0.0, 65535.0)) as u16;
            }
            self.alpha_u16_a[..len].copy_from_slice(&self.alpha_u16_b[..len]);
            return;
        }

        match method {
            BlurMethod::Box3 => {
                let widths = kovesi_box_widths(s);
                box_pass_u16_alpha(
                    &self.alpha_u16_a[..len],
                    &mut self.alpha_u16_b[..len],
                    &mut self.prefix_u64,
                    widths[0],
                    edge,
                );
                box_pass_u16_alpha(
                    &self.alpha_u16_b[..len],
                    &mut self.alpha_u16_a[..len],
                    &mut self.prefix_u64,
                    widths[1],
                    edge,
                );
                box_pass_u16_alpha(
                    &self.alpha_u16_a[..len],
                    &mut self.alpha_u16_b[..len],
                    &mut self.prefix_u64,
                    widths[2],
                    edge,
                );
                self.alpha_u16_a[..len].copy_from_slice(&self.alpha_u16_b[..len]);
            }
            BlurMethod::Iir => {
                let yvv = YvvCoeffs::from_sigma(s as f64);
                const INV65535: f32 = 1.0 / 65535.0;
                for (i, &a) in self.alpha_u16_a[..len].iter().enumerate() {
                    self.chan_a[i] = (a as f32) * INV65535;
                }
                yvv.filter_1d_f32(
                    &self.chan_a[..len],
                    &mut self.chan_b[..len],
                    &mut self.work64[..len],
                    edge,
                );
                for (i, out) in self.alpha_u16_a[..len].iter_mut().enumerate() {
                    let v = self.chan_b[i];
                    let clamped = if v > 0.0 {
                        if v < 1.0 { v } else { 1.0 }
                    } else {
                        0.0
                    };
                    *out = (clamped * 65535.0 + 0.5) as u16;
                }
            }
        }
    }

    fn blur_1d_f32_alpha(
        &mut self,
        len: usize,
        sigma: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let s = sanitize_sigma(sigma);
        if len == 0 || s <= 0.0 {
            return;
        }
        self.prepare_len(len);

        let exact_threshold = match method {
            BlurMethod::Box3 => 1.5,
            BlurMethod::Iir => 0.5,
        };
        if s < exact_threshold {
            let mut weights = [0.0f64; 8];
            let r = small_gaussian_weights(s as f64, &mut weights);
            for x in 0..len {
                let mut sa = (self.chan_a[x] as f64) * weights[0];
                for (k, &wk) in weights.iter().enumerate().take(r + 1).skip(1) {
                    let pl = if x >= k {
                        self.chan_a[x - k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.chan_a[0]
                    } else {
                        0.0
                    };
                    let pr = if x + k < len {
                        self.chan_a[x + k]
                    } else if edge == FilterEdgeMode::Clamp {
                        self.chan_a[len - 1]
                    } else {
                        0.0
                    };
                    sa += ((pl as f64) + (pr as f64)) * wk;
                }
                self.chan_b[x] = sa as f32;
            }
            self.chan_a[..len].copy_from_slice(&self.chan_b[..len]);
            return;
        }

        match method {
            BlurMethod::Box3 => {
                let widths = kovesi_box_widths(s);
                box_pass_f32_alpha(
                    &self.chan_a[..len],
                    &mut self.chan_b[..len],
                    &mut self.prefix_f64,
                    widths[0],
                    edge,
                );
                box_pass_f32_alpha(
                    &self.chan_b[..len],
                    &mut self.chan_a[..len],
                    &mut self.prefix_f64,
                    widths[1],
                    edge,
                );
                box_pass_f32_alpha(
                    &self.chan_a[..len],
                    &mut self.chan_b[..len],
                    &mut self.prefix_f64,
                    widths[2],
                    edge,
                );
                self.chan_a[..len].copy_from_slice(&self.chan_b[..len]);
            }
            BlurMethod::Iir => {
                let yvv = YvvCoeffs::from_sigma(s as f64);
                yvv.filter_1d_f32(
                    &self.chan_a[..len],
                    &mut self.chan_b[..len],
                    &mut self.work64[..len],
                    edge,
                );
                for (dst, &v) in self.chan_a[..len].iter_mut().zip(&self.chan_b[..len]) {
                    *dst = clamp_finite_f32(v, 0.0, 1.0);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn blur_2d_u16_rgba(
        &mut self,
        src: &[LinearRgba16],
        dst: &mut [LinearRgba16],
        width: usize,
        height: usize,
        sigma_x: f32,
        sigma_y: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let n = width * height;
        if n == 0 {
            return;
        }
        let sx = sanitize_sigma(sigma_x);
        let sy = sanitize_sigma(sigma_y);
        if sx <= 0.0 && sy <= 0.0 {
            dst[..n].copy_from_slice(&src[..n]);
            return;
        }

        if self.temp_rgba_u16.len() < n {
            self.temp_rgba_u16.resize(n, LinearRgba16::TRANSPARENT);
        }

        if sx > 0.0 {
            for y in 0..height {
                let off = y * width;
                self.prepare_len(width);
                self.line_u16_a[..width].copy_from_slice(&src[off..off + width]);
                self.blur_1d_u16_rgba(width, sx, method, edge);
                if sy > 0.0 {
                    self.temp_rgba_u16[off..off + width].copy_from_slice(&self.line_u16_a[..width]);
                } else {
                    dst[off..off + width].copy_from_slice(&self.line_u16_a[..width]);
                }
            }
        } else {
            self.temp_rgba_u16[..n].copy_from_slice(&src[..n]);
        }

        if sy > 0.0 {
            self.prepare_len(height);
            for x in 0..width {
                for y in 0..height {
                    self.line_u16_a[y] = self.temp_rgba_u16[y * width + x];
                }
                self.blur_1d_u16_rgba(height, sy, method, edge);
                for y in 0..height {
                    dst[y * width + x] = self.line_u16_a[y];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn blur_2d_f32_rgba(
        &mut self,
        src: &[LinearRgbaF32],
        dst: &mut [LinearRgbaF32],
        width: usize,
        height: usize,
        sigma_x: f32,
        sigma_y: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let n = width * height;
        if n == 0 {
            return;
        }
        let sx = sanitize_sigma(sigma_x);
        let sy = sanitize_sigma(sigma_y);
        if sx <= 0.0 && sy <= 0.0 {
            dst[..n].copy_from_slice(&src[..n]);
            return;
        }

        if self.temp_rgba_f32.len() < n {
            self.temp_rgba_f32.resize(n, LinearRgbaF32::TRANSPARENT);
        }

        if sx > 0.0 {
            for y in 0..height {
                let off = y * width;
                self.prepare_len(width);
                self.line_f32_a[..width].copy_from_slice(&src[off..off + width]);
                self.blur_1d_f32_rgba(width, sx, method, edge);
                if sy > 0.0 {
                    self.temp_rgba_f32[off..off + width].copy_from_slice(&self.line_f32_a[..width]);
                } else {
                    dst[off..off + width].copy_from_slice(&self.line_f32_a[..width]);
                }
            }
        } else {
            self.temp_rgba_f32[..n].copy_from_slice(&src[..n]);
        }

        if sy > 0.0 {
            self.prepare_len(height);
            for x in 0..width {
                for y in 0..height {
                    self.line_f32_a[y] = self.temp_rgba_f32[y * width + x];
                }
                self.blur_1d_f32_rgba(height, sy, method, edge);
                for y in 0..height {
                    dst[y * width + x] = self.line_f32_a[y];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn blur_2d_u16_alpha(
        &mut self,
        buf: &mut [u16],
        width: usize,
        height: usize,
        sigma_x: f32,
        sigma_y: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let sx = sanitize_sigma(sigma_x);
        let sy = sanitize_sigma(sigma_y);
        if width == 0 || height == 0 || (sx <= 0.0 && sy <= 0.0) {
            return;
        }
        if sx > 0.0 {
            self.prepare_len(width);
            for y in 0..height {
                let off = y * width;
                self.alpha_u16_a[..width].copy_from_slice(&buf[off..off + width]);
                self.blur_1d_u16_alpha(width, sx, method, edge);
                buf[off..off + width].copy_from_slice(&self.alpha_u16_a[..width]);
            }
        }
        if sy > 0.0 {
            self.prepare_len(height);
            for x in 0..width {
                for y in 0..height {
                    self.alpha_u16_a[y] = buf[y * width + x];
                }
                self.blur_1d_u16_alpha(height, sy, method, edge);
                for y in 0..height {
                    buf[y * width + x] = self.alpha_u16_a[y];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn blur_2d_f32_alpha(
        &mut self,
        buf: &mut [f32],
        width: usize,
        height: usize,
        sigma_x: f32,
        sigma_y: f32,
        method: BlurMethod,
        edge: FilterEdgeMode,
    ) {
        let sx = sanitize_sigma(sigma_x);
        let sy = sanitize_sigma(sigma_y);
        if width == 0 || height == 0 || (sx <= 0.0 && sy <= 0.0) {
            return;
        }
        if sx > 0.0 {
            self.prepare_len(width);
            for y in 0..height {
                let off = y * width;
                self.chan_a[..width].copy_from_slice(&buf[off..off + width]);
                self.blur_1d_f32_alpha(width, sx, method, edge);
                buf[off..off + width].copy_from_slice(&self.chan_a[..width]);
            }
        }
        if sy > 0.0 {
            self.prepare_len(height);
            for x in 0..width {
                for y in 0..height {
                    self.chan_a[y] = buf[y * width + x];
                }
                self.blur_1d_f32_alpha(height, sy, method, edge);
                for y in 0..height {
                    buf[y * width + x] = self.chan_a[y];
                }
            }
        }
    }
}

#[inline]
fn sample_alpha_shifted_u16(src: &[LinearRgba16], w: usize, h: usize, sx: f32, sy: f32) -> u16 {
    let x0f = floor_f32(sx);
    let y0f = floor_f32(sy);
    let fx = sx - x0f;
    let fy = sy - y0f;
    let x0 = x0f as isize;
    let y0 = y0f as isize;

    let get = |x: isize, y: isize| -> f32 {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            src[(y as usize) * w + (x as usize)].a as f32
        } else {
            0.0
        }
    };

    if fx == 0.0 && fy == 0.0 {
        return get(x0, y0) as u16;
    }
    let a00 = get(x0, y0);
    let a10 = get(x0 + 1, y0);
    let a01 = get(x0, y0 + 1);
    let a11 = get(x0 + 1, y0 + 1);
    let top = a00 + (a10 - a00) * fx;
    let bot = a01 + (a11 - a01) * fx;
    let val = top + (bot - top) * fy;
    round_ties_even_f32(clamp_finite_f32(val, 0.0, 65535.0)) as u16
}

#[inline]
fn sample_alpha_shifted_f32(src: &[LinearRgbaF32], w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    let x0f = floor_f32(sx);
    let y0f = floor_f32(sy);
    let fx = sx - x0f;
    let fy = sy - y0f;
    let x0 = x0f as isize;
    let y0 = y0f as isize;

    let get = |x: isize, y: isize| -> f32 {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            src[(y as usize) * w + (x as usize)].a
        } else {
            0.0
        }
    };

    if fx == 0.0 && fy == 0.0 {
        return get(x0, y0);
    }
    let a00 = get(x0, y0);
    let a10 = get(x0 + 1, y0);
    let a01 = get(x0, y0 + 1);
    let a11 = get(x0 + 1, y0 + 1);
    let top = a00 + (a10 - a00) * fx;
    let bot = a01 + (a11 - a01) * fx;
    top + (bot - top) * fy
}

pub fn apply_filter_u16(
    src: &[LinearRgba16],
    dst: &mut [LinearRgba16],
    width: usize,
    height: usize,
    filter: ImageFilter,
    edge: FilterEdgeMode,
) {
    let n = width * height;
    if n == 0 || src.len() < n || dst.len() < n {
        return;
    }
    let mut scratch = BlurScratch::default();
    match filter {
        ImageFilter::GaussianBlur {
            sigma_x,
            sigma_y,
            method,
        } => {
            scratch.blur_2d_u16_rgba(src, dst, width, height, sigma_x, sigma_y, method, edge);
        }
        ImageFilter::DropShadow {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            method,
            shadow_only,
        } => {
            let sdx = if dx.is_finite() { dx } else { 0.0 };
            let sdy = if dy.is_finite() { dy } else { 0.0 };
            scratch.temp_alpha_u16.resize(n, 0);
            for y in 0..height {
                let sy = (y as f32) - sdy;
                let off = y * width;
                for x in 0..width {
                    scratch.temp_alpha_u16[off + x] =
                        sample_alpha_shifted_u16(src, width, height, (x as f32) - sdx, sy);
                }
            }
            let mut alpha_buf = core::mem::take(&mut scratch.temp_alpha_u16);
            scratch.blur_2d_u16_alpha(
                &mut alpha_buf[..n],
                width,
                height,
                sigma_x,
                sigma_y,
                method,
                FilterEdgeMode::Transparent,
            );
            let sc = color.to_linear_rgba16();
            for i in 0..n {
                let shadow = sc.scale_coverage(alpha_buf[i]);
                dst[i] = if shadow_only {
                    shadow
                } else {
                    src[i].src_over(shadow)
                };
            }
        }
        ImageFilter::ColorMatrix(cm) => {
            for i in 0..n {
                dst[i] = cm.apply_pixel_u16(src[i]);
            }
        }
    }
}

pub fn apply_filter_f32(
    src: &[LinearRgbaF32],
    dst: &mut [LinearRgbaF32],
    width: usize,
    height: usize,
    filter: ImageFilter,
    edge: FilterEdgeMode,
) {
    let n = width * height;
    if n == 0 || src.len() < n || dst.len() < n {
        return;
    }
    let mut scratch = BlurScratch::default();
    match filter {
        ImageFilter::GaussianBlur {
            sigma_x,
            sigma_y,
            method,
        } => {
            scratch.blur_2d_f32_rgba(src, dst, width, height, sigma_x, sigma_y, method, edge);
        }
        ImageFilter::DropShadow {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            method,
            shadow_only,
        } => {
            let sdx = if dx.is_finite() { dx } else { 0.0 };
            let sdy = if dy.is_finite() { dy } else { 0.0 };
            scratch.temp_alpha_f32.resize(n, 0.0);
            for y in 0..height {
                let sy = (y as f32) - sdy;
                let off = y * width;
                for x in 0..width {
                    scratch.temp_alpha_f32[off + x] =
                        sample_alpha_shifted_f32(src, width, height, (x as f32) - sdx, sy);
                }
            }
            let mut alpha_buf = core::mem::take(&mut scratch.temp_alpha_f32);
            scratch.blur_2d_f32_alpha(
                &mut alpha_buf[..n],
                width,
                height,
                sigma_x,
                sigma_y,
                method,
                FilterEdgeMode::Transparent,
            );
            let sc = color.to_linear_f32();
            for i in 0..n {
                let ba = alpha_buf[i];
                let shadow = LinearRgbaF32::new(sc.r * ba, sc.g * ba, sc.b * ba, sc.a * ba);
                dst[i] = if shadow_only {
                    shadow
                } else {
                    src[i].src_over(shadow)
                };
            }
        }
        ImageFilter::ColorMatrix(cm) => {
            for i in 0..n {
                dst[i] = cm.apply_pixel_f32(src[i]);
            }
        }
    }
}

pub fn apply_filter_surface(surface: &mut Surface, filter: ImageFilter, edge: FilterEdgeMode) {
    let w = surface.width() as usize;
    let h = surface.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let use_f32 = surface_uses_f32_pipeline(surface.format(), surface.color_space());
    let dither = crate::math::dither::DitherMode::None;

    if use_f32 {
        let mut src = vec![LinearRgbaF32::TRANSPARENT; w * h];
        let mut tile = TileBufferF32::new();
        for ty in 0..tiles_y {
            let oy = ty * TILE_SIZE;
            let th = (h - oy).min(TILE_SIZE);
            for tx in 0..tiles_x {
                let ox = tx * TILE_SIZE;
                let tw = (w - ox).min(TILE_SIZE);
                load_tile_f32(surface.as_ref(), tx, ty, &mut tile);
                for py in 0..th {
                    src[(oy + py) * w + ox..(oy + py) * w + ox + tw]
                        .copy_from_slice(&tile.row(py)[..tw]);
                }
            }
        }
        let mut dst = vec![LinearRgbaF32::TRANSPARENT; w * h];
        apply_filter_f32(&src, &mut dst, w, h, filter, edge);
        let mut dst_mut = surface.as_mut();
        for ty in 0..tiles_y {
            let oy = ty * TILE_SIZE;
            let th = (h - oy).min(TILE_SIZE);
            for tx in 0..tiles_x {
                let ox = tx * TILE_SIZE;
                let tw = (w - ox).min(TILE_SIZE);
                for py in 0..th {
                    tile.row_mut(py)[..tw]
                        .copy_from_slice(&dst[(oy + py) * w + ox..(oy + py) * w + ox + tw]);
                }
                store_tile_f32(&tile, &mut dst_mut, tx, ty, dither);
            }
        }
    } else {
        let mut src = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut tile = TileBuffer16::new();
        for ty in 0..tiles_y {
            let oy = ty * TILE_SIZE;
            let th = (h - oy).min(TILE_SIZE);
            for tx in 0..tiles_x {
                let ox = tx * TILE_SIZE;
                let tw = (w - ox).min(TILE_SIZE);
                load_tile_u16(surface.as_ref(), tx, ty, &mut tile);
                for py in 0..th {
                    src[(oy + py) * w + ox..(oy + py) * w + ox + tw]
                        .copy_from_slice(&tile.row(py)[..tw]);
                }
            }
        }
        let mut dst = vec![LinearRgba16::TRANSPARENT; w * h];
        apply_filter_u16(&src, &mut dst, w, h, filter, edge);
        let mut dst_mut = surface.as_mut();
        for ty in 0..tiles_y {
            let oy = ty * TILE_SIZE;
            let th = (h - oy).min(TILE_SIZE);
            for tx in 0..tiles_x {
                let ox = tx * TILE_SIZE;
                let tw = (w - ox).min(TILE_SIZE);
                for py in 0..th {
                    tile.row_mut(py)[..tw]
                        .copy_from_slice(&dst[(oy + py) * w + ox..(oy + py) * w + ox + tw]);
                }
                store_tile_u16(&tile, &mut dst_mut, tx, ty, dither);
            }
        }
    }
}

/// Reusable scratch buffers for `32x32` tile-halo filtering.
#[derive(Default)]
pub struct TileHaloScratch16 {
    halo_src: Vec<LinearRgba16>,
    halo_dst: Vec<LinearRgba16>,
    halo_alpha: Vec<u16>,
    blur: BlurScratch,
}

impl TileHaloScratch16 {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Reusable scratch buffers for `32x32` tile-halo `f32` HDR filtering.
#[derive(Default)]
pub struct TileHaloScratchF32 {
    halo_src: Vec<LinearRgbaF32>,
    halo_dst: Vec<LinearRgbaF32>,
    halo_alpha: Vec<f32>,
    blur: BlurScratch,
}

impl TileHaloScratchF32 {
    pub fn new() -> Self {
        Self::default()
    }
}

#[inline]
fn halo_pad_for_blur(sigma: f32, method: BlurMethod) -> usize {
    let base = ImageFilter::blur_radius(sigma) as usize;
    let s = sanitize_sigma(sigma);
    match method {
        BlurMethod::Box3 if s >= 1.5 => {
            let w = kovesi_box_widths(s);
            let box_reach = (w[0] - 1) / 2 + (w[1] - 1) / 2 + (w[2] - 1) / 2;
            base.max(box_reach)
        }
        BlurMethod::Iir if s > 0.0 => base.max(ceil_f32(5.5 * s) as usize),
        _ => base,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn filter_tile_with_halo_u16(
    src: &[LinearRgba16],
    src_w: usize,
    src_h: usize,
    tx: usize,
    ty: usize,
    filter: ImageFilter,
    edge: FilterEdgeMode,
    scratch: &mut TileHaloScratch16,
    out_tile: &mut TileBuffer16,
) {
    let ox = tx * TILE_SIZE;
    let oy = ty * TILE_SIZE;
    if ox >= src_w || oy >= src_h {
        return;
    }
    let tw = (src_w - ox).min(TILE_SIZE);
    let th = (src_h - oy).min(TILE_SIZE);

    match filter {
        ImageFilter::GaussianBlur {
            sigma_x,
            sigma_y,
            method,
        } => {
            let rx = halo_pad_for_blur(sigma_x, method);
            let ry = halo_pad_for_blur(sigma_y, method);
            let hx0 = ox.saturating_sub(rx);
            let hy0 = oy.saturating_sub(ry);
            let hx1 = (ox + tw + rx).min(src_w);
            let hy1 = (oy + th + ry).min(src_h);
            let hw = hx1 - hx0;
            let hh = hy1 - hy0;
            let hn = hw * hh;
            let off_x = ox - hx0;
            let off_y = oy - hy0;
            scratch.halo_src.resize(hn, LinearRgba16::TRANSPARENT);
            scratch.halo_dst.resize(hn, LinearRgba16::TRANSPARENT);
            for hy in 0..hh {
                let s_off = (hy0 + hy) * src_w + hx0;
                scratch.halo_src[hy * hw..hy * hw + hw]
                    .copy_from_slice(&src[s_off..s_off + hw]);
            }
            scratch.blur.blur_2d_u16_rgba(
                &scratch.halo_src[..hn],
                &mut scratch.halo_dst[..hn],
                hw,
                hh,
                sigma_x,
                sigma_y,
                method,
                edge,
            );
            for py in 0..th {
                let src_off = (off_y + py) * hw + off_x;
                out_tile.row_mut(py)[..tw]
                    .copy_from_slice(&scratch.halo_dst[src_off..src_off + tw]);
            }
        }
        ImageFilter::DropShadow {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            method,
            shadow_only,
        } => {
            let rx = halo_pad_for_blur(sigma_x, method);
            let ry = halo_pad_for_blur(sigma_y, method);
            let sdx = if dx.is_finite() { dx } else { 0.0 };
            let sdy = if dy.is_finite() { dy } else { 0.0 };
            let hx0 = ox.saturating_sub(rx);
            let hy0 = oy.saturating_sub(ry);
            let hx1 = (ox + tw + rx).min(src_w);
            let hy1 = (oy + th + ry).min(src_h);
            let hw = hx1 - hx0;
            let hh = hy1 - hy0;
            let hn = hw * hh;
            let off_x = ox - hx0;
            let off_y = oy - hy0;
            scratch.halo_alpha.resize(hn, 0);
            for hy in 0..hh {
                let gy = hy0 + hy;
                let row_off = hy * hw;
                for hx in 0..hw {
                    let gx = hx0 + hx;
                    scratch.halo_alpha[row_off + hx] =
                        sample_alpha_shifted_u16(src, src_w, src_h, (gx as f32) - sdx, (gy as f32) - sdy);
                }
            }
            scratch.blur.blur_2d_u16_alpha(
                &mut scratch.halo_alpha[..hn],
                hw,
                hh,
                sigma_x,
                sigma_y,
                method,
                FilterEdgeMode::Transparent,
            );
            let sc = color.to_linear_rgba16();
            for py in 0..th {
                let a_off = (off_y + py) * hw + off_x;
                let s_off = (oy + py) * src_w + ox;
                let dst_row = &mut out_tile.row_mut(py)[..tw];
                for px in 0..tw {
                    let shadow = sc.scale_coverage(scratch.halo_alpha[a_off + px]);
                    dst_row[px] = if shadow_only {
                        shadow
                    } else {
                        src[s_off + px].src_over(shadow)
                    };
                }
            }
        }
        ImageFilter::ColorMatrix(cm) => {
            for py in 0..th {
                let s_off = (oy + py) * src_w + ox;
                let dst_row = &mut out_tile.row_mut(py)[..tw];
                for px in 0..tw {
                    dst_row[px] = cm.apply_pixel_u16(src[s_off + px]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn filter_tile_with_halo_f32(
    src: &[LinearRgbaF32],
    src_w: usize,
    src_h: usize,
    tx: usize,
    ty: usize,
    filter: ImageFilter,
    edge: FilterEdgeMode,
    scratch: &mut TileHaloScratchF32,
    out_tile: &mut TileBufferF32,
) {
    let ox = tx * TILE_SIZE;
    let oy = ty * TILE_SIZE;
    if ox >= src_w || oy >= src_h {
        return;
    }
    let tw = (src_w - ox).min(TILE_SIZE);
    let th = (src_h - oy).min(TILE_SIZE);

    match filter {
        ImageFilter::GaussianBlur {
            sigma_x,
            sigma_y,
            method,
        } => {
            let rx = halo_pad_for_blur(sigma_x, method);
            let ry = halo_pad_for_blur(sigma_y, method);
            let hx0 = ox.saturating_sub(rx);
            let hy0 = oy.saturating_sub(ry);
            let hx1 = (ox + tw + rx).min(src_w);
            let hy1 = (oy + th + ry).min(src_h);
            let hw = hx1 - hx0;
            let hh = hy1 - hy0;
            let hn = hw * hh;
            let off_x = ox - hx0;
            let off_y = oy - hy0;
            scratch.halo_src.resize(hn, LinearRgbaF32::TRANSPARENT);
            scratch.halo_dst.resize(hn, LinearRgbaF32::TRANSPARENT);
            for hy in 0..hh {
                let s_off = (hy0 + hy) * src_w + hx0;
                scratch.halo_src[hy * hw..hy * hw + hw]
                    .copy_from_slice(&src[s_off..s_off + hw]);
            }
            scratch.blur.blur_2d_f32_rgba(
                &scratch.halo_src[..hn],
                &mut scratch.halo_dst[..hn],
                hw,
                hh,
                sigma_x,
                sigma_y,
                method,
                edge,
            );
            for py in 0..th {
                let src_off = (off_y + py) * hw + off_x;
                out_tile.row_mut(py)[..tw]
                    .copy_from_slice(&scratch.halo_dst[src_off..src_off + tw]);
            }
        }
        ImageFilter::DropShadow {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            method,
            shadow_only,
        } => {
            let rx = halo_pad_for_blur(sigma_x, method);
            let ry = halo_pad_for_blur(sigma_y, method);
            let sdx = if dx.is_finite() { dx } else { 0.0 };
            let sdy = if dy.is_finite() { dy } else { 0.0 };
            let hx0 = ox.saturating_sub(rx);
            let hy0 = oy.saturating_sub(ry);
            let hx1 = (ox + tw + rx).min(src_w);
            let hy1 = (oy + th + ry).min(src_h);
            let hw = hx1 - hx0;
            let hh = hy1 - hy0;
            let hn = hw * hh;
            let off_x = ox - hx0;
            let off_y = oy - hy0;
            scratch.halo_alpha.resize(hn, 0.0);
            for hy in 0..hh {
                let gy = hy0 + hy;
                let row_off = hy * hw;
                for hx in 0..hw {
                    let gx = hx0 + hx;
                    scratch.halo_alpha[row_off + hx] =
                        sample_alpha_shifted_f32(src, src_w, src_h, (gx as f32) - sdx, (gy as f32) - sdy);
                }
            }
            scratch.blur.blur_2d_f32_alpha(
                &mut scratch.halo_alpha[..hn],
                hw,
                hh,
                sigma_x,
                sigma_y,
                method,
                FilterEdgeMode::Transparent,
            );
            let sc = color.to_linear_f32();
            for py in 0..th {
                let a_off = (off_y + py) * hw + off_x;
                let s_off = (oy + py) * src_w + ox;
                let dst_row = &mut out_tile.row_mut(py)[..tw];
                for px in 0..tw {
                    let ba = scratch.halo_alpha[a_off + px];
                    let shadow = LinearRgbaF32::new(sc.r * ba, sc.g * ba, sc.b * ba, sc.a * ba);
                    dst_row[px] = if shadow_only {
                        shadow
                    } else {
                        src[s_off + px].src_over(shadow)
                    };
                }
            }
        }
        ImageFilter::ColorMatrix(cm) => {
            for py in 0..th {
                let s_off = (oy + py) * src_w + ox;
                let dst_row = &mut out_tile.row_mut(py)[..tw];
                for px in 0..tw {
                    dst_row[px] = cm.apply_pixel_f32(src[s_off + px]);
                }
            }
        }
    }
}

pub fn apply_filter_tiled_u16(
    src: &[LinearRgba16],
    dst: &mut [LinearRgba16],
    width: usize,
    height: usize,
    filter: ImageFilter,
    edge: FilterEdgeMode,
) {
    let n = width * height;
    if n == 0 || src.len() < n || dst.len() < n {
        return;
    }
    let tiles_x = width.div_ceil(TILE_SIZE);
    let tiles_y = height.div_ceil(TILE_SIZE);
    let mut scratch = TileHaloScratch16::new();
    let mut tile = TileBuffer16::new();
    for ty in 0..tiles_y {
        let oy = ty * TILE_SIZE;
        let th = (height - oy).min(TILE_SIZE);
        for tx in 0..tiles_x {
            let ox = tx * TILE_SIZE;
            let tw = (width - ox).min(TILE_SIZE);
            filter_tile_with_halo_u16(
                src,
                width,
                height,
                tx,
                ty,
                filter,
                edge,
                &mut scratch,
                &mut tile,
            );
            for py in 0..th {
                dst[(oy + py) * width + ox..(oy + py) * width + ox + tw]
                    .copy_from_slice(&tile.row(py)[..tw]);
            }
        }
    }
}

pub fn apply_filter_tiled_f32(
    src: &[LinearRgbaF32],
    dst: &mut [LinearRgbaF32],
    width: usize,
    height: usize,
    filter: ImageFilter,
    edge: FilterEdgeMode,
) {
    let n = width * height;
    if n == 0 || src.len() < n || dst.len() < n {
        return;
    }
    let tiles_x = width.div_ceil(TILE_SIZE);
    let tiles_y = height.div_ceil(TILE_SIZE);
    let mut scratch = TileHaloScratchF32::new();
    let mut tile = TileBufferF32::new();
    for ty in 0..tiles_y {
        let oy = ty * TILE_SIZE;
        let th = (height - oy).min(TILE_SIZE);
        for tx in 0..tiles_x {
            let ox = tx * TILE_SIZE;
            let tw = (width - ox).min(TILE_SIZE);
            filter_tile_with_halo_f32(
                src,
                width,
                height,
                tx,
                ty,
                filter,
                edge,
                &mut scratch,
                &mut tile,
            );
            for py in 0..th {
                dst[(oy + py) * width + ox..(oy + py) * width + ox + tw]
                    .copy_from_slice(&tile.row(py)[..tw]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::TAU;
    use crate::geom::{FillRule, PathBuilder};
    use crate::math::affine::Rect;
    use crate::math::color::ColorSpace;
    use crate::math::dither::DitherMode;
    use crate::math::float::{exp_f32, sqrt_f32};
    use crate::paint::blend::BlendMode;
    use crate::raster::clip::LayerParams;
    use crate::scene::Context;
    use crate::surface::PixelFormat;

    #[test]
    fn gaussian_impulse_response_and_energy_conservation_box3_and_iir() {
        let w = 128usize;
        let h = 128usize;
        let cx = 64usize;
        let cy = 64usize;

        for &method in &[BlurMethod::Box3, BlurMethod::Iir] {
            for &sigma in &[0.8f32, 4.0f32, 10.0f32] {
                let mut src = vec![LinearRgbaF32::TRANSPARENT; w * h];
                src[cy * w + cx] = LinearRgbaF32::new(1.0, 1.0, 1.0, 1.0);
                let mut dst = vec![LinearRgbaF32::TRANSPARENT; w * h];
                apply_filter_f32(
                    &src,
                    &mut dst,
                    w,
                    h,
                    ImageFilter::gaussian_blur_with_method(sigma, sigma, method),
                    FilterEdgeMode::Transparent,
                );

                let mut energy = 0.0f64;
                for &p in &dst {
                    energy += p.a as f64;
                    assert!(p.r >= 0.0 && p.r <= p.a + 1e-6);
                    assert!(p.g >= 0.0 && p.g <= p.a + 1e-6);
                    assert!(p.b >= 0.0 && p.b <= p.a + 1e-6);
                }
                assert!(
                    (energy - 1.0).abs() < 0.001,
                    "method={method:?} sigma={sigma} energy={energy}"
                );

                // Symmetry across center axes
                for d in 1..20usize {
                    let l = dst[cy * w + (cx - d)].a;
                    let r = dst[cy * w + (cx + d)].a;
                    let u = dst[(cy - d) * w + cx].a;
                    let dn = dst[(cy + d) * w + cx].a;
                    assert!(abs_f32(l - r) < 1e-5, "horiz asymmetry at d={d}: {l} vs {r}");
                    assert!(abs_f32(u - dn) < 1e-5, "vert asymmetry at d={d}: {u} vs {dn}");
                }

                // Compare against analytical 2D Gaussian (peak and radial falloff)
                let norm = 1.0 / (core::f32::consts::TAU * sigma * sigma);
                let peak = dst[cy * w + cx].a;
                let rel_peak_err = abs_f32(peak - norm) / norm;
                let max_peak_err = if sigma < 1.5 { 0.12 } else { 0.10 };
                assert!(
                    rel_peak_err < max_peak_err,
                    "method={method:?} sigma={sigma} peak={peak} expected={norm} rel_err={rel_peak_err}"
                );
                let offset = (sigma * 1.5) as usize;
                let measured = dst[cy * w + cx + offset].a;
                let d_f = offset as f32;
                let expected = norm * exp_f32(-(d_f * d_f) / (2.0 * sigma * sigma));
                assert!(
                    abs_f32(measured - expected) < norm * 0.08,
                    "method={method:?} sigma={sigma} r={offset}: measured={measured} expected={expected}"
                );
            }
        }

        // Verify IIR Triggs-Sdika right-boundary condition against 256-sample zero-padded reference
        // with impulse placed right next to the edge (index len - 2)
        let len = 48usize;
        let pad = 256usize;
        let yvv = YvvCoeffs::from_sigma(6.0);
        let mut s_short = vec![0.0f32; len];
        s_short[len - 2] = 1.0;
        let mut d_short = vec![0.0f32; len];
        let mut w_short = vec![0.0f64; len];
        yvv.filter_1d_f32(&s_short, &mut d_short, &mut w_short, FilterEdgeMode::Transparent);

        let mut s_long = vec![0.0f32; len + pad];
        s_long[len - 2] = 1.0;
        let mut d_long = vec![0.0f32; len + pad];
        let mut w_long = vec![0.0f64; len + pad];
        yvv.filter_1d_f32(&s_long, &mut d_long, &mut w_long, FilterEdgeMode::Transparent);

        for i in 0..len {
            assert!(
                abs_f32(d_short[i] - d_long[i]) < 1e-4,
                "Triggs-Sdika boundary mismatch at i={i}: short={} long={}",
                d_short[i],
                d_long[i]
            );
        }

        // Verify u16 constant white field conservation (Box3 & IIR, Clamp)
        for &method in &[BlurMethod::Box3, BlurMethod::Iir] {
            let white = vec![LinearRgba16::WHITE; 64 * 64];
            let mut out = vec![LinearRgba16::TRANSPARENT; 64 * 64];
            apply_filter_u16(
                &white,
                &mut out,
                64,
                64,
                ImageFilter::gaussian_blur_with_method(8.0, 8.0, method),
                FilterEdgeMode::Clamp,
            );
            for (idx, &p) in out.iter().enumerate() {
                assert_eq!(p, LinearRgba16::WHITE, "clamp constant drift at {idx} ({method:?})");
            }
        }
    }

    #[test]
    fn gaussian_o1_scaling_sigma_80_vs_sigma_4() {
        let w = 256usize;
        let h = 256usize;
        let mut src = vec![LinearRgba16::TRANSPARENT; w * h];
        for y in 64..192 {
            for x in 64..192 {
                src[y * w + x] = LinearRgba16::WHITE;
            }
        }
        let mut dst4 = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut dst80 = vec![LinearRgba16::TRANSPARENT; w * h];

        // Warmup both methods
        for &method in &[BlurMethod::Box3, BlurMethod::Iir] {
            apply_filter_u16(
                &src,
                &mut dst4,
                w,
                h,
                ImageFilter::gaussian_blur_with_method(4.0, 4.0, method),
                FilterEdgeMode::Transparent,
            );
            apply_filter_u16(
                &src,
                &mut dst80,
                w,
                h,
                ImageFilter::gaussian_blur_with_method(80.0, 80.0, method),
                FilterEdgeMode::Transparent,
            );
        }

        #[cfg(feature = "std")]
        {
            for &method in &[BlurMethod::Box3, BlurMethod::Iir] {
                let iters = 3;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    apply_filter_u16(
                        &src,
                        &mut dst4,
                        w,
                        h,
                        ImageFilter::gaussian_blur_with_method(4.0, 4.0, method),
                        FilterEdgeMode::Transparent,
                    );
                }
                let d4 = t0.elapsed();

                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    apply_filter_u16(
                        &src,
                        &mut dst80,
                        w,
                        h,
                        ImageFilter::gaussian_blur_with_method(80.0, 80.0, method),
                        FilterEdgeMode::Transparent,
                    );
                }
                let d80 = t1.elapsed();
                let ratio = (d80.as_secs_f64()) / d4.as_secs_f64().max(1e-9);
                std::eprintln!(
                    "[O(1) {method:?}] sigma=4: {d4:?}, sigma=80: {d80:?}, ratio={ratio:.3}x"
                );
                #[cfg(not(debug_assertions))]
                assert!(ratio < 1.2, "O(1) scaling failed for {method:?}: ratio={ratio:.3}x");
                #[cfg(debug_assertions)]
                assert!(ratio < 1.5, "O(1) scaling failed for {method:?} in debug: ratio={ratio:.3}x");
            }
        }

        // Verify energy conservation even for sigma = 80 on a large 512x512 surface
        let lw = 512usize;
        let lh = 512usize;
        let mut lsrc = vec![LinearRgbaF32::TRANSPARENT; lw * lh];
        for y in 240..272 {
            for x in 240..272 {
                lsrc[y * lw + x] = LinearRgbaF32::new(1.0, 0.5, 0.25, 1.0);
            }
        }
        let in_energy: f64 = lsrc.iter().map(|p| p.a as f64).sum();
        let mut ldst = vec![LinearRgbaF32::TRANSPARENT; lw * lh];
        apply_filter_f32(
            &lsrc,
            &mut ldst,
            lw,
            lh,
            ImageFilter::gaussian_blur(80.0, 80.0),
            FilterEdgeMode::Transparent,
        );
        let out_energy: f64 = ldst.iter().map(|p| p.a as f64).sum();
        assert!(
            ((out_energy - in_energy).abs() / in_energy) < 0.005,
            "sigma=80 energy drift: in={in_energy} out={out_energy}"
        );
    }

    #[test]
    fn tile_halo_zero_seams_across_32x32_tile_edges() {
        let w = 96usize;
        let h = 96usize;
        // Draw shapes crossing x=32, x=64, y=32, y=64 tile boundaries
        let mut src16 = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut src32 = vec![LinearRgbaF32::TRANSPARENT; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32) + 0.5 - 32.0;
                let dy = (y as f32) + 0.5 - 32.0;
                let in_circle = sqrt_f32(dx * dx + dy * dy) <= 18.0;
                let in_bar = (54..78).contains(&x) && (22..74).contains(&y);
                if in_circle || in_bar {
                    let c = if in_circle {
                        Color::from_rgb(0.9, 0.2, 0.1)
                    } else {
                        Color::new(0.1, 0.4, 0.9, 0.8)
                    };
                    src16[y * w + x] = c.to_linear_rgba16();
                    src32[y * w + x] = c.to_linear_f32();
                }
            }
        }

        // Box3 GaussianBlur (symmetric + asymmetric) & DropShadow (int + fractional) must match BIT-FOR-BIT (0 LSB)!
        let box_filters = [
            ImageFilter::gaussian_blur(6.0, 6.0),
            ImageFilter::gaussian_blur(12.0, 3.0),
            ImageFilter::drop_shadow(7.0, 5.0, 5.0, 5.0, Color::new(0.0, 0.0, 0.0, 0.75)),
            ImageFilter::drop_shadow(4.5, -3.5, 4.0, 4.0, Color::from_rgb(0.0, 0.1, 0.3)),
            ImageFilter::color_matrix(ColorMatrix::sepia(0.8)),
        ];

        let mut full16 = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut tiled16 = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut full32 = vec![LinearRgbaF32::TRANSPARENT; w * h];
        let mut tiled32 = vec![LinearRgbaF32::TRANSPARENT; w * h];

        for &f in &box_filters {
            for &edge in &[FilterEdgeMode::Transparent, FilterEdgeMode::Clamp] {
                apply_filter_u16(&src16, &mut full16, w, h, f, edge);
                apply_filter_tiled_u16(&src16, &mut tiled16, w, h, f, edge);
                if full16 != tiled16 {
                    for idx in 0..w * h {
                        if full16[idx] != tiled16[idx] {
                            panic!(
                                "u16 tiled vs full mismatch for {f:?} edge={edge:?} at ({}, {}): full={:?} vs tiled={:?}",
                                idx % w,
                                idx / w,
                                full16[idx],
                                tiled16[idx]
                            );
                        }
                    }
                }

                apply_filter_f32(&src32, &mut full32, w, h, f, edge);
                apply_filter_tiled_f32(&src32, &mut tiled32, w, h, f, edge);
                for i in 0..w * h {
                    let a = full32[i];
                    let b = tiled32[i];
                    assert!(
                        abs_f32(a.r - b.r) < 1e-6
                            && abs_f32(a.g - b.g) < 1e-6
                            && abs_f32(a.b - b.b) < 1e-6
                            && abs_f32(a.a - b.a) < 1e-6,
                        "f32 tiled vs full mismatch at {i} for {f:?}: {a:?} vs {b:?}"
                    );
                }
            }
        }

        // IIR with R = ceil(3 * sigma) halo matches full-image within < 0.003 (zero visible tile seam)
        let iir_f = ImageFilter::gaussian_blur_with_method(6.0, 6.0, BlurMethod::Iir);
        apply_filter_f32(&src32, &mut full32, w, h, iir_f, FilterEdgeMode::Transparent);
        apply_filter_tiled_f32(&src32, &mut tiled32, w, h, iir_f, FilterEdgeMode::Transparent);
        for i in 0..w * h {
            let a = full32[i];
            let b = tiled32[i];
            assert!(
                abs_f32(a.r - b.r) < 0.003
                    && abs_f32(a.g - b.g) < 0.003
                    && abs_f32(a.b - b.b) < 0.003
                    && abs_f32(a.a - b.a) < 0.003,
                "IIR tile halo seam at {i}: {a:?} vs {b:?}"
            );
        }
    }

    #[test]
    fn premultiplied_linear_blur_zero_dark_fringe() {
        let w = 64usize;
        let h = 64usize;
        let yellow = Color::from_rgb(1.0, 1.0, 0.0);
        let y16 = yellow.to_linear_rgba16();
        let y32 = yellow.to_linear_f32();

        let mut src16 = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut src32 = vec![LinearRgbaF32::TRANSPARENT; w * h];
        for y in 20..44 {
            for x in 20..44 {
                src16[y * w + x] = y16;
                src32[y * w + x] = y32;
            }
        }

        let mut dst16 = vec![LinearRgba16::TRANSPARENT; w * h];
        let mut dst32 = vec![LinearRgbaF32::TRANSPARENT; w * h];
        let f = ImageFilter::gaussian_blur(4.0, 4.0);
        apply_filter_u16(&src16, &mut dst16, w, h, f, FilterEdgeMode::Transparent);
        apply_filter_f32(&src32, &mut dst32, w, h, f, FilterEdgeMode::Transparent);

        let mut fringe_checked = 0usize;
        for i in 0..w * h {
            let p32 = dst32[i];
            if p32.a > 0.02 && p32.a < 0.98 {
                let ur = p32.r / p32.a;
                let ug = p32.g / p32.a;
                let ub = p32.b / p32.a;
                assert!(
                    abs_f32(ur - 1.0) < 1e-4 && abs_f32(ug - 1.0) < 1e-4 && abs_f32(ub) < 1e-4,
                    "dark/gray fringe in f32 blur at {i}: straight=({ur}, {ug}, {ub}), a={}",
                    p32.a
                );
                fringe_checked += 1;
            }
            let p16 = dst16[i];
            assert!(p16.r <= p16.a && p16.g <= p16.a && p16.b <= p16.a);
            if p16.a > 2000 && p16.a < 64000 {
                assert_eq!(p16.r, p16.a, "u16 dark fringe at {i}: r={} a={}", p16.r, p16.a);
                assert_eq!(p16.g, p16.a, "u16 dark fringe at {i}: g={} a={}", p16.g, p16.a);
                assert_eq!(p16.b, 0);
            }
        }
        assert!(fringe_checked > 200);
    }

    #[test]
    fn color_matrix_presets_and_invariants() {
        let red_half = LinearRgba16::new(32768, 0, 0, 32768);
        let green = LinearRgba16::new(0, 65535, 0, 65535);
        let blue = LinearRgba16::new(0, 0, 65535, 65535);

        assert_eq!(ColorMatrix::identity().apply_pixel_u16(red_half), red_half);

        // BT.709 luminance weights on pure R/G/B
        let gs = ColorMatrix::grayscale();
        let gr = gs.apply_pixel_f32(Color::RED.to_linear_f32());
        let gg = gs.apply_pixel_f32(Color::GREEN.to_linear_f32());
        let gb = gs.apply_pixel_f32(Color::BLUE.to_linear_f32());
        assert!(abs_f32(gr.r - 0.2126) < 1e-5 && abs_f32(gr.r - gr.g) < 1e-5 && abs_f32(gr.r - gr.b) < 1e-5);
        assert!(abs_f32(gg.r - 0.7152) < 1e-5);
        assert!(abs_f32(gb.r - 0.0722) < 1e-5);

        // saturate(0) == grayscale
        assert_eq!(ColorMatrix::saturate(0.0), ColorMatrix::grayscale());

        // hue_rotate(TAU) == identity
        let hr_tau = ColorMatrix::hue_rotate(TAU);
        let p_in = Color::new(0.8, 0.3, 0.5, 0.7).to_linear_f32();
        let p_hr = hr_tau.apply_pixel_f32(p_in);
        assert!(
            abs_f32(p_hr.r - p_in.r) < 1e-4
                && abs_f32(p_hr.g - p_in.g) < 1e-4
                && abs_f32(p_hr.b - p_in.b) < 1e-4
                && abs_f32(p_hr.a - p_in.a) < 1e-5
        );

        // invert(1.0) on white <-> black, opacity(0.5)
        let inv = ColorMatrix::invert(1.0);
        let inv_w = inv.apply_pixel_u16(LinearRgba16::WHITE);
        assert_eq!(inv_w, LinearRgba16::BLACK);
        assert_eq!(inv.apply_pixel_u16(LinearRgba16::BLACK), LinearRgba16::WHITE);

        let half_op = ColorMatrix::opacity(0.5).apply_pixel_f32(LinearRgbaF32::new(0.8, 0.4, 0.2, 1.0));
        assert!(abs_f32(half_op.r - 0.4) < 1e-5 && abs_f32(half_op.a - 0.5) < 1e-5);

        // Premultiplied invariant r,g,b <= a across contrast/brightness/alpha-boost
        let bright_sepia = ColorMatrix::sepia(0.7).concat(&ColorMatrix::brightness(2.5));
        for px in [red_half, green, blue, LinearRgba16::TRANSPARENT] {
            let o16 = bright_sepia.apply_pixel_u16(px);
            assert!(o16.r <= o16.a && o16.g <= o16.a && o16.b <= o16.a);
        }
    }

    #[test]
    fn context_filtered_layers_blur_shadow_colormatrix_u16_and_f32() {
        // 1. Halo & dirty rect helpers
        let blur = ImageFilter::gaussian_blur(4.0, 6.0);
        assert_eq!(blur.halo_padding(), (12, 18));
        assert!(blur.needs_halo());
        assert_eq!(
            blur.expand_dirty_rect(IRect::new(20, 20, 40, 40)),
            IRect::new(8, 2, 52, 58)
        );
        let shadow = ImageFilter::drop_shadow(5.0, -3.0, 2.0, 2.0, Color::BLACK);
        assert_eq!(shadow.halo_padding(), (11, 9));
        assert_eq!(
            shadow.expand_dirty_rect(IRect::new(20, 20, 40, 40)),
            IRect::new(19, 11, 51, 43)
        );
        let cm = ImageFilter::color_matrix(ColorMatrix::grayscale());
        assert!(!cm.needs_halo());
        assert_eq!(cm.expand_dirty_rect(IRect::new(10, 10, 20, 20)), IRect::new(10, 10, 20, 20));

        // 2. Context GaussianBlur layer straddling (32, 32) tile intersection + ColorMatrix fast layer + DropShadow
        let mut surf =
            Surface::try_new(96, 96, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::TRANSPARENT);

            // Clipped Gaussian blur across (32, 32) tile corner
            let mut clip_pb = PathBuilder::new();
            clip_pb.push_rect(Rect::from_xywh(12.0, 12.0, 60.0, 60.0));
            let clip_p = clip_pb.finish();
            ctx.push_layer_clipped(
                LayerParams::isolated(BlendMode::SrcOver, 1.0)
                    .with_filter(ImageFilter::gaussian_blur(4.0, 4.0)),
                &clip_p,
                FillRule::NonZero,
            );
            let mut circle_pb = PathBuilder::new();
            circle_pb.push_circle(32.0, 32.0, 12.0);
            ctx.fill_with_paint(&circle_pb.finish(), FillRule::NonZero, Color::RED);
            ctx.pop_layer();

            // Parent clip must be restored cleanly; draw solid blue square inside (74..84, 74..84) under ColorMatrix grayscale
            ctx.push_layer(
                LayerParams::isolated(BlendMode::SrcOver, 1.0)
                    .with_filter(ImageFilter::color_matrix(ColorMatrix::grayscale())),
            );
            ctx.set_paint(Color::GREEN);
            ctx.rectangle(74.0, 74.0, 10.0, 10.0);
            ctx.fill_current();
            ctx.pop_layer();
        }
        // Outside blur clip: must stay transparent
        assert_eq!(surf.pixel_at_f32(5, 5).unwrap().a, 0.0);
        // Symmetric across tile boundaries (x=31/32, y=31/32) around circle center (32, 32)
        let p_tl = surf.pixel_at_f32(28, 32).unwrap();
        let p_tr = surf.pixel_at_f32(35, 32).unwrap();
        assert!(abs_f32(p_tl.r - p_tr.r) < 0.002 && p_tl.r > 0.4, "p_tl={p_tl:?} p_tr={p_tr:?}");
        // ColorMatrix grayscale layer converted pure green to neutral gray (0.7152, 0.7152, 0.7152)
        let gs_px = surf.pixel_at_f32(78, 78).unwrap();
        assert!(
            abs_f32(gs_px.r - 0.7152) < 0.002
                && abs_f32(gs_px.g - 0.7152) < 0.002
                && abs_f32(gs_px.b - 0.7152) < 0.002,
            "gs_px={gs_px:?}"
        );

        // 3. Context DropShadow + f32 HDR pipeline test
        let mut hdr =
            Surface::try_new(96, 96, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut hdr);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::WHITE);

            ctx.push_layer(
                LayerParams::isolated(BlendMode::SrcOver, 1.0).with_filter(ImageFilter::drop_shadow(
                    12.0,
                    12.0,
                    3.0,
                    3.0,
                    Color::BLACK,
                )),
            );
            ctx.set_paint(Color::RED);
            ctx.rectangle(20.0, 20.0, 20.0, 20.0);
            ctx.fill_current();
            ctx.pop_layer();
        }
        // Foreground (30, 30): pure red
        let fg = hdr.pixel_at_f32(30, 30).unwrap();
        assert!(abs_f32(fg.r - 1.0) < 1e-4 && abs_f32(fg.g) < 1e-4 && abs_f32(fg.b) < 1e-4);
        // Shifted shadow region (46, 46): outside foreground [20..40], inside shadow [32..52] -> dark gray!
        let sh = hdr.pixel_at_f32(46, 46).unwrap();
        assert!(sh.r < 0.25 && abs_f32(sh.r - sh.g) < 1e-4 && abs_f32(sh.g - sh.b) < 1e-4, "sh={sh:?}");

        // 4. f32 HDR GaussianBlur layer preserves extended HDR values (r > 1.0) & drop_shadow_only omits source
        let mut s_hdr_blur =
            Surface::try_new(64, 64, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_hdr_blur);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::TRANSPARENT);

            ctx.push_layer(
                LayerParams::isolated(BlendMode::SrcOver, 1.0)
                    .with_filter(ImageFilter::gaussian_blur(4.0, 4.0)),
            );
            ctx.set_paint(Color::from_linear_rgba(4.0, 0.0, 0.0, 1.0));
            ctx.rectangle(16.0, 16.0, 32.0, 32.0);
            ctx.fill_current();
            ctx.pop_layer();
        }
        assert!(s_hdr_blur.pixel_at_f32(32, 32).unwrap().r > 3.5);

        let mut s_so = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_so);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::TRANSPARENT);

            ctx.push_layer(
                LayerParams::isolated(BlendMode::SrcOver, 1.0)
                    .with_filter(ImageFilter::drop_shadow_only(16.0, 0.0, 2.0, 2.0, Color::BLUE)),
            );
            ctx.set_paint(Color::RED);
            ctx.rectangle(8.0, 16.0, 16.0, 16.0);
            ctx.fill_current();
            ctx.pop_layer();
        }
        // Source region (12, 24) has zero red because shadow_only = true; shifted (32, 24) is blue shadow
        assert_eq!(s_so.pixel_at_f32(12, 24).unwrap().r, 0.0);
        assert!(s_so.pixel_at_f32(32, 24).unwrap().b > 0.9);
    }
}
