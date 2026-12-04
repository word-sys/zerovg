#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::{Result, ZvgError};
use crate::geom::flatten::flatten_path_for_fill;
use crate::geom::stroke::{LineCap, LineJoin, StrokeStyle, expand_stroke_into};
use crate::geom::{FillRule, Path, PathBuilder};
use crate::math::affine::{Affine2D, Rect, Vec2};
use crate::math::arena::{FrameArena, TILE_AREA, TILE_SIZE, TileCmdKind};
use crate::math::color::{LinearRgba16, LinearRgbaF32, mul_u16};
use crate::math::float::{
    abs_f32, ceil_f32, clamp_finite_f32, floor_f32, floor_f64, log2_f32, round_ties_even_f32,
};
use crate::paint::Paint;
use crate::paint::gradient::PreparedGradient;
use crate::paint::mesh::{MeshTileScratch16, MeshTileScratchF32, PreparedMesh};
use crate::raster::simd::{
    TileBuffer16, TileBufferF32, blend_cov_span_src_over_f32, blend_cov_span_src_over_u16,
    blend_span_src_over_f32, blend_span_src_over_u16, fill_cov_span_src_over_f32,
    fill_cov_span_src_over_u16, fill_solid_span_src_over_f32, fill_solid_span_src_over_u16,
    fill_solid_tile_src_over_f32, fill_solid_tile_src_over_u16,
};
use crate::raster::{AntialiasMode, CoverageSpan, TileFillParams, TileRasterScratch};
use crate::surface::{
    MAX_SURFACE_BYTES, MAX_SURFACE_DIM, PixelFormat, Surface, SurfaceRef, decode_pixel_to_linear16,
};
use crate::tile::{TILE_FLAG_CRISP_EDGES, TILE_FLAG_OPAQUE, TileBinner};

const MAX_VECTOR_PATTERN_CELLS: usize = 4096;
const MAX_PATTERN_DEPTH: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FilterMode {
    Nearest,
    #[default]
    Bilinear,
    Bicubic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExtendMode {
    #[default]
    Pad,
    Repeat,
    Reflect,
    Transparent,
}

#[derive(Debug, Clone)]
struct MipLevel {
    width: u32,
    height: u32,
    pixels: Vec<LinearRgba16>,
}

struct ImageInner {
    width: u32,
    height: u32,
    pixels: Vec<LinearRgba16>,
    is_opaque: bool,
    #[cfg(feature = "std")]
    mipmaps: std::sync::OnceLock<Vec<MipLevel>>,
    #[cfg(not(feature = "std"))]
    mipmaps: Vec<MipLevel>,
}

/// Immutable premultiplied linear-light `LinearRgba16` texture with a linear-light mipmap pyramid.
#[derive(Clone)]
pub struct Image(Arc<ImageInner>);

impl core::fmt::Debug for Image {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Image")
            .field("width", &self.0.width)
            .field("height", &self.0.height)
            .field("is_opaque", &self.0.is_opaque)
            .finish()
    }
}

impl PartialEq for Image {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.width == other.0.width
                && self.0.height == other.0.height
                && self.0.pixels == other.0.pixels)
    }
}

impl Image {
    pub fn from_linear_rgba16(
        width: u32,
        height: u32,
        mut pixels: Vec<LinearRgba16>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ZvgError::InvalidArgument("image dimensions must be non-zero"));
        }
        if width > MAX_SURFACE_DIM || height > MAX_SURFACE_DIM {
            return Err(ZvgError::AllocationLimit);
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(ZvgError::AllocationLimit)?;
        if count.saturating_mul(8) > MAX_SURFACE_BYTES {
            return Err(ZvgError::AllocationLimit);
        }
        if pixels.len() != count {
            return Err(ZvgError::InvalidArgument(
                "pixel buffer length does not match width * height",
            ));
        }
        let mut is_opaque = true;
        for px in &mut pixels {
            if px.r > px.a {
                px.r = px.a;
            }
            if px.g > px.a {
                px.g = px.a;
            }
            if px.b > px.a {
                px.b = px.a;
            }
            if px.a < 65535 {
                is_opaque = false;
            }
        }
        #[cfg(feature = "std")]
        let mipmaps = std::sync::OnceLock::new();
        #[cfg(not(feature = "std"))]
        let mipmaps = build_mipmap_pyramid(width, height, &pixels);
        Ok(Self(Arc::new(ImageInner {
            width,
            height,
            pixels,
            is_opaque,
            mipmaps,
        })))
    }

    pub fn from_surface(surface: SurfaceRef<'_>) -> Result<Self> {
        let w = surface.width();
        let h = surface.height();
        let format = surface.format();
        let color_space = surface.color_space();
        let bpp = format.bytes_per_pixel();
        let count = (w as usize)
            .checked_mul(h as usize)
            .ok_or(ZvgError::AllocationLimit)?;
        let mut pixels = Vec::with_capacity(count);
        for y in 0..h {
            let row = surface
                .row(y)
                .ok_or(ZvgError::OutOfBounds)?;
            for px in row[..(w as usize) * bpp].chunks_exact(bpp) {
                pixels.push(decode_pixel_to_linear16(px, format, color_space));
            }
        }
        Self::from_linear_rgba16(w, h, pixels)
    }

    pub fn from_rgba8_srgb(width: u32, height: u32, rgba: &[u8]) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(ZvgError::AllocationLimit)?;
        if rgba.len() != expected {
            return Err(ZvgError::InvalidArgument(
                "rgba8 buffer length does not match width * height * 4",
            ));
        }
        let mut pixels = Vec::with_capacity(expected / 4);
        for px in rgba.chunks_exact(4) {
            pixels.push(LinearRgba16::from_srgb_u8(px[0], px[1], px[2], px[3]));
        }
        Self::from_linear_rgba16(width, height, pixels)
    }

    #[cfg(feature = "codec-png")]
    pub fn from_png_bytes(data: &[u8]) -> Result<Self> {
        let surf = crate::codec::png::decode_png(data)?;
        Self::from_surface(surf.as_ref())
    }

    #[cfg(feature = "codec-jpeg")]
    pub fn from_jpeg_bytes(data: &[u8]) -> Result<Self> {
        let surf = crate::codec::jpeg::decode_jpeg(data)?;
        Self::from_surface(surf.as_ref())
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.0.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.0.height
    }

    #[inline]
    pub fn is_opaque(&self) -> bool {
        self.0.is_opaque
    }

    #[inline]
    pub fn pixels(&self) -> &[LinearRgba16] {
        &self.0.pixels
    }

    #[inline]
    fn mip_slice(&self) -> &[MipLevel] {
        #[cfg(feature = "std")]
        {
            self.0
                .mipmaps
                .get_or_init(|| build_mipmap_pyramid(self.0.width, self.0.height, &self.0.pixels))
        }
        #[cfg(not(feature = "std"))]
        {
            &self.0.mipmaps
        }
    }

    pub fn ensure_mipmaps(&self) {
        let _ = self.mip_slice();
    }

    pub fn mip_level_count(&self) -> usize {
        1 + self.mip_slice().len()
    }

    pub fn mip_level(&self, level: usize) -> Option<(u32, u32, &[LinearRgba16])> {
        if level == 0 {
            return Some((self.0.width, self.0.height, &self.0.pixels));
        }
        let mips = self.mip_slice();
        mips.get(level - 1)
            .map(|m| (m.width, m.height, m.pixels.as_slice()))
    }
}

// Energy-preserving polyphase 2D box downsampler supporting both even and odd dimensions.
fn downsample_level(src_w: u32, src_h: u32, src: &[LinearRgba16]) -> MipLevel {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = (sw / 2).max(1);
    let dh = (sh / 2).max(1);
    let odd_x = sw > 1 && (sw & 1) == 1;
    let odd_y = sh > 1 && (sh & 1) == 1;

    let mut dst = vec![LinearRgba16::TRANSPARENT; dw * dh];

    for dy in 0..dh {
        let (sy_idx, sy_w, sy_n, sum_wy): ([usize; 3], [u64; 3], usize, u64) = if sh == 1 {
            ([0, 0, 0], [1, 0, 0], 1, 1)
        } else if odd_y {
            let y0 = dy * 2;
            (
                [y0, y0 + 1, y0 + 2],
                [(dh - dy) as u64, dh as u64, (dy + 1) as u64],
                3,
                sh as u64,
            )
        } else {
            let y0 = dy * 2;
            ([y0, y0 + 1, 0], [1, 1, 0], 2, 2)
        };

        let dst_row = &mut dst[dy * dw..(dy + 1) * dw];
        for (dx, out) in dst_row.iter_mut().enumerate() {
            let (sx_idx, sx_w, sx_n, sum_wx): ([usize; 3], [u64; 3], usize, u64) = if sw == 1 {
                ([0, 0, 0], [1, 0, 0], 1, 1)
            } else if odd_x {
                let x0 = dx * 2;
                (
                    [x0, x0 + 1, x0 + 2],
                    [(dw - dx) as u64, dw as u64, (dx + 1) as u64],
                    3,
                    sw as u64,
                )
            } else {
                let x0 = dx * 2;
                ([x0, x0 + 1, 0], [1, 1, 0], 2, 2)
            };

            let mut acc_r = 0u64;
            let mut acc_g = 0u64;
            let mut acc_b = 0u64;
            let mut acc_a = 0u64;

            for yi in 0..sy_n {
                let wy = sy_w[yi];
                let row_off = sy_idx[yi] * sw;
                for xi in 0..sx_n {
                    let w = wy * sx_w[xi];
                    let px = src[row_off + sx_idx[xi]];
                    acc_r += (px.r as u64) * w;
                    acc_g += (px.g as u64) * w;
                    acc_b += (px.b as u64) * w;
                    acc_a += (px.a as u64) * w;
                }
            }

            let total_w = sum_wx * sum_wy;
            let half = total_w >> 1;
            let a = ((acc_a + half) / total_w).min(65535) as u16;
            let r = (((acc_r + half) / total_w) as u16).min(a);
            let g = (((acc_g + half) / total_w) as u16).min(a);
            let b = (((acc_b + half) / total_w) as u16).min(a);
            *out = LinearRgba16::new(r, g, b, a);
        }
    }

    MipLevel {
        width: dw as u32,
        height: dh as u32,
        pixels: dst,
    }
}

fn build_mipmap_pyramid(width: u32, height: u32, level0: &[LinearRgba16]) -> Vec<MipLevel> {
    let mut levels: Vec<MipLevel> = Vec::new();
    let mut cur_w = width;
    let mut cur_h = height;
    while cur_w > 1 || cur_h > 1 {
        let next = if levels.is_empty() {
            downsample_level(cur_w, cur_h, level0)
        } else {
            let prev = &levels[levels.len() - 1];
            downsample_level(prev.width, prev.height, &prev.pixels)
        };
        cur_w = next.width;
        cur_h = next.height;
        levels.push(next);
    }
    levels
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImagePattern {
    pub image: Image,
    pub filter: FilterMode,
    pub extend: ExtendMode,
    pub transform: Affine2D,
}

impl ImagePattern {
    pub fn new(image: Image) -> Self {
        Self {
            image,
            filter: FilterMode::Bilinear,
            extend: ExtendMode::Pad,
            transform: Affine2D::IDENTITY,
        }
    }

    pub fn with_filter(mut self, filter: FilterMode) -> Self {
        self.filter = filter;
        self
    }

    pub fn with_extend(mut self, extend: ExtendMode) -> Self {
        self.extend = extend;
        self
    }

    pub fn with_transform(mut self, transform: Affine2D) -> Self {
        self.transform = transform;
        self
    }
}

#[inline]
fn wrap_coord(i: i64, len: i64, extend: ExtendMode) -> Option<usize> {
    match extend {
        ExtendMode::Pad => Some(i.clamp(0, len - 1) as usize),
        ExtendMode::Repeat => Some(i.rem_euclid(len) as usize),
        ExtendMode::Reflect => {
            let period = len * 2;
            let p = i.rem_euclid(period);
            let idx = if p < len { p } else { period - 1 - p };
            Some(idx as usize)
        }
        ExtendMode::Transparent => {
            if i < 0 || i >= len {
                None
            } else {
                Some(i as usize)
            }
        }
    }
}

#[inline]
fn fetch_texel(
    pixels: &[LinearRgba16],
    w: i64,
    h: i64,
    ix: i64,
    iy: i64,
    extend: ExtendMode,
) -> LinearRgba16 {
    match (wrap_coord(ix, w, extend), wrap_coord(iy, h, extend)) {
        (Some(ux), Some(uy)) => pixels[uy * (w as usize) + ux],
        _ => LinearRgba16::TRANSPARENT,
    }
}

#[inline]
fn safe_floor_i64(v: f64) -> (i64, f32) {
    if !v.is_finite() {
        return (0, 0.0);
    }
    let clamped = v.clamp(-1.0e15, 1.0e15);
    let fl = floor_f64(clamped);
    let i = fl as i64;
    let f = (clamped - fl).clamp(0.0, 1.0) as f32;
    (i, f)
}

// Mitchell-Netravali cubic weights (B = 1/3, C = 1/3) for offset f in [0, 1].
#[inline]
fn mitchell_weights(f: f32) -> [f32; 4] {
    #[inline]
    fn k(t: f32) -> f32 {
        let a = abs_f32(t);
        if a < 1.0 {
            let a2 = a * a;
            (7.0 / 6.0) * a2 * a - 2.0 * a2 + (8.0 / 9.0)
        } else if a < 2.0 {
            let a2 = a * a;
            (-7.0 / 18.0) * a2 * a + 2.0 * a2 - (10.0 / 3.0) * a + (16.0 / 9.0)
        } else {
            0.0
        }
    }
    [k(f + 1.0), k(f), k(1.0 - f), k(2.0 - f)]
}

#[inline]
fn sample_level_f32(
    pixels: &[LinearRgba16],
    w: u32,
    h: u32,
    u: f64,
    v: f64,
    filter: FilterMode,
    extend: ExtendMode,
) -> LinearRgbaF32 {
    const INV65535: f32 = 1.0 / 65535.0;
    let wi = w as i64;
    let hi = h as i64;

    match filter {
        FilterMode::Nearest => {
            let (ix, _) = safe_floor_i64(u);
            let (iy, _) = safe_floor_i64(v);
            LinearRgbaF32::from_linear_rgba16(fetch_texel(pixels, wi, hi, ix, iy, extend))
        }
        FilterMode::Bilinear => {
            let (x0, fx) = safe_floor_i64(u - 0.5);
            let (y0, fy) = safe_floor_i64(v - 0.5);
            let wx0 = 1.0 - fx;
            let wy0 = 1.0 - fy;

            let p00 = fetch_texel(pixels, wi, hi, x0, y0, extend);
            let p10 = fetch_texel(pixels, wi, hi, x0 + 1, y0, extend);
            let p01 = fetch_texel(pixels, wi, hi, x0, y0 + 1, extend);
            let p11 = fetch_texel(pixels, wi, hi, x0 + 1, y0 + 1, extend);

            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;

            let a = clamp_finite_f32(
                ((p00.a as f32) * w00
                    + (p10.a as f32) * w10
                    + (p01.a as f32) * w01
                    + (p11.a as f32) * w11)
                    * INV65535,
                0.0,
                1.0,
            );
            let r = clamp_finite_f32(
                ((p00.r as f32) * w00
                    + (p10.r as f32) * w10
                    + (p01.r as f32) * w01
                    + (p11.r as f32) * w11)
                    * INV65535,
                0.0,
                a,
            );
            let g = clamp_finite_f32(
                ((p00.g as f32) * w00
                    + (p10.g as f32) * w10
                    + (p01.g as f32) * w01
                    + (p11.g as f32) * w11)
                    * INV65535,
                0.0,
                a,
            );
            let b = clamp_finite_f32(
                ((p00.b as f32) * w00
                    + (p10.b as f32) * w10
                    + (p01.b as f32) * w01
                    + (p11.b as f32) * w11)
                    * INV65535,
                0.0,
                a,
            );
            LinearRgbaF32::new(r, g, b, a)
        }
        FilterMode::Bicubic => {
            let (x0, fx) = safe_floor_i64(u - 0.5);
            let (y0, fy) = safe_floor_i64(v - 0.5);
            let wx = mitchell_weights(fx);
            let wy = mitchell_weights(fy);

            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_a = 0.0f32;

            for (j, &ky) in wy.iter().enumerate() {
                let iy = y0 + (j as i64) - 1;
                let mut row_r = 0.0f32;
                let mut row_g = 0.0f32;
                let mut row_b = 0.0f32;
                let mut row_a = 0.0f32;
                for (i, &kx) in wx.iter().enumerate() {
                    let ix = x0 + (i as i64) - 1;
                    let p = fetch_texel(pixels, wi, hi, ix, iy, extend);
                    row_r += (p.r as f32) * kx;
                    row_g += (p.g as f32) * kx;
                    row_b += (p.b as f32) * kx;
                    row_a += (p.a as f32) * kx;
                }
                acc_r += row_r * ky;
                acc_g += row_g * ky;
                acc_b += row_b * ky;
                acc_a += row_a * ky;
            }

            // Negative cubic lobes can overshoot; enforce strict premultiplied invariant 0 <= r,g,b <= a <= 1.
            let a = clamp_finite_f32(acc_a * INV65535, 0.0, 1.0);
            let r = clamp_finite_f32(acc_r * INV65535, 0.0, a);
            let g = clamp_finite_f32(acc_g * INV65535, 0.0, a);
            let b = clamp_finite_f32(acc_b * INV65535, 0.0, a);
            LinearRgbaF32::new(r, g, b, a)
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedImagePattern {
    image: Image,
    filter: FilterMode,
    extend: ExtendMode,
    inv: Affine2D,
    alpha_scale: f32,
    alpha_scale_u16: u16,
    mip_lo: usize,
    mip_hi: usize,
    mip_frac: f32,
    is_opaque: bool,
}

impl PreparedImagePattern {
    pub fn prepare(pat: &ImagePattern, ctm: Affine2D, alpha_scale: f32) -> Option<Self> {
        let alpha_scale = clamp_finite_f32(alpha_scale, 0.0, 1.0);
        if alpha_scale <= 0.0 {
            return None;
        }
        let total = ctm.pre_concat(pat.transform);
        let inv = total.invert()?;

        let mut mip_lo = 0usize;
        let mut mip_hi = 0usize;
        let mut mip_frac = 0.0f32;

        if pat.filter != FilterMode::Nearest {
            let rho = inv.max_scale_factor();
            if rho.is_finite() && rho > 1.0 {
                pat.image.ensure_mipmaps();
                let max_level = pat.image.mip_level_count().saturating_sub(1);
                if max_level > 0 {
                    let lod = log2_f32(rho).clamp(0.0, max_level as f32);
                    let lo = floor_f32(lod) as usize;
                    let hi = (lo + 1).min(max_level);
                    mip_lo = lo;
                    mip_hi = hi;
                    mip_frac = if lo == hi { 0.0 } else { lod - (lo as f32) };
                }
            }
        }

        let alpha_scale_u16 = round_ties_even_f32(alpha_scale * 65535.0) as u16;
        let is_opaque = pat.image.is_opaque()
            && alpha_scale_u16 == 65535
            && pat.extend != ExtendMode::Transparent;

        Some(Self {
            image: pat.image.clone(),
            filter: pat.filter,
            extend: pat.extend,
            inv,
            alpha_scale,
            alpha_scale_u16,
            mip_lo,
            mip_hi,
            mip_frac,
            is_opaque,
        })
    }

    #[inline]
    pub fn is_opaque(&self) -> bool {
        self.is_opaque
    }

    #[inline]
    fn sample_point_f32(&self, u0: f64, v0: f64) -> LinearRgbaF32 {
        let w0 = self.image.width() as f64;
        let h0 = self.image.height() as f64;

        let c = if self.mip_lo == 0 && self.mip_hi == 0 {
            sample_level_f32(
                self.image.pixels(),
                self.image.width(),
                self.image.height(),
                u0,
                v0,
                self.filter,
                self.extend,
            )
        } else {
            let (lw, lh, lpix) = self.image.mip_level(self.mip_lo).unwrap();
            let ul = u0 * ((lw as f64) / w0);
            let vl = v0 * ((lh as f64) / h0);
            let c_lo = sample_level_f32(lpix, lw, lh, ul, vl, self.filter, self.extend);

            if self.mip_frac <= 1e-5 || self.mip_lo == self.mip_hi {
                c_lo
            } else {
                let (hw, hh, hpix) = self.image.mip_level(self.mip_hi).unwrap();
                let uh = u0 * ((hw as f64) / w0);
                let vh = v0 * ((hh as f64) / h0);
                let c_hi = sample_level_f32(hpix, hw, hh, uh, vh, self.filter, self.extend);
                let t = self.mip_frac;
                let s = 1.0 - t;
                let a = clamp_finite_f32(s * c_lo.a + t * c_hi.a, 0.0, 1.0);
                LinearRgbaF32::new(
                    clamp_finite_f32(s * c_lo.r + t * c_hi.r, 0.0, a),
                    clamp_finite_f32(s * c_lo.g + t * c_hi.g, 0.0, a),
                    clamp_finite_f32(s * c_lo.b + t * c_hi.b, 0.0, a),
                    a,
                )
            }
        };

        if self.alpha_scale >= 1.0 {
            c
        } else {
            LinearRgbaF32::new(
                c.r * self.alpha_scale,
                c.g * self.alpha_scale,
                c.b * self.alpha_scale,
                c.a * self.alpha_scale,
            )
        }
    }

    pub fn eval_span_f32(&self, x0: usize, y: usize, out: &mut [LinearRgbaF32]) {
        let [sx, ky, kx, sy, tx, ty] = self.inv.0;
        let fx0 = (x0 as f64) + 0.5;
        let fy = (y as f64) + 0.5;
        let u_start = (sx as f64) * fx0 + (kx as f64) * fy + (tx as f64);
        let v_start = (ky as f64) * fx0 + (sy as f64) * fy + (ty as f64);
        let du = sx as f64;
        let dv = ky as f64;

        for (i, dst) in out.iter_mut().enumerate() {
            let fi = i as f64;
            *dst = self.sample_point_f32(u_start + fi * du, v_start + fi * dv);
        }
    }

    pub fn eval_span_u16(&self, x0: usize, y: usize, out: &mut [LinearRgba16]) {
        let [sx, ky, kx, sy, tx, ty] = self.inv.0;
        let fx0 = (x0 as f64) + 0.5;
        let fy = (y as f64) + 0.5;
        let u_start = (sx as f64) * fx0 + (kx as f64) * fy + (tx as f64);
        let v_start = (ky as f64) * fx0 + (sy as f64) * fy + (ty as f64);
        let du = sx as f64;
        let dv = ky as f64;

        // Fast path: Nearest at level 0 avoids f32 round-trip completely.
        if self.filter == FilterMode::Nearest && self.mip_lo == 0 && self.mip_hi == 0 {
            let w = self.image.width() as i64;
            let h = self.image.height() as i64;
            let pix = self.image.pixels();
            for (i, dst) in out.iter_mut().enumerate() {
                let fi = i as f64;
                let (ix, _) = safe_floor_i64(u_start + fi * du);
                let (iy, _) = safe_floor_i64(v_start + fi * dv);
                let p = fetch_texel(pix, w, h, ix, iy, self.extend);
                *dst = if self.alpha_scale_u16 == 65535 {
                    p
                } else {
                    p.scale_coverage(self.alpha_scale_u16)
                };
            }
            return;
        }

        for (i, dst) in out.iter_mut().enumerate() {
            let fi = i as f64;
            *dst = self
                .sample_point_f32(u_start + fi * du, v_start + fi * dv)
                .to_linear_rgba16();
        }
    }
}

// --- Resolution-Independent Vector ScenePattern ---

#[derive(Debug, Clone, PartialEq)]
pub enum PatternOp {
    Fill {
        path: Path,
        transform: Affine2D,
        fill_rule: FillRule,
        paint: Paint,
    },
    Stroke {
        path: Path,
        transform: Affine2D,
        width: f32,
        cap: LineCap,
        join: LineJoin,
        miter_limit: f32,
        dashes: Vec<f32>,
        dash_offset: f32,
        non_scaling: bool,
        paint: Paint,
    },
}

/// Recorded resolution-independent vector draw list used by `ScenePattern`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PatternScene {
    pub ops: Vec<PatternOp>,
}

impl PatternScene {
    pub const fn new() -> Self {
        Self { ops: Vec::new() }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn fill(&mut self, path: Path, fill_rule: FillRule, paint: impl Into<Paint>) -> &mut Self {
        self.fill_transformed(path, Affine2D::IDENTITY, fill_rule, paint)
    }

    pub fn fill_transformed(
        &mut self,
        path: Path,
        transform: Affine2D,
        fill_rule: FillRule,
        paint: impl Into<Paint>,
    ) -> &mut Self {
        self.ops.push(PatternOp::Fill {
            path,
            transform,
            fill_rule,
            paint: paint.into(),
        });
        self
    }

    pub fn stroke(
        &mut self,
        path: Path,
        style: &StrokeStyle<'_>,
        paint: impl Into<Paint>,
    ) -> &mut Self {
        self.stroke_transformed(path, Affine2D::IDENTITY, style, paint)
    }

    pub fn stroke_transformed(
        &mut self,
        path: Path,
        transform: Affine2D,
        style: &StrokeStyle<'_>,
        paint: impl Into<Paint>,
    ) -> &mut Self {
        self.ops.push(PatternOp::Stroke {
            path,
            transform,
            width: style.width,
            cap: style.cap,
            join: style.join,
            miter_limit: style.miter_limit,
            dashes: style.dash_array.map(|d| d.to_vec()).unwrap_or_default(),
            dash_offset: style.dash_offset,
            non_scaling: style.non_scaling,
            paint: paint.into(),
        });
        self
    }
}

/// Resolution-independent vector tiling pattern (matching SVG `<pattern>` and Cairo `RecordingSurface`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScenePattern {
    pub scene: Arc<PatternScene>,
    pub tile_rect: Rect,
    pub transform: Affine2D,
    pub extend: ExtendMode,
}

impl ScenePattern {
    pub fn new(scene: impl Into<Arc<PatternScene>>, tile_rect: Rect) -> Self {
        Self {
            scene: scene.into(),
            tile_rect,
            transform: Affine2D::IDENTITY,
            extend: ExtendMode::Repeat,
        }
    }

    pub fn with_transform(mut self, transform: Affine2D) -> Self {
        self.transform = transform;
        self
    }

    pub fn with_extend(mut self, extend: ExtendMode) -> Self {
        self.extend = extend;
        self
    }
}

#[derive(Debug, Clone)]
enum PatternOpPaint {
    Solid16(LinearRgba16),
    SolidF32(LinearRgbaF32),
    Gradient(usize),
    Mesh(usize),
    Image(usize),
    Scene(usize),
}

#[derive(Debug, Clone)]
enum PatternDraw {
    BeginCell(u32),
    Op { cell_id: u32, paint: PatternOpPaint },
}

pub(crate) struct ScenePatternScratch16 {
    pat_buf: TileBuffer16,
    cell_buf: TileBuffer16,
    cell_mask: [u16; TILE_AREA],
    raster: TileRasterScratch,
    mesh_scratch: Option<Box<MeshTileScratch16>>,
    nested_scratch: Option<Box<ScenePatternScratch16>>,
}

impl ScenePatternScratch16 {
    pub const fn new() -> Self {
        Self {
            pat_buf: TileBuffer16::new(),
            cell_buf: TileBuffer16::new(),
            cell_mask: [0; TILE_AREA],
            raster: TileRasterScratch::new(),
            mesh_scratch: None,
            nested_scratch: None,
        }
    }

    #[inline]
    pub fn pat_buf(&self) -> &TileBuffer16 {
        &self.pat_buf
    }
}

pub(crate) struct ScenePatternScratchF32 {
    pat_buf: TileBufferF32,
    cell_buf: TileBufferF32,
    cell_mask: [u16; TILE_AREA],
    raster: TileRasterScratch,
    mesh_scratch: Option<Box<MeshTileScratchF32>>,
    nested_scratch: Option<Box<ScenePatternScratchF32>>,
}

impl ScenePatternScratchF32 {
    pub const fn new() -> Self {
        Self {
            pat_buf: TileBufferF32::new(),
            cell_buf: TileBufferF32::new(),
            cell_mask: [0; TILE_AREA],
            raster: TileRasterScratch::new(),
            mesh_scratch: None,
            nested_scratch: None,
        }
    }

    #[inline]
    pub fn pat_buf(&self) -> &TileBufferF32 {
        &self.pat_buf
    }
}

#[derive(Debug)]
struct PreparedVectorScene {
    arena: FrameArena,
    binner: TileBinner,
    draws: Vec<PatternDraw>,
    gradients: Vec<PreparedGradient>,
    meshes: Vec<PreparedMesh>,
    images: Vec<PreparedImagePattern>,
    nested_scenes: Vec<PreparedScenePattern>,
    alpha_scale: f32,
    alpha_scale_u16: u16,
}

#[derive(Debug)]
enum PreparedSceneKind {
    Vector(Box<PreparedVectorScene>),
    RasterFallback(PreparedImagePattern),
}

#[derive(Debug)]
pub(crate) struct PreparedScenePattern {
    kind: PreparedSceneKind,
}

impl PreparedScenePattern {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        pat: &ScenePattern,
        ctm: Affine2D,
        alpha_scale: f32,
        width: u32,
        height: u32,
        tolerance: f32,
        antialias: AntialiasMode,
        use_f32: bool,
    ) -> Option<Self> {
        Self::prepare_depth(
            pat,
            ctm,
            alpha_scale,
            width,
            height,
            tolerance,
            antialias,
            use_f32,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_depth(
        pat: &ScenePattern,
        ctm: Affine2D,
        alpha_scale: f32,
        width: u32,
        height: u32,
        tolerance: f32,
        antialias: AntialiasMode,
        use_f32: bool,
        depth: u8,
    ) -> Option<Self> {
        let alpha_scale = clamp_finite_f32(alpha_scale, 0.0, 1.0);
        if depth >= MAX_PATTERN_DEPTH
            || alpha_scale <= 0.0
            || pat.scene.is_empty()
            || pat.tile_rect.is_empty()
            || !pat.tile_rect.is_finite()
            || width == 0
            || height == 0
        {
            return None;
        }
        let total = ctm.pre_concat(pat.transform);
        let inv = total.invert()?;

        let rx0 = pat.tile_rect.min_x;
        let ry0 = pat.tile_rect.min_y;
        let rw = pat.tile_rect.width();
        let rh = pat.tile_rect.height();
        if rw <= 1e-6 || rh <= 1e-6 {
            return None;
        }

        // Determine pattern-space cell range intersecting the viewport.
        let vp_pat = inv.transform_rect(Rect::new(0.0, 0.0, width as f32, height as f32));
        if vp_pat.is_empty() || !vp_pat.is_finite() {
            return None;
        }

        let (cx_min, cx_max, cy_min, cy_max) = match pat.extend {
            ExtendMode::Transparent | ExtendMode::Pad => (0i32, 0i32, 0i32, 0i32),
            ExtendMode::Repeat | ExtendMode::Reflect => {
                let x0 = floor_f32((vp_pat.min_x - rx0) / rw) as i32;
                let x1 = (ceil_f32((vp_pat.max_x - rx0) / rw) as i32).saturating_sub(1);
                let y0 = floor_f32((vp_pat.min_y - ry0) / rh) as i32;
                let y1 = (ceil_f32((vp_pat.max_y - ry0) / rh) as i32).saturating_sub(1);
                if x0 > x1 || y0 > y1 {
                    return None;
                }
                (x0, x1, y0, y1)
            }
        };

        let nx = (cx_max as i64 - cx_min as i64 + 1).max(0) as u64;
        let ny = (cy_max as i64 - cy_min as i64 + 1).max(0) as u64;
        let total_cells = nx.saturating_mul(ny);

        let cell_px_x = total.transform_vec(Vec2::new(rw, 0.0)).length();
        let cell_px_y = total.transform_vec(Vec2::new(0.0, rh)).length();
        let min_cell_px = cell_px_x.min(cell_px_y);

        // Extreme minification fallback: bake a single cell into a mipmapped ImagePattern
        // so millions of subpixel cells render smoothly without OOM or aliasing.
        if total_cells > MAX_VECTOR_PATTERN_CELLS as u64 || (total_cells > 16 && min_cell_px < 1.5)
        {
            return Self::prepare_raster_fallback(pat, ctm, alpha_scale, tolerance, depth);
        }

        let mut arena = FrameArena::new();
        let mut binner = TileBinner::new();
        binner.reset(width, height);
        let mut draws = Vec::new();
        let mut gradients = Vec::new();
        let mut meshes = Vec::new();
        let mut images = Vec::new();
        let mut nested_scenes = Vec::new();
        let mut stroke_builder = PathBuilder::new();
        let mut stroke_path = Path::empty();

        let mut tile_rect_pb = PathBuilder::new();
        tile_rect_pb.push_rect(pat.tile_rect);
        let tile_rect_path = tile_rect_pb.finish();

        let aa_flags = if antialias == AntialiasMode::None {
            TILE_FLAG_CRISP_EDGES
        } else {
            0
        };

        let mut cell_id = 0u32;
        for cy in cy_min..=cy_max {
            for cx in cx_min..=cx_max {
                let cell_local = cell_local_transform(pat.tile_rect, cx, cy, pat.extend);
                let cell_xform = total.pre_concat(cell_local);

                let clip_range = flatten_path_for_fill(
                    &tile_rect_path,
                    cell_xform,
                    width,
                    height,
                    tolerance,
                    &mut arena,
                );
                if clip_range.is_empty() {
                    continue;
                }

                let begin_idx = draws.len() as u32;
                draws.push(PatternDraw::BeginCell(cell_id));
                binner.bin_path(clip_range, FillRule::NonZero, begin_idx, aa_flags, &mut arena);

                for op in &pat.scene.ops {
                    match op {
                        PatternOp::Fill {
                            path,
                            transform,
                            fill_rule,
                            paint,
                        } => {
                            if path.is_empty() {
                                continue;
                            }
                            let op_xform = cell_xform.pre_concat(*transform);
                            let range = flatten_path_for_fill(
                                path,
                                op_xform,
                                width,
                                height,
                                tolerance,
                                &mut arena,
                            );
                            if range.is_empty() {
                                continue;
                            }
                            let Some((op_paint, is_opaque)) = prepare_op_paint(
                                paint,
                                op_xform,
                                width,
                                height,
                                tolerance,
                                antialias,
                                use_f32,
                                depth + 1,
                                &mut gradients,
                                &mut meshes,
                                &mut images,
                                &mut nested_scenes,
                            ) else {
                                continue;
                            };
                            let op_idx = draws.len() as u32;
                            draws.push(PatternDraw::Op {
                                cell_id,
                                paint: op_paint,
                            });
                            let mut flags = aa_flags;
                            if is_opaque {
                                flags |= TILE_FLAG_OPAQUE;
                            }
                            binner.bin_path(range, *fill_rule, op_idx, flags, &mut arena);
                        }
                        PatternOp::Stroke {
                            path,
                            transform,
                            width: stroke_w,
                            cap,
                            join,
                            miter_limit,
                            dashes,
                            dash_offset,
                            non_scaling,
                            paint,
                        } => {
                            if path.is_empty() || !stroke_w.is_finite() || *stroke_w <= 0.0 {
                                continue;
                            }
                            let op_xform = cell_xform.pre_concat(*transform);
                            let style = StrokeStyle {
                                width: *stroke_w,
                                cap: *cap,
                                join: *join,
                                miter_limit: *miter_limit,
                                dash_array: if dashes.is_empty() {
                                    None
                                } else {
                                    Some(dashes.as_slice())
                                },
                                dash_offset: *dash_offset,
                                non_scaling: *non_scaling,
                            };
                            expand_stroke_into(
                                path,
                                op_xform,
                                &style,
                                tolerance,
                                &mut stroke_builder,
                            );
                            if stroke_builder.finish_into(&mut stroke_path).is_err()
                                || stroke_path.is_empty()
                            {
                                continue;
                            }
                            let range = flatten_path_for_fill(
                                &stroke_path,
                                Affine2D::IDENTITY,
                                width,
                                height,
                                tolerance,
                                &mut arena,
                            );
                            if range.is_empty() {
                                continue;
                            }
                            let Some((op_paint, is_opaque)) = prepare_op_paint(
                                paint,
                                op_xform,
                                width,
                                height,
                                tolerance,
                                antialias,
                                use_f32,
                                depth + 1,
                                &mut gradients,
                                &mut meshes,
                                &mut images,
                                &mut nested_scenes,
                            ) else {
                                continue;
                            };
                            let op_idx = draws.len() as u32;
                            draws.push(PatternDraw::Op {
                                cell_id,
                                paint: op_paint,
                            });
                            let mut flags = aa_flags;
                            if is_opaque {
                                flags |= TILE_FLAG_OPAQUE;
                            }
                            binner.bin_path(range, FillRule::NonZero, op_idx, flags, &mut arena);
                        }
                    }
                }
                cell_id += 1;
            }
        }

        if draws.is_empty() {
            return None;
        }

        let alpha_scale_u16 = round_ties_even_f32(alpha_scale * 65535.0) as u16;
        Some(Self {
            kind: PreparedSceneKind::Vector(Box::new(PreparedVectorScene {
                arena,
                binner,
                draws,
                gradients,
                meshes,
                images,
                nested_scenes,
                alpha_scale,
                alpha_scale_u16,
            })),
        })
    }

    fn prepare_raster_fallback(
        pat: &ScenePattern,
        ctm: Affine2D,
        alpha_scale: f32,
        tolerance: f32,
        depth: u8,
    ) -> Option<Self> {
        if depth >= MAX_PATTERN_DEPTH {
            return None;
        }
        let rw = pat.tile_rect.width();
        let rh = pat.tile_rect.height();
        let bw = (ceil_f32(rw) as u32).clamp(32, 256);
        let bh = (ceil_f32(rh) as u32).clamp(32, 256);
        let mut surf = Surface::try_new(
            bw,
            bh,
            PixelFormat::Rgba16Linear,
            crate::math::color::ColorSpace::LinearSrgb,
        )
        .ok()?;
        let sx = (bw as f32) / rw;
        let sy = (bh as f32) / rh;
        let bake_xform = Affine2D::scale(sx, sy)
            .pre_concat(Affine2D::translate(-pat.tile_rect.min_x, -pat.tile_rect.min_y));
        let single_cell = ScenePattern {
            scene: Arc::clone(&pat.scene),
            tile_rect: pat.tile_rect,
            transform: Affine2D::IDENTITY,
            extend: ExtendMode::Transparent,
        };
        if let Some(prep) = Self::prepare_depth(
            &single_cell,
            bake_xform,
            1.0,
            bw,
            bh,
            tolerance,
            AntialiasMode::Analytic,
            false,
            depth + 1,
        ) {
            let mut scratch = ScenePatternScratch16::new();
            let tiles_x = (bw as usize).div_ceil(TILE_SIZE);
            let tiles_y = (bh as usize).div_ceil(TILE_SIZE);
            let mut sm = surf.as_mut();
            for ty in 0..tiles_y {
                let oy = ty * TILE_SIZE;
                let th = ((bh as usize) - oy).min(TILE_SIZE);
                for tx in 0..tiles_x {
                    let ox = tx * TILE_SIZE;
                    let tw = ((bw as usize) - ox).min(TILE_SIZE);
                    if prep.rasterize_tile_u16(tx, ty, tw, th, &mut scratch) {
                        crate::raster::simd::store_tile_u16(
                            scratch.pat_buf(),
                            &mut sm,
                            tx,
                            ty,
                            crate::math::dither::DitherMode::None,
                        );
                    }
                }
            }
        }
        let image = Image::from_surface(surf.as_ref()).ok()?;
        // Map image pixels [0..bw, 0..bh] back onto pattern tile_rect [min_x..max_x, min_y..max_y].
        let img_to_pat = Affine2D::translate(pat.tile_rect.min_x, pat.tile_rect.min_y)
            .pre_concat(Affine2D::scale(rw / (bw as f32), rh / (bh as f32)));
        let img_pat = ImagePattern::new(image)
            .with_filter(FilterMode::Bilinear)
            .with_extend(pat.extend)
            .with_transform(pat.transform.pre_concat(img_to_pat));
        let prep_img = PreparedImagePattern::prepare(&img_pat, ctm, alpha_scale)?;
        Some(Self {
            kind: PreparedSceneKind::RasterFallback(prep_img),
        })
    }

    #[inline]
    pub fn tile_has_content(&self, tid: usize) -> bool {
        match &self.kind {
            PreparedSceneKind::Vector(v) => {
                tid < v.binner.tile_count() && v.binner.tile_has_cmds(tid)
            }
            PreparedSceneKind::RasterFallback(_) => true,
        }
    }

    /// Rasterizes tile `(tx, ty)` of the pattern into `scratch.pat_buf`.
    /// Returns `true` if any non-transparent pixels were produced.
    pub fn rasterize_tile_u16(
        &self,
        tx: usize,
        ty: usize,
        tw: usize,
        th: usize,
        scratch: &mut ScenePatternScratch16,
    ) -> bool {
        let ox = tx * TILE_SIZE;
        let oy = ty * TILE_SIZE;
        match &self.kind {
            PreparedSceneKind::RasterFallback(img) => {
                for py in 0..th {
                    img.eval_span_u16(ox, oy + py, &mut scratch.pat_buf.row_mut(py)[..tw]);
                }
                true
            }
            PreparedSceneKind::Vector(v) => {
                let PreparedVectorScene {
                    arena,
                    binner,
                    draws,
                    gradients,
                    meshes,
                    images,
                    nested_scenes,
                    alpha_scale_u16,
                    ..
                } = v.as_ref();
                let tid = binner.tile_index(tx, ty);
                if !binner.tile_has_cmds(tid) {
                    return false;
                }
                scratch.pat_buf.clear_rect(tw, th, LinearRgba16::TRANSPARENT);
                let mut span_buf = [LinearRgba16::TRANSPARENT; TILE_SIZE];

                let mut active_cell: Option<u32> = None;
                let mut has_mask = false;
                let mut cell_dirty = false;
                let mut pat_dirty = false;

                for cmd in binner.tile_cmds(tid, arena) {
                    match &draws[cmd.cmd_index as usize] {
                        PatternDraw::BeginCell(cid) => {
                            if active_cell.is_some() && cell_dirty {
                                flush_cell_to_pat_u16(
                                    &scratch.cell_buf,
                                    &scratch.cell_mask,
                                    has_mask,
                                    tw,
                                    th,
                                    &mut scratch.pat_buf,
                                );
                                pat_dirty = true;
                            }
                            active_cell = Some(*cid);
                            cell_dirty = false;
                            if cmd.kind == TileCmdKind::SolidTile {
                                has_mask = false;
                            } else {
                                let params = TileFillParams::from_cmd(cmd, tw, th);
                                scratch.raster.rasterize_tile_mask_u16(
                                    params,
                                    arena,
                                    &mut scratch.cell_mask,
                                );
                                has_mask = true;
                            }
                        }
                        PatternDraw::Op { cell_id, paint } => {
                            if active_cell != Some(*cell_id) {
                                continue;
                            }
                            if !cell_dirty {
                                scratch.cell_buf.clear_rect(tw, th, LinearRgba16::TRANSPARENT);
                                cell_dirty = true;
                            }
                            render_pattern_op_u16(
                                cmd,
                                paint,
                                ox,
                                oy,
                                tx,
                                ty,
                                tw,
                                th,
                                tid,
                                arena,
                                gradients,
                                meshes,
                                images,
                                nested_scenes,
                                &mut scratch.raster,
                                &mut scratch.cell_buf,
                                &mut scratch.mesh_scratch,
                                &mut scratch.nested_scratch,
                                &mut span_buf,
                            );
                        }
                    }
                }

                if active_cell.is_some() && cell_dirty {
                    flush_cell_to_pat_u16(
                        &scratch.cell_buf,
                        &scratch.cell_mask,
                        has_mask,
                        tw,
                        th,
                        &mut scratch.pat_buf,
                    );
                    pat_dirty = true;
                }

                if pat_dirty && *alpha_scale_u16 < 65535 {
                    let a = *alpha_scale_u16;
                    for py in 0..th {
                        for px in &mut scratch.pat_buf.row_mut(py)[..tw] {
                            *px = px.scale_coverage(a);
                        }
                    }
                }
                pat_dirty
            }
        }
    }

    pub fn rasterize_tile_f32(
        &self,
        tx: usize,
        ty: usize,
        tw: usize,
        th: usize,
        scratch: &mut ScenePatternScratchF32,
    ) -> bool {
        let ox = tx * TILE_SIZE;
        let oy = ty * TILE_SIZE;
        match &self.kind {
            PreparedSceneKind::RasterFallback(img) => {
                for py in 0..th {
                    img.eval_span_f32(ox, oy + py, &mut scratch.pat_buf.row_mut(py)[..tw]);
                }
                true
            }
            PreparedSceneKind::Vector(v) => {
                let PreparedVectorScene {
                    arena,
                    binner,
                    draws,
                    gradients,
                    meshes,
                    images,
                    nested_scenes,
                    alpha_scale,
                    ..
                } = v.as_ref();
                let tid = binner.tile_index(tx, ty);
                if !binner.tile_has_cmds(tid) {
                    return false;
                }
                scratch.pat_buf.clear_rect(tw, th, LinearRgbaF32::TRANSPARENT);
                let mut span_buf = [LinearRgbaF32::TRANSPARENT; TILE_SIZE];

                let mut active_cell: Option<u32> = None;
                let mut has_mask = false;
                let mut cell_dirty = false;
                let mut pat_dirty = false;

                for cmd in binner.tile_cmds(tid, arena) {
                    match &draws[cmd.cmd_index as usize] {
                        PatternDraw::BeginCell(cid) => {
                            if active_cell.is_some() && cell_dirty {
                                flush_cell_to_pat_f32(
                                    &scratch.cell_buf,
                                    &scratch.cell_mask,
                                    has_mask,
                                    tw,
                                    th,
                                    &mut scratch.pat_buf,
                                );
                                pat_dirty = true;
                            }
                            active_cell = Some(*cid);
                            cell_dirty = false;
                            if cmd.kind == TileCmdKind::SolidTile {
                                has_mask = false;
                            } else {
                                let params = TileFillParams::from_cmd(cmd, tw, th);
                                scratch.raster.rasterize_tile_mask_u16(
                                    params,
                                    arena,
                                    &mut scratch.cell_mask,
                                );
                                has_mask = true;
                            }
                        }
                        PatternDraw::Op { cell_id, paint } => {
                            if active_cell != Some(*cell_id) {
                                continue;
                            }
                            if !cell_dirty {
                                scratch.cell_buf.clear_rect(tw, th, LinearRgbaF32::TRANSPARENT);
                                cell_dirty = true;
                            }
                            render_pattern_op_f32(
                                cmd,
                                paint,
                                ox,
                                oy,
                                tx,
                                ty,
                                tw,
                                th,
                                tid,
                                arena,
                                gradients,
                                meshes,
                                images,
                                nested_scenes,
                                &mut scratch.raster,
                                &mut scratch.cell_buf,
                                &mut scratch.mesh_scratch,
                                &mut scratch.nested_scratch,
                                &mut span_buf,
                            );
                        }
                    }
                }

                if active_cell.is_some() && cell_dirty {
                    flush_cell_to_pat_f32(
                        &scratch.cell_buf,
                        &scratch.cell_mask,
                        has_mask,
                        tw,
                        th,
                        &mut scratch.pat_buf,
                    );
                    pat_dirty = true;
                }

                if pat_dirty && *alpha_scale < 1.0 {
                    let a = *alpha_scale;
                    for py in 0..th {
                        for px in &mut scratch.pat_buf.row_mut(py)[..tw] {
                            px.r *= a;
                            px.g *= a;
                            px.b *= a;
                            px.a *= a;
                        }
                    }
                }
                pat_dirty
            }
        }
    }
}

#[inline]
fn cell_local_transform(tile_rect: Rect, cx: i32, cy: i32, extend: ExtendMode) -> Affine2D {
    let rx0 = tile_rect.min_x;
    let ry0 = tile_rect.min_y;
    let rw = tile_rect.width();
    let rh = tile_rect.height();
    match extend {
        ExtendMode::Reflect => {
            let odd_x = (cx & 1) != 0;
            let odd_y = (cy & 1) != 0;
            let (sx, tx) = if odd_x {
                (-1.0, 2.0 * rx0 + ((cx + 1) as f32) * rw)
            } else {
                (1.0, (cx as f32) * rw)
            };
            let (sy, ty) = if odd_y {
                (-1.0, 2.0 * ry0 + ((cy + 1) as f32) * rh)
            } else {
                (1.0, (cy as f32) * rh)
            };
            Affine2D::from_coeffs(sx, 0.0, 0.0, sy, tx, ty)
        }
        _ => Affine2D::translate((cx as f32) * rw, (cy as f32) * rh),
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_op_paint(
    paint: &Paint,
    ctm: Affine2D,
    width: u32,
    height: u32,
    tolerance: f32,
    antialias: AntialiasMode,
    use_f32: bool,
    depth: u8,
    gradients: &mut Vec<PreparedGradient>,
    meshes: &mut Vec<PreparedMesh>,
    images: &mut Vec<PreparedImagePattern>,
    nested_scenes: &mut Vec<PreparedScenePattern>,
) -> Option<(PatternOpPaint, bool)> {
    match paint {
        Paint::Solid(c) => {
            if use_f32 {
                let lin = c.to_linear_f32();
                if lin.a <= 0.0 && lin.r == 0.0 && lin.g == 0.0 && lin.b == 0.0 {
                    return None;
                }
                Some((PatternOpPaint::SolidF32(lin), lin.a >= 1.0))
            } else {
                let lin = c.to_linear_rgba16();
                if lin.a == 0 {
                    return None;
                }
                Some((PatternOpPaint::Solid16(lin), lin.a == 65535))
            }
        }
        Paint::LinearGradient(g) => {
            let prep = PreparedGradient::prepare_linear(g, ctm, 1.0, use_f32)?;
            let opaque = prep.is_opaque();
            let idx = gradients.len();
            gradients.push(prep);
            Some((PatternOpPaint::Gradient(idx), opaque))
        }
        Paint::RadialGradient(g) => {
            let prep = PreparedGradient::prepare_radial(g, ctm, 1.0, use_f32)?;
            let opaque = prep.is_opaque();
            let idx = gradients.len();
            gradients.push(prep);
            Some((PatternOpPaint::Gradient(idx), opaque))
        }
        Paint::ConicGradient(g) => {
            let prep = PreparedGradient::prepare_conic(g, ctm, 1.0, use_f32)?;
            let opaque = prep.is_opaque();
            let idx = gradients.len();
            gradients.push(prep);
            Some((PatternOpPaint::Gradient(idx), opaque))
        }
        Paint::MeshGradient(m) => {
            let prep = PreparedMesh::prepare(m, ctm, 1.0, width, height, tolerance)?;
            let idx = meshes.len();
            meshes.push(prep);
            Some((PatternOpPaint::Mesh(idx), false))
        }
        Paint::ImagePattern(ip) => {
            let prep = PreparedImagePattern::prepare(ip, ctm, 1.0)?;
            let opaque = prep.is_opaque();
            let idx = images.len();
            images.push(prep);
            Some((PatternOpPaint::Image(idx), opaque))
        }
        Paint::ScenePattern(sp) => {
            let prep = PreparedScenePattern::prepare_depth(
                sp, ctm, 1.0, width, height, tolerance, antialias, use_f32, depth,
            )?;
            let idx = nested_scenes.len();
            nested_scenes.push(prep);
            Some((PatternOpPaint::Scene(idx), false))
        }
    }
}

// Disjoint-partition additive accumulation prevents seams across fractional/rotated cell borders.
fn flush_cell_to_pat_u16(
    cell_buf: &TileBuffer16,
    cell_mask: &[u16; TILE_AREA],
    has_mask: bool,
    tw: usize,
    th: usize,
    pat_buf: &mut TileBuffer16,
) {
    if !has_mask {
        for py in 0..th {
            let src = &cell_buf.row(py)[..tw];
            let dst = &mut pat_buf.row_mut(py)[..tw];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                if s.a != 0 {
                    d.r = d.r.saturating_add(s.r);
                    d.g = d.g.saturating_add(s.g);
                    d.b = d.b.saturating_add(s.b);
                    d.a = d.a.saturating_add(s.a);
                }
            }
        }
    } else {
        for py in 0..th {
            let src = &cell_buf.row(py)[..tw];
            let mask = &cell_mask[py * TILE_SIZE..py * TILE_SIZE + tw];
            let dst = &mut pat_buf.row_mut(py)[..tw];
            for ((d, &s), &m) in dst.iter_mut().zip(src.iter()).zip(mask.iter()) {
                if m == 0 || s.a == 0 {
                    continue;
                }
                let sc = if m == 65535 {
                    s
                } else {
                    LinearRgba16::new(
                        mul_u16(s.r, m),
                        mul_u16(s.g, m),
                        mul_u16(s.b, m),
                        mul_u16(s.a, m),
                    )
                };
                d.r = d.r.saturating_add(sc.r);
                d.g = d.g.saturating_add(sc.g);
                d.b = d.b.saturating_add(sc.b);
                d.a = d.a.saturating_add(sc.a);
            }
        }
    }
}

fn flush_cell_to_pat_f32(
    cell_buf: &TileBufferF32,
    cell_mask: &[u16; TILE_AREA],
    has_mask: bool,
    tw: usize,
    th: usize,
    pat_buf: &mut TileBufferF32,
) {
    const INV65535: f32 = 1.0 / 65535.0;
    if !has_mask {
        for py in 0..th {
            let src = &cell_buf.row(py)[..tw];
            let dst = &mut pat_buf.row_mut(py)[..tw];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                d.r += s.r;
                d.g += s.g;
                d.b += s.b;
                d.a = (d.a + s.a).min(1.0);
            }
        }
    } else {
        for py in 0..th {
            let src = &cell_buf.row(py)[..tw];
            let mask = &cell_mask[py * TILE_SIZE..py * TILE_SIZE + tw];
            let dst = &mut pat_buf.row_mut(py)[..tw];
            for ((d, &s), &m) in dst.iter_mut().zip(src.iter()).zip(mask.iter()) {
                if m == 0 {
                    continue;
                }
                let mf = (m as f32) * INV65535;
                d.r += s.r * mf;
                d.g += s.g * mf;
                d.b += s.b * mf;
                d.a = (d.a + s.a * mf).min(1.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pattern_op_u16(
    cmd: crate::math::arena::TileCmd,
    paint: &PatternOpPaint,
    ox: usize,
    oy: usize,
    tx: usize,
    ty: usize,
    tw: usize,
    th: usize,
    tid: usize,
    arena: &FrameArena,
    gradients: &[PreparedGradient],
    meshes: &[PreparedMesh],
    images: &[PreparedImagePattern],
    nested_scenes: &[PreparedScenePattern],
    raster: &mut TileRasterScratch,
    dst: &mut TileBuffer16,
    mesh_scratch: &mut Option<Box<MeshTileScratch16>>,
    nested_scratch: &mut Option<Box<ScenePatternScratch16>>,
    span_buf: &mut [LinearRgba16; TILE_SIZE],
) {
    match *paint {
        PatternOpPaint::Solid16(src) => match cmd.kind {
            TileCmdKind::SolidTile => fill_solid_tile_src_over_u16(dst, tw, th, src),
            TileCmdKind::PathFill => {
                let params = TileFillParams::from_cmd(cmd, tw, th);
                raster.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        fill_solid_span_src_over_u16(&mut dst.row_mut(y)[x0..x1], src);
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        fill_cov_span_src_over_u16(&mut dst.row_mut(y)[x0..x0 + cov.len()], cov, src);
                    }
                });
            }
            _ => {}
        },
        PatternOpPaint::Gradient(idx) => {
            let grad = &gradients[idx];
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        grad.eval_span_u16(ox, oy + py, &mut span_buf[..tw]);
                        blend_span_src_over_u16(&mut dst.row_mut(py)[..tw], &span_buf[..tw]);
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            let len = x1 - x0;
                            grad.eval_span_u16(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_span_src_over_u16(&mut dst.row_mut(y)[x0..x1], &span_buf[..len]);
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let len = cov.len();
                            grad.eval_span_u16(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_cov_span_src_over_u16(
                                &mut dst.row_mut(y)[x0..x0 + len],
                                cov,
                                &span_buf[..len],
                            );
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Image(idx) => {
            let img = &images[idx];
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        img.eval_span_u16(ox, oy + py, &mut span_buf[..tw]);
                        blend_span_src_over_u16(&mut dst.row_mut(py)[..tw], &span_buf[..tw]);
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            let len = x1 - x0;
                            img.eval_span_u16(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_span_src_over_u16(&mut dst.row_mut(y)[x0..x1], &span_buf[..len]);
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let len = cov.len();
                            img.eval_span_u16(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_cov_span_src_over_u16(
                                &mut dst.row_mut(y)[x0..x0 + len],
                                cov,
                                &span_buf[..len],
                            );
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Mesh(idx) => {
            let mesh = &meshes[idx];
            if !mesh.tile_has_tris(tid) {
                return;
            }
            let mode = if (cmd.flags & TILE_FLAG_CRISP_EDGES) != 0 {
                AntialiasMode::None
            } else {
                AntialiasMode::Analytic
            };
            let ms = mesh_scratch.get_or_insert_with(|| Box::new(MeshTileScratch16::new()));
            mesh.rasterize_tile_u16(tx, ty, tw, th, mode, ms);
            if ms.is_empty() {
                return;
            }
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        let mask = ms.row_mask(py);
                        if mask == 0 {
                            continue;
                        }
                        for (px, d) in dst.row_mut(py)[..tw].iter_mut().enumerate() {
                            if (mask & (1u32 << px)) != 0 {
                                *d = ms.resolve_pixel(px, py, mode).src_over(*d);
                            }
                        }
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            let mask = ms.row_mask(y);
                            if mask == 0 {
                                return;
                            }
                            for (px, d) in dst.row_mut(y).iter_mut().enumerate().take(x1).skip(x0) {
                                if (mask & (1u32 << px)) != 0 {
                                    *d = ms.resolve_pixel(px, y, mode).src_over(*d);
                                }
                            }
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let mask = ms.row_mask(y);
                            if mask == 0 {
                                return;
                            }
                            let row = dst.row_mut(y);
                            for (i, &c) in cov.iter().enumerate() {
                                let px = x0 + i;
                                if c != 0 && (mask & (1u32 << px)) != 0 {
                                    let s = ms.resolve_pixel(px, y, mode);
                                    if s.a != 0 {
                                        row[px] = s.scale_coverage(c).src_over(row[px]);
                                    }
                                }
                            }
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Scene(idx) => {
            let nested = &nested_scenes[idx];
            if !nested.tile_has_content(tid) {
                return;
            }
            let ns = nested_scratch.get_or_insert_with(|| Box::new(ScenePatternScratch16::new()));
            if !nested.rasterize_tile_u16(tx, ty, tw, th, ns) {
                return;
            }
            let src_buf = ns.pat_buf();
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        blend_span_src_over_u16(
                            &mut dst.row_mut(py)[..tw],
                            &src_buf.row(py)[..tw],
                        );
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            blend_span_src_over_u16(
                                &mut dst.row_mut(y)[x0..x1],
                                &src_buf.row(y)[x0..x1],
                            );
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let len = cov.len();
                            blend_cov_span_src_over_u16(
                                &mut dst.row_mut(y)[x0..x0 + len],
                                cov,
                                &src_buf.row(y)[x0..x0 + len],
                            );
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::SolidF32(_) => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pattern_op_f32(
    cmd: crate::math::arena::TileCmd,
    paint: &PatternOpPaint,
    ox: usize,
    oy: usize,
    tx: usize,
    ty: usize,
    tw: usize,
    th: usize,
    tid: usize,
    arena: &FrameArena,
    gradients: &[PreparedGradient],
    meshes: &[PreparedMesh],
    images: &[PreparedImagePattern],
    nested_scenes: &[PreparedScenePattern],
    raster: &mut TileRasterScratch,
    dst: &mut TileBufferF32,
    mesh_scratch: &mut Option<Box<MeshTileScratchF32>>,
    nested_scratch: &mut Option<Box<ScenePatternScratchF32>>,
    span_buf: &mut [LinearRgbaF32; TILE_SIZE],
) {
    match *paint {
        PatternOpPaint::SolidF32(src) => match cmd.kind {
            TileCmdKind::SolidTile => fill_solid_tile_src_over_f32(dst, tw, th, src),
            TileCmdKind::PathFill => {
                let params = TileFillParams::from_cmd(cmd, tw, th);
                raster.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        fill_solid_span_src_over_f32(&mut dst.row_mut(y)[x0..x1], src);
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        fill_cov_span_src_over_f32(
                            &mut dst.row_mut(y)[x0..x0 + cov.len()],
                            cov,
                            src,
                        );
                    }
                });
            }
            _ => {}
        },
        PatternOpPaint::Gradient(idx) => {
            let grad = &gradients[idx];
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        grad.eval_span_f32(ox, oy + py, &mut span_buf[..tw]);
                        blend_span_src_over_f32(&mut dst.row_mut(py)[..tw], &span_buf[..tw]);
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            let len = x1 - x0;
                            grad.eval_span_f32(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_span_src_over_f32(&mut dst.row_mut(y)[x0..x1], &span_buf[..len]);
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let len = cov.len();
                            grad.eval_span_f32(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_cov_span_src_over_f32(
                                &mut dst.row_mut(y)[x0..x0 + len],
                                cov,
                                &span_buf[..len],
                            );
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Image(idx) => {
            let img = &images[idx];
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        img.eval_span_f32(ox, oy + py, &mut span_buf[..tw]);
                        blend_span_src_over_f32(&mut dst.row_mut(py)[..tw], &span_buf[..tw]);
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            let len = x1 - x0;
                            img.eval_span_f32(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_span_src_over_f32(&mut dst.row_mut(y)[x0..x1], &span_buf[..len]);
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let len = cov.len();
                            img.eval_span_f32(ox + x0, oy + y, &mut span_buf[..len]);
                            blend_cov_span_src_over_f32(
                                &mut dst.row_mut(y)[x0..x0 + len],
                                cov,
                                &span_buf[..len],
                            );
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Mesh(idx) => {
            let mesh = &meshes[idx];
            if !mesh.tile_has_tris(tid) {
                return;
            }
            let mode = if (cmd.flags & TILE_FLAG_CRISP_EDGES) != 0 {
                AntialiasMode::None
            } else {
                AntialiasMode::Analytic
            };
            let ms = mesh_scratch.get_or_insert_with(|| Box::new(MeshTileScratchF32::new()));
            mesh.rasterize_tile_f32(tx, ty, tw, th, mode, ms);
            if ms.is_empty() {
                return;
            }
            const INV65535: f32 = 1.0 / 65535.0;
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        let mask = ms.row_mask(py);
                        if mask == 0 {
                            continue;
                        }
                        for (px, d) in dst.row_mut(py)[..tw].iter_mut().enumerate() {
                            if (mask & (1u32 << px)) != 0 {
                                *d = ms.resolve_pixel(px, py, mode).src_over(*d);
                            }
                        }
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            let mask = ms.row_mask(y);
                            if mask == 0 {
                                return;
                            }
                            for (px, d) in dst.row_mut(y).iter_mut().enumerate().take(x1).skip(x0) {
                                if (mask & (1u32 << px)) != 0 {
                                    *d = ms.resolve_pixel(px, y, mode).src_over(*d);
                                }
                            }
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let mask = ms.row_mask(y);
                            if mask == 0 {
                                return;
                            }
                            let row = dst.row_mut(y);
                            for (i, &c) in cov.iter().enumerate() {
                                let px = x0 + i;
                                if c != 0 && (mask & (1u32 << px)) != 0 {
                                    let s = ms.resolve_pixel(px, y, mode);
                                    let cf = (c as f32) * INV65535;
                                    let sc = LinearRgbaF32::new(
                                        s.r * cf,
                                        s.g * cf,
                                        s.b * cf,
                                        s.a * cf,
                                    );
                                    row[px] = sc.src_over(row[px]);
                                }
                            }
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Scene(idx) => {
            let nested = &nested_scenes[idx];
            if !nested.tile_has_content(tid) {
                return;
            }
            let ns = nested_scratch.get_or_insert_with(|| Box::new(ScenePatternScratchF32::new()));
            if !nested.rasterize_tile_f32(tx, ty, tw, th, ns) {
                return;
            }
            let src_buf = ns.pat_buf();
            match cmd.kind {
                TileCmdKind::SolidTile => {
                    for py in 0..th {
                        blend_span_src_over_f32(
                            &mut dst.row_mut(py)[..tw],
                            &src_buf.row(py)[..tw],
                        );
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tw, th);
                    raster.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            blend_span_src_over_f32(
                                &mut dst.row_mut(y)[x0..x1],
                                &src_buf.row(y)[x0..x1],
                            );
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            let len = cov.len();
                            blend_cov_span_src_over_f32(
                                &mut dst.row_mut(y)[x0..x0 + len],
                                cov,
                                &src_buf.row(y)[x0..x0 + len],
                            );
                        }
                    });
                }
                _ => {}
            }
        }
        PatternOpPaint::Solid16(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::affine::Point;
    use crate::math::color::{Color, ColorSpace};
    use crate::math::dither::DitherMode;
    use crate::math::float::sincos_f32;
    use crate::paint::{LinearGradient, MeshGradient, MeshPatch};
    use crate::scene::Context;

    fn make_checkerboard_image(w: u32, h: u32) -> Image {
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                if ((x + y) & 1) == 0 {
                    pixels.push(LinearRgba16::WHITE);
                } else {
                    pixels.push(LinearRgba16::BLACK);
                }
            }
        }
        Image::from_linear_rgba16(w, h, pixels).unwrap()
    }

    fn build_star_path(cx: f32, cy: f32, r_outer: f32, r_inner: f32) -> Path {
        let mut pb = PathBuilder::new();
        for i in 0..10 {
            let angle = -core::f32::consts::FRAC_PI_2 + (i as f32) * core::f32::consts::PI / 5.0;
            let r = if (i & 1) == 0 { r_outer } else { r_inner };
            let (s, c) = sincos_f32(angle);
            let x = cx + r * c;
            let y = cy + r * s;
            if i == 0 {
                pb.move_to(x, y);
            } else {
                pb.line_to(x, y);
            }
        }
        pb.close();
        pb.finish()
    }

    #[test]
    fn checkerboard_downscale_0_13x_preserves_50_percent_linear_luminance() {
        for (cw, ch) in [(256u32, 256u32), (127, 127)] {
            let checker = make_checkerboard_image(cw, ch);
            for filter in [FilterMode::Bilinear, FilterMode::Bicubic] {
                let pat = ImagePattern::new(checker.clone())
                    .with_filter(filter)
                    .with_extend(ExtendMode::Repeat)
                    .with_transform(Affine2D::scale(0.13, 0.13));

                let mut surf =
                    Surface::try_new(64, 64, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb)
                        .unwrap();
                {
                    let mut ctx = Context::new(&mut surf);
                    ctx.set_paint(pat);
                    ctx.paint();
                }

                let mut sum_lum = 0.0f64;
                for y in 4..60u32 {
                    for x in 4..60u32 {
                        let px = surf.pixel_at_f32(x, y).unwrap();
                        sum_lum += (px.r as f64 + px.g as f64 + px.b as f64) / 3.0;
                        assert!(abs_f32(px.a - 1.0) < 1e-4);
                    }
                }
                let mean_lum = sum_lum / (56.0 * 56.0);
                assert!(
                    (mean_lum - 0.5).abs() < 0.005,
                    "checker {cw}x{ch} filter={filter:?}: expected mean linear luminance ~0.500, got {mean_lum}"
                );
            }
        }
    }

    #[test]
    fn odd_dimension_mipmap_pyramid_exact_energy_conservation() {
        for (w, h) in [(5u32, 3u32), (7, 11), (13, 1), (1, 9), (17, 19)] {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let a = (((x * 37 + y * 53 + 17) % 256) as u16) * 257;
                    let r = mul_u16((((x * 97 + y * 13) % 256) as u16) * 257, a);
                    let g = mul_u16((((x * 29 + y * 71) % 256) as u16) * 257, a);
                    let b = mul_u16((((x * 61 + y * 43) % 256) as u16) * 257, a);
                    pixels.push(LinearRgba16::new(r, g, b, a));
                }
            }
            let img = Image::from_linear_rgba16(w, h, pixels).unwrap();
            img.ensure_mipmaps();

            let level_mean = |lvl: usize| -> [f64; 4] {
                let (lw, lh, data) = img.mip_level(lvl).unwrap();
                let n = (lw as f64) * (lh as f64);
                let mut s = [0.0f64; 4];
                for p in data {
                    s[0] += p.r as f64;
                    s[1] += p.g as f64;
                    s[2] += p.b as f64;
                    s[3] += p.a as f64;
                    assert!(p.r <= p.a && p.g <= p.a && p.b <= p.a);
                }
                [s[0] / n, s[1] / n, s[2] / n, s[3] / n]
            };

            let m0 = level_mean(0);
            let levels = img.mip_level_count();
            let (last_w, last_h, _) = img.mip_level(levels - 1).unwrap();
            assert_eq!((last_w, last_h), (1, 1));

            for l in 1..levels {
                let ml = level_mean(l);
                for ch in 0..4 {
                    assert!(
                        (ml[ch] - m0[ch]).abs() < 3.0,
                        "dim={w}x{h} level={l} ch={ch}: m0={} ml={}",
                        m0[ch],
                        ml[ch]
                    );
                }
            }
        }
    }

    #[test]
    fn bicubic_preserves_premultiplied_invariant_on_high_contrast_alpha_edges() {
        // High-contrast alpha transitions designed to maximize Mitchell-Netravali negative-lobe ringing:
        // opaque bright colors immediately adjacent to transparent and semi-transparent black.
        let w = 8u32;
        let h = 8u32;
        let mut pixels = vec![LinearRgba16::TRANSPARENT; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                pixels[y * (w as usize) + x] = match (x, y) {
                    (0..=3, 0..=3) => LinearRgba16::WHITE,
                    (4..=5, 0..=3) => LinearRgba16::new(0, 0, 0, 32768),
                    (2, 5) => LinearRgba16::new(65535, 0, 0, 65535), // isolated bright red impulse
                    (5, 5) => LinearRgba16::new(0, 65535, 0, 65535), // isolated bright green impulse
                    _ => LinearRgba16::TRANSPARENT,
                };
            }
        }
        let img = Image::from_linear_rgba16(w, h, pixels).unwrap();

        for extend in [
            ExtendMode::Pad,
            ExtendMode::Repeat,
            ExtendMode::Reflect,
            ExtendMode::Transparent,
        ] {
            for iy in -20..180 {
                let v = (iy as f64) * 0.05;
                for ix in -20..180 {
                    let u = (ix as f64) * 0.05;
                    let c = sample_level_f32(
                        img.pixels(),
                        w,
                        h,
                        u,
                        v,
                        FilterMode::Bicubic,
                        extend,
                    );
                    assert!(
                        c.a >= 0.0
                            && c.a <= 1.0
                            && c.r >= 0.0
                            && c.g >= 0.0
                            && c.b >= 0.0
                            && c.r <= c.a + 1e-7
                            && c.g <= c.a + 1e-7
                            && c.b <= c.a + 1e-7,
                        "premultiplied invariant violated at ({u},{v}) extend={extend:?}: {c:?}"
                    );
                    let c16 = c.to_linear_rgba16();
                    assert!(
                        c16.r <= c16.a && c16.g <= c16.a && c16.b <= c16.a,
                        "u16 invariant violated at ({u},{v}): {c16:?}"
                    );
                }
            }
        }

        // Partition of unity: solid image sampled with Bicubic reproduces exact color everywhere.
        let solid_px = LinearRgba16::new(40000, 20000, 10000, 50000);
        let solid = Image::from_linear_rgba16(4, 4, vec![solid_px; 16]).unwrap();
        let s = sample_level_f32(solid.pixels(), 4, 4, 1.73, 2.29, FilterMode::Bicubic, ExtendMode::Pad)
            .to_linear_rgba16();
        assert!(
            s.r.abs_diff(solid_px.r) <= 1
                && s.g.abs_diff(solid_px.g) <= 1
                && s.b.abs_diff(solid_px.b) <= 1
                && s.a.abs_diff(solid_px.a) <= 1,
            "got={s:?} want={solid_px:?}"
        );
    }

    #[test]
    fn image_extend_modes_filters_and_codec_decoders() {
        // 3x1 distinct texels: RED, GREEN, BLUE
        let tex = Image::from_linear_rgba16(
            3,
            1,
            vec![
                LinearRgba16::new(65535, 0, 0, 65535),
                LinearRgba16::new(0, 65535, 0, 65535),
                LinearRgba16::new(0, 0, 65535, 65535),
            ],
        )
        .unwrap();

        let sample_x = |x: f64, extend: ExtendMode| -> LinearRgba16 {
            sample_level_f32(tex.pixels(), 3, 1, x, 0.5, FilterMode::Nearest, extend)
                .to_linear_rgba16()
        };

        // Pad clamps to edge texels
        assert_eq!(sample_x(-2.5, ExtendMode::Pad).r, 65535);
        assert_eq!(sample_x(5.5, ExtendMode::Pad).b, 65535);
        // Repeat wraps modulo 3: -1 -> 2 (BLUE), 3 -> 0 (RED)
        assert_eq!(sample_x(-0.5, ExtendMode::Repeat).b, 65535);
        assert_eq!(sample_x(3.5, ExtendMode::Repeat).r, 65535);
        // Reflect mirrors: -1 -> 0 (RED), 3 -> 2 (BLUE), 4 -> 1 (GREEN), 5 -> 0 (RED)
        assert_eq!(sample_x(-0.5, ExtendMode::Reflect).r, 65535);
        assert_eq!(sample_x(3.5, ExtendMode::Reflect).b, 65535);
        assert_eq!(sample_x(4.5, ExtendMode::Reflect).g, 65535);
        assert_eq!(sample_x(5.5, ExtendMode::Reflect).r, 65535);
        // Transparent returns zero outside [0, 3)
        assert_eq!(sample_x(-0.5, ExtendMode::Transparent), LinearRgba16::TRANSPARENT);
        assert_eq!(sample_x(3.5, ExtendMode::Transparent), LinearRgba16::TRANSPARENT);

        // Surface -> PNG -> Image::from_png_bytes -> Context render round-trip
        #[cfg(feature = "codec-png")]
        {
            let mut src_surf = Surface::new_rgba8(16, 16).unwrap();
            {
                let mut ctx = Context::new(&mut src_surf);
                ctx.set_dither_mode(DitherMode::None);
                ctx.clear(Color::from_hex(0x2244CC));
                ctx.set_paint(Color::from_hex(0xFFAA00));
                ctx.rectangle(4.0, 4.0, 8.0, 8.0);
                ctx.fill_current();
            }
            let png = crate::codec::png::encode_png(src_surf.as_ref()).unwrap();
            let decoded_img = Image::from_png_bytes(&png).unwrap();
            assert_eq!((decoded_img.width(), decoded_img.height()), (16, 16));
            assert!(decoded_img.is_opaque());

            let mut dst_surf = Surface::new_rgba8(32, 32).unwrap();
            {
                let mut ctx = Context::new(&mut dst_surf);
                ctx.set_dither_mode(DitherMode::None);
                ctx.set_paint(
                    ImagePattern::new(decoded_img)
                        .with_filter(FilterMode::Nearest)
                        .with_extend(ExtendMode::Repeat),
                );
                ctx.paint();
            }
            // Cell (0,0) center (8,8) and repeated cell (1,1) center (24,24) both match orange!
            let p0 = &dst_surf.row(8).unwrap()[8 * 4..8 * 4 + 4];
            let p1 = &dst_surf.row(24).unwrap()[24 * 4..24 * 4 + 4];
            assert_eq!(p0, &[0xFF, 0xAA, 0x00, 0xFF]);
            assert_eq!(p0, p1);
        }
    }

    #[test]
    fn vector_scene_pattern_star_10x_zoom_is_razor_sharp_with_zero_pixelation() {
        // Build a 20x20 vector star pattern cell and zoom 10x -> each cell is 200x200 px!
        let star = build_star_path(10.0, 10.0, 8.5, 3.6);
        let mut scene = PatternScene::new();
        scene.fill(star.clone(), FillRule::NonZero, Color::from_hex(0xFFCC00));

        let pat = ScenePattern::new(scene, Rect::from_xywh(0.0, 0.0, 20.0, 20.0))
            .with_extend(ExtendMode::Repeat)
            .with_transform(Affine2D::scale(10.0, 10.0));

        // Render 400x200 viewport containing two side-by-side 200x200 cells!
        let mut pat_surf = Surface::new_rgba8(400, 200).unwrap();
        {
            let mut ctx = Context::new(&mut pat_surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::from_hex(0x101828));
            ctx.set_paint(pat);
            ctx.paint();
        }

        // Render direct 10x-zoomed reference star onto 200x200 surface:
        let mut ref_surf = Surface::new_rgba8(200, 200).unwrap();
        {
            let mut ctx = Context::new(&mut ref_surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::from_hex(0x101828));
            ctx.scale(10.0, 10.0);
            ctx.set_paint(Color::from_hex(0xFFCC00));
            ctx.fill(&star, FillRule::NonZero);
        }

        // Compare cell (0,0) [0..200] bit-for-bit against the direct 10x vector render,
        // and cell (1,0) [200..400] (shifted by non-tile-aligned +200px) within <= 1 sRGB LSB!
        for y in 0..200u32 {
            let ref_row = ref_surf.row(y).unwrap();
            let pat_row = pat_surf.row(y).unwrap();
            assert_eq!(
                &pat_row[0..200 * 4],
                &ref_row[0..200 * 4],
                "cell (0,0) diverged from native 10x vector star at row {y}"
            );
            for i in 0..200 * 4 {
                let a = pat_row[200 * 4 + i];
                let b = ref_row[i];
                assert!(
                    a.abs_diff(b) <= 1,
                    "cell (1,0) diverged from native 10x vector star at row {y} byte {i}: got {a}, want {b}"
                );
            }
        }
    }

    #[test]
    fn vector_scene_pattern_cell_clipping_fractional_seam_reflect_and_nested_paints() {
        // 1. Disjoint-cell additive seam check: opaque cell tiled under rotated + fractional scale
        //    must produce ZERO hairline seams anywhere across the viewport!
        let mut bg_scene = PatternScene::new();
        let mut rpb = PathBuilder::new();
        rpb.push_rect(Rect::from_xywh(-5.0, -5.0, 30.0, 30.0)); // deliberately oversized past tile_rect!
        bg_scene.fill(rpb.finish(), FillRule::NonZero, Color::from_hex(0x00CC88));

        let pat_seam = ScenePattern::new(bg_scene, Rect::from_xywh(0.0, 0.0, 20.0, 20.0))
            .with_extend(ExtendMode::Repeat)
            .with_transform(Affine2D::rotate(0.25).pre_concat(Affine2D::scale(1.07, 1.07)));

        let mut s_seam = Surface::new_rgba8(96, 96).unwrap();
        {
            let mut ctx = Context::new(&mut s_seam);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::RED); // any crack would leak red!
            ctx.set_paint(pat_seam);
            ctx.paint();
        }
        for y in 0..96u32 {
            let row = s_seam.row(y).unwrap();
            for x in 0..96usize {
                let px = &row[x * 4..x * 4 + 4];
                assert!(
                    px[0] <= 2 && px[1] >= 200 && px[3] == 255,
                    "seam leak at ({x},{y}): {px:?}"
                );
            }
        }

        // 2. Oversized circle in ExtendMode::Transparent is strictly clipped to tile_rect [0..20]x[0..20]
        let mut clip_scene = PatternScene::new();
        let mut cpb = PathBuilder::new();
        cpb.push_circle(10.0, 10.0, 18.0); // extends 8px outside tile_rect on all sides
        clip_scene.fill(cpb.finish(), FillRule::NonZero, Color::BLUE);

        let pat_clip = ScenePattern::new(clip_scene, Rect::from_xywh(0.0, 0.0, 20.0, 20.0))
            .with_extend(ExtendMode::Transparent)
            .with_transform(Affine2D::translate(12.0, 12.0));

        let mut s_clip = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_clip);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.set_paint(pat_clip);
            ctx.paint();
        }
        // Inside tile_rect at (22, 22): pure blue
        assert_eq!(&s_clip.row(22).unwrap()[22 * 4..22 * 4 + 4], &[0, 0, 255, 255]);
        // Outside tile_rect at (34, 22) (inside unclipped circle radius, but outside 12+20=32!): black
        assert_eq!(&s_clip.row(22).unwrap()[34 * 4..34 * 4 + 4], &[0, 0, 0, 255]);

        // 3. ExtendMode::Reflect mirrors asymmetric shape horizontally & vertically
        let mut asym = PatternScene::new();
        let mut tpb = PathBuilder::new();
        tpb.push_rect(Rect::from_xywh(0.0, 0.0, 8.0, 8.0)); // top-left corner of 20x20 cell
        asym.fill(tpb.finish(), FillRule::NonZero, Color::RED);

        let pat_ref = ScenePattern::new(asym, Rect::from_xywh(0.0, 0.0, 20.0, 20.0))
            .with_extend(ExtendMode::Reflect);
        let mut s_ref = Surface::new_rgba8(40, 40).unwrap();
        {
            let mut ctx = Context::new(&mut s_ref);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.set_paint(pat_ref);
            ctx.paint();
        }
        // Cell (0,0): top-left (4,4) is RED, top-right (16,4) is BLACK
        assert_eq!(&s_ref.row(4).unwrap()[4 * 4..4 * 4 + 4], &[255, 0, 0, 255]);
        assert_eq!(&s_ref.row(4).unwrap()[16 * 4..16 * 4 + 4], &[0, 0, 0, 255]);
        // Cell (1,0) mirrored in X: left (24,4) is BLACK, right (36,4) is RED!
        assert_eq!(&s_ref.row(4).unwrap()[24 * 4..24 * 4 + 4], &[0, 0, 0, 255]);
        assert_eq!(&s_ref.row(4).unwrap()[36 * 4..36 * 4 + 4], &[255, 0, 0, 255]);
        // Cell (0,1) mirrored in Y: top (4,24) is BLACK, bottom (4,36) is RED!
        assert_eq!(&s_ref.row(24).unwrap()[4 * 4..4 * 4 + 4], &[0, 0, 0, 255]);
        assert_eq!(&s_ref.row(36).unwrap()[4 * 4..4 * 4 + 4], &[255, 0, 0, 255]);
        // Cell (1,1) mirrored in X & Y: bottom-right (36,36) is RED!
        assert_eq!(&s_ref.row(36).unwrap()[36 * 4..36 * 4 + 4], &[255, 0, 0, 255]);

        // 4. Stroke + Gradient + Mesh inside PatternScene, clipped by circle PathFill & f32 HDR pipeline
        let mut rich = PatternScene::new();
        let mut lpb = PathBuilder::new();
        lpb.move_to(2.0, 16.0).line_to(30.0, 16.0);
        let grad = LinearGradient::new(Point::new(0.0, 0.0), Point::new(32.0, 0.0))
            .add_stop(0.0, Color::RED)
            .add_stop(1.0, Color::BLUE);
        rich.stroke(lpb.finish(), &StrokeStyle::new(6.0), grad);
        let mesh = MeshGradient::new().add_patch(MeshPatch::bilinear(
            Point::new(4.0, 2.0),
            Point::new(28.0, 2.0),
            Point::new(28.0, 10.0),
            Point::new(4.0, 10.0),
            [Color::GREEN; 4],
        ));
        let mut mpb = PathBuilder::new();
        mpb.push_rect(Rect::from_xywh(4.0, 2.0, 24.0, 8.0));
        rich.fill(mpb.finish(), FillRule::NonZero, mesh);

        let rich_pat = ScenePattern::new(rich, Rect::from_xywh(0.0, 0.0, 32.0, 32.0));
        let mut s_hdr =
            Surface::try_new(64, 64, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_hdr);
            ctx.clear(Color::BLACK);
            ctx.set_paint(rich_pat);
            let mut outer = PathBuilder::new();
            outer.push_circle(32.0, 32.0, 28.0);
            ctx.fill(&outer.finish(), FillRule::NonZero);
        }
        // Outside outer circle (2, 2): untouched black
        let out_px = s_hdr.pixel_at_f32(2, 2).unwrap();
        assert!(out_px.r < 1e-4 && out_px.g < 1e-4 && out_px.b < 1e-4);
        // Inside circle on green mesh bar of cell (1,1) at (48, 38): strong green
        let in_px = s_hdr.pixel_at_f32(48, 38).unwrap();
        assert!(in_px.g > 0.9, "in_px={in_px:?}");
    }

    #[test]
    fn scene_pattern_extreme_minification_fallback_and_hostile_inputs() {
        // 2x2 black-and-white vector checkerboard in 20x20 cell scaled down to 0.02x (>10,000 cells!)
        let mut cb = PatternScene::new();
        let mut bg = PathBuilder::new();
        bg.push_rect(Rect::from_xywh(0.0, 0.0, 20.0, 20.0));
        cb.fill(bg.finish(), FillRule::NonZero, Color::BLACK);
        let mut w = PathBuilder::new();
        w.push_rect(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        w.push_rect(Rect::from_xywh(10.0, 10.0, 10.0, 10.0));
        cb.fill(w.finish(), FillRule::NonZero, Color::WHITE);

        let tiny = ScenePattern::new(cb, Rect::from_xywh(0.0, 0.0, 20.0, 20.0))
            .with_extend(ExtendMode::Repeat)
            .with_transform(Affine2D::scale(0.02, 0.02));

        let mut surf =
            Surface::try_new(64, 64, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_paint(tiny);
            ctx.paint();
        }
        let px = surf.pixel_at_f32(32, 32).unwrap();
        assert!(
            abs_f32(px.r - 0.5) < 0.03 && abs_f32(px.a - 1.0) < 0.01,
            "minified fallback expected ~0.5 linear gray, got {px:?}"
        );

        // Hostile / degenerate inputs must never panic
        let mut s2 = Surface::new_rgba8(32, 32).unwrap();
        {
            let mut ctx = Context::new(&mut s2);
            ctx.set_paint(ScenePattern::new(PatternScene::new(), Rect::EMPTY));
            ctx.paint();

            let mut sc = PatternScene::new();
            let mut pb = PathBuilder::new();
            pb.push_rect(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
            sc.fill(pb.finish(), FillRule::NonZero, Color::RED);
            ctx.set_paint(
                ScenePattern::new(sc, Rect::from_xywh(0.0, 0.0, 10.0, 10.0))
                    .with_transform(Affine2D::scale(0.0, 0.0)),
            );
            ctx.paint();

            let img = make_checkerboard_image(2, 2);
            ctx.set_paint(
                ImagePattern::new(img)
                    .with_filter(FilterMode::Bicubic)
                    .with_transform(Affine2D::translate(1.0e20, -1.0e20)),
            );
            ctx.paint();
        }
    }
}
