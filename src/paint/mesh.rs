#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::geom::flatten::wang_cubic_subdivs;
use crate::math::affine::{Affine2D, Point};
use crate::math::arena::{TILE_AREA, TILE_SIZE};
use crate::math::color::{Color, LinearRgba16, LinearRgbaF32, Oklab, srgb_to_linear_f32};
use crate::math::fixed::Fixed24_8;
use crate::math::float::{abs_f32, ceil_f32, clamp_finite_f32, sqrt_f32};
use crate::paint::gradient::InterpolationSpace;
use crate::raster::AntialiasMode;

pub const MAX_MESH_SUBDIVS: usize = 128;
const NO_NODE: u32 = u32::MAX;

// 4x Rotated Grid Super-Sampling offsets relative to pixel center (128, 128) in 24.8 fixed point.
// Sample positions inside [0, 256)^2: (96, 32), (224, 96), (32, 160), (160, 224).
const RGSS_OFF_X: [i128; 4] = [-32, 96, -96, 32];
const RGSS_OFF_Y: [i128; 4] = [-96, -32, 32, 96];

/// A bicubic tensor-product (PDF Type 7) or Coons (PDF Type 6) gradient patch.
///
/// Control points are indexed as `points[v][u]` (`v` in `0..4`, `u` in `0..4`):
/// - Corner 0 (`u = 0, v = 0`): `points[0][0]`
/// - Corner 1 (`u = 1, v = 0`): `points[0][3]`
/// - Corner 2 (`u = 1, v = 1`): `points[3][3]`
/// - Corner 3 (`u = 0, v = 1`): `points[3][0]`
///
/// Corner colors are in perimeter order: `[C0, C1, C2, C3]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshPatch {
    pub points: [[Point; 4]; 4],
    pub colors: [Color; 4],
}

impl MeshPatch {
    #[inline]
    pub const fn tensor_product(points: [[Point; 4]; 4], colors: [Color; 4]) -> Self {
        Self { points, colors }
    }

    /// Constructs a Coons patch from 12 perimeter boundary control points in order:
    /// `[C0, t1, t2, C1, r1, r2, C2, b1, b2, C3, l1, l2]` and corner colors `[C0, C1, C2, C3]`.
    pub fn coons(boundary: [Point; 12], colors: [Color; 4]) -> Self {
        let mut points = [[Point::ZERO; 4]; 4];
        // Top edge (v = 0, u: 0 -> 1): C0 -> C1
        points[0][0] = boundary[0];
        points[0][1] = boundary[1];
        points[0][2] = boundary[2];
        points[0][3] = boundary[3];
        // Right edge (u = 1, v: 0 -> 1): C1 -> C2
        points[1][3] = boundary[4];
        points[2][3] = boundary[5];
        points[3][3] = boundary[6];
        // Bottom edge (v = 1, u: 1 -> 0): C2 -> C3
        points[3][2] = boundary[7];
        points[3][1] = boundary[8];
        points[3][0] = boundary[9];
        // Left edge (u = 0, v: 1 -> 0): C3 -> C0
        points[2][0] = boundary[10];
        points[1][0] = boundary[11];

        Self::compute_coons_interior(&mut points);
        Self { points, colors }
    }

    /// Constructs a Coons patch from 4 oriented boundary cubic curves:
    /// - `top`: `u: 0 -> 1` at `v = 0` (`C0 -> C1`)
    /// - `bottom`: `u: 0 -> 1` at `v = 1` (`C3 -> C2`)
    /// - `left`: `v: 0 -> 1` at `u = 0` (`C0 -> C3`)
    /// - `right`: `v: 0 -> 1` at `u = 1` (`C1 -> C2`)
    /// - `colors`: `[C0, C1, C2, C3]`
    pub fn coons_curves(
        top: [Point; 4],
        bottom: [Point; 4],
        left: [Point; 4],
        right: [Point; 4],
        colors: [Color; 4],
    ) -> Self {
        let mut points = [[Point::ZERO; 4]; 4];
        points[0] = top;
        points[3] = bottom;
        points[1][0] = left[1];
        points[2][0] = left[2];
        points[1][3] = right[1];
        points[2][3] = right[2];
        Self::compute_coons_interior(&mut points);
        Self { points, colors }
    }

    /// Constructs a straight-edged bilinear quad patch from 4 corners `[C0, C1, C2, C3]`.
    pub fn bilinear(p0: Point, p1: Point, p2: Point, p3: Point, colors: [Color; 4]) -> Self {
        let top = linear_cubic(p0, p1);
        let bottom = linear_cubic(p3, p2);
        let left = linear_cubic(p0, p3);
        let right = linear_cubic(p1, p2);
        Self::coons_curves(top, bottom, left, right, colors)
    }

    /// Computes the 4 interior bicubic control points from the 12 boundary points
    /// using the exact PDF 1.7 (§8.7.4.5.8) / Cairo Coons patch formula.
    pub fn compute_coons_interior(p: &mut [[Point; 4]; 4]) {
        p[1][1] = coons_interior_point(
            p[0][0], p[0][1], p[1][0], p[0][3], p[3][0], p[3][1], p[1][3], p[3][3],
        );
        p[1][2] = coons_interior_point(
            p[0][3], p[0][2], p[1][3], p[0][0], p[3][3], p[3][2], p[1][0], p[3][0],
        );
        p[2][1] = coons_interior_point(
            p[3][0], p[3][1], p[2][0], p[3][3], p[0][0], p[0][1], p[2][3], p[0][3],
        );
        p[2][2] = coons_interior_point(
            p[3][3], p[3][2], p[2][3], p[3][0], p[0][3], p[0][2], p[2][0], p[0][0],
        );
    }

    /// Evaluates the exact tensor-product bicubic surface `S(u, v)` at `(u, v) in [0, 1]^2`.
    pub fn eval_point(&self, u: f32, v: f32) -> Point {
        let bu = bernstein3(u);
        let bv = bernstein3(v);
        let mut x = 0.0f64;
        let mut y = 0.0f64;
        for (j, &bj) in bv.iter().enumerate() {
            for (i, &bi) in bu.iter().enumerate() {
                let w = (bi as f64) * (bj as f64);
                x += w * (self.points[j][i].x as f64);
                y += w * (self.points[j][i].y as f64);
            }
        }
        Point::new(x as f32, y as f32)
    }

    pub fn is_finite(&self) -> bool {
        for row in &self.points {
            for p in row {
                if !p.x.is_finite() || !p.y.is_finite() {
                    return false;
                }
            }
        }
        true
    }
}

#[inline]
fn linear_cubic(a: Point, b: Point) -> [Point; 4] {
    [
        a,
        Point::new((2.0 * a.x + b.x) * (1.0 / 3.0), (2.0 * a.y + b.y) * (1.0 / 3.0)),
        Point::new((a.x + 2.0 * b.x) * (1.0 / 3.0), (a.y + 2.0 * b.y) * (1.0 / 3.0)),
        b,
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn coons_interior_point(
    c_near: Point,
    e_u: Point,
    e_v: Point,
    c_adj_u: Point,
    c_adj_v: Point,
    opp_u: Point,
    opp_v: Point,
    c_far: Point,
) -> Point {
    const INV9: f64 = 1.0 / 9.0;
    let x = (-4.0 * (c_near.x as f64)
        + 6.0 * ((e_u.x as f64) + (e_v.x as f64))
        - 2.0 * ((c_adj_u.x as f64) + (c_adj_v.x as f64))
        + 3.0 * ((opp_u.x as f64) + (opp_v.x as f64))
        - (c_far.x as f64))
        * INV9;
    let y = (-4.0 * (c_near.y as f64)
        + 6.0 * ((e_u.y as f64) + (e_v.y as f64))
        - 2.0 * ((c_adj_u.y as f64) + (c_adj_v.y as f64))
        + 3.0 * ((opp_u.y as f64) + (opp_v.y as f64))
        - (c_far.y as f64))
        * INV9;
    Point::new(x as f32, y as f32)
}

#[inline]
fn bernstein3(t: f32) -> [f32; 4] {
    let s = 1.0 - t;
    let s2 = s * s;
    let t2 = t * t;
    [s2 * s, 3.0 * s2 * t, 3.0 * s * t2, t2 * t]
}

/// Cairo `cairo_mesh_pattern` compatible incremental builder for a single `MeshPatch`.
#[derive(Debug, Clone)]
pub struct MeshPatchBuilder {
    has_start: bool,
    current: Point,
    edges: usize,
    points: [[Point; 4]; 4],
    interior_set: [bool; 4],
    colors: [Color; 4],
}

impl Default for MeshPatchBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshPatchBuilder {
    pub const fn new() -> Self {
        Self {
            has_start: false,
            current: Point::ZERO,
            edges: 0,
            points: [[Point::ZERO; 4]; 4],
            interior_set: [false; 4],
            colors: [Color::TRANSPARENT; 4],
        }
    }

    pub fn move_to(&mut self, p: Point) -> &mut Self {
        if self.edges == 0 {
            self.points[0][0] = p;
            self.current = p;
            self.has_start = true;
        }
        self
    }

    pub fn line_to(&mut self, p: Point) -> &mut Self {
        if !self.has_start {
            return self.move_to(p);
        }
        let seg = linear_cubic(self.current, p);
        self.curve_to(seg[1], seg[2], seg[3])
    }

    pub fn curve_to(&mut self, c1: Point, c2: Point, p: Point) -> &mut Self {
        if !self.has_start || self.edges >= 4 {
            return self;
        }
        match self.edges {
            0 => {
                self.points[0][1] = c1;
                self.points[0][2] = c2;
                self.points[0][3] = p;
            }
            1 => {
                self.points[1][3] = c1;
                self.points[2][3] = c2;
                self.points[3][3] = p;
            }
            2 => {
                self.points[3][2] = c1;
                self.points[3][1] = c2;
                self.points[3][0] = p;
            }
            3 => {
                self.points[2][0] = c1;
                self.points[1][0] = c2;
            }
            _ => {}
        }
        self.current = p;
        self.edges += 1;
        self
    }

    /// Sets explicit interior control point (`0` near C0 `[1][1]`, `1` near C1 `[1][2]`,
    /// `2` near C2 `[2][2]`, `3` near C3 `[2][1]`). Unset interior points use Coons formula.
    pub fn set_control_point(&mut self, corner_idx: usize, p: Point) -> &mut Self {
        match corner_idx {
            0 => {
                self.points[1][1] = p;
                self.interior_set[0] = true;
            }
            1 => {
                self.points[1][2] = p;
                self.interior_set[1] = true;
            }
            2 => {
                self.points[2][2] = p;
                self.interior_set[2] = true;
            }
            3 => {
                self.points[2][1] = p;
                self.interior_set[3] = true;
            }
            _ => {}
        }
        self
    }

    pub fn set_corner_color(&mut self, corner_idx: usize, color: Color) -> &mut Self {
        if corner_idx < 4 {
            self.colors[corner_idx] = color;
        }
        self
    }

    pub fn finish(&self) -> Option<MeshPatch> {
        if !self.has_start || self.edges < 2 {
            return None;
        }
        let mut pts = self.points;
        // Match Cairo behavior: degenerate 2-edge or 3-edge patches close remaining sides linearly.
        if self.edges == 2 {
            let p2 = pts[3][3];
            let deg = linear_cubic(p2, p2);
            pts[3][2] = deg[1];
            pts[3][1] = deg[2];
            pts[3][0] = p2;
            let close = linear_cubic(p2, pts[0][0]);
            pts[2][0] = close[1];
            pts[1][0] = close[2];
        } else if self.edges == 3 {
            let close = linear_cubic(pts[3][0], pts[0][0]);
            pts[2][0] = close[1];
            pts[1][0] = close[2];
        }

        let mut coons = pts;
        MeshPatch::compute_coons_interior(&mut coons);
        if !self.interior_set[0] {
            pts[1][1] = coons[1][1];
        }
        if !self.interior_set[1] {
            pts[1][2] = coons[1][2];
        }
        if !self.interior_set[2] {
            pts[2][2] = coons[2][2];
        }
        if !self.interior_set[3] {
            pts[2][1] = coons[2][1];
        }

        let patch = MeshPatch::tensor_product(pts, self.colors);
        if patch.is_finite() { Some(patch) } else { None }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeshGradient {
    pub patches: Vec<MeshPatch>,
    pub interpolation: InterpolationSpace,
    pub transform: Affine2D,
}

impl Default for MeshGradient {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshGradient {
    pub fn new() -> Self {
        Self {
            patches: Vec::new(),
            interpolation: InterpolationSpace::LinearSrgb,
            transform: Affine2D::IDENTITY,
        }
    }

    pub fn add_patch(mut self, patch: MeshPatch) -> Self {
        self.patches.push(patch);
        self
    }

    pub fn push_patch(&mut self, patch: MeshPatch) {
        self.patches.push(patch);
    }

    pub fn with_patches(mut self, patches: &[MeshPatch]) -> Self {
        self.patches.clear();
        self.patches.extend_from_slice(patches);
        self
    }

    pub fn with_interpolation(mut self, interpolation: InterpolationSpace) -> Self {
        self.interpolation = interpolation;
        self
    }

    pub fn with_transform(mut self, transform: Affine2D) -> Self {
        self.transform = transform;
        self
    }

    #[inline]
    pub fn patch_builder() -> MeshPatchBuilder {
        MeshPatchBuilder::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeshColorMode {
    LinearSrgb,
    Oklab,
    Srgb,
}

impl MeshColorMode {
    #[inline]
    fn from_space(space: InterpolationSpace) -> Self {
        match space {
            InterpolationSpace::LinearSrgb => Self::LinearSrgb,
            InterpolationSpace::Srgb => Self::Srgb,
            InterpolationSpace::Oklab
            | InterpolationSpace::OklchShorter
            | InterpolationSpace::OklchLonger => Self::Oklab,
        }
    }

    #[inline]
    fn encode_corner(self, c: Color, alpha_scale: f32) -> [f32; 4] {
        match self {
            Self::LinearSrgb => {
                let lin = c.to_linear_f32();
                [
                    lin.r * alpha_scale,
                    lin.g * alpha_scale,
                    lin.b * alpha_scale,
                    lin.a * alpha_scale,
                ]
            }
            Self::Oklab => {
                let ok = c.to_oklab();
                let a = ok.alpha * alpha_scale;
                [ok.l * a, ok.a * a, ok.b * a, a]
            }
            Self::Srgb => {
                let a = clamp_finite_f32(c.a, 0.0, 1.0) * alpha_scale;
                let r = clamp_finite_f32(c.r, -8.0, 8.0);
                let g = clamp_finite_f32(c.g, -8.0, 8.0);
                let b = clamp_finite_f32(c.b, -8.0, 8.0);
                [r * a, g * a, b * a, a]
            }
        }
    }

    #[inline]
    fn decode_f32(self, v: [f32; 4]) -> LinearRgbaF32 {
        match self {
            Self::LinearSrgb => LinearRgbaF32::new(v[0], v[1], v[2], v[3]),
            Self::Oklab => {
                let alpha = clamp_finite_f32(v[3], 0.0, 1.0);
                if alpha <= 1e-7 {
                    return LinearRgbaF32::TRANSPARENT;
                }
                let inv_a = 1.0 / alpha;
                let (lr, lg, lb) =
                    Oklab::new(v[0] * inv_a, v[1] * inv_a, v[2] * inv_a, alpha).to_linear_srgb();
                LinearRgbaF32::new(
                    lr.max(0.0) * alpha,
                    lg.max(0.0) * alpha,
                    lb.max(0.0) * alpha,
                    alpha,
                )
            }
            Self::Srgb => {
                let alpha = clamp_finite_f32(v[3], 0.0, 1.0);
                if alpha <= 1e-7 {
                    return LinearRgbaF32::TRANSPARENT;
                }
                let inv_a = 1.0 / alpha;
                LinearRgbaF32::new(
                    srgb_to_linear_f32(v[0] * inv_a) * alpha,
                    srgb_to_linear_f32(v[1] * inv_a) * alpha,
                    srgb_to_linear_f32(v[2] * inv_a) * alpha,
                    alpha,
                )
            }
        }
    }

    #[inline]
    fn decode_u16(self, v: [f32; 4]) -> LinearRgba16 {
        self.decode_f32(v).to_linear_rgba16()
    }
}

#[derive(Debug, Clone, Copy)]
struct MeshTri {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    min_x: u16,
    max_x: u16,
    min_y: u16,
    max_y: u16,
    bias01: i8,
    bias12: i8,
    bias20: i8,
    inv_area2: f64,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalEdgeKey([(u32, u32); 4]);

#[inline]
fn canon_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0u32 } else { v.to_bits() }
}

fn canonical_edge_key(c: [Point; 4]) -> CanonicalEdgeKey {
    let fwd = [
        (canon_f32_bits(c[0].x), canon_f32_bits(c[0].y)),
        (canon_f32_bits(c[1].x), canon_f32_bits(c[1].y)),
        (canon_f32_bits(c[2].x), canon_f32_bits(c[2].y)),
        (canon_f32_bits(c[3].x), canon_f32_bits(c[3].y)),
    ];
    let rev = [fwd[3], fwd[2], fwd[1], fwd[0]];
    if fwd <= rev {
        CanonicalEdgeKey(fwd)
    } else {
        CanonicalEdgeKey(rev)
    }
}

#[inline]
fn next_pow2_clamped(n: usize) -> usize {
    if n <= 1 {
        1
    } else if n >= MAX_MESH_SUBDIVS {
        MAX_MESH_SUBDIVS
    } else {
        n.next_power_of_two().min(MAX_MESH_SUBDIVS)
    }
}

#[inline]
fn mid_pt(a: Point, b: Point) -> Point {
    // 0.5*x + 0.5*y is commutative (reversal-invariant) and overflow-free near f32::MAX.
    Point::new(0.5 * a.x + 0.5 * b.x, 0.5 * a.y + 0.5 * b.y)
}

fn subdivide_cubic_pow2(c: [Point; 4], depth: u32, out: &mut [Point]) {
    if depth == 0 {
        out[0] = c[0];
        out[1] = c[3];
        return;
    }
    let q01 = mid_pt(c[0], c[1]);
    let q12 = mid_pt(c[1], c[2]);
    let q23 = mid_pt(c[2], c[3]);
    let r0 = mid_pt(q01, q12);
    let r1 = mid_pt(q12, q23);
    let m = mid_pt(r0, r1);
    let half = (out.len() - 1) >> 1;
    subdivide_cubic_pow2([c[0], q01, r0, m], depth - 1, &mut out[..=half]);
    subdivide_cubic_pow2([m, r1, q23, c[3]], depth - 1, &mut out[half..]);
}

#[inline]
fn lerp4_symmetric(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let s = 1.0 - t;
    [
        s * a[0] + t * b[0],
        s * a[1] + t * b[1],
        s * a[2] + t * b[2],
        s * a[3] + t * b[3],
    ]
}

#[inline]
fn is_top_left_edge(ax: i32, ay: i32, bx: i32, by: i32) -> bool {
    (ay == by && bx > ax) || (by < ay)
}

#[inline]
fn cross_i128(ax: i32, ay: i32, bx: i32, by: i32, cx: i32, cy: i32) -> i128 {
    let dx1 = (bx as i128) - (ax as i128);
    let dy1 = (by as i128) - (ay as i128);
    let dx2 = (cx as i128) - (ax as i128);
    let dy2 = (cy as i128) - (ay as i128);
    dx1 * dy2 - dy1 * dx2
}

#[inline]
fn edge_eval(ax: i32, ay: i32, bx: i32, by: i32, px: i128, py: i128) -> i128 {
    ((bx as i128) - (ax as i128)) * (py - (ay as i128))
        - ((by as i128) - (ay as i128)) * (px - (ax as i128))
}

#[inline]
fn interp_tri_color(c0: [f32; 4], c1: [f32; 4], c2: [f32; 4], w0: f32, w1: f32, w2: f32) -> [f32; 4] {
    [
        w0 * c0[0] + w1 * c1[0] + w2 * c2[0],
        w0 * c0[1] + w1 * c1[1] + w2 * c2[1],
        w0 * c0[2] + w1 * c1[2] + w2 * c2[2],
        w0 * c0[3] + w1 * c1[3] + w2 * c2[3],
    ]
}

struct VisiblePatch {
    pts: [[Point; 4]; 4],
    colors: [[f32; 4]; 4],
    n_u: usize,
    n_v: usize,
    has_color_twist: bool,
    has_geo_twist: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedMesh {
    color_mode: MeshColorMode,
    tris: Vec<MeshTri>,
    tiles_x: usize,
    tiles_y: usize,
    tile_heads: Vec<u32>,
    node_tri: Vec<u32>,
    node_next: Vec<u32>,
}

impl PreparedMesh {
    pub fn prepare(
        mesh: &MeshGradient,
        ctm: Affine2D,
        alpha_scale: f32,
        width: u32,
        height: u32,
        tolerance: f32,
    ) -> Option<Self> {
        let alpha_scale = clamp_finite_f32(alpha_scale, 0.0, 1.0);
        if mesh.patches.is_empty() || alpha_scale <= 0.0 || width == 0 || height == 0 {
            return None;
        }
        let total = ctm.pre_concat(mesh.transform);
        if !total.is_finite() {
            return None;
        }

        let wf = width as f32;
        let hf = height as f32;
        let tol = tolerance.max(0.05);
        let color_mode = MeshColorMode::from_space(mesh.interpolation);

        let mut visible = Vec::with_capacity(mesh.patches.len());
        for patch in &mesh.patches {
            if !patch.is_finite() {
                continue;
            }
            let mut sp = [[Point::ZERO; 4]; 4];
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut ok = true;
            for (j, row) in patch.points.iter().enumerate() {
                for (i, &pt) in row.iter().enumerate() {
                    let tp = total.transform_point(pt);
                    if !tp.x.is_finite() || !tp.y.is_finite() {
                        ok = false;
                        break;
                    }
                    sp[j][i] = tp;
                    if tp.x < min_x {
                        min_x = tp.x;
                    }
                    if tp.x > max_x {
                        max_x = tp.x;
                    }
                    if tp.y < min_y {
                        min_y = tp.y;
                    }
                    if tp.y > max_y {
                        max_y = tp.y;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok || max_x <= 0.0 || min_x >= wf || max_y <= 0.0 || min_y >= hf {
                continue;
            }

            let mut nu = 1usize;
            for row in &sp {
                nu = nu.max(wang_cubic_subdivs(row[0], row[1], row[2], row[3], tol));
            }
            let mut nv = 1usize;
            for col in [0usize, 1, 2, 3] {
                nv = nv.max(wang_cubic_subdivs(
                    sp[0][col],
                    sp[1][col],
                    sp[2][col],
                    sp[3][col],
                    tol,
                ));
            }

            // Geometric bilinear twist vector: zero for all parallelograms/rects.
            let tx = sp[0][0].x - sp[0][3].x + sp[3][3].x - sp[3][0].x;
            let ty = sp[0][0].y - sp[0][3].y + sp[3][3].y - sp[3][0].y;
            let geo_twist = sqrt_f32(tx * tx + ty * ty);
            let has_geo_twist = geo_twist > 1e-3;
            if has_geo_twist {
                let nt = ceil_f32(sqrt_f32(geo_twist / (4.0 * tol))) as usize;
                nu = nu.max(nt);
                nv = nv.max(nt);
            }

            let c = [
                color_mode.encode_corner(patch.colors[0], alpha_scale),
                color_mode.encode_corner(patch.colors[1], alpha_scale),
                color_mode.encode_corner(patch.colors[2], alpha_scale),
                color_mode.encode_corner(patch.colors[3], alpha_scale),
            ];
            let mut max_ct = 0.0f32;
            for ch in [0usize, 1, 2, 3] {
                let ct = abs_f32(c[0][ch] - c[1][ch] + c[2][ch] - c[3][ch]);
                if ct > max_ct {
                    max_ct = ct;
                }
            }
            let has_color_twist = max_ct > 1e-4;
            if has_color_twist {
                // With 4-triangle symmetric quad splitting, error <= max_ct / (32 * nu * nv).
                let nc = ceil_f32(sqrt_f32(32.0 * max_ct)) as usize;
                let max_extent = ceil_f32((max_x - min_x).max(max_y - min_y).max(1.0)) as usize;
                let nc_clamped = nc.min(max_extent);
                nu = nu.max(nc_clamped);
                nv = nv.max(nc_clamped);
            }

            visible.push(VisiblePatch {
                pts: sp,
                colors: c,
                n_u: next_pow2_clamped(nu),
                n_v: next_pow2_clamped(nv),
                has_color_twist,
                has_geo_twist,
            });
        }

        if visible.is_empty() {
            return None;
        }

        // Harmonize subdivision counts across shared boundary curves so adjacent patches
        // produce bit-identical edge polylines with zero T-junctions.
        if visible.len() > 1 {
            let mut edges = Vec::with_capacity(visible.len() * 4);
            for (idx, vp) in visible.iter().enumerate() {
                let top = vp.pts[0];
                let bot = vp.pts[3];
                let left = [vp.pts[0][0], vp.pts[1][0], vp.pts[2][0], vp.pts[3][0]];
                let right = [vp.pts[0][3], vp.pts[1][3], vp.pts[2][3], vp.pts[3][3]];
                edges.push((canonical_edge_key(top), idx, true));
                edges.push((canonical_edge_key(bot), idx, true));
                edges.push((canonical_edge_key(left), idx, false));
                edges.push((canonical_edge_key(right), idx, false));
            }
            edges.sort_unstable_by_key(|a| a.0);

            for _ in 0..4 {
                let mut changed = false;
                let mut i = 0usize;
                while i < edges.len() {
                    let key = edges[i].0;
                    let mut j = i + 1;
                    while j < edges.len() && edges[j].0 == key {
                        j += 1;
                    }
                    if j - i > 1 {
                        let mut max_n = 1usize;
                        for &(_, pidx, is_u) in &edges[i..j] {
                            let n = if is_u { visible[pidx].n_u } else { visible[pidx].n_v };
                            if n > max_n {
                                max_n = n;
                            }
                        }
                        for &(_, pidx, is_u) in &edges[i..j] {
                            let slot = if is_u {
                                &mut visible[pidx].n_u
                            } else {
                                &mut visible[pidx].n_v
                            };
                            if *slot < max_n {
                                *slot = max_n;
                                changed = true;
                            }
                        }
                    }
                    i = j;
                }
                if !changed {
                    break;
                }
            }
        }

        let tiles_x = (width as usize).div_ceil(TILE_SIZE);
        let tiles_y = (height as usize).div_ceil(TILE_SIZE);
        let tile_count = tiles_x * tiles_y;
        let mut tile_heads = vec![NO_NODE; tile_count];
        let mut tile_tails = vec![NO_NODE; tile_count];
        let mut tris = Vec::new();
        let mut node_tri = Vec::new();
        let mut node_next = Vec::new();

        let mut row_pts: [Vec<Point>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut col_pts: Vec<Point> = Vec::new();
        let mut grid_fx: Vec<(i32, i32)> = Vec::new();
        let mut grid_col: Vec<[f32; 4]> = Vec::new();

        for vp in &visible {
            let nu = vp.n_u;
            let nv = vp.n_v;
            let du = nu.trailing_zeros();
            let dv = nv.trailing_zeros();

            for (r, row_buf) in row_pts.iter_mut().enumerate() {
                row_buf.resize(nu + 1, Point::ZERO);
                subdivide_cubic_pow2(vp.pts[r], du, row_buf);
            }

            let stride_u = nu + 1;
            let total_verts = stride_u * (nv + 1);
            grid_fx.resize(total_verts, (0, 0));
            grid_col.resize(total_verts, [0.0; 4]);
            col_pts.resize(nv + 1, Point::ZERO);

            let inv_nu = 1.0 / (nu as f32);
            let inv_nv = 1.0 / (nv as f32);

            let [ref r0, ref r1, ref r2, ref r3] = row_pts;
            for iu in 0..=nu {
                let col_cubic = [r0[iu], r1[iu], r2[iu], r3[iu]];
                subdivide_cubic_pow2(col_cubic, dv, &mut col_pts);

                let u = (iu as f32) * inv_nu;
                let top_c = lerp4_symmetric(vp.colors[0], vp.colors[1], u);
                let bot_c = lerp4_symmetric(vp.colors[3], vp.colors[2], u);

                for (iv, &pt) in col_pts.iter().enumerate() {
                    let idx = iv * stride_u + iu;
                    grid_fx[idx] = (
                        Fixed24_8::from_f32_clamped(pt.x).raw(),
                        Fixed24_8::from_f32_clamped(pt.y).raw(),
                    );
                    let v = (iv as f32) * inv_nv;
                    grid_col[idx] = lerp4_symmetric(top_c, bot_c, v);
                }
            }

            let use_center_split = vp.has_color_twist || vp.has_geo_twist;

            for iv in 0..nv {
                let row0 = iv * stride_u;
                let row1 = (iv + 1) * stride_u;
                for iu in 0..nu {
                    let i00 = row0 + iu;
                    let i10 = i00 + 1;
                    let i01 = row1 + iu;
                    let i11 = i01 + 1;

                    let v00 = grid_fx[i00];
                    let v10 = grid_fx[i10];
                    let v11 = grid_fx[i11];
                    let v01 = grid_fx[i01];
                    let c00 = grid_col[i00];
                    let c10 = grid_col[i10];
                    let c11 = grid_col[i11];
                    let c01 = grid_col[i01];

                    let z0 = cross_i128(v00.0, v00.1, v10.0, v10.1, v11.0, v11.1);
                    let z1 = cross_i128(v10.0, v10.1, v11.0, v11.1, v01.0, v01.1);
                    let z2 = cross_i128(v11.0, v11.1, v01.0, v01.1, v00.0, v00.1);
                    let z3 = cross_i128(v01.0, v01.1, v00.0, v00.1, v10.0, v10.1);
                    let strictly_convex = (z0 > 0 && z1 > 0 && z2 > 0 && z3 > 0)
                        || (z0 < 0 && z1 < 0 && z2 < 0 && z3 < 0);

                    if use_center_split && strictly_convex {
                        let mx = (((v00.0 as i64)
                            + (v10.0 as i64)
                            + (v11.0 as i64)
                            + (v01.0 as i64)
                            + 2)
                            >> 2) as i32;
                        let my = (((v00.1 as i64)
                            + (v10.1 as i64)
                            + (v11.1 as i64)
                            + (v01.1 as i64)
                            + 2)
                            >> 2) as i32;
                        let vm = (mx, my);
                        let cm = [
                            0.25 * (c00[0] + c10[0] + c11[0] + c01[0]),
                            0.25 * (c00[1] + c10[1] + c11[1] + c01[1]),
                            0.25 * (c00[2] + c10[2] + c11[2] + c01[2]),
                            0.25 * (c00[3] + c10[3] + c11[3] + c01[3]),
                        ];
                        push_tri_to_tiles(
                            v00,
                            v10,
                            vm,
                            c00,
                            c10,
                            cm,
                            width,
                            height,
                            tiles_x,
                            &mut tris,
                            &mut tile_heads,
                            &mut tile_tails,
                            &mut node_tri,
                            &mut node_next,
                        );
                        push_tri_to_tiles(
                            v10,
                            v11,
                            vm,
                            c10,
                            c11,
                            cm,
                            width,
                            height,
                            tiles_x,
                            &mut tris,
                            &mut tile_heads,
                            &mut tile_tails,
                            &mut node_tri,
                            &mut node_next,
                        );
                        push_tri_to_tiles(
                            v11,
                            v01,
                            vm,
                            c11,
                            c01,
                            cm,
                            width,
                            height,
                            tiles_x,
                            &mut tris,
                            &mut tile_heads,
                            &mut tile_tails,
                            &mut node_tri,
                            &mut node_next,
                        );
                        push_tri_to_tiles(
                            v01,
                            v00,
                            vm,
                            c01,
                            c00,
                            cm,
                            width,
                            height,
                            tiles_x,
                            &mut tris,
                            &mut tile_heads,
                            &mut tile_tails,
                            &mut node_tri,
                            &mut node_next,
                        );
                    } else {
                        // For concave darts, split along the diagonal connecting the reflex vertex.
                        let pos_count = (z0 > 0) as u8
                            + (z1 > 0) as u8
                            + (z2 > 0) as u8
                            + (z3 > 0) as u8;
                        let split_10_01 = (pos_count == 3 && (z0 <= 0 || z2 <= 0))
                            || (pos_count == 1 && (z0 > 0 || z2 > 0));
                        if split_10_01 {
                            push_tri_to_tiles(
                                v00,
                                v10,
                                v01,
                                c00,
                                c10,
                                c01,
                                width,
                                height,
                                tiles_x,
                                &mut tris,
                                &mut tile_heads,
                                &mut tile_tails,
                                &mut node_tri,
                                &mut node_next,
                            );
                            push_tri_to_tiles(
                                v10,
                                v11,
                                v01,
                                c10,
                                c11,
                                c01,
                                width,
                                height,
                                tiles_x,
                                &mut tris,
                                &mut tile_heads,
                                &mut tile_tails,
                                &mut node_tri,
                                &mut node_next,
                            );
                        } else {
                            push_tri_to_tiles(
                                v00,
                                v10,
                                v11,
                                c00,
                                c10,
                                c11,
                                width,
                                height,
                                tiles_x,
                                &mut tris,
                                &mut tile_heads,
                                &mut tile_tails,
                                &mut node_tri,
                                &mut node_next,
                            );
                            push_tri_to_tiles(
                                v00,
                                v11,
                                v01,
                                c00,
                                c11,
                                c01,
                                width,
                                height,
                                tiles_x,
                                &mut tris,
                                &mut tile_heads,
                                &mut tile_tails,
                                &mut node_tri,
                                &mut node_next,
                            );
                        }
                    }
                }
            }
        }

        if tris.is_empty() {
            return None;
        }

        Some(Self {
            color_mode,
            tris,
            tiles_x,
            tiles_y,
            tile_heads,
            node_tri,
            node_next,
        })
    }

    #[inline]
    pub fn tile_has_tris(&self, tid: usize) -> bool {
        tid < self.tile_heads.len() && self.tile_heads[tid] != NO_NODE
    }

    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles_x * self.tiles_y
    }

    pub fn rasterize_tile_u16(
        &self,
        tx: usize,
        ty: usize,
        tw: usize,
        th: usize,
        mode: AntialiasMode,
        scratch: &mut MeshTileScratch16,
    ) {
        scratch.clear();
        if tw == 0 || th == 0 {
            return;
        }
        let tid = ty * self.tiles_x + tx;
        let mut node = self.tile_heads[tid];
        if node == NO_NODE {
            return;
        }
        let ox = tx * TILE_SIZE;
        let oy = ty * TILE_SIZE;
        let ox_end = ox + tw.min(TILE_SIZE);
        let oy_end = oy + th.min(TILE_SIZE);

        match mode {
            AntialiasMode::Analytic => {
                while node != NO_NODE {
                    let tri = &self.tris[self.node_tri[node as usize] as usize];
                    node = self.node_next[node as usize];
                    rasterize_tri_rgss_u16(tri, self.color_mode, ox, oy, ox_end, oy_end, scratch);
                }
            }
            AntialiasMode::None => {
                while node != NO_NODE {
                    let tri = &self.tris[self.node_tri[node as usize] as usize];
                    node = self.node_next[node as usize];
                    rasterize_tri_crisp_u16(tri, self.color_mode, ox, oy, ox_end, oy_end, scratch);
                }
            }
        }
    }

    pub fn rasterize_tile_f32(
        &self,
        tx: usize,
        ty: usize,
        tw: usize,
        th: usize,
        mode: AntialiasMode,
        scratch: &mut MeshTileScratchF32,
    ) {
        scratch.clear();
        if tw == 0 || th == 0 {
            return;
        }
        let tid = ty * self.tiles_x + tx;
        let mut node = self.tile_heads[tid];
        if node == NO_NODE {
            return;
        }
        let ox = tx * TILE_SIZE;
        let oy = ty * TILE_SIZE;
        let ox_end = ox + tw.min(TILE_SIZE);
        let oy_end = oy + th.min(TILE_SIZE);

        match mode {
            AntialiasMode::Analytic => {
                while node != NO_NODE {
                    let tri = &self.tris[self.node_tri[node as usize] as usize];
                    node = self.node_next[node as usize];
                    rasterize_tri_rgss_f32(tri, self.color_mode, ox, oy, ox_end, oy_end, scratch);
                }
            }
            AntialiasMode::None => {
                while node != NO_NODE {
                    let tri = &self.tris[self.node_tri[node as usize] as usize];
                    node = self.node_next[node as usize];
                    rasterize_tri_crisp_f32(tri, self.color_mode, ox, oy, ox_end, oy_end, scratch);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_tri_to_tiles(
    v0: (i32, i32),
    mut v1: (i32, i32),
    mut v2: (i32, i32),
    c0: [f32; 4],
    mut c1: [f32; 4],
    mut c2: [f32; 4],
    width: u32,
    height: u32,
    tiles_x: usize,
    tris: &mut Vec<MeshTri>,
    tile_heads: &mut [u32],
    tile_tails: &mut [u32],
    node_tri: &mut Vec<u32>,
    node_next: &mut Vec<u32>,
) {
    let mut area2 = cross_i128(v0.0, v0.1, v1.0, v1.1, v2.0, v2.1);
    if area2 == 0 {
        return;
    }
    if area2 < 0 {
        core::mem::swap(&mut v1, &mut v2);
        core::mem::swap(&mut c1, &mut c2);
        area2 = -area2;
    }

    let min_x_fx = v0.0.min(v1.0).min(v2.0);
    let max_x_fx = v0.0.max(v1.0).max(v2.0);
    let min_y_fx = v0.1.min(v1.1).min(v2.1);
    let max_y_fx = v0.1.max(v1.1).max(v2.1);

    let w_max = (width as i32) - 1;
    let h_max = (height as i32) - 1;
    let min_x = (min_x_fx >> 8).max(0);
    let max_x = (max_x_fx >> 8).min(w_max);
    let min_y = (min_y_fx >> 8).max(0);
    let max_y = (max_y_fx >> 8).min(h_max);
    if min_x > max_x || min_y > max_y {
        return;
    }

    let tri_idx = tris.len() as u32;
    tris.push(MeshTri {
        x0: v0.0,
        y0: v0.1,
        x1: v1.0,
        y1: v1.1,
        x2: v2.0,
        y2: v2.1,
        min_x: min_x as u16,
        max_x: max_x as u16,
        min_y: min_y as u16,
        max_y: max_y as u16,
        bias01: if is_top_left_edge(v0.0, v0.1, v1.0, v1.1) { 0 } else { -1 },
        bias12: if is_top_left_edge(v1.0, v1.1, v2.0, v2.1) { 0 } else { -1 },
        bias20: if is_top_left_edge(v2.0, v2.1, v0.0, v0.1) { 0 } else { -1 },
        inv_area2: 1.0 / (area2 as f64),
        c0,
        c1,
        c2,
    });

    let tx0 = (min_x as usize) >> 5;
    let tx1 = (max_x as usize) >> 5;
    let ty0 = (min_y as usize) >> 5;
    let ty1 = (max_y as usize) >> 5;

    for ty in ty0..=ty1 {
        let row = ty * tiles_x;
        for tx in tx0..=tx1 {
            let tid = row + tx;
            let nidx = node_tri.len() as u32;
            node_tri.push(tri_idx);
            node_next.push(NO_NODE);
            let tail = tile_tails[tid];
            if tail == NO_NODE {
                tile_heads[tid] = nidx;
            } else {
                node_next[tail as usize] = nidx;
            }
            tile_tails[tid] = nidx;
        }
    }
}

pub(crate) struct MeshTileScratch16 {
    samples: [[LinearRgba16; 4]; TILE_AREA],
    touched: [u32; TILE_SIZE],
    any_touched: bool,
}

impl MeshTileScratch16 {
    pub const fn new() -> Self {
        Self {
            samples: [[LinearRgba16::TRANSPARENT; 4]; TILE_AREA],
            touched: [0; TILE_SIZE],
            any_touched: false,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        if self.any_touched {
            self.touched = [0; TILE_SIZE];
            self.any_touched = false;
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.any_touched
    }

    #[inline]
    pub fn row_mask(&self, y: usize) -> u32 {
        self.touched[y]
    }

    #[inline]
    pub fn resolve_pixel(&self, x: usize, y: usize, mode: AntialiasMode) -> LinearRgba16 {
        let s = self.samples[y * TILE_SIZE + x];
        match mode {
            AntialiasMode::Analytic => LinearRgba16::new(
                (((s[0].r as u32) + (s[1].r as u32) + (s[2].r as u32) + (s[3].r as u32) + 2) >> 2)
                    as u16,
                (((s[0].g as u32) + (s[1].g as u32) + (s[2].g as u32) + (s[3].g as u32) + 2) >> 2)
                    as u16,
                (((s[0].b as u32) + (s[1].b as u32) + (s[2].b as u32) + (s[3].b as u32) + 2) >> 2)
                    as u16,
                (((s[0].a as u32) + (s[1].a as u32) + (s[2].a as u32) + (s[3].a as u32) + 2) >> 2)
                    as u16,
            ),
            AntialiasMode::None => s[0],
        }
    }
}

pub(crate) struct MeshTileScratchF32 {
    samples: [[LinearRgbaF32; 4]; TILE_AREA],
    touched: [u32; TILE_SIZE],
    any_touched: bool,
}

impl MeshTileScratchF32 {
    pub const fn new() -> Self {
        Self {
            samples: [[LinearRgbaF32::TRANSPARENT; 4]; TILE_AREA],
            touched: [0; TILE_SIZE],
            any_touched: false,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        if self.any_touched {
            self.touched = [0; TILE_SIZE];
            self.any_touched = false;
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.any_touched
    }

    #[inline]
    pub fn row_mask(&self, y: usize) -> u32 {
        self.touched[y]
    }

    #[inline]
    pub fn resolve_pixel(&self, x: usize, y: usize, mode: AntialiasMode) -> LinearRgbaF32 {
        let s = self.samples[y * TILE_SIZE + x];
        match mode {
            AntialiasMode::Analytic => LinearRgbaF32::new(
                0.25 * (s[0].r + s[1].r + s[2].r + s[3].r),
                0.25 * (s[0].g + s[1].g + s[2].g + s[3].g),
                0.25 * (s[0].b + s[1].b + s[2].b + s[3].b),
                0.25 * (s[0].a + s[1].a + s[2].a + s[3].a),
            ),
            AntialiasMode::None => s[0],
        }
    }
}

#[inline]
fn edge_sample_deltas(dx: i128, dy: i128) -> ([i128; 4], i128, i128) {
    let d = [
        dx * RGSS_OFF_Y[0] - dy * RGSS_OFF_X[0],
        dx * RGSS_OFF_Y[1] - dy * RGSS_OFF_X[1],
        dx * RGSS_OFF_Y[2] - dy * RGSS_OFF_X[2],
        dx * RGSS_OFF_Y[3] - dy * RGSS_OFF_X[3],
    ];
    let min_d = d[0].min(d[1]).min(d[2]).min(d[3]);
    let max_d = d[0].max(d[1]).max(d[2]).max(d[3]);
    (d, min_d, max_d)
}

#[inline]
fn eval_tri_bary_color(tri: &MeshTri, e01_raw: i128, e12_raw: i128) -> [f32; 4] {
    let w2 = ((e01_raw as f64) * tri.inv_area2).clamp(0.0, 1.0) as f32;
    let w0 = ((e12_raw as f64) * tri.inv_area2).clamp(0.0, 1.0) as f32;
    let w1 = (1.0 - w0 - w2).clamp(0.0, 1.0);
    interp_tri_color(tri.c0, tri.c1, tri.c2, w0, w1, w2)
}

fn rasterize_tri_rgss_u16(
    tri: &MeshTri,
    color_mode: MeshColorMode,
    ox: usize,
    oy: usize,
    ox_end: usize,
    oy_end: usize,
    scratch: &mut MeshTileScratch16,
) {
    let gx0 = (tri.min_x as usize).max(ox);
    let gx1 = (tri.max_x as usize).min(ox_end - 1);
    let gy0 = (tri.min_y as usize).max(oy);
    let gy1 = (tri.max_y as usize).min(oy_end - 1);
    if gx0 > gx1 || gy0 > gy1 {
        return;
    }

    let dx01 = (tri.x1 as i128) - (tri.x0 as i128);
    let dy01 = (tri.y1 as i128) - (tri.y0 as i128);
    let dx12 = (tri.x2 as i128) - (tri.x1 as i128);
    let dy12 = (tri.y2 as i128) - (tri.y1 as i128);
    let dx20 = (tri.x0 as i128) - (tri.x2 as i128);
    let dy20 = (tri.y0 as i128) - (tri.y2 as i128);

    let (d01, min_d01, max_d01) = edge_sample_deltas(dx01, dy01);
    let (d12, min_d12, max_d12) = edge_sample_deltas(dx12, dy12);
    let (d20, min_d20, max_d20) = edge_sample_deltas(dx20, dy20);

    let step_x01 = -(dy01 << 8);
    let step_x12 = -(dy12 << 8);
    let step_x20 = -(dy20 << 8);
    let step_y01 = dx01 << 8;
    let step_y12 = dx12 << 8;
    let step_y20 = dx20 << 8;

    let b01 = tri.bias01 as i128;
    let b12 = tri.bias12 as i128;
    let b20 = tri.bias20 as i128;

    let start_px = ((gx0 as i128) << 8) + 128;
    let start_py = ((gy0 as i128) << 8) + 128;
    let mut row_e01 = edge_eval(tri.x0, tri.y0, tri.x1, tri.y1, start_px, start_py) + b01;
    let mut row_e12 = edge_eval(tri.x1, tri.y1, tri.x2, tri.y2, start_px, start_py) + b12;
    let mut row_e20 = edge_eval(tri.x2, tri.y2, tri.x0, tri.y0, start_px, start_py) + b20;

    for gy in gy0..=gy1 {
        let ly = gy - oy;
        let row_off = ly * TILE_SIZE;
        let mut e01 = row_e01;
        let mut e12 = row_e12;
        let mut e20 = row_e20;

        for gx in gx0..=gx1 {
            if e01 + max_d01 >= 0 && e12 + max_d12 >= 0 && e20 + max_d20 >= 0 {
                let lx = gx - ox;
                let bit = 1u32 << lx;
                let idx = row_off + lx;
                if e01 + min_d01 >= 0 && e12 + min_d12 >= 0 && e20 + min_d20 >= 0 {
                    let c = color_mode.decode_u16(eval_tri_bary_color(tri, e01 - b01, e12 - b12));
                    scratch.samples[idx] = [c, c, c, c];
                    scratch.touched[ly] |= bit;
                    scratch.any_touched = true;
                } else {
                    for s in 0..4 {
                        let se01 = e01 + d01[s];
                        let se12 = e12 + d12[s];
                        let se20 = e20 + d20[s];
                        if se01 >= 0 && se12 >= 0 && se20 >= 0 {
                            if (scratch.touched[ly] & bit) == 0 {
                                scratch.samples[idx] = [LinearRgba16::TRANSPARENT; 4];
                                scratch.touched[ly] |= bit;
                                scratch.any_touched = true;
                            }
                            let c = color_mode
                                .decode_u16(eval_tri_bary_color(tri, se01 - b01, se12 - b12));
                            scratch.samples[idx][s] = c;
                        }
                    }
                }
            }
            e01 += step_x01;
            e12 += step_x12;
            e20 += step_x20;
        }

        row_e01 += step_y01;
        row_e12 += step_y12;
        row_e20 += step_y20;
    }
}

fn rasterize_tri_crisp_u16(
    tri: &MeshTri,
    color_mode: MeshColorMode,
    ox: usize,
    oy: usize,
    ox_end: usize,
    oy_end: usize,
    scratch: &mut MeshTileScratch16,
) {
    let gx0 = (tri.min_x as usize).max(ox);
    let gx1 = (tri.max_x as usize).min(ox_end - 1);
    let gy0 = (tri.min_y as usize).max(oy);
    let gy1 = (tri.max_y as usize).min(oy_end - 1);
    if gx0 > gx1 || gy0 > gy1 {
        return;
    }

    let step_x01 = -(((tri.y1 as i128) - (tri.y0 as i128)) << 8);
    let step_x12 = -(((tri.y2 as i128) - (tri.y1 as i128)) << 8);
    let step_x20 = -(((tri.y0 as i128) - (tri.y2 as i128)) << 8);
    let step_y01 = ((tri.x1 as i128) - (tri.x0 as i128)) << 8;
    let step_y12 = ((tri.x2 as i128) - (tri.x1 as i128)) << 8;
    let step_y20 = ((tri.x0 as i128) - (tri.x2 as i128)) << 8;

    let b01 = tri.bias01 as i128;
    let b12 = tri.bias12 as i128;
    let b20 = tri.bias20 as i128;

    let start_px = ((gx0 as i128) << 8) + 128;
    let start_py = ((gy0 as i128) << 8) + 128;
    let mut row_e01 = edge_eval(tri.x0, tri.y0, tri.x1, tri.y1, start_px, start_py) + b01;
    let mut row_e12 = edge_eval(tri.x1, tri.y1, tri.x2, tri.y2, start_px, start_py) + b12;
    let mut row_e20 = edge_eval(tri.x2, tri.y2, tri.x0, tri.y0, start_px, start_py) + b20;

    for gy in gy0..=gy1 {
        let ly = gy - oy;
        let row_off = ly * TILE_SIZE;
        let mut e01 = row_e01;
        let mut e12 = row_e12;
        let mut e20 = row_e20;

        for gx in gx0..=gx1 {
            if e01 >= 0 && e12 >= 0 && e20 >= 0 {
                let lx = gx - ox;
                let c = color_mode.decode_u16(eval_tri_bary_color(tri, e01 - b01, e12 - b12));
                scratch.samples[row_off + lx][0] = c;
                scratch.touched[ly] |= 1u32 << lx;
                scratch.any_touched = true;
            }
            e01 += step_x01;
            e12 += step_x12;
            e20 += step_x20;
        }

        row_e01 += step_y01;
        row_e12 += step_y12;
        row_e20 += step_y20;
    }
}

fn rasterize_tri_rgss_f32(
    tri: &MeshTri,
    color_mode: MeshColorMode,
    ox: usize,
    oy: usize,
    ox_end: usize,
    oy_end: usize,
    scratch: &mut MeshTileScratchF32,
) {
    let gx0 = (tri.min_x as usize).max(ox);
    let gx1 = (tri.max_x as usize).min(ox_end - 1);
    let gy0 = (tri.min_y as usize).max(oy);
    let gy1 = (tri.max_y as usize).min(oy_end - 1);
    if gx0 > gx1 || gy0 > gy1 {
        return;
    }

    let dx01 = (tri.x1 as i128) - (tri.x0 as i128);
    let dy01 = (tri.y1 as i128) - (tri.y0 as i128);
    let dx12 = (tri.x2 as i128) - (tri.x1 as i128);
    let dy12 = (tri.y2 as i128) - (tri.y1 as i128);
    let dx20 = (tri.x0 as i128) - (tri.x2 as i128);
    let dy20 = (tri.y0 as i128) - (tri.y2 as i128);

    let (d01, min_d01, max_d01) = edge_sample_deltas(dx01, dy01);
    let (d12, min_d12, max_d12) = edge_sample_deltas(dx12, dy12);
    let (d20, min_d20, max_d20) = edge_sample_deltas(dx20, dy20);

    let step_x01 = -(dy01 << 8);
    let step_x12 = -(dy12 << 8);
    let step_x20 = -(dy20 << 8);
    let step_y01 = dx01 << 8;
    let step_y12 = dx12 << 8;
    let step_y20 = dx20 << 8;

    let b01 = tri.bias01 as i128;
    let b12 = tri.bias12 as i128;
    let b20 = tri.bias20 as i128;

    let start_px = ((gx0 as i128) << 8) + 128;
    let start_py = ((gy0 as i128) << 8) + 128;
    let mut row_e01 = edge_eval(tri.x0, tri.y0, tri.x1, tri.y1, start_px, start_py) + b01;
    let mut row_e12 = edge_eval(tri.x1, tri.y1, tri.x2, tri.y2, start_px, start_py) + b12;
    let mut row_e20 = edge_eval(tri.x2, tri.y2, tri.x0, tri.y0, start_px, start_py) + b20;

    for gy in gy0..=gy1 {
        let ly = gy - oy;
        let row_off = ly * TILE_SIZE;
        let mut e01 = row_e01;
        let mut e12 = row_e12;
        let mut e20 = row_e20;

        for gx in gx0..=gx1 {
            if e01 + max_d01 >= 0 && e12 + max_d12 >= 0 && e20 + max_d20 >= 0 {
                let lx = gx - ox;
                let bit = 1u32 << lx;
                let idx = row_off + lx;
                if e01 + min_d01 >= 0 && e12 + min_d12 >= 0 && e20 + min_d20 >= 0 {
                    let c = color_mode.decode_f32(eval_tri_bary_color(tri, e01 - b01, e12 - b12));
                    scratch.samples[idx] = [c, c, c, c];
                    scratch.touched[ly] |= bit;
                    scratch.any_touched = true;
                } else {
                    for s in 0..4 {
                        let se01 = e01 + d01[s];
                        let se12 = e12 + d12[s];
                        let se20 = e20 + d20[s];
                        if se01 >= 0 && se12 >= 0 && se20 >= 0 {
                            if (scratch.touched[ly] & bit) == 0 {
                                scratch.samples[idx] = [LinearRgbaF32::TRANSPARENT; 4];
                                scratch.touched[ly] |= bit;
                                scratch.any_touched = true;
                            }
                            let c = color_mode
                                .decode_f32(eval_tri_bary_color(tri, se01 - b01, se12 - b12));
                            scratch.samples[idx][s] = c;
                        }
                    }
                }
            }
            e01 += step_x01;
            e12 += step_x12;
            e20 += step_x20;
        }

        row_e01 += step_y01;
        row_e12 += step_y12;
        row_e20 += step_y20;
    }
}

fn rasterize_tri_crisp_f32(
    tri: &MeshTri,
    color_mode: MeshColorMode,
    ox: usize,
    oy: usize,
    ox_end: usize,
    oy_end: usize,
    scratch: &mut MeshTileScratchF32,
) {
    let gx0 = (tri.min_x as usize).max(ox);
    let gx1 = (tri.max_x as usize).min(ox_end - 1);
    let gy0 = (tri.min_y as usize).max(oy);
    let gy1 = (tri.max_y as usize).min(oy_end - 1);
    if gx0 > gx1 || gy0 > gy1 {
        return;
    }

    let step_x01 = -(((tri.y1 as i128) - (tri.y0 as i128)) << 8);
    let step_x12 = -(((tri.y2 as i128) - (tri.y1 as i128)) << 8);
    let step_x20 = -(((tri.y0 as i128) - (tri.y2 as i128)) << 8);
    let step_y01 = ((tri.x1 as i128) - (tri.x0 as i128)) << 8;
    let step_y12 = ((tri.x2 as i128) - (tri.x1 as i128)) << 8;
    let step_y20 = ((tri.x0 as i128) - (tri.x2 as i128)) << 8;

    let b01 = tri.bias01 as i128;
    let b12 = tri.bias12 as i128;
    let b20 = tri.bias20 as i128;

    let start_px = ((gx0 as i128) << 8) + 128;
    let start_py = ((gy0 as i128) << 8) + 128;
    let mut row_e01 = edge_eval(tri.x0, tri.y0, tri.x1, tri.y1, start_px, start_py) + b01;
    let mut row_e12 = edge_eval(tri.x1, tri.y1, tri.x2, tri.y2, start_px, start_py) + b12;
    let mut row_e20 = edge_eval(tri.x2, tri.y2, tri.x0, tri.y0, start_px, start_py) + b20;

    for gy in gy0..=gy1 {
        let ly = gy - oy;
        let row_off = ly * TILE_SIZE;
        let mut e01 = row_e01;
        let mut e12 = row_e12;
        let mut e20 = row_e20;

        for gx in gx0..=gx1 {
            if e01 >= 0 && e12 >= 0 && e20 >= 0 {
                let lx = gx - ox;
                let c = color_mode.decode_f32(eval_tri_bary_color(tri, e01 - b01, e12 - b12));
                scratch.samples[row_off + lx][0] = c;
                scratch.touched[ly] |= 1u32 << lx;
                scratch.any_touched = true;
            }
            e01 += step_x01;
            e12 += step_x12;
            e20 += step_x20;
        }

        row_e01 += step_y01;
        row_e12 += step_y12;
        row_e20 += step_y20;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{FillRule, PathBuilder};
    use crate::math::color::ColorSpace;
    use crate::math::dither::DitherMode;
    use crate::scene::Context;
    use crate::surface::{PixelFormat, Surface};

    fn eval_cubic(c: [Point; 4], t: f32) -> Point {
        let b = bernstein3(t);
        Point::new(
            b[0] * c[0].x + b[1] * c[1].x + b[2] * c[2].x + b[3] * c[3].x,
            b[0] * c[0].y + b[1] * c[1].y + b[2] * c[2].y + b[3] * c[3].y,
        )
    }

    #[test]
    fn coons_interior_formula_matches_analytic_coons_surface() {
        let top = [
            Point::new(10.0, 20.0),
            Point::new(40.0, -10.0),
            Point::new(80.0, 50.0),
            Point::new(120.0, 15.0),
        ];
        let bottom = [
            Point::new(5.0, 110.0),
            Point::new(45.0, 140.0),
            Point::new(90.0, 95.0),
            Point::new(130.0, 125.0),
        ];
        let left = [
            top[0],
            Point::new(-15.0, 55.0),
            Point::new(25.0, 85.0),
            bottom[0],
        ];
        let right = [
            top[3],
            Point::new(150.0, 45.0),
            Point::new(105.0, 85.0),
            bottom[3],
        ];
        let colors = [Color::RED, Color::GREEN, Color::BLUE, Color::WHITE];
        let patch = MeshPatch::coons_curves(top, bottom, left, right, colors);

        // Also check perimeter-loop MeshPatch::coons produces bit-identical control points.
        let loop_patch = MeshPatch::coons(
            [
                top[0], top[1], top[2], top[3], right[1], right[2], right[3], bottom[2], bottom[1],
                bottom[0], left[2], left[1],
            ],
            colors,
        );
        assert_eq!(patch, loop_patch);

        // Verify tensor-product eval matches direct analytical Coons bilinear-blended formula.
        for iv in 0..=10 {
            let v = (iv as f32) * 0.1;
            for iu in 0..=10 {
                let u = (iu as f32) * 0.1;
                let ct = eval_cubic(top, u);
                let cb = eval_cubic(bottom, u);
                let cl = eval_cubic(left, v);
                let cr = eval_cubic(right, v);
                let c00 = top[0];
                let c10 = top[3];
                let c01 = bottom[0];
                let c11 = bottom[3];

                let ex = (1.0 - v) * ct.x + v * cb.x + (1.0 - u) * cl.x + u * cr.x
                    - ((1.0 - u) * (1.0 - v) * c00.x
                        + u * (1.0 - v) * c10.x
                        + (1.0 - u) * v * c01.x
                        + u * v * c11.x);
                let ey = (1.0 - v) * ct.y + v * cb.y + (1.0 - u) * cl.y + u * cr.y
                    - ((1.0 - u) * (1.0 - v) * c00.y
                        + u * (1.0 - v) * c10.y
                        + (1.0 - u) * v * c01.y
                        + u * v * c11.y);
                let got = patch.eval_point(u, v);
                assert!(
                    abs_f32(got.x - ex) < 1e-4 && abs_f32(got.y - ey) < 1e-4,
                    "u={u} v={v}: got={got:?} expected=({ex},{ey})"
                );
            }
        }
    }

    #[test]
    fn mesh_patch_builder_cairo_semantics() {
        // 1. 4-edge curved patch with selective interior override
        let mut b = MeshGradient::patch_builder();
        b.move_to(Point::new(0.0, 0.0))
            .curve_to(Point::new(30.0, -10.0), Point::new(70.0, 10.0), Point::new(100.0, 0.0))
            .line_to(Point::new(100.0, 100.0))
            .line_to(Point::new(0.0, 100.0))
            .curve_to(Point::new(-10.0, 70.0), Point::new(10.0, 30.0), Point::new(0.0, 0.0))
            .set_control_point(0, Point::new(42.0, 42.0))
            .set_corner_color(0, Color::RED)
            .set_corner_color(1, Color::GREEN)
            .set_corner_color(2, Color::BLUE)
            .set_corner_color(3, Color::WHITE);
        let p = b.finish().unwrap();
        assert_eq!(p.points[1][1], Point::new(42.0, 42.0));
        // Unset interior points should equal Coons values
        let mut coons = p.points;
        MeshPatch::compute_coons_interior(&mut coons);
        assert_eq!(p.points[1][2], coons[1][2]);
        assert_eq!(p.points[2][1], coons[2][1]);
        assert_eq!(p.points[2][2], coons[2][2]);

        // 2. 3-edge patch auto-closes 4th side linearly
        let mut b3 = MeshPatchBuilder::new();
        b3.move_to(Point::new(0.0, 0.0))
            .line_to(Point::new(60.0, 0.0))
            .line_to(Point::new(60.0, 60.0))
            .line_to(Point::new(0.0, 60.0))
            .set_corner_color(0, Color::RED)
            .set_corner_color(1, Color::GREEN)
            .set_corner_color(2, Color::BLUE)
            .set_corner_color(3, Color::WHITE);
        let p3 = b3.finish().unwrap();
        assert_eq!(p3.points[3][0], Point::new(0.0, 60.0));
        assert!(abs_f32(p3.points[1][0].y - 20.0) < 1e-4);

        // 3. 2-edge triangular patch (Cairo degenerate 3rd side)
        let mut b2 = MeshPatchBuilder::new();
        b2.move_to(Point::new(10.0, 10.0))
            .line_to(Point::new(50.0, 10.0))
            .line_to(Point::new(30.0, 50.0))
            .set_corner_color(0, Color::RED)
            .set_corner_color(1, Color::GREEN)
            .set_corner_color(2, Color::BLUE)
            .set_corner_color(3, Color::BLUE);
        let p2 = b2.finish().unwrap();
        assert_eq!(p2.points[3][0], Point::new(30.0, 50.0));
        assert_eq!(p2.points[3][3], Point::new(30.0, 50.0));

        // 4. Rejects <2 edges and NaN coordinates
        assert!(MeshPatchBuilder::new().move_to(Point::ZERO).finish().is_none());
        let mut b_nan = MeshPatchBuilder::new();
        b_nan
            .move_to(Point::new(f32::NAN, 0.0))
            .line_to(Point::new(10.0, 0.0))
            .line_to(Point::new(10.0, 10.0));
        assert!(b_nan.finish().is_none());
    }

    #[test]
    fn midpoint_subdivision_is_bit_exact_under_reversal() {
        let fwd = [
            Point::new(13.37, 29.125),
            Point::new(47.89, -11.23),
            Point::new(88.11, 103.77),
            Point::new(141.63, 64.09),
        ];
        let rev = [fwd[3], fwd[2], fwd[1], fwd[0]];

        for depth in 0..=7u32 {
            let n = 1usize << depth;
            let mut out_fwd = vec![Point::ZERO; n + 1];
            let mut out_rev = vec![Point::ZERO; n + 1];
            subdivide_cubic_pow2(fwd, depth, &mut out_fwd);
            subdivide_cubic_pow2(rev, depth, &mut out_rev);
            for i in 0..=n {
                assert_eq!(
                    out_fwd[i].x.to_bits(),
                    out_rev[n - i].x.to_bits(),
                    "depth={depth} i={i} x mismatch"
                );
                assert_eq!(
                    out_fwd[i].y.to_bits(),
                    out_rev[n - i].y.to_bits(),
                    "depth={depth} i={i} y mismatch"
                );
            }
        }
    }

    #[test]
    fn bilinear_four_corner_color_accuracy_and_oklab_perceptual_shading() {
        // 1. 4 distinct corners on 128x128 rect: center (64,64) must match true bilinear average
        //    0.25 * (RED + GREEN + BLUE + YELLOW) = (0.5, 0.5, 0.25, 1.0) in linear light!
        let yellow = Color::from_rgb(1.0, 1.0, 0.0);
        let patch = MeshPatch::bilinear(
            Point::new(0.0, 0.0),
            Point::new(128.0, 0.0),
            Point::new(128.0, 128.0),
            Point::new(0.0, 128.0),
            [Color::RED, Color::GREEN, Color::BLUE, yellow],
        );
        let mesh = MeshGradient::new()
            .add_patch(patch)
            .with_interpolation(InterpolationSpace::LinearSrgb);

        let mut surf =
            Surface::try_new(128, 128, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_paint(mesh);
            ctx.paint();
        }
        let mid = surf.pixel_at_f32(64, 64).unwrap();
        assert!(
            abs_f32(mid.r - 0.5) < 0.015
                && abs_f32(mid.g - 0.5) < 0.015
                && abs_f32(mid.b - 0.25) < 0.015
                && abs_f32(mid.a - 1.0) < 1e-4,
            "center bilinear mismatch: {mid:?}"
        );

        // 2. Oklab blue (#0066FF) -> orange (#FF4400) patch matches perceptual Oklab midpoint
        let blue = Color::from_hex(0x0066FF);
        let orange = Color::from_hex(0xFF4400);
        let p_ok = MeshPatch::bilinear(
            Point::new(0.0, 0.0),
            Point::new(128.0, 0.0),
            Point::new(128.0, 32.0),
            Point::new(0.0, 32.0),
            [blue, orange, orange, blue],
        );
        let mut s_ok =
            Surface::try_new(128, 32, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_ok);
            ctx.set_paint(
                MeshGradient::new()
                    .add_patch(p_ok)
                    .with_interpolation(InterpolationSpace::Oklab),
            );
            ctx.paint();
        }
        let px_mid = s_ok.pixel_at_f32(64, 16).unwrap();
        let ok_mid = Oklab::from_linear_srgb(px_mid.r, px_mid.g, px_mid.b, 1.0);
        let expected_l = 0.5 * (blue.to_oklab().l + orange.to_oklab().l);
        assert!(
            abs_f32(ok_mid.l - expected_l) < 0.015,
            "ok_mid.l={} expected_l={expected_l}",
            ok_mid.l
        );
    }

    #[test]
    fn multi_patch_2x2_curved_shared_edges_zero_hairline_cracks() {
        // 2x2 Coons mesh spanning multiple 32x32 tiles with curved shared internal seams
        // and intentionally asymmetric outer edge curvatures to stress edge harmonization.
        let p00 = Point::new(8.0, 8.0);
        let p10 = Point::new(64.0, 12.0);
        let p20 = Point::new(120.0, 8.0);
        let p01 = Point::new(10.0, 64.0);
        let p11 = Point::new(66.0, 62.0);
        let p21 = Point::new(118.0, 64.0);
        let p02 = Point::new(8.0, 120.0);
        let p12 = Point::new(64.0, 118.0);
        let p22 = Point::new(120.0, 120.0);

        // Horizontal curves (u: 0 -> 1)
        let h00 = [p00, Point::new(26.0, 2.0), Point::new(46.0, 22.0), p10]; // curvy outer
        let h01 = linear_cubic(p10, p20); // straight outer
        let h10 = [p01, Point::new(28.0, 52.0), Point::new(48.0, 74.0), p11]; // shared curved seam
        let h11 = [p11, Point::new(84.0, 50.0), Point::new(102.0, 76.0), p21]; // shared curved seam
        let h20 = linear_cubic(p02, p12); // straight outer
        let h21 = [p12, Point::new(82.0, 126.0), Point::new(102.0, 112.0), p22]; // curvy outer

        // Vertical curves (v: 0 -> 1)
        let v00 = [p00, Point::new(2.0, 28.0), Point::new(18.0, 46.0), p01];
        let v10 = [p10, Point::new(54.0, 30.0), Point::new(76.0, 44.0), p11]; // shared curved seam
        let v20 = linear_cubic(p20, p21);
        let v01 = linear_cubic(p01, p02);
        let v11 = [p11, Point::new(78.0, 80.0), Point::new(52.0, 100.0), p12]; // shared curved seam
        let v21 = [p21, Point::new(126.0, 82.0), Point::new(112.0, 102.0), p22];

        // Pure cyan/blue/green/yellow colors (NO magenta -> B=0 or R=0, never R=255 & B=255 & G=0)
        let c00 = Color::from_hex(0x00C8FF);
        let c10 = Color::from_hex(0x00FF88);
        let c20 = Color::from_hex(0x66FF00);
        let c01 = Color::from_hex(0x0088FF);
        let c11 = Color::from_hex(0x00DDAA);
        let c21 = Color::from_hex(0x44EE44);
        let c02 = Color::from_hex(0x0055EE);
        let c12 = Color::from_hex(0x00BB99);
        let c22 = Color::from_hex(0x22CC66);

        let patches = [
            MeshPatch::coons_curves(h00, h10, v00, v10, [c00, c10, c11, c01]),
            MeshPatch::coons_curves(h01, h11, v10, v20, [c10, c20, c21, c11]),
            MeshPatch::coons_curves(h10, h20, v01, v11, [c01, c11, c12, c02]),
            MeshPatch::coons_curves(h11, h21, v11, v21, [c11, c21, c22, c12]),
        ];

        for space in [InterpolationSpace::LinearSrgb, InterpolationSpace::Oklab] {
            for aa in [AntialiasMode::Analytic, AntialiasMode::None] {
                let mesh = MeshGradient::new()
                    .with_patches(&patches)
                    .with_interpolation(space);
                let mut surf = Surface::new_rgba8(128, 128).unwrap();
                {
                    let mut ctx = Context::new(&mut surf);
                    ctx.set_dither_mode(DitherMode::None);
                    ctx.set_antialias(aa);
                    // Bright magenta background: any crack would leak high R!
                    ctx.clear(Color::from_hex(0xFF00FF));
                    ctx.set_paint(mesh);
                    ctx.paint();
                }
                // Check strict interior box [24..104]x[24..104] covering all 4 shared seams and 4-way junction:
                // Every mesh corner has R <= 0x66 (102), whereas background magenta has R = 255.
                // Any hairline crack (even 1/4 RGSS sample) would push R noticeably above 115 or drop G.
                for y in 24..104u32 {
                    let row = surf.row(y).unwrap();
                    for x in 24..104usize {
                        let px = &row[x * 4..x * 4 + 4];
                        assert!(
                            px[0] <= 110 && px[1] >= 80 && px[3] == 255,
                            "hairline crack detected at ({x},{y}) space={space:?} aa={aa:?}: px={px:?}"
                        );
                    }
                }
            }
        }

        // Semi-transparent 2x2 mesh: alpha across interior & shared seams must stay uniformly 0.5
        // (zero cracks -> no drop below 0.48; zero double-blend -> no spike to 0.75!)
        let semi_patches: Vec<MeshPatch> = patches
            .iter()
            .map(|p| MeshPatch {
                points: p.points,
                colors: [
                    Color::new(0.0, 0.8, 1.0, 0.5),
                    Color::new(0.0, 1.0, 0.5, 0.5),
                    Color::new(0.2, 0.9, 0.6, 0.5),
                    Color::new(0.0, 0.6, 0.9, 0.5),
                ],
            })
            .collect();
        let mut s_semi =
            Surface::try_new(128, 128, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_semi);
            ctx.clear(Color::TRANSPARENT);
            ctx.set_paint(MeshGradient::new().with_patches(&semi_patches));
            ctx.paint();
        }
        for y in 24..104u32 {
            for x in 24..104u32 {
                let px = s_semi.pixel_at_f32(x, y).unwrap();
                assert!(
                    abs_f32(px.a - 0.5) < 0.01,
                    "seam alpha anomaly at ({x},{y}): a={} (expected 0.50)",
                    px.a
                );
            }
        }
    }

    #[test]
    fn shared_curved_edge_reversed_and_transposed_zero_cracks() {
        // Shared curved seam between Patch A's RIGHT edge (v: 0->1) and Patch B's TOP edge (u: 1->0, reversed + transposed!)
        let seam = [
            Point::new(48.0, 12.0),
            Point::new(34.0, 32.0),
            Point::new(62.0, 52.0),
            Point::new(48.0, 72.0),
        ];
        let seam_rev = [seam[3], seam[2], seam[1], seam[0]];

        let cyan = Color::from_rgb(0.0, 1.0, 1.0);
        let patch_a = MeshPatch::coons_curves(
            linear_cubic(Point::new(10.0, 12.0), seam[0]),
            linear_cubic(Point::new(10.0, 72.0), seam[3]),
            linear_cubic(Point::new(10.0, 12.0), Point::new(10.0, 72.0)),
            seam,
            [Color::GREEN, cyan, cyan, Color::GREEN],
        );
        // Patch B has `seam_rev` as its TOP edge (v=0, u: 0->1 going from (48,72) to (48,12)),
        // and extends right to x=88!
        let patch_b = MeshPatch::coons_curves(
            seam_rev,
            linear_cubic(Point::new(88.0, 72.0), Point::new(88.0, 12.0)),
            linear_cubic(seam_rev[0], Point::new(88.0, 72.0)),
            linear_cubic(seam_rev[3], Point::new(88.0, 12.0)),
            [cyan, cyan, Color::GREEN, Color::GREEN],
        );

        let mut surf = Surface::new_rgba8(96, 84).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::RED);
            ctx.set_paint(MeshGradient::new().add_patch(patch_a).add_patch(patch_b));
            ctx.paint();
        }
        // Every pixel inside [20..78]x[20..64] across the reversed+transposed curved seam must have R == 0!
        for y in 20..64u32 {
            let row = surf.row(y).unwrap();
            for x in 20..78usize {
                let px = &row[x * 4..x * 4 + 4];
                assert_eq!(px[0], 0, "crack leaking red at ({x},{y}): {px:?}");
                assert!(px[1] >= 250 && px[3] == 255);
            }
        }
    }

    #[test]
    fn cairo_classic_curved_rainbow_ribbon_and_png_roundtrip() {
        let top = [
            Point::new(12.0, 44.0),
            Point::new(48.0, 6.0),
            Point::new(80.0, 82.0),
            Point::new(116.0, 44.0),
        ];
        let bottom = [
            Point::new(12.0, 76.0),
            Point::new(48.0, 38.0),
            Point::new(80.0, 114.0),
            Point::new(116.0, 76.0),
        ];
        let left = linear_cubic(top[0], bottom[0]);
        let right = linear_cubic(top[3], bottom[3]);
        let ribbon = MeshPatch::coons_curves(
            top,
            bottom,
            left,
            right,
            [
                Color::from_hex(0x0066FF),
                Color::from_hex(0xFF4400),
                Color::from_hex(0xFFCC00),
                Color::from_hex(0x00CC88),
            ],
        );
        let mesh = MeshGradient::new()
            .add_patch(ribbon)
            .with_interpolation(InterpolationSpace::Oklab);

        let mut surf = Surface::new_rgba8(128, 128).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::BlueNoise);
            ctx.clear(Color::from_hex(0x10141C));
            ctx.set_paint(mesh);
            ctx.paint();
        }
        // Ribbon passes through (64, 60): should be brightly shaded (not background dark blue-gray)
        let mid = &surf.row(60).unwrap()[64 * 4..64 * 4 + 4];
        assert!(mid[0] > 100 || mid[1] > 100 || mid[2] > 100, "mid={mid:?}");
        // Far corner (4, 4) is outside ribbon -> untouched background
        let bg = &surf.row(4).unwrap()[4 * 4..4 * 4 + 4];
        assert_eq!(bg, &[0x10, 0x14, 0x1C, 255]);

        #[cfg(feature = "codec-png")]
        {
            let png = crate::codec::png::encode_png(surf.as_ref()).unwrap();
            let decoded = crate::codec::png::decode_png(&png).unwrap();
            assert_eq!(decoded.data(), surf.data());
        }
    }

    #[test]
    fn cairo_classic_folded_3d_coons_patch_painters_order() {
        // Folded 3D-like Coons patch: left & right curves fold downward then back upward,
        // so the v=1 (blue/cyan) bottom half folds directly on top of the v=0 (red) top half
        // near the center (64, 48). Painter's order (increasing v) means the blue/cyan fold wins!
        let top = linear_cubic(Point::new(16.0, 40.0), Point::new(112.0, 40.0));
        let bottom = linear_cubic(Point::new(24.0, 32.0), Point::new(104.0, 32.0));
        let left = [
            top[0],
            Point::new(16.0, 120.0),
            Point::new(24.0, 120.0),
            bottom[0],
        ];
        let right = [
            top[3],
            Point::new(112.0, 120.0),
            Point::new(104.0, 120.0),
            bottom[3],
        ];
        let folded = MeshPatch::coons_curves(
            top,
            bottom,
            left,
            right,
            [Color::RED, Color::RED, Color::BLUE, Color::BLUE],
        );

        let mut surf = Surface::new_rgba8(128, 128).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.set_paint(MeshGradient::new().add_patch(folded));
            ctx.paint();
        }
        // At (64, 52), both early v (~0.1, red-dominant) and late v (~0.85, blue-dominant) overlap;
        // painter's order guarantees the later v (blue-dominant) is visible on top!
        let px = &surf.row(52).unwrap()[64 * 4..64 * 4 + 4];
        assert!(
            px[2] > px[0] + 60,
            "expected blue-dominant upper fold on top at (64,52), got {px:?}"
        );
    }

    #[test]
    fn bicubic_tensor_product_interior_control_points_warp_surface() {
        // Same 12 boundary points as a square, but interior control points pulled sharply to top-left!
        let base = MeshPatch::bilinear(
            Point::new(0.0, 0.0),
            Point::new(64.0, 0.0),
            Point::new(64.0, 64.0),
            Point::new(0.0, 64.0),
            [Color::RED, Color::GREEN, Color::BLUE, Color::WHITE],
        );
        let mut warped = base;
        warped.points[1][1] = Point::new(4.0, 4.0);
        warped.points[1][2] = Point::new(10.0, 4.0);
        warped.points[2][1] = Point::new(4.0, 10.0);
        warped.points[2][2] = Point::new(10.0, 10.0);

        let mut s_coons = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_coons);
            ctx.set_dither_mode(DitherMode::None);
            ctx.set_paint(MeshGradient::new().add_patch(base));
            ctx.paint();
        }
        let mut s_tensor = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_tensor);
            ctx.set_dither_mode(DitherMode::None);
            ctx.set_paint(MeshGradient::new().add_patch(warped));
            ctx.paint();
        }
        // At (32, 32), pulling interior control points toward (0,0) shifts higher (u,v) -> more BLUE, less RED!
        let c_px = &s_coons.row(32).unwrap()[32 * 4..32 * 4 + 4];
        let t_px = &s_tensor.row(32).unwrap()[32 * 4..32 * 4 + 4];
        assert!(
            t_px[2] > c_px[2] + 20 && t_px[0] + 20 < c_px[0],
            "expected tensor-product warp to shift toward blue & away from red: coons={c_px:?} tensor={t_px:?}"
        );
    }

    #[test]
    fn concave_dart_quad_does_not_leak_outside_reflex_notch() {
        // Concave dart: C0=(8,8), C1=(56,8), C2=(24,24) [reflex inward], C3=(8,56).
        // Diagonal (C0,C2) stays inside; diagonal (C1,C3) would leak into the empty notch at (44,44)!
        let dart = MeshPatch::bilinear(
            Point::new(8.0, 8.0),
            Point::new(56.0, 8.0),
            Point::new(24.0, 24.0),
            Point::new(8.0, 56.0),
            [Color::RED, Color::GREEN, Color::BLUE, Color::WHITE],
        );
        let mut surf = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.set_paint(MeshGradient::new().add_patch(dart));
            ctx.paint();
        }
        // Inside dart near (14, 14): non-black
        let inside = &surf.row(14).unwrap()[14 * 4..14 * 4 + 4];
        assert!(inside[0] > 120 || inside[1] > 120, "inside={inside:?}");
        // Outside reflex notch at (44, 44): strictly untouched black!
        let notch = &surf.row(44).unwrap()[44 * 4..44 * 4 + 4];
        assert_eq!(notch, &[0, 0, 0, 255], "concave dart leaked into notch: {notch:?}");
    }

    #[test]
    fn context_mesh_fill_clipping_stroke_transforms_alpha_and_hdr_f32() {
        let patch = MeshPatch::bilinear(
            Point::new(0.0, 0.0),
            Point::new(64.0, 0.0),
            Point::new(64.0, 64.0),
            Point::new(0.0, 64.0),
            [Color::RED, Color::GREEN, Color::BLUE, Color::WHITE],
        );

        // 1. Circle path fill clips mesh cleanly with antialiased rim
        let mut s_clip = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_clip);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.set_paint(MeshGradient::new().add_patch(patch));
            let mut pb = PathBuilder::new();
            pb.push_circle(32.0, 32.0, 20.0);
            ctx.fill(&pb.finish(), FillRule::NonZero);
        }
        // Outside circle (4, 4): untouched black
        assert_eq!(&s_clip.row(4).unwrap()[4 * 4..4 * 4 + 4], &[0, 0, 0, 255]);
        // Center (32, 32): shaded mesh pixel
        let c_mid = &s_clip.row(32).unwrap()[32 * 4..32 * 4 + 4];
        assert!(c_mid[0] > 150 && c_mid[1] > 150 && c_mid[2] > 100, "c_mid={c_mid:?}");

        // 2. Stroke painted with mesh gradient under CTM + mesh.transform
        let mut s_stroke = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s_stroke);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.translate(8.0, 8.0);
            let mesh = MeshGradient::new()
                .add_patch(MeshPatch::bilinear(
                    Point::new(0.0, 0.0),
                    Point::new(48.0, 0.0),
                    Point::new(48.0, 48.0),
                    Point::new(0.0, 48.0),
                    [Color::RED, Color::GREEN, Color::GREEN, Color::RED],
                ))
                .with_transform(Affine2D::IDENTITY);
            ctx.set_paint(mesh);
            ctx.set_line_width(8.0);
            ctx.move_to(0.0, 24.0);
            ctx.line_to(48.0, 24.0);
            ctx.stroke_current();
        }
        let st_l = &s_stroke.row(32).unwrap()[10 * 4..10 * 4 + 4];
        let st_r = &s_stroke.row(32).unwrap()[54 * 4..54 * 4 + 4];
        assert!(st_l[0] > 230 && st_l[1] < 90, "st_l={st_l:?}");
        assert!(st_r[1] > 230 && st_r[0] < 90, "st_r={st_r:?}");

        // 3. paint_with_alpha(0.5) over black -> 50% linear luminance
        let mut s_alpha = Surface::new_rgba8(32, 32).unwrap();
        {
            let mut ctx = Context::new(&mut s_alpha);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            let white_mesh = MeshGradient::new().add_patch(MeshPatch::bilinear(
                Point::new(0.0, 0.0),
                Point::new(32.0, 0.0),
                Point::new(32.0, 32.0),
                Point::new(0.0, 32.0),
                [Color::WHITE; 4],
            ));
            ctx.set_paint(white_mesh);
            ctx.paint_with_alpha(0.5);
        }
        let apx = &s_alpha.row(16).unwrap()[16 * 4..16 * 4 + 4];
        assert!(apx[0] >= 186 && apx[0] <= 190, "apx={apx:?}");

        // 4. HDR f32 surface preserves super-white linear colors > 1.0, and Display P3 renders cleanly
        let hdr_patch = MeshPatch::bilinear(
            Point::new(0.0, 0.0),
            Point::new(64.0, 0.0),
            Point::new(64.0, 32.0),
            Point::new(0.0, 32.0),
            [
                Color::from_linear_rgba(0.0, 0.0, 0.0, 1.0),
                Color::from_linear_rgba(4.0, 2.0, 0.0, 1.0),
                Color::from_linear_rgba(4.0, 2.0, 0.0, 1.0),
                Color::from_linear_rgba(0.0, 0.0, 0.0, 1.0),
            ],
        );
        let mut hdr =
            Surface::try_new(64, 32, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut hdr);
            ctx.set_paint(MeshGradient::new().add_patch(hdr_patch));
            ctx.paint();
        }
        let hmid = hdr.pixel_at_f32(32, 16).unwrap();
        assert!(
            abs_f32(hmid.r - 2.0) < 0.05 && abs_f32(hmid.g - 1.0) < 0.05,
            "hmid={hmid:?}"
        );

        let mut p3 =
            Surface::try_new(32, 32, PixelFormat::Rgba8Srgb, ColorSpace::DisplayP3).unwrap();
        {
            let mut ctx = Context::new(&mut p3);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            let p3_red = Color::from_display_p3(1.0, 0.0, 0.0, 1.0);
            ctx.set_paint(MeshGradient::new().add_patch(MeshPatch::bilinear(
                Point::new(0.0, 0.0),
                Point::new(32.0, 0.0),
                Point::new(32.0, 32.0),
                Point::new(0.0, 32.0),
                [p3_red; 4],
            )));
            ctx.paint();
        }
        assert_eq!(&p3.row(16).unwrap()[16 * 4..16 * 4 + 4], &[255, 0, 0, 255]);
    }

    #[test]
    fn degenerate_offscreen_extreme_and_non_finite_meshes_never_panic() {
        for (w, h) in [(1u32, 1u32), (31, 33), (75, 53)] {
            let mut surf = Surface::new_rgba8(w, h).unwrap();
            let mut ctx = Context::new(&mut surf);
            ctx.clear(Color::BLACK);

            // Empty mesh
            ctx.set_paint(MeshGradient::new());
            ctx.paint();

            // Zero-area collapsed patch
            ctx.set_paint(MeshGradient::new().add_patch(MeshPatch::bilinear(
                Point::new(10.0, 10.0),
                Point::new(10.0, 10.0),
                Point::new(10.0, 10.0),
                Point::new(10.0, 10.0),
                [Color::RED; 4],
            )));
            ctx.paint();

            // Completely off-screen patch
            ctx.set_paint(MeshGradient::new().add_patch(MeshPatch::bilinear(
                Point::new(-5000.0, -5000.0),
                Point::new(-4000.0, -5000.0),
                Point::new(-4000.0, -4000.0),
                Point::new(-5000.0, -4000.0),
                [Color::GREEN; 4],
            )));
            ctx.paint();

            // Non-finite patch
            let mut nan_patch = MeshPatch::bilinear(
                Point::new(0.0, 0.0),
                Point::new(10.0, 0.0),
                Point::new(10.0, 10.0),
                Point::new(0.0, 10.0),
                [Color::BLUE; 4],
            );
            nan_patch.points[1][2] = Point::new(f32::INFINITY, f32::NAN);
            ctx.set_paint(MeshGradient::new().add_patch(nan_patch));
            ctx.paint();

            // Huge coordinates extending far off-screen
            ctx.set_paint(MeshGradient::new().add_patch(MeshPatch::bilinear(
                Point::new(-100_000.0, -100_000.0),
                Point::new(100_000.0, -100_000.0),
                Point::new(100_000.0, 100_000.0),
                Point::new(-100_000.0, 100_000.0),
                [Color::RED, Color::GREEN, Color::BLUE, Color::WHITE],
            )));
            ctx.paint();

            // Singular transform
            ctx.save();
            ctx.scale(0.0, 0.0);
            ctx.paint();
            ctx.restore();
        }

        // Bit-exact determinism check across two independent renders
        let make_scene = || {
            let mut s = Surface::new_rgba8(75, 53).unwrap();
            {
                let mut ctx = Context::new(&mut s);
                ctx.set_dither_mode(DitherMode::BlueNoise);
                ctx.clear(Color::from_hex(0x0B0E14));
                let mut b = MeshPatchBuilder::new();
                b.move_to(Point::new(4.0, 8.0))
                    .curve_to(Point::new(28.0, -6.0), Point::new(48.0, 24.0), Point::new(70.0, 6.0))
                    .curve_to(Point::new(82.0, 22.0), Point::new(58.0, 36.0), Point::new(68.0, 48.0))
                    .curve_to(Point::new(46.0, 58.0), Point::new(26.0, 38.0), Point::new(6.0, 46.0))
                    .curve_to(Point::new(-4.0, 32.0), Point::new(14.0, 18.0), Point::new(4.0, 8.0))
                    .set_corner_color(0, Color::from_hex(0xFF3366))
                    .set_corner_color(1, Color::from_hex(0x33CCFF))
                    .set_corner_color(2, Color::from_hex(0x66FF33))
                    .set_corner_color(3, Color::from_hex(0xFFCC00));
                ctx.set_paint(
                    MeshGradient::new()
                        .add_patch(b.finish().unwrap())
                        .with_interpolation(InterpolationSpace::Oklab),
                );
                ctx.paint();
            }
            s
        };
        assert_eq!(make_scene().data(), make_scene().data());
    }
}
