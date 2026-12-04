#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::error::{Result, ZvgError};
use crate::geom::bounds::path_tight_bounds;
use crate::geom::flatten::{DEFAULT_TOLERANCE, flatten_path_for_fill, flatten_path_segments};
use crate::geom::stroke::{LineCap, LineJoin, StrokeStyle, expand_stroke_into};
use crate::geom::{FillRule, Path, PathBuilder};
use crate::math::affine::{Affine2D, Point, Rect, Vec2};
use crate::math::arena::{FrameArena, NO_CHUNK, TILE_SIZE, TileCmd, TileCmdKind};
use crate::math::color::{Color, LinearRgba16, LinearRgbaF32};
use crate::math::dither::DitherMode;
use crate::math::float::clamp_finite_f32;
use crate::paint::Paint;
use crate::paint::blend::{
    BlendMode, blend_cov_span_mode_f32, blend_cov_span_mode_u16, blend_pixel_cov_f32,
    blend_pixel_cov_u16, blend_pixel_f32, blend_pixel_u16, blend_span_mode_f32,
    blend_span_mode_u16, fill_cov_span_blend_f32, fill_cov_span_blend_u16,
    fill_solid_span_blend_f32, fill_solid_span_blend_u16, fill_solid_tile_blend_f32,
    fill_solid_tile_blend_u16,
};
use crate::paint::gradient::PreparedGradient;
use crate::paint::mesh::{MeshTileScratch16, MeshTileScratchF32, PreparedMesh};
use crate::paint::pattern::{
    PreparedImagePattern, PreparedScenePattern, ScenePatternScratch16, ScenePatternScratchF32,
};
use crate::raster::simd::{
    TileBuffer16, TileBufferF32, load_tile_f32, load_tile_u16, store_tile_f32, store_tile_u16,
    surface_uses_f32_pipeline,
};
use crate::raster::{AntialiasMode, CoverageSpan, TileFillParams, TileRasterScratch};
use crate::surface::{Surface, SurfaceMut};
use crate::tile::{TILE_FLAG_CRISP_EDGES, TILE_FLAG_OPAQUE, TileBinner};

#[derive(Debug, Clone)]
struct ContextState {
    transform: Affine2D,
    paint: Paint,
    blend_mode: BlendMode,
    fill_rule: FillRule,
    antialias: AntialiasMode,
    dither_mode: DitherMode,
    tolerance: f32,
    line_width: f32,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f32,
    non_scaling_stroke: bool,
    dash_start: usize,
    dash_len: usize,
    dash_offset: f32,
}

impl Default for ContextState {
    fn default() -> Self {
        Self {
            transform: Affine2D::IDENTITY,
            paint: Paint::Solid(Color::BLACK),
            blend_mode: BlendMode::SrcOver,
            fill_rule: FillRule::NonZero,
            antialias: AntialiasMode::Analytic,
            dither_mode: DitherMode::BlueNoise,
            tolerance: DEFAULT_TOLERANCE,
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 4.0,
            non_scaling_stroke: false,
            dash_start: 0,
            dash_len: 0,
            dash_offset: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum DrawPaint16 {
    Solid(LinearRgba16),
    Gradient(usize),
    Mesh(usize),
    Image(usize),
    ScenePattern(usize),
}

#[derive(Debug, Clone, Copy)]
enum DrawPaintF32 {
    Solid(LinearRgbaF32),
    Gradient(usize),
    Mesh(usize),
    Image(usize),
    ScenePattern(usize),
}

pub struct Context<'a> {
    surface: SurfaceMut<'a>,
    state: ContextState,
    state_stack: Vec<ContextState>,
    dash_storage: Vec<f32>,
    current_path: PathBuilder,
    scratch_path: Path,
    stroke_builder: PathBuilder,
    arena: FrameArena,
    binner: TileBinner,
    scratch: TileRasterScratch,
    tile_buf16: TileBuffer16,
    tile_buf_f32: TileBufferF32,
    mesh_scratch16: Option<Box<MeshTileScratch16>>,
    mesh_scratch_f32: Option<Box<MeshTileScratchF32>>,
    pattern_scratch16: Option<Box<ScenePatternScratch16>>,
    pattern_scratch_f32: Option<Box<ScenePatternScratchF32>>,
    draw_paints16: Vec<(DrawPaint16, BlendMode)>,
    draw_paints_f32: Vec<(DrawPaintF32, BlendMode)>,
    draw_gradients: Vec<PreparedGradient>,
    draw_meshes: Vec<PreparedMesh>,
    draw_images: Vec<PreparedImagePattern>,
    draw_scene_patterns: Vec<PreparedScenePattern>,
    pending_clear: Option<Color>,
    use_f32: bool,
}

impl<'a> Context<'a> {
    pub fn new(surface: &'a mut Surface) -> Self {
        Self::from_surface_mut(surface.as_mut())
    }

    pub fn from_surface_mut(surface: SurfaceMut<'a>) -> Self {
        let w = surface.width();
        let h = surface.height();
        let use_f32 = surface_uses_f32_pipeline(surface.format(), surface.color_space());
        let mut binner = TileBinner::new();
        binner.reset(w, h);
        Self {
            surface,
            state: ContextState::default(),
            state_stack: Vec::new(),
            dash_storage: Vec::new(),
            current_path: PathBuilder::new(),
            scratch_path: Path::empty(),
            stroke_builder: PathBuilder::new(),
            arena: FrameArena::new(),
            binner,
            scratch: TileRasterScratch::new(),
            tile_buf16: TileBuffer16::new(),
            tile_buf_f32: TileBufferF32::new(),
            mesh_scratch16: None,
            mesh_scratch_f32: None,
            pattern_scratch16: None,
            pattern_scratch_f32: None,
            draw_paints16: Vec::new(),
            draw_paints_f32: Vec::new(),
            draw_gradients: Vec::new(),
            draw_meshes: Vec::new(),
            draw_images: Vec::new(),
            draw_scene_patterns: Vec::new(),
            pending_clear: None,
            use_f32,
        }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.surface.width()
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.surface.height()
    }

    #[inline]
    pub fn save(&mut self) {
        self.state_stack.push(self.state.clone());
    }

    #[inline]
    pub fn restore(&mut self) -> bool {
        if let Some(prev) = self.state_stack.pop() {
            let old_ctm = self.state.transform;
            self.state = prev;
            self.dash_storage
                .truncate(self.state.dash_start + self.state.dash_len);
            self.adapt_current_path_ctm(old_ctm, self.state.transform);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn try_restore(&mut self) -> Result<()> {
        if self.restore() {
            Ok(())
        } else {
            Err(ZvgError::InvalidArgument("context state stack underflow"))
        }
    }

    fn adapt_current_path_ctm(&mut self, old_ctm: Affine2D, new_ctm: Affine2D) {
        if self.current_path.is_empty() || old_ctm == new_ctm {
            return;
        }
        if let Some(inv_new) = new_ctm.invert() {
            self.current_path.transform_in_place(inv_new * old_ctm);
        }
    }

    #[inline]
    pub fn transform(&self) -> Affine2D {
        self.state.transform
    }

    #[inline]
    pub fn set_transform(&mut self, transform: Affine2D) {
        if !transform.is_finite() {
            return;
        }
        let old_ctm = self.state.transform;
        self.state.transform = transform;
        self.adapt_current_path_ctm(old_ctm, transform);
    }

    #[inline]
    pub fn reset_transform(&mut self) {
        self.set_transform(Affine2D::IDENTITY);
    }

    #[inline]
    pub fn concat_transform(&mut self, transform: Affine2D) {
        if !transform.is_finite() {
            return;
        }
        let new_ctm = self.state.transform.pre_concat(transform);
        self.set_transform(new_ctm);
    }

    #[inline]
    pub fn translate(&mut self, tx: f32, ty: f32) {
        self.concat_transform(Affine2D::translate(tx, ty));
    }

    #[inline]
    pub fn scale(&mut self, sx: f32, sy: f32) {
        self.concat_transform(Affine2D::scale(sx, sy));
    }

    #[inline]
    pub fn rotate(&mut self, radians: f32) {
        self.concat_transform(Affine2D::rotate(radians));
    }

    #[inline]
    pub fn set_paint(&mut self, paint: impl Into<Paint>) {
        let mut p = paint.into();
        if !self.use_f32 {
            p.bake();
        }
        self.state.paint = p;
    }

    #[inline]
    pub fn set_source_rgb(&mut self, r: f32, g: f32, b: f32) {
        self.state.paint = Paint::Solid(Color::from_rgb(r, g, b));
    }

    #[inline]
    pub fn set_source_rgba(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.state.paint = Paint::Solid(Color::new(r, g, b, a));
    }

    #[inline]
    pub fn current_paint(&self) -> &Paint {
        &self.state.paint
    }

    #[inline]
    pub fn paint_color(&self) -> Color {
        match self.state.paint {
            Paint::Solid(c) => c,
            _ => Color::TRANSPARENT,
        }
    }

    #[inline]
    pub fn set_blend_mode(&mut self, mode: BlendMode) {
        self.state.blend_mode = mode;
    }

    #[inline]
    pub fn blend_mode(&self) -> BlendMode {
        self.state.blend_mode
    }

    #[inline]
    pub fn set_fill_rule(&mut self, fill_rule: FillRule) {
        self.state.fill_rule = fill_rule;
    }

    #[inline]
    pub fn fill_rule(&self) -> FillRule {
        self.state.fill_rule
    }

    #[inline]
    pub fn set_antialias(&mut self, mode: AntialiasMode) {
        self.state.antialias = mode;
    }

    #[inline]
    pub fn antialias(&self) -> AntialiasMode {
        self.state.antialias
    }

    #[inline]
    pub fn set_dither_mode(&mut self, mode: DitherMode) {
        self.state.dither_mode = mode;
    }

    #[inline]
    pub fn dither_mode(&self) -> DitherMode {
        self.state.dither_mode
    }

    #[inline]
    pub fn set_tolerance(&mut self, tolerance: f32) {
        if tolerance.is_finite() && tolerance > 0.0 {
            self.state.tolerance = tolerance.max(1e-4);
        }
    }

    #[inline]
    pub fn tolerance(&self) -> f32 {
        self.state.tolerance
    }

    #[inline]
    pub fn set_line_width(&mut self, width: f32) {
        if width.is_finite() && width >= 0.0 {
            self.state.line_width = width;
        }
    }

    #[inline]
    pub fn line_width(&self) -> f32 {
        self.state.line_width
    }

    #[inline]
    pub fn set_line_cap(&mut self, cap: LineCap) {
        self.state.line_cap = cap;
    }

    #[inline]
    pub fn line_cap(&self) -> LineCap {
        self.state.line_cap
    }

    #[inline]
    pub fn set_line_join(&mut self, join: LineJoin) {
        self.state.line_join = join;
    }

    #[inline]
    pub fn line_join(&self) -> LineJoin {
        self.state.line_join
    }

    #[inline]
    pub fn set_miter_limit(&mut self, miter_limit: f32) {
        if miter_limit.is_finite() && miter_limit >= 1.0 {
            self.state.miter_limit = miter_limit;
        }
    }

    #[inline]
    pub fn miter_limit(&self) -> f32 {
        self.state.miter_limit
    }

    #[inline]
    pub fn set_dash(&mut self, dashes: &[f32], offset: f32) {
        if dashes.is_empty() {
            self.clear_dash();
            return;
        }
        let start = self.dash_storage.len();
        self.dash_storage.extend_from_slice(dashes);
        self.state.dash_start = start;
        self.state.dash_len = dashes.len();
        self.state.dash_offset = offset;
    }

    #[inline]
    pub fn clear_dash(&mut self) {
        self.state.dash_len = 0;
        self.state.dash_offset = 0.0;
    }

    #[inline]
    pub fn set_stroke_style(&mut self, style: StrokeStyle<'_>) {
        self.set_line_width(style.width);
        self.state.line_cap = style.cap;
        self.state.line_join = style.join;
        self.set_miter_limit(style.miter_limit);
        self.state.non_scaling_stroke = style.non_scaling;
        if let Some(dashes) = style.dash_array {
            self.set_dash(dashes, style.dash_offset);
        } else {
            self.clear_dash();
        }
    }

    #[inline]
    pub fn stroke_style(&self) -> StrokeStyle<'_> {
        let dash_array = if self.state.dash_len > 0 {
            Some(&self.dash_storage[self.state.dash_start..self.state.dash_start + self.state.dash_len])
        } else {
            None
        };
        StrokeStyle {
            width: self.state.line_width,
            cap: self.state.line_cap,
            join: self.state.line_join,
            miter_limit: self.state.miter_limit,
            dash_array,
            dash_offset: self.state.dash_offset,
            non_scaling: self.state.non_scaling_stroke,
        }
    }

    // Clears the entire surface; supersedes any previously queued commands.
    pub fn clear(&mut self, color: Color) {
        let w = self.surface.width();
        let h = self.surface.height();
        self.arena.reset();
        self.binner.reset(w, h);
        self.draw_paints16.clear();
        self.draw_paints_f32.clear();
        self.draw_gradients.clear();
        self.draw_meshes.clear();
        self.draw_images.clear();
        self.draw_scene_patterns.clear();
        self.pending_clear = Some(color);
    }

    // Modern immutable path fill API.
    pub fn fill(&mut self, path: &Path, fill_rule: FillRule) {
        let transform = self.state.transform;
        let paint = self.state.paint.clone();
        self.fill_internal(path, transform, fill_rule, &paint, transform);
    }

    pub fn fill_with_paint(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        paint: impl Into<Paint>,
    ) {
        let transform = self.state.transform;
        let paint = paint.into();
        self.fill_internal(path, transform, fill_rule, &paint, transform);
    }

    pub fn stroke(&mut self, path: &Path, style: &StrokeStyle<'_>) {
        if path.is_empty() || !style.width.is_finite() || style.width <= 0.0 {
            return;
        }
        expand_stroke_into(
            path,
            self.state.transform,
            style,
            self.state.tolerance,
            &mut self.stroke_builder,
        );
        if self.stroke_builder.finish_into(&mut self.scratch_path).is_ok() {
            let paint = self.state.paint.clone();
            let paint_ctm = self.state.transform;
            self.fill_scratch_path(Affine2D::IDENTITY, FillRule::NonZero, &paint, paint_ctm);
        }
    }

    // --- Cairo-Compatible Stateful Current-Path API ---

    #[inline]
    pub fn new_path(&mut self) {
        self.current_path.clear();
    }

    #[inline]
    pub fn new_sub_path(&mut self) {
        self.current_path.new_sub_path();
    }

    #[inline]
    pub fn move_to(&mut self, x: f32, y: f32) {
        self.current_path.move_to(x, y);
    }

    #[inline]
    pub fn rel_move_to(&mut self, dx: f32, dy: f32) {
        self.current_path.rel_move_to(dx, dy);
    }

    #[inline]
    pub fn line_to(&mut self, x: f32, y: f32) {
        self.current_path.line_to(x, y);
    }

    #[inline]
    pub fn rel_line_to(&mut self, dx: f32, dy: f32) {
        self.current_path.rel_line_to(dx, dy);
    }

    #[inline]
    pub fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.current_path.quad_to(cx, cy, x, y);
    }

    #[inline]
    pub fn rel_quad_to(&mut self, dcx: f32, dcy: f32, dx: f32, dy: f32) {
        self.current_path.rel_quad_to(dcx, dcy, dx, dy);
    }

    #[inline]
    pub fn curve_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) {
        self.current_path.cubic_to(c1x, c1y, c2x, c2y, x, y);
    }

    #[inline]
    pub fn rel_curve_to(
        &mut self,
        dc1x: f32,
        dc1y: f32,
        dc2x: f32,
        dc2y: f32,
        dx: f32,
        dy: f32,
    ) {
        self.current_path
            .rel_cubic_to(dc1x, dc1y, dc2x, dc2y, dx, dy);
    }

    #[inline]
    pub fn arc(&mut self, cx: f32, cy: f32, r: f32, a1: f32, a2: f32) {
        self.current_path.arc_center(cx, cy, r, a1, a2, false);
    }

    #[inline]
    pub fn arc_negative(&mut self, cx: f32, cy: f32, r: f32, a1: f32, a2: f32) {
        self.current_path.arc_center(cx, cy, r, a1, a2, true);
    }

    #[inline]
    pub fn rectangle(&mut self, x: f32, y: f32, width: f32, height: f32) {
        self.current_path
            .push_rect(Rect::from_xywh(x, y, width, height));
    }

    #[inline]
    pub fn close_path(&mut self) {
        self.current_path.close();
    }

    #[inline]
    pub fn current_point(&self) -> Option<Point> {
        self.current_path.current_point()
    }

    pub fn fill_preserve(&mut self) {
        if self.current_path.is_empty() {
            return;
        }
        if self
            .current_path
            .clone_into_path(&mut self.scratch_path)
            .is_ok()
        {
            let transform = self.state.transform;
            let fill_rule = self.state.fill_rule;
            let paint = self.state.paint.clone();
            self.fill_scratch_path(transform, fill_rule, &paint, transform);
        }
    }

    pub fn fill_current(&mut self) {
        if self.current_path.is_empty() {
            return;
        }
        if self
            .current_path
            .finish_into(&mut self.scratch_path)
            .is_ok()
        {
            let transform = self.state.transform;
            let fill_rule = self.state.fill_rule;
            let paint = self.state.paint.clone();
            self.fill_scratch_path(transform, fill_rule, &paint, transform);
        }
    }

    pub fn stroke_preserve(&mut self) {
        if self.current_path.is_empty() {
            return;
        }
        if let Ok(path) = self.current_path.try_finish() {
            let dashes_copy: Option<Vec<f32>> = if self.state.dash_len > 0 {
                Some(
                    self.dash_storage
                        [self.state.dash_start..self.state.dash_start + self.state.dash_len]
                        .to_vec(),
                )
            } else {
                None
            };
            let style = StrokeStyle {
                width: self.state.line_width,
                cap: self.state.line_cap,
                join: self.state.line_join,
                miter_limit: self.state.miter_limit,
                dash_array: dashes_copy.as_deref(),
                dash_offset: self.state.dash_offset,
                non_scaling: self.state.non_scaling_stroke,
            };
            self.stroke(&path, &style);
        }
    }

    pub fn stroke_current(&mut self) {
        self.stroke_preserve();
        self.current_path.clear();
    }

    // Paints the entire viewport with the active paint using SrcOver.
    pub fn paint(&mut self) {
        self.paint_with_alpha(1.0);
    }

    pub fn paint_with_alpha(&mut self, alpha: f32) {
        let a = clamp_finite_f32(alpha, 0.0, 1.0);
        let blend = self.state.blend_mode;
        if a <= 0.0 || blend.is_dst_noop() {
            return;
        }
        if blend == BlendMode::Clear {
            if a >= 1.0 {
                self.clear(Color::TRANSPARENT);
                return;
            }
            let Some((cmd_index, _)) = self.push_draw_paint_with_blend(
                &Paint::Solid(Color::new(0.0, 0.0, 0.0, a)),
                self.state.transform,
                1.0,
                BlendMode::DstOut,
            ) else {
                return;
            };
            self.binner.push_cmd_to_all_tiles(
                TileCmd {
                    kind: TileCmdKind::SolidTile,
                    flags: 0,
                    aux: 0,
                    cmd_index,
                    head_chunk: NO_CHUNK,
                    backdrop: 1,
                },
                &mut self.arena,
            );
            return;
        }
        if let Paint::Solid(c) = self.state.paint {
            let color = c.with_alpha(clamp_finite_f32(c.a, 0.0, 1.0) * a);
            let Some((cmd_index, overwrites)) =
                self.push_draw_paint(&Paint::Solid(color), self.state.transform, 1.0)
            else {
                return;
            };
            if overwrites {
                self.clear(color);
                return;
            }
            self.binner.push_cmd_to_all_tiles(
                TileCmd {
                    kind: TileCmdKind::SolidTile,
                    flags: 0,
                    aux: 0,
                    cmd_index,
                    head_chunk: NO_CHUNK,
                    backdrop: 1,
                },
                &mut self.arena,
            );
            return;
        }
        let paint = self.state.paint.clone();
        let Some((cmd_index, overwrites)) = self.push_draw_paint(&paint, self.state.transform, a)
        else {
            return;
        };
        let mut flags = if overwrites { TILE_FLAG_OPAQUE } else { 0 };
        if self.state.antialias == AntialiasMode::None {
            flags |= TILE_FLAG_CRISP_EDGES;
        }
        let cmd = TileCmd {
            kind: TileCmdKind::SolidTile,
            flags,
            aux: 0,
            cmd_index,
            head_chunk: NO_CHUNK,
            backdrop: 1,
        };
        let sparse_ok = blend.is_noop_when_src_transparent();
        if sparse_ok && matches!(paint, Paint::MeshGradient(_)) {
            let mesh = &self.draw_meshes[self.draw_meshes.len() - 1];
            let count = mesh.tile_count().min(self.binner.tile_count());
            for tid in 0..count {
                if mesh.tile_has_tris(tid) {
                    self.binner.push_tile_cmd(tid, cmd, &mut self.arena);
                }
            }
        } else if sparse_ok && matches!(paint, Paint::ScenePattern(_)) {
            let sp = &self.draw_scene_patterns[self.draw_scene_patterns.len() - 1];
            let count = self.binner.tile_count();
            for tid in 0..count {
                if sp.tile_has_content(tid) {
                    self.binner.push_tile_cmd(tid, cmd, &mut self.arena);
                }
            }
        } else {
            self.binner.push_cmd_to_all_tiles(cmd, &mut self.arena);
        }
    }

    pub fn path_extents(&self) -> Rect {
        if self.current_path.is_empty() {
            return Rect::EMPTY;
        }
        match self.current_path.try_finish() {
            Ok(p) => path_tight_bounds(&p),
            Err(_) => Rect::EMPTY,
        }
    }

    #[inline]
    pub fn user_to_device(&self, p: Point) -> Point {
        self.state.transform.transform_point(p)
    }

    #[inline]
    pub fn user_to_device_distance(&self, v: Vec2) -> Vec2 {
        self.state.transform.transform_vec(v)
    }

    #[inline]
    pub fn device_to_user(&self, p: Point) -> Option<Point> {
        self.state.transform.invert().map(|inv| inv.transform_point(p))
    }

    #[inline]
    pub fn device_to_user_distance(&self, v: Vec2) -> Option<Vec2> {
        self.state.transform.invert().map(|inv| inv.transform_vec(v))
    }

    pub fn copy_path(&self) -> Path {
        self.current_path.try_finish().unwrap_or_default()
    }

    pub fn copy_path_flat(&self) -> Path {
        let Ok(src) = self.current_path.try_finish() else {
            return Path::empty();
        };
        if !src.has_curves() {
            return src;
        }
        let mut pb = PathBuilder::new();
        let mut prev_end: Option<Point> = None;
        flatten_path_segments(&src, Affine2D::IDENTITY, self.state.tolerance, false, &mut |a, b| {
            if prev_end != Some(a) {
                pb.move_to(a.x, a.y);
            }
            pb.line_to(b.x, b.y);
            prev_end = Some(b);
        });
        pb.finish()
    }

    fn push_draw_paint(
        &mut self,
        paint: &Paint,
        ctm: Affine2D,
        alpha_scale: f32,
    ) -> Option<(u32, bool)> {
        self.push_draw_paint_with_blend(paint, ctm, alpha_scale, self.state.blend_mode)
    }

    fn push_draw_paint_with_blend(
        &mut self,
        paint: &Paint,
        ctm: Affine2D,
        alpha_scale: f32,
        blend: BlendMode,
    ) -> Option<(u32, bool)> {
        if blend.is_dst_noop() {
            return None;
        }
        if blend == BlendMode::Clear {
            let cmd_idx = if self.use_f32 {
                let idx = self.draw_paints_f32.len() as u32;
                self.draw_paints_f32
                    .push((DrawPaintF32::Solid(LinearRgbaF32::TRANSPARENT), blend));
                idx
            } else {
                let idx = self.draw_paints16.len() as u32;
                self.draw_paints16
                    .push((DrawPaint16::Solid(LinearRgba16::TRANSPARENT), blend));
                idx
            };
            return Some((cmd_idx, true));
        }
        match paint {
            Paint::Solid(color) => {
                let c = if alpha_scale < 1.0 {
                    color.with_alpha(clamp_finite_f32(color.a, 0.0, 1.0) * alpha_scale)
                } else {
                    *color
                };
                if self.use_f32 {
                    let lin = c.to_linear_f32();
                    if blend.is_noop_when_src_transparent()
                        && lin.a <= 0.0
                        && lin.r == 0.0
                        && lin.g == 0.0
                        && lin.b == 0.0
                    {
                        return None;
                    }
                    let idx = self.draw_paints_f32.len() as u32;
                    self.draw_paints_f32.push((DrawPaintF32::Solid(lin), blend));
                    let overwrites =
                        blend == BlendMode::Src || (lin.a >= 1.0 && blend.overwrites_dst_when_src_opaque());
                    Some((idx, overwrites))
                } else {
                    let lin = c.to_linear_rgba16();
                    if blend.is_noop_when_src_transparent() && lin.a == 0 {
                        return None;
                    }
                    let idx = self.draw_paints16.len() as u32;
                    self.draw_paints16.push((DrawPaint16::Solid(lin), blend));
                    let overwrites =
                        blend == BlendMode::Src || (lin.a == 65535 && blend.overwrites_dst_when_src_opaque());
                    Some((idx, overwrites))
                }
            }
            Paint::LinearGradient(g) => {
                let prep = PreparedGradient::prepare_linear(g, ctm, alpha_scale, self.use_f32)?;
                Some(self.push_prepared_gradient(prep, blend))
            }
            Paint::RadialGradient(g) => {
                let prep = PreparedGradient::prepare_radial(g, ctm, alpha_scale, self.use_f32)?;
                Some(self.push_prepared_gradient(prep, blend))
            }
            Paint::ConicGradient(g) => {
                let prep = PreparedGradient::prepare_conic(g, ctm, alpha_scale, self.use_f32)?;
                Some(self.push_prepared_gradient(prep, blend))
            }
            Paint::MeshGradient(m) => {
                let w = self.surface.width();
                let h = self.surface.height();
                if let Some(prep) =
                    PreparedMesh::prepare(m, ctm, alpha_scale, w, h, self.state.tolerance)
                {
                    Some(self.push_prepared_mesh(prep, blend))
                } else if !blend.is_noop_when_src_transparent() {
                    self.push_draw_paint_with_blend(&Paint::Solid(Color::TRANSPARENT), ctm, 1.0, blend)
                } else {
                    None
                }
            }
            Paint::ImagePattern(ip) => {
                let prep = PreparedImagePattern::prepare(ip, ctm, alpha_scale)?;
                Some(self.push_prepared_image(prep, blend))
            }
            Paint::ScenePattern(sp) => {
                let w = self.surface.width();
                let h = self.surface.height();
                if let Some(prep) = PreparedScenePattern::prepare(
                    sp,
                    ctm,
                    alpha_scale,
                    w,
                    h,
                    self.state.tolerance,
                    self.state.antialias,
                    self.use_f32,
                ) {
                    Some(self.push_prepared_scene_pattern(prep, blend))
                } else if !blend.is_noop_when_src_transparent() {
                    self.push_draw_paint_with_blend(&Paint::Solid(Color::TRANSPARENT), ctm, 1.0, blend)
                } else {
                    None
                }
            }
        }
    }

    fn push_prepared_gradient(&mut self, prep: PreparedGradient, blend: BlendMode) -> (u32, bool) {
        let overwrites =
            blend == BlendMode::Src || (prep.is_opaque() && blend.overwrites_dst_when_src_opaque());
        let grad_idx = self.draw_gradients.len();
        self.draw_gradients.push(prep);
        let cmd_idx = if self.use_f32 {
            let idx = self.draw_paints_f32.len() as u32;
            self.draw_paints_f32
                .push((DrawPaintF32::Gradient(grad_idx), blend));
            idx
        } else {
            let idx = self.draw_paints16.len() as u32;
            self.draw_paints16
                .push((DrawPaint16::Gradient(grad_idx), blend));
            idx
        };
        (cmd_idx, overwrites)
    }

    fn push_prepared_mesh(&mut self, prep: PreparedMesh, blend: BlendMode) -> (u32, bool) {
        let mesh_idx = self.draw_meshes.len();
        self.draw_meshes.push(prep);
        let cmd_idx = if self.use_f32 {
            let idx = self.draw_paints_f32.len() as u32;
            self.draw_paints_f32
                .push((DrawPaintF32::Mesh(mesh_idx), blend));
            idx
        } else {
            let idx = self.draw_paints16.len() as u32;
            self.draw_paints16
                .push((DrawPaint16::Mesh(mesh_idx), blend));
            idx
        };
        (cmd_idx, blend == BlendMode::Src)
    }

    fn push_prepared_image(&mut self, prep: PreparedImagePattern, blend: BlendMode) -> (u32, bool) {
        let overwrites =
            blend == BlendMode::Src || (prep.is_opaque() && blend.overwrites_dst_when_src_opaque());
        let img_idx = self.draw_images.len();
        self.draw_images.push(prep);
        let cmd_idx = if self.use_f32 {
            let idx = self.draw_paints_f32.len() as u32;
            self.draw_paints_f32
                .push((DrawPaintF32::Image(img_idx), blend));
            idx
        } else {
            let idx = self.draw_paints16.len() as u32;
            self.draw_paints16
                .push((DrawPaint16::Image(img_idx), blend));
            idx
        };
        (cmd_idx, overwrites)
    }

    fn push_prepared_scene_pattern(
        &mut self,
        prep: PreparedScenePattern,
        blend: BlendMode,
    ) -> (u32, bool) {
        let sp_idx = self.draw_scene_patterns.len();
        self.draw_scene_patterns.push(prep);
        let cmd_idx = if self.use_f32 {
            let idx = self.draw_paints_f32.len() as u32;
            self.draw_paints_f32
                .push((DrawPaintF32::ScenePattern(sp_idx), blend));
            idx
        } else {
            let idx = self.draw_paints16.len() as u32;
            self.draw_paints16
                .push((DrawPaint16::ScenePattern(sp_idx), blend));
            idx
        };
        (cmd_idx, blend == BlendMode::Src)
    }

    fn fill_internal(
        &mut self,
        path: &Path,
        transform: Affine2D,
        fill_rule: FillRule,
        paint: &Paint,
        paint_ctm: Affine2D,
    ) {
        if path.is_empty() {
            return;
        }
        let w = self.surface.width();
        let h = self.surface.height();
        let range = flatten_path_for_fill(
            path,
            transform,
            w,
            h,
            self.state.tolerance,
            &mut self.arena,
        );
        if range.is_empty() {
            return;
        }
        let Some((cmd_index, is_opaque)) = self.push_draw_paint(paint, paint_ctm, 1.0) else {
            return;
        };
        let mut flags = 0u8;
        if is_opaque {
            flags |= TILE_FLAG_OPAQUE;
        }
        if self.state.antialias == AntialiasMode::None {
            flags |= TILE_FLAG_CRISP_EDGES;
        }
        self.binner
            .bin_path(range, fill_rule, cmd_index, flags, &mut self.arena);
    }

    fn fill_scratch_path(
        &mut self,
        transform: Affine2D,
        fill_rule: FillRule,
        paint: &Paint,
        paint_ctm: Affine2D,
    ) {
        if self.scratch_path.is_empty() {
            return;
        }
        let w = self.surface.width();
        let h = self.surface.height();
        let range = flatten_path_for_fill(
            &self.scratch_path,
            transform,
            w,
            h,
            self.state.tolerance,
            &mut self.arena,
        );
        if range.is_empty() {
            return;
        }
        let Some((cmd_index, is_opaque)) = self.push_draw_paint(paint, paint_ctm, 1.0) else {
            return;
        };
        let mut flags = 0u8;
        if is_opaque {
            flags |= TILE_FLAG_OPAQUE;
        }
        if self.state.antialias == AntialiasMode::None {
            flags |= TILE_FLAG_CRISP_EDGES;
        }
        self.binner
            .bin_path(range, fill_rule, cmd_index, flags, &mut self.arena);
    }

    // Composites all queued tile commands in a single L1-resident pass per tile.
    pub fn flush(&mut self) {
        let has_draws = if self.use_f32 {
            !self.draw_paints_f32.is_empty()
        } else {
            !self.draw_paints16.is_empty()
        };
        if self.pending_clear.is_none() && !has_draws {
            return;
        }

        let w = self.surface.width();
        let h = self.surface.height();
        let dither = self.state.dither_mode;

        if !has_draws && dither == DitherMode::None {
            if let Some(bg) = self.pending_clear.take() {
                self.surface.clear(bg);
            }
            self.arena.reset();
            self.binner.reset(w, h);
            return;
        }

        let tiles_x = self.binner.tiles_x();
        let tiles_y = self.binner.tiles_y();

        if self.use_f32 {
            let clear_lin = self.pending_clear.map(Color::to_linear_f32);
            let mut span_buf = [LinearRgbaF32::TRANSPARENT; TILE_SIZE];
            for ty in 0..tiles_y {
                let oy = ty * TILE_SIZE;
                for tx in 0..tiles_x {
                    let ox = tx * TILE_SIZE;
                    let tid = self.binner.tile_index(tx, ty);
                    let has_cmds = self.binner.tile_has_cmds(tid);
                    if !has_cmds && clear_lin.is_none() {
                        continue;
                    }
                    let tw = ((w as usize) - ox).min(TILE_SIZE);
                    let th = ((h as usize) - oy).min(TILE_SIZE);

                    if let Some(bg) = clear_lin {
                        self.tile_buf_f32.clear_rect(tw, th, bg);
                    } else {
                        let first_opaque_solid = self
                            .binner
                            .tile_cmds(tid, &self.arena)
                            .next()
                            .is_some_and(|c| {
                                c.kind == TileCmdKind::SolidTile
                                    && (c.flags & TILE_FLAG_OPAQUE) != 0
                            });
                        if !first_opaque_solid {
                            load_tile_f32(self.surface.as_ref(), tx, ty, &mut self.tile_buf_f32);
                        }
                    }

                    for cmd in self.binner.tile_cmds(tid, &self.arena) {
                        let (paint_kind, blend) = self.draw_paints_f32[cmd.cmd_index as usize];
                        match paint_kind {
                            DrawPaintF32::Solid(src) => match cmd.kind {
                                TileCmdKind::Clear => self.tile_buf_f32.clear_rect(tw, th, src),
                                TileCmdKind::SolidTile => {
                                    fill_solid_tile_blend_f32(
                                        &mut self.tile_buf_f32,
                                        tw,
                                        th,
                                        src,
                                        blend,
                                    );
                                }
                                TileCmdKind::PathFill => {
                                    let params = TileFillParams::from_cmd(cmd, tw, th);
                                    let tile_buf = &mut self.tile_buf_f32;
                                    self.scratch.rasterize_tile_spans(
                                        params,
                                        &self.arena,
                                        |span| match span {
                                            CoverageSpan::Solid { y, x0, x1 } => {
                                                fill_solid_span_blend_f32(
                                                    &mut tile_buf.row_mut(y)[x0..x1],
                                                    src,
                                                    blend,
                                                );
                                            }
                                            CoverageSpan::Fractional { y, x0, cov } => {
                                                fill_cov_span_blend_f32(
                                                    &mut tile_buf.row_mut(y)[x0..x0 + cov.len()],
                                                    cov,
                                                    src,
                                                    blend,
                                                );
                                            }
                                        },
                                    );
                                }
                                _ => {}
                            },
                            DrawPaintF32::Gradient(grad_idx) => {
                                let grad = &self.draw_gradients[grad_idx];
                                let direct_write = blend == BlendMode::Src
                                    || (grad.is_opaque() && blend.overwrites_dst_when_src_opaque());
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        if direct_write || cmd.kind == TileCmdKind::Clear {
                                            for py in 0..th {
                                                grad.eval_span_f32(
                                                    ox,
                                                    oy + py,
                                                    &mut self.tile_buf_f32.row_mut(py)[..tw],
                                                );
                                            }
                                        } else {
                                            for py in 0..th {
                                                grad.eval_span_f32(
                                                    ox,
                                                    oy + py,
                                                    &mut span_buf[..tw],
                                                );
                                                blend_span_mode_f32(
                                                    &mut self.tile_buf_f32.row_mut(py)[..tw],
                                                    &span_buf[..tw],
                                                    blend,
                                                );
                                            }
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf_f32;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    if direct_write {
                                                        grad.eval_span_f32(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                        );
                                                    } else {
                                                        let len = x1 - x0;
                                                        grad.eval_span_f32(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut span_buf[..len],
                                                        );
                                                        blend_span_mode_f32(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            &span_buf[..len],
                                                            blend,
                                                        );
                                                    }
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let len = cov.len();
                                                    grad.eval_span_f32(
                                                        ox + x0,
                                                        oy + y,
                                                        &mut span_buf[..len],
                                                    );
                                                    blend_cov_span_mode_f32(
                                                        &mut tile_buf.row_mut(y)[x0..x0 + len],
                                                        cov,
                                                        &span_buf[..len],
                                                        blend,
                                                    );
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            DrawPaintF32::Mesh(mesh_idx) => {
                                let mesh = &self.draw_meshes[mesh_idx];
                                let skip_transparent = blend.is_noop_when_src_transparent();
                                let mode = if (cmd.flags & TILE_FLAG_CRISP_EDGES) != 0 {
                                    AntialiasMode::None
                                } else {
                                    AntialiasMode::Analytic
                                };
                                let has_mesh = if mesh.tile_has_tris(tid) {
                                    let mesh_scratch = self
                                        .mesh_scratch_f32
                                        .get_or_insert_with(|| Box::new(MeshTileScratchF32::new()));
                                    mesh.rasterize_tile_f32(tx, ty, tw, th, mode, mesh_scratch);
                                    !mesh_scratch.is_empty()
                                } else {
                                    false
                                };
                                if !has_mesh {
                                    if skip_transparent {
                                        continue;
                                    }
                                    match cmd.kind {
                                        TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                            fill_solid_tile_blend_f32(
                                                &mut self.tile_buf_f32,
                                                tw,
                                                th,
                                                LinearRgbaF32::TRANSPARENT,
                                                blend,
                                            );
                                        }
                                        TileCmdKind::PathFill => {
                                            let params = TileFillParams::from_cmd(cmd, tw, th);
                                            let tile_buf = &mut self.tile_buf_f32;
                                            self.scratch.rasterize_tile_spans(
                                                params,
                                                &self.arena,
                                                |span| match span {
                                                    CoverageSpan::Solid { y, x0, x1 } => {
                                                        fill_solid_span_blend_f32(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            LinearRgbaF32::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                    CoverageSpan::Fractional { y, x0, cov } => {
                                                        fill_cov_span_blend_f32(
                                                            &mut tile_buf.row_mut(y)
                                                                [x0..x0 + cov.len()],
                                                            cov,
                                                            LinearRgbaF32::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                        _ => {}
                                    }
                                    continue;
                                }
                                let mesh_scratch = self.mesh_scratch_f32.as_ref().unwrap();
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        for py in 0..th {
                                            let mask = mesh_scratch.row_mask(py);
                                            if mask == 0 && skip_transparent {
                                                continue;
                                            }
                                            let dst_row = &mut self.tile_buf_f32.row_mut(py)[..tw];
                                            for (px, dst) in dst_row.iter_mut().enumerate() {
                                                if (mask & (1u32 << px)) != 0 {
                                                    let s =
                                                        mesh_scratch.resolve_pixel(px, py, mode);
                                                    *dst = blend_pixel_f32(s, *dst, blend);
                                                } else if !skip_transparent {
                                                    *dst = blend_pixel_f32(
                                                        LinearRgbaF32::TRANSPARENT,
                                                        *dst,
                                                        blend,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf_f32;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    let mask = mesh_scratch.row_mask(y);
                                                    if mask == 0 && skip_transparent {
                                                        return;
                                                    }
                                                    let dst_row = tile_buf.row_mut(y);
                                                    for (px, dst) in dst_row
                                                        .iter_mut()
                                                        .enumerate()
                                                        .take(x1)
                                                        .skip(x0)
                                                    {
                                                        if (mask & (1u32 << px)) != 0 {
                                                            let s = mesh_scratch
                                                                .resolve_pixel(px, y, mode);
                                                            *dst = blend_pixel_f32(s, *dst, blend);
                                                        } else if !skip_transparent {
                                                            *dst = blend_pixel_f32(
                                                                LinearRgbaF32::TRANSPARENT,
                                                                *dst,
                                                                blend,
                                                            );
                                                        }
                                                    }
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let mask = mesh_scratch.row_mask(y);
                                                    if mask == 0 && skip_transparent {
                                                        return;
                                                    }
                                                    let dst_row = tile_buf.row_mut(y);
                                                    for (i, &c) in cov.iter().enumerate() {
                                                        let px = x0 + i;
                                                        if c == 0 {
                                                            continue;
                                                        }
                                                        if (mask & (1u32 << px)) != 0 {
                                                            let s = mesh_scratch
                                                                .resolve_pixel(px, y, mode);
                                                            dst_row[px] = blend_pixel_cov_f32(
                                                                s,
                                                                dst_row[px],
                                                                c,
                                                                blend,
                                                            );
                                                        } else if !skip_transparent {
                                                            dst_row[px] = blend_pixel_cov_f32(
                                                                LinearRgbaF32::TRANSPARENT,
                                                                dst_row[px],
                                                                c,
                                                                blend,
                                                            );
                                                        }
                                                    }
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            DrawPaintF32::Image(img_idx) => {
                                let img = &self.draw_images[img_idx];
                                let direct_write = blend == BlendMode::Src
                                    || (img.is_opaque() && blend.overwrites_dst_when_src_opaque());
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        if direct_write || cmd.kind == TileCmdKind::Clear {
                                            for py in 0..th {
                                                img.eval_span_f32(
                                                    ox,
                                                    oy + py,
                                                    &mut self.tile_buf_f32.row_mut(py)[..tw],
                                                );
                                            }
                                        } else {
                                            for py in 0..th {
                                                img.eval_span_f32(ox, oy + py, &mut span_buf[..tw]);
                                                blend_span_mode_f32(
                                                    &mut self.tile_buf_f32.row_mut(py)[..tw],
                                                    &span_buf[..tw],
                                                    blend,
                                                );
                                            }
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf_f32;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    if direct_write {
                                                        img.eval_span_f32(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                        );
                                                    } else {
                                                        let len = x1 - x0;
                                                        img.eval_span_f32(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut span_buf[..len],
                                                        );
                                                        blend_span_mode_f32(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            &span_buf[..len],
                                                            blend,
                                                        );
                                                    }
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let len = cov.len();
                                                    img.eval_span_f32(
                                                        ox + x0,
                                                        oy + y,
                                                        &mut span_buf[..len],
                                                    );
                                                    blend_cov_span_mode_f32(
                                                        &mut tile_buf.row_mut(y)[x0..x0 + len],
                                                        cov,
                                                        &span_buf[..len],
                                                        blend,
                                                    );
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            DrawPaintF32::ScenePattern(sp_idx) => {
                                let sp = &self.draw_scene_patterns[sp_idx];
                                let skip_transparent = blend.is_noop_when_src_transparent();
                                let has_pat = if sp.tile_has_content(tid) {
                                    let pat_scratch = self.pattern_scratch_f32.get_or_insert_with(
                                        || Box::new(ScenePatternScratchF32::new()),
                                    );
                                    sp.rasterize_tile_f32(tx, ty, tw, th, pat_scratch)
                                } else {
                                    false
                                };
                                if !has_pat {
                                    if skip_transparent {
                                        continue;
                                    }
                                    match cmd.kind {
                                        TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                            fill_solid_tile_blend_f32(
                                                &mut self.tile_buf_f32,
                                                tw,
                                                th,
                                                LinearRgbaF32::TRANSPARENT,
                                                blend,
                                            );
                                        }
                                        TileCmdKind::PathFill => {
                                            let params = TileFillParams::from_cmd(cmd, tw, th);
                                            let tile_buf = &mut self.tile_buf_f32;
                                            self.scratch.rasterize_tile_spans(
                                                params,
                                                &self.arena,
                                                |span| match span {
                                                    CoverageSpan::Solid { y, x0, x1 } => {
                                                        fill_solid_span_blend_f32(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            LinearRgbaF32::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                    CoverageSpan::Fractional { y, x0, cov } => {
                                                        fill_cov_span_blend_f32(
                                                            &mut tile_buf.row_mut(y)
                                                                [x0..x0 + cov.len()],
                                                            cov,
                                                            LinearRgbaF32::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                        _ => {}
                                    }
                                    continue;
                                }
                                let pat_buf = self.pattern_scratch_f32.as_ref().unwrap().pat_buf();
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        for py in 0..th {
                                            blend_span_mode_f32(
                                                &mut self.tile_buf_f32.row_mut(py)[..tw],
                                                &pat_buf.row(py)[..tw],
                                                blend,
                                            );
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf_f32;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    blend_span_mode_f32(
                                                        &mut tile_buf.row_mut(y)[x0..x1],
                                                        &pat_buf.row(y)[x0..x1],
                                                        blend,
                                                    );
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let len = cov.len();
                                                    blend_cov_span_mode_f32(
                                                        &mut tile_buf.row_mut(y)[x0..x0 + len],
                                                        cov,
                                                        &pat_buf.row(y)[x0..x0 + len],
                                                        blend,
                                                    );
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    store_tile_f32(&self.tile_buf_f32, &mut self.surface, tx, ty, dither);
                }
            }
        } else {
            let clear_lin = self.pending_clear.map(Color::to_linear_rgba16);
            let mut span_buf = [LinearRgba16::TRANSPARENT; TILE_SIZE];
            for ty in 0..tiles_y {
                let oy = ty * TILE_SIZE;
                for tx in 0..tiles_x {
                    let ox = tx * TILE_SIZE;
                    let tid = self.binner.tile_index(tx, ty);
                    let has_cmds = self.binner.tile_has_cmds(tid);
                    if !has_cmds && clear_lin.is_none() {
                        continue;
                    }
                    let tw = ((w as usize) - ox).min(TILE_SIZE);
                    let th = ((h as usize) - oy).min(TILE_SIZE);

                    if let Some(bg) = clear_lin {
                        self.tile_buf16.clear_rect(tw, th, bg);
                    } else {
                        let first_opaque_solid = self
                            .binner
                            .tile_cmds(tid, &self.arena)
                            .next()
                            .is_some_and(|c| {
                                c.kind == TileCmdKind::SolidTile
                                    && (c.flags & TILE_FLAG_OPAQUE) != 0
                            });
                        if !first_opaque_solid {
                            load_tile_u16(self.surface.as_ref(), tx, ty, &mut self.tile_buf16);
                        }
                    }

                    for cmd in self.binner.tile_cmds(tid, &self.arena) {
                        let (paint_kind, blend) = self.draw_paints16[cmd.cmd_index as usize];
                        match paint_kind {
                            DrawPaint16::Solid(src) => match cmd.kind {
                                TileCmdKind::Clear => self.tile_buf16.clear_rect(tw, th, src),
                                TileCmdKind::SolidTile => {
                                    fill_solid_tile_blend_u16(
                                        &mut self.tile_buf16,
                                        tw,
                                        th,
                                        src,
                                        blend,
                                    );
                                }
                                TileCmdKind::PathFill => {
                                    let params = TileFillParams::from_cmd(cmd, tw, th);
                                    let tile_buf = &mut self.tile_buf16;
                                    self.scratch.rasterize_tile_spans(
                                        params,
                                        &self.arena,
                                        |span| match span {
                                            CoverageSpan::Solid { y, x0, x1 } => {
                                                fill_solid_span_blend_u16(
                                                    &mut tile_buf.row_mut(y)[x0..x1],
                                                    src,
                                                    blend,
                                                );
                                            }
                                            CoverageSpan::Fractional { y, x0, cov } => {
                                                fill_cov_span_blend_u16(
                                                    &mut tile_buf.row_mut(y)[x0..x0 + cov.len()],
                                                    cov,
                                                    src,
                                                    blend,
                                                );
                                            }
                                        },
                                    );
                                }
                                _ => {}
                            },
                            DrawPaint16::Gradient(grad_idx) => {
                                let grad = &self.draw_gradients[grad_idx];
                                let direct_write = blend == BlendMode::Src
                                    || (grad.is_opaque() && blend.overwrites_dst_when_src_opaque());
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        if direct_write || cmd.kind == TileCmdKind::Clear {
                                            for py in 0..th {
                                                grad.eval_span_u16(
                                                    ox,
                                                    oy + py,
                                                    &mut self.tile_buf16.row_mut(py)[..tw],
                                                );
                                            }
                                        } else {
                                            for py in 0..th {
                                                grad.eval_span_u16(
                                                    ox,
                                                    oy + py,
                                                    &mut span_buf[..tw],
                                                );
                                                blend_span_mode_u16(
                                                    &mut self.tile_buf16.row_mut(py)[..tw],
                                                    &span_buf[..tw],
                                                    blend,
                                                );
                                            }
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf16;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    if direct_write {
                                                        grad.eval_span_u16(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                        );
                                                    } else {
                                                        let len = x1 - x0;
                                                        grad.eval_span_u16(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut span_buf[..len],
                                                        );
                                                        blend_span_mode_u16(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            &span_buf[..len],
                                                            blend,
                                                        );
                                                    }
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let len = cov.len();
                                                    grad.eval_span_u16(
                                                        ox + x0,
                                                        oy + y,
                                                        &mut span_buf[..len],
                                                    );
                                                    blend_cov_span_mode_u16(
                                                        &mut tile_buf.row_mut(y)[x0..x0 + len],
                                                        cov,
                                                        &span_buf[..len],
                                                        blend,
                                                    );
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            DrawPaint16::Mesh(mesh_idx) => {
                                let mesh = &self.draw_meshes[mesh_idx];
                                let skip_transparent = blend.is_noop_when_src_transparent();
                                let mode = if (cmd.flags & TILE_FLAG_CRISP_EDGES) != 0 {
                                    AntialiasMode::None
                                } else {
                                    AntialiasMode::Analytic
                                };
                                let has_mesh = if mesh.tile_has_tris(tid) {
                                    let mesh_scratch = self
                                        .mesh_scratch16
                                        .get_or_insert_with(|| Box::new(MeshTileScratch16::new()));
                                    mesh.rasterize_tile_u16(tx, ty, tw, th, mode, mesh_scratch);
                                    !mesh_scratch.is_empty()
                                } else {
                                    false
                                };
                                if !has_mesh {
                                    if skip_transparent {
                                        continue;
                                    }
                                    match cmd.kind {
                                        TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                            fill_solid_tile_blend_u16(
                                                &mut self.tile_buf16,
                                                tw,
                                                th,
                                                LinearRgba16::TRANSPARENT,
                                                blend,
                                            );
                                        }
                                        TileCmdKind::PathFill => {
                                            let params = TileFillParams::from_cmd(cmd, tw, th);
                                            let tile_buf = &mut self.tile_buf16;
                                            self.scratch.rasterize_tile_spans(
                                                params,
                                                &self.arena,
                                                |span| match span {
                                                    CoverageSpan::Solid { y, x0, x1 } => {
                                                        fill_solid_span_blend_u16(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            LinearRgba16::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                    CoverageSpan::Fractional { y, x0, cov } => {
                                                        fill_cov_span_blend_u16(
                                                            &mut tile_buf.row_mut(y)
                                                                [x0..x0 + cov.len()],
                                                            cov,
                                                            LinearRgba16::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                        _ => {}
                                    }
                                    continue;
                                }
                                let mesh_scratch = self.mesh_scratch16.as_ref().unwrap();
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        for py in 0..th {
                                            let mask = mesh_scratch.row_mask(py);
                                            if mask == 0 && skip_transparent {
                                                continue;
                                            }
                                            let dst_row = &mut self.tile_buf16.row_mut(py)[..tw];
                                            for (px, dst) in dst_row.iter_mut().enumerate() {
                                                if (mask & (1u32 << px)) != 0 {
                                                    let s =
                                                        mesh_scratch.resolve_pixel(px, py, mode);
                                                    *dst = blend_pixel_u16(s, *dst, blend);
                                                } else if !skip_transparent {
                                                    *dst = blend_pixel_u16(
                                                        LinearRgba16::TRANSPARENT,
                                                        *dst,
                                                        blend,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf16;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    let mask = mesh_scratch.row_mask(y);
                                                    if mask == 0 && skip_transparent {
                                                        return;
                                                    }
                                                    let dst_row = tile_buf.row_mut(y);
                                                    for (px, dst) in dst_row
                                                        .iter_mut()
                                                        .enumerate()
                                                        .take(x1)
                                                        .skip(x0)
                                                    {
                                                        if (mask & (1u32 << px)) != 0 {
                                                            let s = mesh_scratch
                                                                .resolve_pixel(px, y, mode);
                                                            *dst = blend_pixel_u16(s, *dst, blend);
                                                        } else if !skip_transparent {
                                                            *dst = blend_pixel_u16(
                                                                LinearRgba16::TRANSPARENT,
                                                                *dst,
                                                                blend,
                                                            );
                                                        }
                                                    }
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let mask = mesh_scratch.row_mask(y);
                                                    if mask == 0 && skip_transparent {
                                                        return;
                                                    }
                                                    let dst_row = tile_buf.row_mut(y);
                                                    for (i, &c) in cov.iter().enumerate() {
                                                        let px = x0 + i;
                                                        if c == 0 {
                                                            continue;
                                                        }
                                                        if (mask & (1u32 << px)) != 0 {
                                                            let s = mesh_scratch
                                                                .resolve_pixel(px, y, mode);
                                                            dst_row[px] = blend_pixel_cov_u16(
                                                                s,
                                                                dst_row[px],
                                                                c,
                                                                blend,
                                                            );
                                                        } else if !skip_transparent {
                                                            dst_row[px] = blend_pixel_cov_u16(
                                                                LinearRgba16::TRANSPARENT,
                                                                dst_row[px],
                                                                c,
                                                                blend,
                                                            );
                                                        }
                                                    }
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            DrawPaint16::Image(img_idx) => {
                                let img = &self.draw_images[img_idx];
                                let direct_write = blend == BlendMode::Src
                                    || (img.is_opaque() && blend.overwrites_dst_when_src_opaque());
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        if direct_write || cmd.kind == TileCmdKind::Clear {
                                            for py in 0..th {
                                                img.eval_span_u16(
                                                    ox,
                                                    oy + py,
                                                    &mut self.tile_buf16.row_mut(py)[..tw],
                                                );
                                            }
                                        } else {
                                            for py in 0..th {
                                                img.eval_span_u16(ox, oy + py, &mut span_buf[..tw]);
                                                blend_span_mode_u16(
                                                    &mut self.tile_buf16.row_mut(py)[..tw],
                                                    &span_buf[..tw],
                                                    blend,
                                                );
                                            }
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf16;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    if direct_write {
                                                        img.eval_span_u16(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                        );
                                                    } else {
                                                        let len = x1 - x0;
                                                        img.eval_span_u16(
                                                            ox + x0,
                                                            oy + y,
                                                            &mut span_buf[..len],
                                                        );
                                                        blend_span_mode_u16(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            &span_buf[..len],
                                                            blend,
                                                        );
                                                    }
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let len = cov.len();
                                                    img.eval_span_u16(
                                                        ox + x0,
                                                        oy + y,
                                                        &mut span_buf[..len],
                                                    );
                                                    blend_cov_span_mode_u16(
                                                        &mut tile_buf.row_mut(y)[x0..x0 + len],
                                                        cov,
                                                        &span_buf[..len],
                                                        blend,
                                                    );
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            DrawPaint16::ScenePattern(sp_idx) => {
                                let sp = &self.draw_scene_patterns[sp_idx];
                                let skip_transparent = blend.is_noop_when_src_transparent();
                                let has_pat = if sp.tile_has_content(tid) {
                                    let pat_scratch = self.pattern_scratch16.get_or_insert_with(
                                        || Box::new(ScenePatternScratch16::new()),
                                    );
                                    sp.rasterize_tile_u16(tx, ty, tw, th, pat_scratch)
                                } else {
                                    false
                                };
                                if !has_pat {
                                    if skip_transparent {
                                        continue;
                                    }
                                    match cmd.kind {
                                        TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                            fill_solid_tile_blend_u16(
                                                &mut self.tile_buf16,
                                                tw,
                                                th,
                                                LinearRgba16::TRANSPARENT,
                                                blend,
                                            );
                                        }
                                        TileCmdKind::PathFill => {
                                            let params = TileFillParams::from_cmd(cmd, tw, th);
                                            let tile_buf = &mut self.tile_buf16;
                                            self.scratch.rasterize_tile_spans(
                                                params,
                                                &self.arena,
                                                |span| match span {
                                                    CoverageSpan::Solid { y, x0, x1 } => {
                                                        fill_solid_span_blend_u16(
                                                            &mut tile_buf.row_mut(y)[x0..x1],
                                                            LinearRgba16::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                    CoverageSpan::Fractional { y, x0, cov } => {
                                                        fill_cov_span_blend_u16(
                                                            &mut tile_buf.row_mut(y)
                                                                [x0..x0 + cov.len()],
                                                            cov,
                                                            LinearRgba16::TRANSPARENT,
                                                            blend,
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                        _ => {}
                                    }
                                    continue;
                                }
                                let pat_buf = self.pattern_scratch16.as_ref().unwrap().pat_buf();
                                match cmd.kind {
                                    TileCmdKind::Clear | TileCmdKind::SolidTile => {
                                        for py in 0..th {
                                            blend_span_mode_u16(
                                                &mut self.tile_buf16.row_mut(py)[..tw],
                                                &pat_buf.row(py)[..tw],
                                                blend,
                                            );
                                        }
                                    }
                                    TileCmdKind::PathFill => {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        let tile_buf = &mut self.tile_buf16;
                                        self.scratch.rasterize_tile_spans(
                                            params,
                                            &self.arena,
                                            |span| match span {
                                                CoverageSpan::Solid { y, x0, x1 } => {
                                                    blend_span_mode_u16(
                                                        &mut tile_buf.row_mut(y)[x0..x1],
                                                        &pat_buf.row(y)[x0..x1],
                                                        blend,
                                                    );
                                                }
                                                CoverageSpan::Fractional { y, x0, cov } => {
                                                    let len = cov.len();
                                                    blend_cov_span_mode_u16(
                                                        &mut tile_buf.row_mut(y)[x0..x0 + len],
                                                        cov,
                                                        &pat_buf.row(y)[x0..x0 + len],
                                                        blend,
                                                    );
                                                }
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    store_tile_u16(&self.tile_buf16, &mut self.surface, tx, ty, dither);
                }
            }
        }

        self.pending_clear = None;
        self.draw_paints16.clear();
        self.draw_paints_f32.clear();
        self.draw_gradients.clear();
        self.draw_meshes.clear();
        self.draw_images.clear();
        self.draw_scene_patterns.clear();
        self.arena.reset();
        self.binner.reset(w, h);
    }

    #[inline]
    pub fn finish(mut self) {
        self.flush();
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::float::abs_f32;

    #[test]
    fn cairo_stateful_api_matches_path_builder_bit_for_bit() {
        let mut s_cairo = Surface::new_rgba8(128, 128).unwrap();
        {
            let mut ctx = Context::new(&mut s_cairo);
            ctx.set_dither_mode(DitherMode::BlueNoise);
            ctx.clear(Color::from_hex(0x101820));

            ctx.save();
            ctx.translate(10.0, 12.0);
            ctx.scale(1.25, 1.25);

            ctx.set_paint(Color::from_hex(0xFF6600));
            ctx.move_to(20.0, 20.0);
            ctx.rel_line_to(40.0, 0.0);
            ctx.rel_line_to(-10.0, 35.0);
            ctx.close_path();
            ctx.fill_preserve();

            ctx.set_paint(Color::new(0.2, 0.7, 1.0, 0.5));
            ctx.fill_current();

            ctx.arc(48.0, 52.0, 22.0, 0.0, core::f32::consts::PI * 1.5);
            ctx.line_to(48.0, 52.0);
            ctx.close_path();
            ctx.set_paint(Color::from_hex(0x33CC66));
            ctx.fill_current();
            ctx.restore();
        }

        let mut s_modern = Surface::new_rgba8(128, 128).unwrap();
        {
            let mut ctx = Context::new(&mut s_modern);
            ctx.set_dither_mode(DitherMode::BlueNoise);
            ctx.clear(Color::from_hex(0x101820));

            ctx.save();
            ctx.translate(10.0, 12.0);
            ctx.scale(1.25, 1.25);

            let mut pb1 = PathBuilder::new();
            pb1.move_to(20.0, 20.0)
                .rel_line_to(40.0, 0.0)
                .rel_line_to(-10.0, 35.0)
                .close();
            let p1 = pb1.finish();
            ctx.fill_with_paint(&p1, FillRule::NonZero, Color::from_hex(0xFF6600));
            ctx.fill_with_paint(&p1, FillRule::NonZero, Color::new(0.2, 0.7, 1.0, 0.5));

            let mut pb2 = PathBuilder::new();
            pb2.arc_center(48.0, 52.0, 22.0, 0.0, core::f32::consts::PI * 1.5, false)
                .line_to(48.0, 52.0)
                .close();
            let p2 = pb2.finish();
            ctx.fill_with_paint(&p2, FillRule::NonZero, Color::from_hex(0x33CC66));
            ctx.restore();
        }

        assert_eq!(s_cairo.data(), s_modern.data());
    }

    #[test]
    fn save_restore_extents_transforms_and_copy_path_flat() {
        let mut surf = Surface::new_rgba8(64, 64).unwrap();
        let mut ctx = Context::new(&mut surf);

        ctx.save();
        ctx.translate(10.0, 20.0);
        ctx.scale(2.0, 4.0);
        let dev = ctx.user_to_device(Point::new(5.0, 3.0));
        assert_eq!(dev, Point::new(20.0, 32.0));
        let usr = ctx.device_to_user(dev).unwrap();
        assert!(abs_f32(usr.x - 5.0) < 1e-5 && abs_f32(usr.y - 3.0) < 1e-5);
        assert!(ctx.restore());
        assert!(!ctx.restore());
        assert_eq!(ctx.transform(), Affine2D::IDENTITY);

        ctx.move_to(0.0, 0.0);
        ctx.curve_to(0.0, 20.0, 40.0, 20.0, 40.0, 0.0);
        let ext = ctx.path_extents();
        assert!(abs_f32(ext.min_x) < 1e-4 && abs_f32(ext.max_x - 40.0) < 1e-4);
        assert!(abs_f32(ext.min_y) < 1e-4 && abs_f32(ext.max_y - 15.0) < 1e-3);

        let copied = ctx.copy_path();
        assert!(copied.has_curves());
        let flat = ctx.copy_path_flat();
        assert!(!flat.has_curves());
        assert!(flat.points().len() > 4);
    }

    #[test]
    fn paint_with_alpha_and_basic_stroke() {
        let mut surf = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.set_paint(Color::WHITE);
            ctx.paint_with_alpha(0.5);

            ctx.set_paint(Color::RED);
            ctx.set_line_width(4.0);
            ctx.move_to(8.0, 32.0);
            ctx.line_to(56.0, 32.0);
            ctx.stroke_current();
        }
        // Background pixel (2, 2): 50% linear white over black -> ~188 sRGB
        let bg = &surf.row(2).unwrap()[2 * 4..2 * 4 + 4];
        assert!(bg[0] >= 186 && bg[0] <= 190, "bg={bg:?}");
        // Stroke center pixel (32, 32): pure red
        let st = &surf.row(32).unwrap()[32 * 4..32 * 4 + 4];
        assert_eq!(st, &[255, 0, 0, 255]);
    }
}
