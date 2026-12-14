#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::error::{Result, ZvgError};
use crate::geom::bounds::path_tight_bounds;
use crate::geom::flatten::{DEFAULT_TOLERANCE, flatten_path_for_fill, flatten_path_segments};
use crate::geom::stroke::{LineCap, LineJoin, StrokeStyle, expand_stroke_into};
use crate::geom::{FillRule, Path, PathBuilder};
use crate::math::affine::{Affine2D, IRect, Point, Rect, Vec2};
use crate::math::arena::{FrameArena, NO_CHUNK, TILE_AREA, TILE_SIZE, TileCmd, TileCmdKind};
use crate::math::color::{Color, ColorSpace, LinearRgba16, LinearRgbaF32, mul_u16, u8_to_u16_linear};
use crate::math::dither::DitherMode;
use crate::math::float::{abs_f32, ceil_f32, clamp_finite_f32, floor_f32, round_ties_even_f32};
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
    ExtendMode, FilterMode, Image, ImagePattern, PreparedImagePattern, PreparedScenePattern,
    ScenePatternScratch16, ScenePatternScratchF32,
};
use crate::raster::clip::{
    CLIP_AUX_PAINT_MASK, CLIP_AUX_PATH, CLIP_AUX_SCISSOR, LayerParams, LayerSpec, MaskMode,
    TILE_FLAG_MASK_LUMINANCE, TileClipStack, TileLayerStack16, TileLayerStackF32,
    composite_cov_span_clipped_f32, composite_cov_span_clipped_u16, composite_pixel_f32,
    composite_pixel_u16, composite_solid_span_clipped_f32, composite_solid_span_clipped_u16,
    composite_src_span_clipped_f32, composite_src_span_clipped_u16,
};
#[cfg(feature = "filters")]
use crate::raster::filter::{FilterEdgeMode, apply_filter_surface};
use crate::raster::simd::{
    TileBuffer16, TileBufferF32, load_tile_f32, load_tile_u16, store_tile_f32, store_tile_u16,
    surface_uses_f32_pipeline,
};
use crate::raster::{AntialiasMode, CoverageSpan, TileFillParams, TileRasterScratch};
use crate::surface::{PixelFormat, Surface, SurfaceMut};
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
    scissor: IRect,
    clip_depth: usize,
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
            scissor: IRect::EMPTY,
            clip_depth: 0,
        }
    }
}

#[derive(Debug, Clone)]
enum RecordedClip {
    Scissor(IRect),
    Path {
        path: Path,
        transform: Affine2D,
        fill_rule: FillRule,
        antialias: AntialiasMode,
        tolerance: f32,
    },
    PaintMask {
        paint: Paint,
        transform: Affine2D,
        mode: MaskMode,
    },
    UnreplayableMask,
}

#[derive(Debug, Clone, Copy)]
struct LayerEntry {
    saved_clip_depth: usize,
    saved_scissor: IRect,
    pre_clip_depth: usize,
    pre_clip_scissor: IRect,
    pop_extra_clip: bool,
}

#[cfg(feature = "filters")]
#[derive(Debug, Clone, Copy)]
struct FilteredLayerMeta {
    params: LayerParams,
    saved_clip_depth: usize,
    saved_scissor: IRect,
    pre_clip_depth: usize,
    pre_clip_scissor: IRect,
    pop_extra_clip: bool,
}

struct GroupFrame {
    surface: Surface,
    saved_clips: Vec<RecordedClip>,
    saved_layer_entries: Vec<LayerEntry>,
    saved_layer_depth: usize,
    #[cfg(feature = "filters")]
    filtered_layer: Option<FilteredLayerMeta>,
}

#[derive(Debug, Clone, Copy)]
enum DrawPaint16 {
    Solid(LinearRgba16),
    Gradient(usize),
    Mesh(usize),
    Image(usize),
    ScenePattern(usize),
    #[cfg_attr(not(feature = "filters"), allow(dead_code))]
    LayerSurface(usize, u16),
}

#[derive(Debug, Clone, Copy)]
enum DrawPaintF32 {
    Solid(LinearRgbaF32),
    Gradient(usize),
    Mesh(usize),
    Image(usize),
    ScenePattern(usize),
    #[cfg_attr(not(feature = "filters"), allow(dead_code))]
    LayerSurface(usize, f32),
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
    clip_stack: TileClipStack,
    layer_stack16: TileLayerStack16,
    layer_stack_f32: TileLayerStackF32,
    mask_tmp16: Option<Box<TileBuffer16>>,
    mask_tmp_f32: Option<Box<TileBufferF32>>,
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
    draw_surfaces: Vec<Surface>,
    draw_scissors: Vec<IRect>,
    draw_layers: Vec<LayerSpec>,
    active_clips: Vec<RecordedClip>,
    saved_reset_clips: Vec<(usize, Vec<RecordedClip>)>,
    layer_entries: Vec<LayerEntry>,
    layer_depth: usize,
    group_stack: Vec<GroupFrame>,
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
        let state = ContextState {
            scissor: IRect::new(0, 0, w as i32, h as i32),
            ..ContextState::default()
        };
        Self {
            surface,
            state,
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
            clip_stack: TileClipStack::new(),
            layer_stack16: TileLayerStack16::new(),
            layer_stack_f32: TileLayerStackF32::new(),
            mask_tmp16: None,
            mask_tmp_f32: None,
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
            draw_surfaces: Vec::new(),
            draw_scissors: Vec::new(),
            draw_layers: Vec::new(),
            active_clips: Vec::new(),
            saved_reset_clips: Vec::new(),
            layer_entries: Vec::new(),
            layer_depth: 0,
            group_stack: Vec::new(),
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
            let cur_clips = self.state.clip_depth;
            let prev_clips = prev.clip_depth;
            if cur_clips > prev_clips {
                self.pop_clips_to(prev_clips);
            } else if cur_clips < prev_clips
                && let Some((_, snap)) = self
                    .saved_reset_clips
                    .iter()
                    .rev()
                    .find(|(_, c)| c.len() >= prev_clips)
                    .cloned()
            {
                for clip in &snap[cur_clips..prev_clips] {
                    self.emit_recorded_clip(clip);
                    self.active_clips.push(clip.clone());
                }
            }
            while self
                .saved_reset_clips
                .last()
                .is_some_and(|(lvl, _)| *lvl > self.state_stack.len())
            {
                self.saved_reset_clips.pop();
            }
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
        self.draw_surfaces.clear();
        self.draw_scissors.clear();
        self.draw_layers.clear();
        self.layer_entries.clear();
        self.layer_depth = 0;
        self.pending_clear = Some(color);
        if !self.active_clips.is_empty() {
            let clips = self.active_clips.clone();
            for clip in &clips {
                self.emit_recorded_clip(clip);
            }
        }
    }

    #[inline]
    fn viewport_irect(&self) -> IRect {
        IRect::new(0, 0, self.surface.width() as i32, self.surface.height() as i32)
    }

    fn emit_pop_clip_cmd(&mut self) {
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PopClip,
                flags: 0,
                aux: 0,
                cmd_index: 0,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
    }

    fn pop_clips_to(&mut self, target_depth: usize) {
        while self.state.clip_depth > target_depth {
            self.emit_pop_clip_cmd();
            self.state.clip_depth -= 1;
            self.active_clips.pop();
        }
    }

    fn emit_scissor_clip(&mut self, rect: IRect) {
        let idx = self.draw_scissors.len() as u32;
        self.draw_scissors.push(rect);
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PushClip,
                flags: 0,
                aux: CLIP_AUX_SCISSOR,
                cmd_index: idx,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
    }

    fn emit_path_clip(
        &mut self,
        path: &Path,
        transform: Affine2D,
        fill_rule: FillRule,
        antialias: AntialiasMode,
        tolerance: f32,
    ) {
        let w = self.surface.width();
        let h = self.surface.height();
        let range = flatten_path_for_fill(path, transform, w, h, tolerance, &mut self.arena);
        let flags = if antialias == AntialiasMode::None {
            TILE_FLAG_CRISP_EDGES
        } else {
            0
        };
        self.binner
            .bin_clip_path(range, fill_rule, flags, &mut self.arena);
    }

    fn emit_paint_mask_clip(&mut self, paint: &Paint, transform: Affine2D, mode: MaskMode) {
        let Some((cmd_index, _)) =
            self.push_draw_paint_with_blend(paint, transform, 1.0, BlendMode::Src)
        else {
            self.emit_scissor_clip(IRect::EMPTY);
            return;
        };
        let mut flags = if mode == MaskMode::Luminance {
            TILE_FLAG_MASK_LUMINANCE
        } else {
            0
        };
        if self.state.antialias == AntialiasMode::None {
            flags |= TILE_FLAG_CRISP_EDGES;
        }
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PushClip,
                flags,
                aux: CLIP_AUX_PAINT_MASK,
                cmd_index,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
    }

    fn emit_recorded_clip(&mut self, clip: &RecordedClip) {
        match clip {
            RecordedClip::Scissor(r) => self.emit_scissor_clip(*r),
            RecordedClip::Path {
                path,
                transform,
                fill_rule,
                antialias,
                tolerance,
            } => self.emit_path_clip(path, *transform, *fill_rule, *antialias, *tolerance),
            RecordedClip::PaintMask {
                paint,
                transform,
                mode,
            } => self.emit_paint_mask_clip(paint, *transform, *mode),
            RecordedClip::UnreplayableMask => {}
        }
    }

    fn try_integer_scissor(path: &Path, ctm: Affine2D) -> Option<IRect> {
        let local_rect = path.as_rect()?;
        if !ctm.is_axis_aligned_rect() {
            return None;
        }
        let r = ctm.transform_rect(local_rect);
        if !r.is_finite() {
            return None;
        }
        let rx0 = round_ties_even_f32(r.min_x);
        let ry0 = round_ties_even_f32(r.min_y);
        let rx1 = round_ties_even_f32(r.max_x);
        let ry1 = round_ties_even_f32(r.max_y);
        if abs_f32(r.min_x - rx0) <= 1e-4
            && abs_f32(r.min_y - ry0) <= 1e-4
            && abs_f32(r.max_x - rx1) <= 1e-4
            && abs_f32(r.max_y - ry1) <= 1e-4
        {
            Some(IRect::new(rx0 as i32, ry0 as i32, rx1 as i32, ry1 as i32))
        } else {
            None
        }
    }

    // --- Clipping API (Scissor Fast-Path + Nested 1 KB Tile Masks) ---

    pub fn clip(&mut self, path: &Path, fill_rule: FillRule) {
        if path.is_empty() {
            self.clip_scissor_internal(IRect::EMPTY);
            return;
        }
        let ctm = self.state.transform;
        if let Some(sc) = Self::try_integer_scissor(path, ctm) {
            self.clip_scissor_internal(sc);
            return;
        }
        let bounds = ctm.transform_rect(path_tight_bounds(path));
        if bounds.is_empty() || !bounds.is_finite() {
            self.clip_scissor_internal(IRect::EMPTY);
            return;
        }
        let bound_irect = IRect::new(
            floor_f32(bounds.min_x) as i32,
            floor_f32(bounds.min_y) as i32,
            ceil_f32(bounds.max_x) as i32,
            ceil_f32(bounds.max_y) as i32,
        );
        self.state.scissor = self.state.scissor.intersect(bound_irect);
        if self.state.scissor.is_empty() {
            self.emit_scissor_clip(IRect::EMPTY);
            self.active_clips.push(RecordedClip::Scissor(IRect::EMPTY));
            self.state.clip_depth += 1;
            return;
        }
        let aa = self.state.antialias;
        let tol = self.state.tolerance;
        self.emit_path_clip(path, ctm, fill_rule, aa, tol);
        self.active_clips.push(RecordedClip::Path {
            path: path.clone(),
            transform: ctm,
            fill_rule,
            antialias: aa,
            tolerance: tol,
        });
        self.state.clip_depth += 1;
    }

    fn clip_scissor_internal(&mut self, rect: IRect) {
        self.state.scissor = self.state.scissor.intersect(rect);
        let sc = self.state.scissor;
        self.emit_scissor_clip(sc);
        self.active_clips.push(RecordedClip::Scissor(sc));
        self.state.clip_depth += 1;
    }

    pub fn clip_rect(&mut self, rect: Rect) {
        if rect.is_empty() || !rect.is_finite() {
            self.clip_scissor_internal(IRect::EMPTY);
            return;
        }
        let mut pb = PathBuilder::new();
        pb.push_rect(rect);
        self.clip(&pb.finish(), FillRule::NonZero);
    }

    pub fn clip_preserve(&mut self) {
        if self.current_path.is_empty() {
            self.clip_scissor_internal(IRect::EMPTY);
            return;
        }
        if let Ok(path) = self.current_path.try_finish() {
            let rule = self.state.fill_rule;
            self.clip(&path, rule);
        }
    }

    pub fn clip_current(&mut self) {
        self.clip_preserve();
        self.current_path.clear();
    }

    pub fn reset_clip(&mut self) {
        let (base_depth, base_scissor) = self
            .layer_entries
            .last()
            .map(|e| (e.saved_clip_depth, e.saved_scissor))
            .unwrap_or((0, self.viewport_irect()));
        if self.state.clip_depth > base_depth
            && !self.state_stack.is_empty()
            && self.state_stack.iter().any(|s| s.clip_depth > base_depth)
        {
            self.saved_reset_clips
                .push((self.state_stack.len(), self.active_clips.clone()));
        }
        self.pop_clips_to(base_depth);
        self.state.scissor = base_scissor;
    }

    // --- Alpha & Luminance Masks ---

    pub fn push_mask(&mut self, mask_paint: impl Into<Paint>, mode: MaskMode) {
        let paint = mask_paint.into();
        let ctm = self.state.transform;
        self.emit_paint_mask_clip(&paint, ctm, mode);
        self.active_clips.push(RecordedClip::PaintMask {
            paint,
            transform: ctm,
            mode,
        });
        self.state.clip_depth += 1;
    }

    pub fn pop_mask(&mut self) {
        let base = self
            .layer_entries
            .last()
            .map(|e| e.saved_clip_depth)
            .unwrap_or(0);
        if self.state.clip_depth > base {
            self.pop_clips_to(self.state.clip_depth - 1);
        }
    }

    pub fn mask(&mut self, mask_paint: impl Into<Paint>) {
        self.mask_with_mode(mask_paint, MaskMode::Alpha);
    }

    pub fn mask_with_mode(&mut self, mask_paint: impl Into<Paint>, mode: MaskMode) {
        self.push_mask(mask_paint, mode);
        self.paint();
        self.pop_mask();
    }

    /// Begins rendering arbitrary vector/gradient/image content into a temporary mask layer.
    /// Call `finish_mask_layer()` to convert it into an active tile clip mask, then `pop_mask()`
    /// once masked drawing is complete.
    pub fn begin_mask_layer(&mut self, mode: MaskMode) {
        let idx = self.draw_layers.len() as u32;
        self.draw_layers.push(LayerSpec {
            params: LayerParams::isolated(BlendMode::SrcOver, 1.0),
            mask_mode: Some(mode),
        });
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PushLayer,
                flags: 0,
                aux: 0,
                cmd_index: idx,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
        self.layer_entries.push(LayerEntry {
            saved_clip_depth: self.state.clip_depth,
            saved_scissor: self.state.scissor,
            pre_clip_depth: self.state.clip_depth,
            pre_clip_scissor: self.state.scissor,
            pop_extra_clip: false,
        });
        self.layer_depth += 1;
    }

    pub fn finish_mask_layer(&mut self) {
        if self.layer_depth == 0 {
            return;
        }
        let entry = self.layer_entries.pop().unwrap();
        self.active_clips.truncate(entry.saved_clip_depth);
        self.active_clips.push(RecordedClip::UnreplayableMask);
        self.state.clip_depth = entry.saved_clip_depth + 1;
        self.state.scissor = entry.saved_scissor;
        self.layer_depth -= 1;
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PopLayer,
                flags: 0,
                aux: 0,
                cmd_index: 0,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
    }

    // --- Isolated, Non-Isolated & PDF 1.7 Knockout Transparency Groups ---

    pub fn push_layer(&mut self, params: LayerParams) {
        self.push_layer_internal(
            params,
            self.state.clip_depth,
            self.state.scissor,
            false,
        );
    }

    pub fn push_layer_clipped(&mut self, params: LayerParams, clip_path: &Path, fill_rule: FillRule) {
        let pre_depth = self.state.clip_depth;
        let pre_scissor = self.state.scissor;
        self.clip(clip_path, fill_rule);
        self.push_layer_internal(params, pre_depth, pre_scissor, true);
    }

    fn push_layer_internal(
        &mut self,
        params: LayerParams,
        pre_clip_depth: usize,
        pre_clip_scissor: IRect,
        pop_extra_clip: bool,
    ) {
        #[cfg(feature = "filters")]
        if self.layer_depth == 0
            && params.filter.is_some_and(|f| f.needs_halo())
            && self.push_filtered_layer_surface(
                params,
                pre_clip_depth,
                pre_clip_scissor,
                pop_extra_clip,
            )
        {
            return;
        }
        let idx = self.draw_layers.len() as u32;
        self.draw_layers.push(LayerSpec {
            params,
            mask_mode: None,
        });
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PushLayer,
                flags: 0,
                aux: 0,
                cmd_index: idx,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
        self.layer_entries.push(LayerEntry {
            saved_clip_depth: self.state.clip_depth,
            saved_scissor: self.state.scissor,
            pre_clip_depth,
            pre_clip_scissor,
            pop_extra_clip,
        });
        self.layer_depth += 1;
    }

    #[cfg(feature = "filters")]
    fn push_filtered_layer_surface(
        &mut self,
        params: LayerParams,
        pre_clip_depth: usize,
        pre_clip_scissor: IRect,
        pop_extra_clip: bool,
    ) -> bool {
        self.flush_internal(false);
        let w = self.surface.width();
        let h = self.surface.height();
        let fmt = if self.use_f32 {
            PixelFormat::RgbaF32Linear
        } else {
            PixelFormat::Rgba16Linear
        };
        let Ok(mut layer_surf) = Surface::try_new(w, h, fmt, ColorSpace::LinearSrgb) else {
            return false;
        };
        if !params.isolated {
            let tiles_x = w.div_ceil(TILE_SIZE as u32) as usize;
            let tiles_y = h.div_ceil(TILE_SIZE as u32) as usize;
            if self.use_f32 {
                let mut tile = TileBufferF32::new();
                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let src_ref = self
                            .group_stack
                            .last()
                            .map(|f| f.surface.as_ref())
                            .unwrap_or_else(|| self.surface.as_ref());
                        load_tile_f32(src_ref, tx, ty, &mut tile);
                        let mut dst_mut = layer_surf.as_mut();
                        store_tile_f32(&tile, &mut dst_mut, tx, ty, DitherMode::None);
                    }
                }
            } else {
                let mut tile = TileBuffer16::new();
                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let src_ref = self
                            .group_stack
                            .last()
                            .map(|f| f.surface.as_ref())
                            .unwrap_or_else(|| self.surface.as_ref());
                        load_tile_u16(src_ref, tx, ty, &mut tile);
                        let mut dst_mut = layer_surf.as_mut();
                        store_tile_u16(&tile, &mut dst_mut, tx, ty, DitherMode::None);
                    }
                }
            }
        }
        let saved_clips = core::mem::take(&mut self.active_clips);
        let saved_layer_entries = core::mem::take(&mut self.layer_entries);
        let saved_layer_depth = self.layer_depth;
        let saved_clip_depth = self.state.clip_depth;
        let saved_scissor = self.state.scissor;
        self.layer_depth = 0;
        self.state.clip_depth = 0;
        self.state.scissor = self.viewport_irect();
        self.group_stack.push(GroupFrame {
            surface: layer_surf,
            saved_clips,
            saved_layer_entries,
            saved_layer_depth,
            filtered_layer: Some(FilteredLayerMeta {
                params,
                saved_clip_depth,
                saved_scissor,
                pre_clip_depth,
                pre_clip_scissor,
                pop_extra_clip,
            }),
        });
        true
    }

    pub fn pop_layer(&mut self) {
        if self.layer_depth == 0 {
            #[cfg(feature = "filters")]
            if self
                .group_stack
                .last()
                .is_some_and(|g| g.filtered_layer.is_some())
            {
                self.pop_filtered_layer_surface();
            }
            return;
        }
        let entry = self.layer_entries.pop().unwrap();
        self.active_clips.truncate(entry.saved_clip_depth);
        self.state.clip_depth = entry.saved_clip_depth;
        self.state.scissor = entry.saved_scissor;
        self.layer_depth -= 1;
        self.binner.push_cmd_to_all_tiles(
            TileCmd {
                kind: TileCmdKind::PopLayer,
                flags: 0,
                aux: 0,
                cmd_index: 0,
                head_chunk: NO_CHUNK,
                backdrop: 0,
            },
            &mut self.arena,
        );
        if entry.pop_extra_clip {
            self.pop_clips_to(entry.pre_clip_depth);
            self.state.scissor = entry.pre_clip_scissor;
        }
    }

    #[cfg(feature = "filters")]
    fn pop_filtered_layer_surface(&mut self) {
        self.flush_internal(false);
        let mut frame = self.group_stack.pop().unwrap();
        let fl = frame.filtered_layer.unwrap();
        if let Some(filter) = fl.params.filter {
            apply_filter_surface(&mut frame.surface, filter, FilterEdgeMode::Transparent);
        }
        self.active_clips = frame.saved_clips;
        self.layer_entries = frame.saved_layer_entries;
        self.layer_depth = frame.saved_layer_depth;
        self.state.clip_depth = fl.saved_clip_depth;
        self.state.scissor = fl.saved_scissor;
        if !self.active_clips.is_empty() {
            let clips = self.active_clips.clone();
            for clip in &clips {
                self.emit_recorded_clip(clip);
            }
        }
        let opacity = clamp_finite_f32(fl.params.opacity, 0.0, 1.0);
        let blend = fl.params.blend_mode;
        if opacity > 0.0 && !blend.is_dst_noop() {
            let surf_idx = self.draw_surfaces.len();
            self.draw_surfaces.push(frame.surface);
            let cmd_index = if self.use_f32 {
                let idx = self.draw_paints_f32.len() as u32;
                self.draw_paints_f32
                    .push((DrawPaintF32::LayerSurface(surf_idx, opacity), blend));
                idx
            } else {
                let op16 = round_ties_even_f32(opacity * 65535.0) as u16;
                let idx = self.draw_paints16.len() as u32;
                self.draw_paints16
                    .push((DrawPaint16::LayerSurface(surf_idx, op16), blend));
                idx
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
        }
        if fl.pop_extra_clip {
            self.pop_clips_to(fl.pre_clip_depth);
            self.state.scissor = fl.pre_clip_scissor;
        }
    }

    // --- Cairo-Style push_group() / pop_group() / pop_group_to_source() ---

    pub fn push_group(&mut self) -> Result<()> {
        self.flush_internal(false);
        let w = self.surface.width();
        let h = self.surface.height();
        let fmt = if self.use_f32 {
            PixelFormat::RgbaF32Linear
        } else {
            PixelFormat::Rgba16Linear
        };
        let group_surf = Surface::try_new(w, h, fmt, ColorSpace::LinearSrgb)?;
        self.save();

        let saved_clips = core::mem::take(&mut self.active_clips);
        let saved_layer_entries = core::mem::take(&mut self.layer_entries);
        let saved_layer_depth = self.layer_depth;
        self.layer_depth = 0;
        self.state.clip_depth = 0;
        self.state.scissor = self.viewport_irect();
        self.state.blend_mode = BlendMode::SrcOver;

        self.group_stack.push(GroupFrame {
            surface: group_surf,
            saved_clips,
            saved_layer_entries,
            saved_layer_depth,
            #[cfg(feature = "filters")]
            filtered_layer: None,
        });
        Ok(())
    }

    pub fn pop_group(&mut self) -> Result<ImagePattern> {
        #[cfg(feature = "filters")]
        let is_group = self
            .group_stack
            .last()
            .is_some_and(|g| g.filtered_layer.is_none());
        #[cfg(not(feature = "filters"))]
        let is_group = !self.group_stack.is_empty();
        if !is_group {
            return Err(ZvgError::InvalidArgument("pop_group called without matching push_group"));
        }
        self.flush_internal(false);
        let frame = self.group_stack.pop().unwrap();
        let img = Image::from_surface(frame.surface.as_ref())?;

        // Restore saved parent state & clip stack
        self.active_clips = frame.saved_clips;
        self.layer_entries = frame.saved_layer_entries;
        self.layer_depth = frame.saved_layer_depth;
        // Bypass clip-pop emission since the group's tile binner was already reset
        if let Some(prev) = self.state_stack.pop() {
            let old_ctm = self.state.transform;
            self.state = prev;
            self.dash_storage
                .truncate(self.state.dash_start + self.state.dash_len);
            self.adapt_current_path_ctm(old_ctm, self.state.transform);
        }
        // Re-emit parent's active clips onto the clean tile binner
        if !self.active_clips.is_empty() {
            let clips = self.active_clips.clone();
            for clip in &clips {
                self.emit_recorded_clip(clip);
            }
        }

        let inv_ctm = self.state.transform.invert().unwrap_or(Affine2D::IDENTITY);
        Ok(ImagePattern::new(img)
            .with_filter(FilterMode::Nearest)
            .with_extend(ExtendMode::Transparent)
            .with_transform(inv_ctm))
    }

    pub fn pop_group_to_source(&mut self) -> Result<()> {
        let pat = self.pop_group()?;
        self.set_paint(pat);
        Ok(())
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
        if self.state.scissor.is_empty() {
            return;
        }
        let a = clamp_finite_f32(alpha, 0.0, 1.0);
        let blend = self.state.blend_mode;
        if a <= 0.0 || blend.is_dst_noop() {
            return;
        }
        let can_clear_shortcut = self.state.clip_depth == 0
            && self.layer_depth == 0
            && self.state.scissor == self.viewport_irect();
        if blend == BlendMode::Clear {
            if a >= 1.0 && can_clear_shortcut {
                self.clear(Color::TRANSPARENT);
                return;
            }
            let (eff_alpha, eff_blend) = if a >= 1.0 {
                (0.0, BlendMode::Clear)
            } else {
                (a, BlendMode::DstOut)
            };
            let Some((cmd_index, overwrites)) = self.push_draw_paint_with_blend(
                &Paint::Solid(Color::new(0.0, 0.0, 0.0, eff_alpha)),
                self.state.transform,
                1.0,
                eff_blend,
            ) else {
                return;
            };
            self.binner.push_cmd_to_all_tiles(
                TileCmd {
                    kind: TileCmdKind::SolidTile,
                    flags: if overwrites { TILE_FLAG_OPAQUE } else { 0 },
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
            if overwrites && can_clear_shortcut {
                self.clear(color);
                return;
            }
            self.binner.push_cmd_to_all_tiles(
                TileCmd {
                    kind: TileCmdKind::SolidTile,
                    flags: if overwrites { TILE_FLAG_OPAQUE } else { 0 },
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
        let sparse_ok = blend.is_noop_when_src_transparent() && self.layer_depth == 0;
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
        if path.is_empty() || self.state.scissor.is_empty() {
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
        if self.scratch_path.is_empty() || self.state.scissor.is_empty() {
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
        self.flush_internal(true);
    }

    fn flush_internal(&mut self, reemit_clips: bool) {
        let has_draws = if self.use_f32 {
            !self.draw_paints_f32.is_empty()
        } else {
            !self.draw_paints16.is_empty()
        };
        let w = self.surface.width();
        let h = self.surface.height();
        if self.pending_clear.is_none() && !has_draws {
            if !reemit_clips {
                self.draw_scissors.clear();
                self.draw_layers.clear();
                self.arena.reset();
                self.binner.reset(w, h);
            }
            return;
        }

        let dither = self.state.dither_mode;
        let has_group = !self.group_stack.is_empty();

        if !has_draws && dither == DitherMode::None && self.draw_layers.is_empty() {
            if let Some(bg) = self.pending_clear.take() {
                if let Some(frame) = self.group_stack.last_mut() {
                    frame.surface.clear(bg);
                } else {
                    self.surface.clear(bg);
                }
            }
            self.draw_scissors.clear();
            self.draw_layers.clear();
            self.arena.reset();
            self.binner.reset(w, h);
            if reemit_clips && !self.active_clips.is_empty() && self.layer_depth == 0 {
                let clips = self.active_clips.clone();
                for clip in &clips {
                    self.emit_recorded_clip(clip);
                }
            }
            return;
        }

        let tiles_x = self.binner.tiles_x();
        let tiles_y = self.binner.tiles_y();
        let mut target: SurfaceMut<'_> = if has_group {
            self.group_stack.last_mut().unwrap().surface.as_mut()
        } else {
            self.surface.as_mut()
        };

        if self.use_f32 {
            let clear_lin = self.pending_clear.map(Color::to_linear_f32);
            let mut span_buf = [LinearRgbaF32::TRANSPARENT; TILE_SIZE];
            let mut clip_mask_tmp = [0u8; TILE_AREA];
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
                    let tg = TileGeom {
                        tx,
                        ty,
                        ox,
                        oy,
                        tw,
                        th,
                        tid,
                    };

                    self.clip_stack.reset(ox, oy, tw, th);
                    self.layer_stack_f32.reset();
                    let mut loaded = false;
                    let mut modified = false;

                    if let Some(bg) = clear_lin {
                        self.tile_buf_f32.clear_rect(tw, th, bg);
                        loaded = true;
                        modified = true;
                    }

                    for cmd in self.binner.tile_cmds(tid, &self.arena) {
                        match cmd.kind {
                            TileCmdKind::PushClip => match cmd.aux {
                                CLIP_AUX_SCISSOR => {
                                    let rect = self.draw_scissors[cmd.cmd_index as usize];
                                    self.clip_stack.push_scissor(rect);
                                }
                                CLIP_AUX_PATH => {
                                    if cmd.head_chunk == NO_CHUNK {
                                        if cmd.backdrop == 0 {
                                            self.clip_stack.push_empty();
                                        } else {
                                            self.clip_stack.push_inherit();
                                        }
                                    } else if self.clip_stack.is_empty() {
                                        self.clip_stack.push_empty();
                                    } else {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        self.scratch.rasterize_tile_mask_u8(
                                            params,
                                            &self.arena,
                                            &mut clip_mask_tmp,
                                        );
                                        self.clip_stack.push_mask_u8(&clip_mask_tmp, tw, th);
                                    }
                                }
                                CLIP_AUX_PAINT_MASK => {
                                    if self.clip_stack.is_empty() {
                                        self.clip_stack.push_empty();
                                    } else {
                                        let (paint_kind, _) =
                                            self.draw_paints_f32[cmd.cmd_index as usize];
                                        let mode = if (cmd.flags & TILE_FLAG_MASK_LUMINANCE) != 0 {
                                            MaskMode::Luminance
                                        } else {
                                            MaskMode::Alpha
                                        };
                                        let mask_buf = self
                                            .mask_tmp_f32
                                            .get_or_insert_with(|| Box::new(TileBufferF32::new()));
                                        eval_paint_tile_f32(
                                            paint_kind,
                                            cmd.flags,
                                            tg,
                                            &self.draw_gradients,
                                            &self.draw_meshes,
                                            &self.draw_images,
                                            &self.draw_scene_patterns,
                                            &self.draw_surfaces,
                                            &mut self.mesh_scratch_f32,
                                            &mut self.pattern_scratch_f32,
                                            mask_buf,
                                        );
                                        self.clip_stack
                                            .push_mask_from_f32_buf(mask_buf, mode, tw, th);
                                    }
                                }
                                _ => {}
                            },
                            TileCmdKind::PopClip => {
                                self.clip_stack.pop();
                            }
                            TileCmdKind::PushLayer => {
                                let spec = self.draw_layers[cmd.cmd_index as usize];
                                if !spec.params.isolated
                                    && spec.mask_mode.is_none()
                                    && self.layer_stack_f32.depth() == 0
                                    && !loaded
                                {
                                    load_tile_f32(target.as_ref(), tx, ty, &mut self.tile_buf_f32);
                                    loaded = true;
                                }
                                let saved_clip = self.clip_stack.depth();
                                self.layer_stack_f32.push(
                                    spec,
                                    &self.tile_buf_f32,
                                    tw,
                                    th,
                                    saved_clip,
                                );
                                self.clip_stack.push_layer_scope();
                            }
                            TileCmdKind::PopLayer => {
                                if self.layer_stack_f32.depth() == 1
                                    && !self.layer_stack_f32.is_top_mask_layer()
                                {
                                    if !loaded {
                                        load_tile_f32(
                                            target.as_ref(),
                                            tx,
                                            ty,
                                            &mut self.tile_buf_f32,
                                        );
                                        loaded = true;
                                    }
                                    modified = true;
                                }
                                self.layer_stack_f32.pop(
                                    &mut self.tile_buf_f32,
                                    &mut self.clip_stack,
                                    ox,
                                    oy,
                                    tw,
                                    th,
                                );
                            }
                            TileCmdKind::Clear | TileCmdKind::SolidTile | TileCmdKind::PathFill => {
                                if self.clip_stack.is_empty() {
                                    continue;
                                }
                                if self.layer_stack_f32.depth() == 0 {
                                    if !loaded {
                                        let overwrites_full = self.clip_stack.is_full_unclipped()
                                            && (cmd.kind == TileCmdKind::Clear
                                                || (cmd.kind == TileCmdKind::SolidTile
                                                    && (cmd.flags & TILE_FLAG_OPAQUE) != 0));
                                        if !overwrites_full {
                                            load_tile_f32(
                                                target.as_ref(),
                                                tx,
                                                ty,
                                                &mut self.tile_buf_f32,
                                            );
                                        }
                                        loaded = true;
                                    }
                                    modified = true;
                                }
                                let (paint_kind, blend) =
                                    self.draw_paints_f32[cmd.cmd_index as usize];
                                let knockout = self.layer_stack_f32.is_knockout();
                                let (dst_buf, backdrop_opt) = self
                                    .layer_stack_f32
                                    .current_and_backdrop_mut(&mut self.tile_buf_f32);
                                exec_draw_cmd_f32(
                                    cmd,
                                    paint_kind,
                                    blend,
                                    tg,
                                    &self.arena,
                                    &self.clip_stack,
                                    knockout,
                                    dst_buf,
                                    backdrop_opt,
                                    &mut self.scratch,
                                    &self.draw_gradients,
                                    &self.draw_meshes,
                                    &self.draw_images,
                                    &self.draw_scene_patterns,
                                    &self.draw_surfaces,
                                    &mut self.mesh_scratch_f32,
                                    &mut self.pattern_scratch_f32,
                                    &mut span_buf,
                                );
                            }
                            TileCmdKind::GlyphRun => {}
                        }
                    }

                    while self.layer_stack_f32.depth() > 0 {
                        if self.layer_stack_f32.depth() == 1
                            && !self.layer_stack_f32.is_top_mask_layer()
                        {
                            if !loaded {
                                load_tile_f32(target.as_ref(), tx, ty, &mut self.tile_buf_f32);
                                loaded = true;
                            }
                            modified = true;
                        }
                        self.layer_stack_f32.pop(
                            &mut self.tile_buf_f32,
                            &mut self.clip_stack,
                            ox,
                            oy,
                            tw,
                            th,
                        );
                    }

                    if modified {
                        store_tile_f32(&self.tile_buf_f32, &mut target, tx, ty, dither);
                    }
                }
            }
        } else {
            let clear_lin = self.pending_clear.map(Color::to_linear_rgba16);
            let mut span_buf = [LinearRgba16::TRANSPARENT; TILE_SIZE];
            let mut clip_mask_tmp = [0u8; TILE_AREA];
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
                    let tg = TileGeom {
                        tx,
                        ty,
                        ox,
                        oy,
                        tw,
                        th,
                        tid,
                    };

                    self.clip_stack.reset(ox, oy, tw, th);
                    self.layer_stack16.reset();
                    let mut loaded = false;
                    let mut modified = false;

                    if let Some(bg) = clear_lin {
                        self.tile_buf16.clear_rect(tw, th, bg);
                        loaded = true;
                        modified = true;
                    }

                    for cmd in self.binner.tile_cmds(tid, &self.arena) {
                        match cmd.kind {
                            TileCmdKind::PushClip => match cmd.aux {
                                CLIP_AUX_SCISSOR => {
                                    let rect = self.draw_scissors[cmd.cmd_index as usize];
                                    self.clip_stack.push_scissor(rect);
                                }
                                CLIP_AUX_PATH => {
                                    if cmd.head_chunk == NO_CHUNK {
                                        if cmd.backdrop == 0 {
                                            self.clip_stack.push_empty();
                                        } else {
                                            self.clip_stack.push_inherit();
                                        }
                                    } else if self.clip_stack.is_empty() {
                                        self.clip_stack.push_empty();
                                    } else {
                                        let params = TileFillParams::from_cmd(cmd, tw, th);
                                        self.scratch.rasterize_tile_mask_u8(
                                            params,
                                            &self.arena,
                                            &mut clip_mask_tmp,
                                        );
                                        self.clip_stack.push_mask_u8(&clip_mask_tmp, tw, th);
                                    }
                                }
                                CLIP_AUX_PAINT_MASK => {
                                    if self.clip_stack.is_empty() {
                                        self.clip_stack.push_empty();
                                    } else {
                                        let (paint_kind, _) =
                                            self.draw_paints16[cmd.cmd_index as usize];
                                        let mode = if (cmd.flags & TILE_FLAG_MASK_LUMINANCE) != 0 {
                                            MaskMode::Luminance
                                        } else {
                                            MaskMode::Alpha
                                        };
                                        let mask_buf = self
                                            .mask_tmp16
                                            .get_or_insert_with(|| Box::new(TileBuffer16::new()));
                                        eval_paint_tile_u16(
                                            paint_kind,
                                            cmd.flags,
                                            tg,
                                            &self.draw_gradients,
                                            &self.draw_meshes,
                                            &self.draw_images,
                                            &self.draw_scene_patterns,
                                            &self.draw_surfaces,
                                            &mut self.mesh_scratch16,
                                            &mut self.pattern_scratch16,
                                            mask_buf,
                                        );
                                        self.clip_stack
                                            .push_mask_from_u16_buf(mask_buf, mode, tw, th);
                                    }
                                }
                                _ => {}
                            },
                            TileCmdKind::PopClip => {
                                self.clip_stack.pop();
                            }
                            TileCmdKind::PushLayer => {
                                let spec = self.draw_layers[cmd.cmd_index as usize];
                                if !spec.params.isolated
                                    && spec.mask_mode.is_none()
                                    && self.layer_stack16.depth() == 0
                                    && !loaded
                                {
                                    load_tile_u16(target.as_ref(), tx, ty, &mut self.tile_buf16);
                                    loaded = true;
                                }
                                let saved_clip = self.clip_stack.depth();
                                self.layer_stack16.push(
                                    spec,
                                    &self.tile_buf16,
                                    tw,
                                    th,
                                    saved_clip,
                                );
                                self.clip_stack.push_layer_scope();
                            }
                            TileCmdKind::PopLayer => {
                                if self.layer_stack16.depth() == 1
                                    && !self.layer_stack16.is_top_mask_layer()
                                {
                                    if !loaded {
                                        load_tile_u16(
                                            target.as_ref(),
                                            tx,
                                            ty,
                                            &mut self.tile_buf16,
                                        );
                                        loaded = true;
                                    }
                                    modified = true;
                                }
                                self.layer_stack16.pop(
                                    &mut self.tile_buf16,
                                    &mut self.clip_stack,
                                    ox,
                                    oy,
                                    tw,
                                    th,
                                );
                            }
                            TileCmdKind::Clear | TileCmdKind::SolidTile | TileCmdKind::PathFill => {
                                if self.clip_stack.is_empty() {
                                    continue;
                                }
                                if self.layer_stack16.depth() == 0 {
                                    if !loaded {
                                        let overwrites_full = self.clip_stack.is_full_unclipped()
                                            && (cmd.kind == TileCmdKind::Clear
                                                || (cmd.kind == TileCmdKind::SolidTile
                                                    && (cmd.flags & TILE_FLAG_OPAQUE) != 0));
                                        if !overwrites_full {
                                            load_tile_u16(
                                                target.as_ref(),
                                                tx,
                                                ty,
                                                &mut self.tile_buf16,
                                            );
                                        }
                                        loaded = true;
                                    }
                                    modified = true;
                                }
                                let (paint_kind, blend) =
                                    self.draw_paints16[cmd.cmd_index as usize];
                                let knockout = self.layer_stack16.is_knockout();
                                let (dst_buf, backdrop_opt) = self
                                    .layer_stack16
                                    .current_and_backdrop_mut(&mut self.tile_buf16);
                                exec_draw_cmd_u16(
                                    cmd,
                                    paint_kind,
                                    blend,
                                    tg,
                                    &self.arena,
                                    &self.clip_stack,
                                    knockout,
                                    dst_buf,
                                    backdrop_opt,
                                    &mut self.scratch,
                                    &self.draw_gradients,
                                    &self.draw_meshes,
                                    &self.draw_images,
                                    &self.draw_scene_patterns,
                                    &self.draw_surfaces,
                                    &mut self.mesh_scratch16,
                                    &mut self.pattern_scratch16,
                                    &mut span_buf,
                                );
                            }
                            TileCmdKind::GlyphRun => {}
                        }
                    }

                    while self.layer_stack16.depth() > 0 {
                        if self.layer_stack16.depth() == 1
                            && !self.layer_stack16.is_top_mask_layer()
                        {
                            if !loaded {
                                load_tile_u16(target.as_ref(), tx, ty, &mut self.tile_buf16);
                                loaded = true;
                            }
                            modified = true;
                        }
                        self.layer_stack16.pop(
                            &mut self.tile_buf16,
                            &mut self.clip_stack,
                            ox,
                            oy,
                            tw,
                            th,
                        );
                    }

                    if modified {
                        store_tile_u16(&self.tile_buf16, &mut target, tx, ty, dither);
                    }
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
        self.draw_surfaces.clear();
        self.draw_scissors.clear();
        self.draw_layers.clear();
        self.arena.reset();
        self.binner.reset(w, h);
        if reemit_clips && !self.active_clips.is_empty() && self.layer_depth == 0 {
            let clips = self.active_clips.clone();
            for clip in &clips {
                self.emit_recorded_clip(clip);
            }
        }
    }

    #[inline]
    pub fn finish(mut self) {
        self.flush_internal(false);
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        self.flush_internal(false);
    }
}

#[derive(Debug, Clone, Copy)]
struct TileGeom {
    tx: usize,
    ty: usize,
    ox: usize,
    oy: usize,
    tw: usize,
    th: usize,
    tid: usize,
}

#[inline]
fn eval_surface_span_f32(surf: &Surface, opacity: f32, x: usize, y: usize, out: &mut [LinearRgbaF32]) {
    let Some(row) = surf.row(y as u32) else {
        out.fill(LinearRgbaF32::TRANSPARENT);
        return;
    };
    let start = x * 16;
    for (i, dst) in out.iter_mut().enumerate() {
        let off = start + i * 16;
        if off + 16 > row.len() {
            *dst = LinearRgbaF32::TRANSPARENT;
            continue;
        }
        let r = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
        let g = f32::from_le_bytes([row[off + 4], row[off + 5], row[off + 6], row[off + 7]]);
        let b = f32::from_le_bytes([row[off + 8], row[off + 9], row[off + 10], row[off + 11]]);
        let a = f32::from_le_bytes([row[off + 12], row[off + 13], row[off + 14], row[off + 15]]);
        *dst = if opacity >= 1.0 {
            LinearRgbaF32::new(r, g, b, a)
        } else {
            LinearRgbaF32::new(r * opacity, g * opacity, b * opacity, a * opacity)
        };
    }
}

#[inline]
fn eval_surface_span_u16(surf: &Surface, opacity16: u16, x: usize, y: usize, out: &mut [LinearRgba16]) {
    let Some(row) = surf.row(y as u32) else {
        out.fill(LinearRgba16::TRANSPARENT);
        return;
    };
    let start = x * 8;
    for (i, dst) in out.iter_mut().enumerate() {
        let off = start + i * 8;
        if off + 8 > row.len() {
            *dst = LinearRgba16::TRANSPARENT;
            continue;
        }
        let px = LinearRgba16::new(
            u16::from_le_bytes([row[off], row[off + 1]]),
            u16::from_le_bytes([row[off + 2], row[off + 3]]),
            u16::from_le_bytes([row[off + 4], row[off + 5]]),
            u16::from_le_bytes([row[off + 6], row[off + 7]]),
        );
        *dst = px.scale_coverage(opacity16);
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_paint_tile_f32(
    paint_kind: DrawPaintF32,
    flags: u8,
    tg: TileGeom,
    draw_gradients: &[PreparedGradient],
    draw_meshes: &[PreparedMesh],
    draw_images: &[PreparedImagePattern],
    draw_scene_patterns: &[PreparedScenePattern],
    draw_surfaces: &[Surface],
    mesh_scratch_slot: &mut Option<Box<MeshTileScratchF32>>,
    pattern_scratch_slot: &mut Option<Box<ScenePatternScratchF32>>,
    out: &mut TileBufferF32,
) {
    match paint_kind {
        DrawPaintF32::Solid(src) => out.clear_rect(tg.tw, tg.th, src),
        DrawPaintF32::Gradient(grad_idx) => {
            let grad = &draw_gradients[grad_idx];
            for py in 0..tg.th {
                grad.eval_span_f32(tg.ox, tg.oy + py, &mut out.row_mut(py)[..tg.tw]);
            }
        }
        DrawPaintF32::Image(img_idx) => {
            let img = &draw_images[img_idx];
            for py in 0..tg.th {
                img.eval_span_f32(tg.ox, tg.oy + py, &mut out.row_mut(py)[..tg.tw]);
            }
        }
        DrawPaintF32::Mesh(mesh_idx) => {
            out.clear_rect(tg.tw, tg.th, LinearRgbaF32::TRANSPARENT);
            let mesh = &draw_meshes[mesh_idx];
            if mesh.tile_has_tris(tg.tid) {
                let mode = if (flags & TILE_FLAG_CRISP_EDGES) != 0 {
                    AntialiasMode::None
                } else {
                    AntialiasMode::Analytic
                };
                let ms = mesh_scratch_slot.get_or_insert_with(|| Box::new(MeshTileScratchF32::new()));
                mesh.rasterize_tile_f32(tg.tx, tg.ty, tg.tw, tg.th, mode, ms);
                if !ms.is_empty() {
                    for py in 0..tg.th {
                        let mask = ms.row_mask(py);
                        if mask == 0 {
                            continue;
                        }
                        let row = &mut out.row_mut(py)[..tg.tw];
                        for (px, dst) in row.iter_mut().enumerate() {
                            if (mask & (1u32 << px)) != 0 {
                                *dst = ms.resolve_pixel(px, py, mode);
                            }
                        }
                    }
                }
            }
        }
        DrawPaintF32::ScenePattern(sp_idx) => {
            let sp = &draw_scene_patterns[sp_idx];
            let has_pat = if sp.tile_has_content(tg.tid) {
                let ps = pattern_scratch_slot
                    .get_or_insert_with(|| Box::new(ScenePatternScratchF32::new()));
                sp.rasterize_tile_f32(tg.tx, tg.ty, tg.tw, tg.th, ps)
            } else {
                false
            };
            if has_pat {
                let pat_buf = pattern_scratch_slot.as_ref().unwrap().pat_buf();
                for py in 0..tg.th {
                    out.row_mut(py)[..tg.tw].copy_from_slice(&pat_buf.row(py)[..tg.tw]);
                }
            } else {
                out.clear_rect(tg.tw, tg.th, LinearRgbaF32::TRANSPARENT);
            }
        }
        DrawPaintF32::LayerSurface(surf_idx, opacity) => {
            let surf = &draw_surfaces[surf_idx];
            for py in 0..tg.th {
                eval_surface_span_f32(surf, opacity, tg.ox, tg.oy + py, &mut out.row_mut(py)[..tg.tw]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_paint_tile_u16(
    paint_kind: DrawPaint16,
    flags: u8,
    tg: TileGeom,
    draw_gradients: &[PreparedGradient],
    draw_meshes: &[PreparedMesh],
    draw_images: &[PreparedImagePattern],
    draw_scene_patterns: &[PreparedScenePattern],
    draw_surfaces: &[Surface],
    mesh_scratch_slot: &mut Option<Box<MeshTileScratch16>>,
    pattern_scratch_slot: &mut Option<Box<ScenePatternScratch16>>,
    out: &mut TileBuffer16,
) {
    match paint_kind {
        DrawPaint16::Solid(src) => out.clear_rect(tg.tw, tg.th, src),
        DrawPaint16::Gradient(grad_idx) => {
            let grad = &draw_gradients[grad_idx];
            for py in 0..tg.th {
                grad.eval_span_u16(tg.ox, tg.oy + py, &mut out.row_mut(py)[..tg.tw]);
            }
        }
        DrawPaint16::Image(img_idx) => {
            let img = &draw_images[img_idx];
            for py in 0..tg.th {
                img.eval_span_u16(tg.ox, tg.oy + py, &mut out.row_mut(py)[..tg.tw]);
            }
        }
        DrawPaint16::Mesh(mesh_idx) => {
            out.clear_rect(tg.tw, tg.th, LinearRgba16::TRANSPARENT);
            let mesh = &draw_meshes[mesh_idx];
            if mesh.tile_has_tris(tg.tid) {
                let mode = if (flags & TILE_FLAG_CRISP_EDGES) != 0 {
                    AntialiasMode::None
                } else {
                    AntialiasMode::Analytic
                };
                let ms = mesh_scratch_slot.get_or_insert_with(|| Box::new(MeshTileScratch16::new()));
                mesh.rasterize_tile_u16(tg.tx, tg.ty, tg.tw, tg.th, mode, ms);
                if !ms.is_empty() {
                    for py in 0..tg.th {
                        let mask = ms.row_mask(py);
                        if mask == 0 {
                            continue;
                        }
                        let row = &mut out.row_mut(py)[..tg.tw];
                        for (px, dst) in row.iter_mut().enumerate() {
                            if (mask & (1u32 << px)) != 0 {
                                *dst = ms.resolve_pixel(px, py, mode);
                            }
                        }
                    }
                }
            }
        }
        DrawPaint16::ScenePattern(sp_idx) => {
            let sp = &draw_scene_patterns[sp_idx];
            let has_pat = if sp.tile_has_content(tg.tid) {
                let ps = pattern_scratch_slot
                    .get_or_insert_with(|| Box::new(ScenePatternScratch16::new()));
                sp.rasterize_tile_u16(tg.tx, tg.ty, tg.tw, tg.th, ps)
            } else {
                false
            };
            if has_pat {
                let pat_buf = pattern_scratch_slot.as_ref().unwrap().pat_buf();
                for py in 0..tg.th {
                    out.row_mut(py)[..tg.tw].copy_from_slice(&pat_buf.row(py)[..tg.tw]);
                }
            } else {
                out.clear_rect(tg.tw, tg.th, LinearRgba16::TRANSPARENT);
            }
        }
        DrawPaint16::LayerSurface(surf_idx, op16) => {
            let surf = &draw_surfaces[surf_idx];
            for py in 0..tg.th {
                eval_surface_span_u16(surf, op16, tg.ox, tg.oy + py, &mut out.row_mut(py)[..tg.tw]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_solid_draw_f32(
    cmd: TileCmd,
    src: LinearRgbaF32,
    blend: BlendMode,
    tg: TileGeom,
    arena: &FrameArena,
    fast_unclipped: bool,
    lx0: usize,
    ly0: usize,
    lx1: usize,
    ly1: usize,
    clip_mask: Option<&[u8; TILE_AREA]>,
    knockout: bool,
    dst_buf: &mut TileBufferF32,
    backdrop_opt: Option<&TileBufferF32>,
    scratch: &mut TileRasterScratch,
) {
    match cmd.kind {
        TileCmdKind::Clear | TileCmdKind::SolidTile => {
            if fast_unclipped {
                if cmd.kind == TileCmdKind::Clear {
                    dst_buf.clear_rect(tg.tw, tg.th, src);
                } else {
                    fill_solid_tile_blend_f32(dst_buf, tg.tw, tg.th, src, blend);
                }
            } else {
                let eff_blend = if cmd.kind == TileCmdKind::Clear {
                    BlendMode::Src
                } else {
                    blend
                };
                for py in ly0..ly1 {
                    let m_row = clip_mask.map(|m| &m[py * TILE_SIZE..py * TILE_SIZE + TILE_SIZE]);
                    let b_row = backdrop_opt.map(|b| b.row(py));
                    composite_solid_span_clipped_f32(
                        dst_buf.row_mut(py),
                        b_row,
                        m_row,
                        lx0,
                        lx1,
                        src,
                        eff_blend,
                        knockout,
                    );
                }
            }
        }
        TileCmdKind::PathFill => {
            let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
            if fast_unclipped {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        fill_solid_span_blend_f32(&mut dst_buf.row_mut(y)[x0..x1], src, blend);
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        fill_cov_span_blend_f32(
                            &mut dst_buf.row_mut(y)[x0..x0 + cov.len()],
                            cov,
                            src,
                            blend,
                        );
                    }
                });
            } else {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let sx0 = x0.max(lx0);
                        let sx1 = x1.min(lx1);
                        if sx0 < sx1 {
                            let m_row =
                                clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(y));
                            composite_solid_span_clipped_f32(
                                dst_buf.row_mut(y),
                                b_row,
                                m_row,
                                sx0,
                                sx1,
                                src,
                                blend,
                                knockout,
                            );
                        }
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let m_row =
                            clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                        let b_row = backdrop_opt.map(|b| b.row(y));
                        composite_cov_span_clipped_f32(
                            dst_buf.row_mut(y),
                            b_row,
                            m_row,
                            x0,
                            cov,
                            lx0,
                            lx1,
                            src,
                            blend,
                            knockout,
                        );
                    }
                });
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_solid_draw_u16(
    cmd: TileCmd,
    src: LinearRgba16,
    blend: BlendMode,
    tg: TileGeom,
    arena: &FrameArena,
    fast_unclipped: bool,
    lx0: usize,
    ly0: usize,
    lx1: usize,
    ly1: usize,
    clip_mask: Option<&[u8; TILE_AREA]>,
    knockout: bool,
    dst_buf: &mut TileBuffer16,
    backdrop_opt: Option<&TileBuffer16>,
    scratch: &mut TileRasterScratch,
) {
    match cmd.kind {
        TileCmdKind::Clear | TileCmdKind::SolidTile => {
            if fast_unclipped {
                if cmd.kind == TileCmdKind::Clear {
                    dst_buf.clear_rect(tg.tw, tg.th, src);
                } else {
                    fill_solid_tile_blend_u16(dst_buf, tg.tw, tg.th, src, blend);
                }
            } else {
                let eff_blend = if cmd.kind == TileCmdKind::Clear {
                    BlendMode::Src
                } else {
                    blend
                };
                for py in ly0..ly1 {
                    let m_row = clip_mask.map(|m| &m[py * TILE_SIZE..py * TILE_SIZE + TILE_SIZE]);
                    let b_row = backdrop_opt.map(|b| b.row(py));
                    composite_solid_span_clipped_u16(
                        dst_buf.row_mut(py),
                        b_row,
                        m_row,
                        lx0,
                        lx1,
                        src,
                        eff_blend,
                        knockout,
                    );
                }
            }
        }
        TileCmdKind::PathFill => {
            let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
            if fast_unclipped {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        fill_solid_span_blend_u16(&mut dst_buf.row_mut(y)[x0..x1], src, blend);
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        fill_cov_span_blend_u16(
                            &mut dst_buf.row_mut(y)[x0..x0 + cov.len()],
                            cov,
                            src,
                            blend,
                        );
                    }
                });
            } else {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let sx0 = x0.max(lx0);
                        let sx1 = x1.min(lx1);
                        if sx0 < sx1 {
                            let m_row =
                                clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(y));
                            composite_solid_span_clipped_u16(
                                dst_buf.row_mut(y),
                                b_row,
                                m_row,
                                sx0,
                                sx1,
                                src,
                                blend,
                                knockout,
                            );
                        }
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let m_row =
                            clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                        let b_row = backdrop_opt.map(|b| b.row(y));
                        composite_cov_span_clipped_u16(
                            dst_buf.row_mut(y),
                            b_row,
                            m_row,
                            x0,
                            cov,
                            lx0,
                            lx1,
                            src,
                            blend,
                            knockout,
                        );
                    }
                });
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_span_paint_f32<F>(
    cmd: TileCmd,
    direct_write: bool,
    blend: BlendMode,
    tg: TileGeom,
    arena: &FrameArena,
    fast_unclipped: bool,
    lx0: usize,
    ly0: usize,
    lx1: usize,
    ly1: usize,
    clip_mask: Option<&[u8; TILE_AREA]>,
    knockout: bool,
    dst_buf: &mut TileBufferF32,
    backdrop_opt: Option<&TileBufferF32>,
    scratch: &mut TileRasterScratch,
    span_buf: &mut [LinearRgbaF32; TILE_SIZE],
    mut eval_span: F,
) where
    F: FnMut(usize, usize, &mut [LinearRgbaF32]),
{
    match cmd.kind {
        TileCmdKind::Clear | TileCmdKind::SolidTile => {
            if fast_unclipped {
                if direct_write || cmd.kind == TileCmdKind::Clear {
                    for py in 0..tg.th {
                        eval_span(tg.ox, tg.oy + py, &mut dst_buf.row_mut(py)[..tg.tw]);
                    }
                } else {
                    for py in 0..tg.th {
                        eval_span(tg.ox, tg.oy + py, &mut span_buf[..tg.tw]);
                        blend_span_mode_f32(
                            &mut dst_buf.row_mut(py)[..tg.tw],
                            &span_buf[..tg.tw],
                            blend,
                        );
                    }
                }
            } else {
                let eff_blend = if cmd.kind == TileCmdKind::Clear {
                    BlendMode::Src
                } else {
                    blend
                };
                let len = lx1 - lx0;
                for py in ly0..ly1 {
                    eval_span(tg.ox + lx0, tg.oy + py, &mut span_buf[..len]);
                    let m_row = clip_mask.map(|m| &m[py * TILE_SIZE..py * TILE_SIZE + TILE_SIZE]);
                    let b_row = backdrop_opt.map(|b| b.row(py));
                    composite_src_span_clipped_f32(
                        dst_buf.row_mut(py),
                        b_row,
                        m_row,
                        lx0,
                        &span_buf[..len],
                        None,
                        lx0,
                        lx1,
                        eff_blend,
                        knockout,
                    );
                }
            }
        }
        TileCmdKind::PathFill => {
            let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
            if fast_unclipped {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        if direct_write {
                            eval_span(tg.ox + x0, tg.oy + y, &mut dst_buf.row_mut(y)[x0..x1]);
                        } else {
                            let len = x1 - x0;
                            eval_span(tg.ox + x0, tg.oy + y, &mut span_buf[..len]);
                            blend_span_mode_f32(
                                &mut dst_buf.row_mut(y)[x0..x1],
                                &span_buf[..len],
                                blend,
                            );
                        }
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        let len = cov.len();
                        eval_span(tg.ox + x0, tg.oy + y, &mut span_buf[..len]);
                        blend_cov_span_mode_f32(
                            &mut dst_buf.row_mut(y)[x0..x0 + len],
                            cov,
                            &span_buf[..len],
                            blend,
                        );
                    }
                });
            } else {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let sx0 = x0.max(lx0);
                        let sx1 = x1.min(lx1);
                        if sx0 < sx1 {
                            let len = sx1 - sx0;
                            eval_span(tg.ox + sx0, tg.oy + y, &mut span_buf[..len]);
                            let m_row =
                                clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(y));
                            composite_src_span_clipped_f32(
                                dst_buf.row_mut(y),
                                b_row,
                                m_row,
                                sx0,
                                &span_buf[..len],
                                None,
                                sx0,
                                sx1,
                                blend,
                                knockout,
                            );
                        }
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let sx0 = x0.max(lx0);
                        let sx1 = (x0 + cov.len()).min(lx1);
                        if sx0 < sx1 {
                            let len = sx1 - sx0;
                            eval_span(tg.ox + sx0, tg.oy + y, &mut span_buf[..len]);
                            let m_row =
                                clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(y));
                            composite_src_span_clipped_f32(
                                dst_buf.row_mut(y),
                                b_row,
                                m_row,
                                sx0,
                                &span_buf[..len],
                                Some(&cov[sx0 - x0..sx1 - x0]),
                                sx0,
                                sx1,
                                blend,
                                knockout,
                            );
                        }
                    }
                });
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_span_paint_u16<F>(
    cmd: TileCmd,
    direct_write: bool,
    blend: BlendMode,
    tg: TileGeom,
    arena: &FrameArena,
    fast_unclipped: bool,
    lx0: usize,
    ly0: usize,
    lx1: usize,
    ly1: usize,
    clip_mask: Option<&[u8; TILE_AREA]>,
    knockout: bool,
    dst_buf: &mut TileBuffer16,
    backdrop_opt: Option<&TileBuffer16>,
    scratch: &mut TileRasterScratch,
    span_buf: &mut [LinearRgba16; TILE_SIZE],
    mut eval_span: F,
) where
    F: FnMut(usize, usize, &mut [LinearRgba16]),
{
    match cmd.kind {
        TileCmdKind::Clear | TileCmdKind::SolidTile => {
            if fast_unclipped {
                if direct_write || cmd.kind == TileCmdKind::Clear {
                    for py in 0..tg.th {
                        eval_span(tg.ox, tg.oy + py, &mut dst_buf.row_mut(py)[..tg.tw]);
                    }
                } else {
                    for py in 0..tg.th {
                        eval_span(tg.ox, tg.oy + py, &mut span_buf[..tg.tw]);
                        blend_span_mode_u16(
                            &mut dst_buf.row_mut(py)[..tg.tw],
                            &span_buf[..tg.tw],
                            blend,
                        );
                    }
                }
            } else {
                let eff_blend = if cmd.kind == TileCmdKind::Clear {
                    BlendMode::Src
                } else {
                    blend
                };
                let len = lx1 - lx0;
                for py in ly0..ly1 {
                    eval_span(tg.ox + lx0, tg.oy + py, &mut span_buf[..len]);
                    let m_row = clip_mask.map(|m| &m[py * TILE_SIZE..py * TILE_SIZE + TILE_SIZE]);
                    let b_row = backdrop_opt.map(|b| b.row(py));
                    composite_src_span_clipped_u16(
                        dst_buf.row_mut(py),
                        b_row,
                        m_row,
                        lx0,
                        &span_buf[..len],
                        None,
                        lx0,
                        lx1,
                        eff_blend,
                        knockout,
                    );
                }
            }
        }
        TileCmdKind::PathFill => {
            let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
            if fast_unclipped {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        if direct_write {
                            eval_span(tg.ox + x0, tg.oy + y, &mut dst_buf.row_mut(y)[x0..x1]);
                        } else {
                            let len = x1 - x0;
                            eval_span(tg.ox + x0, tg.oy + y, &mut span_buf[..len]);
                            blend_span_mode_u16(
                                &mut dst_buf.row_mut(y)[x0..x1],
                                &span_buf[..len],
                                blend,
                            );
                        }
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        let len = cov.len();
                        eval_span(tg.ox + x0, tg.oy + y, &mut span_buf[..len]);
                        blend_cov_span_mode_u16(
                            &mut dst_buf.row_mut(y)[x0..x0 + len],
                            cov,
                            &span_buf[..len],
                            blend,
                        );
                    }
                });
            } else {
                scratch.rasterize_tile_spans(params, arena, |span| match span {
                    CoverageSpan::Solid { y, x0, x1 } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let sx0 = x0.max(lx0);
                        let sx1 = x1.min(lx1);
                        if sx0 < sx1 {
                            let len = sx1 - sx0;
                            eval_span(tg.ox + sx0, tg.oy + y, &mut span_buf[..len]);
                            let m_row =
                                clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(y));
                            composite_src_span_clipped_u16(
                                dst_buf.row_mut(y),
                                b_row,
                                m_row,
                                sx0,
                                &span_buf[..len],
                                None,
                                sx0,
                                sx1,
                                blend,
                                knockout,
                            );
                        }
                    }
                    CoverageSpan::Fractional { y, x0, cov } => {
                        if y < ly0 || y >= ly1 {
                            return;
                        }
                        let sx0 = x0.max(lx0);
                        let sx1 = (x0 + cov.len()).min(lx1);
                        if sx0 < sx1 {
                            let len = sx1 - sx0;
                            eval_span(tg.ox + sx0, tg.oy + y, &mut span_buf[..len]);
                            let m_row =
                                clip_mask.map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(y));
                            composite_src_span_clipped_u16(
                                dst_buf.row_mut(y),
                                b_row,
                                m_row,
                                sx0,
                                &span_buf[..len],
                                Some(&cov[sx0 - x0..sx1 - x0]),
                                sx0,
                                sx1,
                                blend,
                                knockout,
                            );
                        }
                    }
                });
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_draw_cmd_f32(
    cmd: TileCmd,
    paint_kind: DrawPaintF32,
    blend: BlendMode,
    tg: TileGeom,
    arena: &FrameArena,
    clip_stack: &TileClipStack,
    knockout: bool,
    dst_buf: &mut TileBufferF32,
    backdrop_opt: Option<&TileBufferF32>,
    scratch: &mut TileRasterScratch,
    draw_gradients: &[PreparedGradient],
    draw_meshes: &[PreparedMesh],
    draw_images: &[PreparedImagePattern],
    draw_scene_patterns: &[PreparedScenePattern],
    draw_surfaces: &[Surface],
    mesh_scratch_slot: &mut Option<Box<MeshTileScratchF32>>,
    pattern_scratch_slot: &mut Option<Box<ScenePatternScratchF32>>,
    span_buf: &mut [LinearRgbaF32; TILE_SIZE],
) {
    let Some((lx0, ly0, lx1, ly1)) = clip_stack.local_scissor_bounds(tg.ox, tg.oy) else {
        return;
    };
    let clip_mask = clip_stack.active_mask();
    let fast_unclipped = clip_stack.is_full_unclipped() && !knockout;

    match paint_kind {
        DrawPaintF32::Solid(src) => {
            exec_solid_draw_f32(
                cmd,
                src,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
            );
        }
        DrawPaintF32::Gradient(grad_idx) => {
            let grad = &draw_gradients[grad_idx];
            let direct_write = blend == BlendMode::Src
                || (grad.is_opaque() && blend.overwrites_dst_when_src_opaque());
            exec_span_paint_f32(
                cmd,
                direct_write,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
                span_buf,
                |x, y, out| grad.eval_span_f32(x, y, out),
            );
        }
        DrawPaintF32::Image(img_idx) => {
            let img = &draw_images[img_idx];
            let direct_write = blend == BlendMode::Src
                || (img.is_opaque() && blend.overwrites_dst_when_src_opaque());
            exec_span_paint_f32(
                cmd,
                direct_write,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
                span_buf,
                |x, y, out| img.eval_span_f32(x, y, out),
            );
        }
        DrawPaintF32::Mesh(mesh_idx) => {
            let mesh = &draw_meshes[mesh_idx];
            let skip_transparent = blend.is_noop_when_src_transparent() && !knockout;
            let mode = if (cmd.flags & TILE_FLAG_CRISP_EDGES) != 0 {
                AntialiasMode::None
            } else {
                AntialiasMode::Analytic
            };
            let has_mesh = if mesh.tile_has_tris(tg.tid) {
                let ms = mesh_scratch_slot.get_or_insert_with(|| Box::new(MeshTileScratchF32::new()));
                mesh.rasterize_tile_f32(tg.tx, tg.ty, tg.tw, tg.th, mode, ms);
                !ms.is_empty()
            } else {
                false
            };
            if !has_mesh {
                if skip_transparent {
                    return;
                }
                exec_solid_draw_f32(
                    cmd,
                    LinearRgbaF32::TRANSPARENT,
                    blend,
                    tg,
                    arena,
                    fast_unclipped,
                    lx0,
                    ly0,
                    lx1,
                    ly1,
                    clip_mask,
                    knockout,
                    dst_buf,
                    backdrop_opt,
                    scratch,
                );
                return;
            }
            let ms = mesh_scratch_slot.as_ref().unwrap();
            match cmd.kind {
                TileCmdKind::Clear | TileCmdKind::SolidTile => {
                    if fast_unclipped {
                        for py in 0..tg.th {
                            let mask = ms.row_mask(py);
                            if mask == 0 && skip_transparent {
                                continue;
                            }
                            let dst_row = &mut dst_buf.row_mut(py)[..tg.tw];
                            for (px, dst) in dst_row.iter_mut().enumerate() {
                                if (mask & (1u32 << px)) != 0 {
                                    *dst = blend_pixel_f32(ms.resolve_pixel(px, py, mode), *dst, blend);
                                } else if !skip_transparent {
                                    *dst = blend_pixel_f32(LinearRgbaF32::TRANSPARENT, *dst, blend);
                                }
                            }
                        }
                    } else {
                        let eff_blend = if cmd.kind == TileCmdKind::Clear {
                            BlendMode::Src
                        } else {
                            blend
                        };
                        for py in ly0..ly1 {
                            let mask = ms.row_mask(py);
                            if mask == 0 && skip_transparent {
                                continue;
                            }
                            let dst_row = dst_buf.row_mut(py);
                            for px in lx0..lx1 {
                                let cov = match clip_mask {
                                    Some(m) => u8_to_u16_linear(m[py * TILE_SIZE + px]),
                                    None => 65535,
                                };
                                if cov == 0 {
                                    continue;
                                }
                                let b0 = backdrop_opt
                                    .map(|b| b.row(py)[px])
                                    .unwrap_or(LinearRgbaF32::TRANSPARENT);
                                if (mask & (1u32 << px)) != 0 {
                                    let s = ms.resolve_pixel(px, py, mode);
                                    dst_row[px] = composite_pixel_f32(
                                        s,
                                        dst_row[px],
                                        cov,
                                        eff_blend,
                                        knockout,
                                        b0,
                                    );
                                } else if !skip_transparent {
                                    dst_row[px] = composite_pixel_f32(
                                        LinearRgbaF32::TRANSPARENT,
                                        dst_row[px],
                                        cov,
                                        eff_blend,
                                        knockout,
                                        b0,
                                    );
                                }
                            }
                        }
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
                    scratch.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            if !fast_unclipped && (y < ly0 || y >= ly1) {
                                return;
                            }
                            let mask = ms.row_mask(y);
                            if mask == 0 && skip_transparent {
                                return;
                            }
                            let (sx0, sx1) = if fast_unclipped {
                                (x0, x1)
                            } else {
                                (x0.max(lx0), x1.min(lx1))
                            };
                            if sx0 >= sx1 {
                                return;
                            }
                            let dst_row = dst_buf.row_mut(y);
                            if fast_unclipped {
                                for (px, dst) in dst_row.iter_mut().enumerate().take(sx1).skip(sx0) {
                                    if (mask & (1u32 << px)) != 0 {
                                        *dst = blend_pixel_f32(
                                            ms.resolve_pixel(px, y, mode),
                                            *dst,
                                            blend,
                                        );
                                    } else if !skip_transparent {
                                        *dst = blend_pixel_f32(
                                            LinearRgbaF32::TRANSPARENT,
                                            *dst,
                                            blend,
                                        );
                                    }
                                }
                            } else {
                                for px in sx0..sx1 {
                                    let cov = match clip_mask {
                                        Some(m) => u8_to_u16_linear(m[y * TILE_SIZE + px]),
                                        None => 65535,
                                    };
                                    if cov == 0 {
                                        continue;
                                    }
                                    let b0 = backdrop_opt
                                        .map(|b| b.row(y)[px])
                                        .unwrap_or(LinearRgbaF32::TRANSPARENT);
                                    if (mask & (1u32 << px)) != 0 {
                                        let s = ms.resolve_pixel(px, y, mode);
                                        dst_row[px] = composite_pixel_f32(
                                            s,
                                            dst_row[px],
                                            cov,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    } else if !skip_transparent {
                                        dst_row[px] = composite_pixel_f32(
                                            LinearRgbaF32::TRANSPARENT,
                                            dst_row[px],
                                            cov,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    }
                                }
                            }
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            if !fast_unclipped && (y < ly0 || y >= ly1) {
                                return;
                            }
                            let mask = ms.row_mask(y);
                            if mask == 0 && skip_transparent {
                                return;
                            }
                            let dst_row = dst_buf.row_mut(y);
                            if fast_unclipped {
                                for (i, &c) in cov.iter().enumerate() {
                                    let px = x0 + i;
                                    if c == 0 {
                                        continue;
                                    }
                                    if (mask & (1u32 << px)) != 0 {
                                        let s = ms.resolve_pixel(px, y, mode);
                                        dst_row[px] = blend_pixel_cov_f32(s, dst_row[px], c, blend);
                                    } else if !skip_transparent {
                                        dst_row[px] = blend_pixel_cov_f32(
                                            LinearRgbaF32::TRANSPARENT,
                                            dst_row[px],
                                            c,
                                            blend,
                                        );
                                    }
                                }
                            } else {
                                let sx0 = x0.max(lx0);
                                let sx1 = (x0 + cov.len()).min(lx1);
                                for px in sx0..sx1 {
                                    let c = cov[px - x0];
                                    if c == 0 {
                                        continue;
                                    }
                                    let eff = match clip_mask {
                                        Some(m) => mul_u16(c, u8_to_u16_linear(m[y * TILE_SIZE + px])),
                                        None => c,
                                    };
                                    if eff == 0 {
                                        continue;
                                    }
                                    let b0 = backdrop_opt
                                        .map(|b| b.row(y)[px])
                                        .unwrap_or(LinearRgbaF32::TRANSPARENT);
                                    if (mask & (1u32 << px)) != 0 {
                                        let s = ms.resolve_pixel(px, y, mode);
                                        dst_row[px] = composite_pixel_f32(
                                            s,
                                            dst_row[px],
                                            eff,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    } else if !skip_transparent {
                                        dst_row[px] = composite_pixel_f32(
                                            LinearRgbaF32::TRANSPARENT,
                                            dst_row[px],
                                            eff,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    }
                                }
                            }
                        }
                    });
                }
                _ => {}
            }
        }
        DrawPaintF32::ScenePattern(sp_idx) => {
            let sp = &draw_scene_patterns[sp_idx];
            let skip_transparent = blend.is_noop_when_src_transparent() && !knockout;
            let has_pat = if sp.tile_has_content(tg.tid) {
                let ps = pattern_scratch_slot
                    .get_or_insert_with(|| Box::new(ScenePatternScratchF32::new()));
                sp.rasterize_tile_f32(tg.tx, tg.ty, tg.tw, tg.th, ps)
            } else {
                false
            };
            if !has_pat {
                if skip_transparent {
                    return;
                }
                exec_solid_draw_f32(
                    cmd,
                    LinearRgbaF32::TRANSPARENT,
                    blend,
                    tg,
                    arena,
                    fast_unclipped,
                    lx0,
                    ly0,
                    lx1,
                    ly1,
                    clip_mask,
                    knockout,
                    dst_buf,
                    backdrop_opt,
                    scratch,
                );
                return;
            }
            let pat_buf = pattern_scratch_slot.as_ref().unwrap().pat_buf();
            match cmd.kind {
                TileCmdKind::Clear | TileCmdKind::SolidTile => {
                    if fast_unclipped {
                        for py in 0..tg.th {
                            blend_span_mode_f32(
                                &mut dst_buf.row_mut(py)[..tg.tw],
                                &pat_buf.row(py)[..tg.tw],
                                blend,
                            );
                        }
                    } else {
                        let eff_blend = if cmd.kind == TileCmdKind::Clear {
                            BlendMode::Src
                        } else {
                            blend
                        };
                        for py in ly0..ly1 {
                            let m_row =
                                clip_mask.map(|m| &m[py * TILE_SIZE..py * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(py));
                            composite_src_span_clipped_f32(
                                dst_buf.row_mut(py),
                                b_row,
                                m_row,
                                lx0,
                                &pat_buf.row(py)[lx0..lx1],
                                None,
                                lx0,
                                lx1,
                                eff_blend,
                                knockout,
                            );
                        }
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
                    if fast_unclipped {
                        scratch.rasterize_tile_spans(params, arena, |span| match span {
                            CoverageSpan::Solid { y, x0, x1 } => {
                                blend_span_mode_f32(
                                    &mut dst_buf.row_mut(y)[x0..x1],
                                    &pat_buf.row(y)[x0..x1],
                                    blend,
                                );
                            }
                            CoverageSpan::Fractional { y, x0, cov } => {
                                let len = cov.len();
                                blend_cov_span_mode_f32(
                                    &mut dst_buf.row_mut(y)[x0..x0 + len],
                                    cov,
                                    &pat_buf.row(y)[x0..x0 + len],
                                    blend,
                                );
                            }
                        });
                    } else {
                        scratch.rasterize_tile_spans(params, arena, |span| match span {
                            CoverageSpan::Solid { y, x0, x1 } => {
                                if y < ly0 || y >= ly1 {
                                    return;
                                }
                                let sx0 = x0.max(lx0);
                                let sx1 = x1.min(lx1);
                                if sx0 < sx1 {
                                    let m_row = clip_mask
                                        .map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                                    let b_row = backdrop_opt.map(|b| b.row(y));
                                    composite_src_span_clipped_f32(
                                        dst_buf.row_mut(y),
                                        b_row,
                                        m_row,
                                        sx0,
                                        &pat_buf.row(y)[sx0..sx1],
                                        None,
                                        sx0,
                                        sx1,
                                        blend,
                                        knockout,
                                    );
                                }
                            }
                            CoverageSpan::Fractional { y, x0, cov } => {
                                if y < ly0 || y >= ly1 {
                                    return;
                                }
                                let sx0 = x0.max(lx0);
                                let sx1 = (x0 + cov.len()).min(lx1);
                                if sx0 < sx1 {
                                    let m_row = clip_mask
                                        .map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                                    let b_row = backdrop_opt.map(|b| b.row(y));
                                    composite_src_span_clipped_f32(
                                        dst_buf.row_mut(y),
                                        b_row,
                                        m_row,
                                        sx0,
                                        &pat_buf.row(y)[sx0..sx1],
                                        Some(&cov[sx0 - x0..sx1 - x0]),
                                        sx0,
                                        sx1,
                                        blend,
                                        knockout,
                                    );
                                }
                            }
                        });
                    }
                }
                _ => {}
            }
        }
        DrawPaintF32::LayerSurface(surf_idx, opacity) => {
            let surf = &draw_surfaces[surf_idx];
            let direct_write = blend == BlendMode::Src;
            exec_span_paint_f32(
                cmd,
                direct_write,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
                span_buf,
                |x, y, out| eval_surface_span_f32(surf, opacity, x, y, out),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_draw_cmd_u16(
    cmd: TileCmd,
    paint_kind: DrawPaint16,
    blend: BlendMode,
    tg: TileGeom,
    arena: &FrameArena,
    clip_stack: &TileClipStack,
    knockout: bool,
    dst_buf: &mut TileBuffer16,
    backdrop_opt: Option<&TileBuffer16>,
    scratch: &mut TileRasterScratch,
    draw_gradients: &[PreparedGradient],
    draw_meshes: &[PreparedMesh],
    draw_images: &[PreparedImagePattern],
    draw_scene_patterns: &[PreparedScenePattern],
    draw_surfaces: &[Surface],
    mesh_scratch_slot: &mut Option<Box<MeshTileScratch16>>,
    pattern_scratch_slot: &mut Option<Box<ScenePatternScratch16>>,
    span_buf: &mut [LinearRgba16; TILE_SIZE],
) {
    let Some((lx0, ly0, lx1, ly1)) = clip_stack.local_scissor_bounds(tg.ox, tg.oy) else {
        return;
    };
    let clip_mask = clip_stack.active_mask();
    let fast_unclipped = clip_stack.is_full_unclipped() && !knockout;

    match paint_kind {
        DrawPaint16::Solid(src) => {
            exec_solid_draw_u16(
                cmd,
                src,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
            );
        }
        DrawPaint16::Gradient(grad_idx) => {
            let grad = &draw_gradients[grad_idx];
            let direct_write = blend == BlendMode::Src
                || (grad.is_opaque() && blend.overwrites_dst_when_src_opaque());
            exec_span_paint_u16(
                cmd,
                direct_write,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
                span_buf,
                |x, y, out| grad.eval_span_u16(x, y, out),
            );
        }
        DrawPaint16::Image(img_idx) => {
            let img = &draw_images[img_idx];
            let direct_write = blend == BlendMode::Src
                || (img.is_opaque() && blend.overwrites_dst_when_src_opaque());
            exec_span_paint_u16(
                cmd,
                direct_write,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
                span_buf,
                |x, y, out| img.eval_span_u16(x, y, out),
            );
        }
        DrawPaint16::Mesh(mesh_idx) => {
            let mesh = &draw_meshes[mesh_idx];
            let skip_transparent = blend.is_noop_when_src_transparent() && !knockout;
            let mode = if (cmd.flags & TILE_FLAG_CRISP_EDGES) != 0 {
                AntialiasMode::None
            } else {
                AntialiasMode::Analytic
            };
            let has_mesh = if mesh.tile_has_tris(tg.tid) {
                let ms = mesh_scratch_slot.get_or_insert_with(|| Box::new(MeshTileScratch16::new()));
                mesh.rasterize_tile_u16(tg.tx, tg.ty, tg.tw, tg.th, mode, ms);
                !ms.is_empty()
            } else {
                false
            };
            if !has_mesh {
                if skip_transparent {
                    return;
                }
                exec_solid_draw_u16(
                    cmd,
                    LinearRgba16::TRANSPARENT,
                    blend,
                    tg,
                    arena,
                    fast_unclipped,
                    lx0,
                    ly0,
                    lx1,
                    ly1,
                    clip_mask,
                    knockout,
                    dst_buf,
                    backdrop_opt,
                    scratch,
                );
                return;
            }
            let ms = mesh_scratch_slot.as_ref().unwrap();
            match cmd.kind {
                TileCmdKind::Clear | TileCmdKind::SolidTile => {
                    if fast_unclipped {
                        for py in 0..tg.th {
                            let mask = ms.row_mask(py);
                            if mask == 0 && skip_transparent {
                                continue;
                            }
                            let dst_row = &mut dst_buf.row_mut(py)[..tg.tw];
                            for (px, dst) in dst_row.iter_mut().enumerate() {
                                if (mask & (1u32 << px)) != 0 {
                                    *dst = blend_pixel_u16(ms.resolve_pixel(px, py, mode), *dst, blend);
                                } else if !skip_transparent {
                                    *dst = blend_pixel_u16(LinearRgba16::TRANSPARENT, *dst, blend);
                                }
                            }
                        }
                    } else {
                        let eff_blend = if cmd.kind == TileCmdKind::Clear {
                            BlendMode::Src
                        } else {
                            blend
                        };
                        for py in ly0..ly1 {
                            let mask = ms.row_mask(py);
                            if mask == 0 && skip_transparent {
                                continue;
                            }
                            let dst_row = dst_buf.row_mut(py);
                            for px in lx0..lx1 {
                                let cov = match clip_mask {
                                    Some(m) => u8_to_u16_linear(m[py * TILE_SIZE + px]),
                                    None => 65535,
                                };
                                if cov == 0 {
                                    continue;
                                }
                                let b0 = backdrop_opt
                                    .map(|b| b.row(py)[px])
                                    .unwrap_or(LinearRgba16::TRANSPARENT);
                                if (mask & (1u32 << px)) != 0 {
                                    let s = ms.resolve_pixel(px, py, mode);
                                    dst_row[px] = composite_pixel_u16(
                                        s,
                                        dst_row[px],
                                        cov,
                                        eff_blend,
                                        knockout,
                                        b0,
                                    );
                                } else if !skip_transparent {
                                    dst_row[px] = composite_pixel_u16(
                                        LinearRgba16::TRANSPARENT,
                                        dst_row[px],
                                        cov,
                                        eff_blend,
                                        knockout,
                                        b0,
                                    );
                                }
                            }
                        }
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
                    scratch.rasterize_tile_spans(params, arena, |span| match span {
                        CoverageSpan::Solid { y, x0, x1 } => {
                            if !fast_unclipped && (y < ly0 || y >= ly1) {
                                return;
                            }
                            let mask = ms.row_mask(y);
                            if mask == 0 && skip_transparent {
                                return;
                            }
                            let (sx0, sx1) = if fast_unclipped {
                                (x0, x1)
                            } else {
                                (x0.max(lx0), x1.min(lx1))
                            };
                            if sx0 >= sx1 {
                                return;
                            }
                            let dst_row = dst_buf.row_mut(y);
                            if fast_unclipped {
                                for (px, dst) in dst_row.iter_mut().enumerate().take(sx1).skip(sx0) {
                                    if (mask & (1u32 << px)) != 0 {
                                        *dst = blend_pixel_u16(
                                            ms.resolve_pixel(px, y, mode),
                                            *dst,
                                            blend,
                                        );
                                    } else if !skip_transparent {
                                        *dst = blend_pixel_u16(
                                            LinearRgba16::TRANSPARENT,
                                            *dst,
                                            blend,
                                        );
                                    }
                                }
                            } else {
                                for px in sx0..sx1 {
                                    let cov = match clip_mask {
                                        Some(m) => u8_to_u16_linear(m[y * TILE_SIZE + px]),
                                        None => 65535,
                                    };
                                    if cov == 0 {
                                        continue;
                                    }
                                    let b0 = backdrop_opt
                                        .map(|b| b.row(y)[px])
                                        .unwrap_or(LinearRgba16::TRANSPARENT);
                                    if (mask & (1u32 << px)) != 0 {
                                        let s = ms.resolve_pixel(px, y, mode);
                                        dst_row[px] = composite_pixel_u16(
                                            s,
                                            dst_row[px],
                                            cov,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    } else if !skip_transparent {
                                        dst_row[px] = composite_pixel_u16(
                                            LinearRgba16::TRANSPARENT,
                                            dst_row[px],
                                            cov,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    }
                                }
                            }
                        }
                        CoverageSpan::Fractional { y, x0, cov } => {
                            if !fast_unclipped && (y < ly0 || y >= ly1) {
                                return;
                            }
                            let mask = ms.row_mask(y);
                            if mask == 0 && skip_transparent {
                                return;
                            }
                            let dst_row = dst_buf.row_mut(y);
                            if fast_unclipped {
                                for (i, &c) in cov.iter().enumerate() {
                                    let px = x0 + i;
                                    if c == 0 {
                                        continue;
                                    }
                                    if (mask & (1u32 << px)) != 0 {
                                        let s = ms.resolve_pixel(px, y, mode);
                                        dst_row[px] = blend_pixel_cov_u16(s, dst_row[px], c, blend);
                                    } else if !skip_transparent {
                                        dst_row[px] = blend_pixel_cov_u16(
                                            LinearRgba16::TRANSPARENT,
                                            dst_row[px],
                                            c,
                                            blend,
                                        );
                                    }
                                }
                            } else {
                                let sx0 = x0.max(lx0);
                                let sx1 = (x0 + cov.len()).min(lx1);
                                for px in sx0..sx1 {
                                    let c = cov[px - x0];
                                    if c == 0 {
                                        continue;
                                    }
                                    let eff = match clip_mask {
                                        Some(m) => mul_u16(c, u8_to_u16_linear(m[y * TILE_SIZE + px])),
                                        None => c,
                                    };
                                    if eff == 0 {
                                        continue;
                                    }
                                    let b0 = backdrop_opt
                                        .map(|b| b.row(y)[px])
                                        .unwrap_or(LinearRgba16::TRANSPARENT);
                                    if (mask & (1u32 << px)) != 0 {
                                        let s = ms.resolve_pixel(px, y, mode);
                                        dst_row[px] = composite_pixel_u16(
                                            s,
                                            dst_row[px],
                                            eff,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    } else if !skip_transparent {
                                        dst_row[px] = composite_pixel_u16(
                                            LinearRgba16::TRANSPARENT,
                                            dst_row[px],
                                            eff,
                                            blend,
                                            knockout,
                                            b0,
                                        );
                                    }
                                }
                            }
                        }
                    });
                }
                _ => {}
            }
        }
        DrawPaint16::ScenePattern(sp_idx) => {
            let sp = &draw_scene_patterns[sp_idx];
            let skip_transparent = blend.is_noop_when_src_transparent() && !knockout;
            let has_pat = if sp.tile_has_content(tg.tid) {
                let ps = pattern_scratch_slot
                    .get_or_insert_with(|| Box::new(ScenePatternScratch16::new()));
                sp.rasterize_tile_u16(tg.tx, tg.ty, tg.tw, tg.th, ps)
            } else {
                false
            };
            if !has_pat {
                if skip_transparent {
                    return;
                }
                exec_solid_draw_u16(
                    cmd,
                    LinearRgba16::TRANSPARENT,
                    blend,
                    tg,
                    arena,
                    fast_unclipped,
                    lx0,
                    ly0,
                    lx1,
                    ly1,
                    clip_mask,
                    knockout,
                    dst_buf,
                    backdrop_opt,
                    scratch,
                );
                return;
            }
            let pat_buf = pattern_scratch_slot.as_ref().unwrap().pat_buf();
            match cmd.kind {
                TileCmdKind::Clear | TileCmdKind::SolidTile => {
                    if fast_unclipped {
                        for py in 0..tg.th {
                            blend_span_mode_u16(
                                &mut dst_buf.row_mut(py)[..tg.tw],
                                &pat_buf.row(py)[..tg.tw],
                                blend,
                            );
                        }
                    } else {
                        let eff_blend = if cmd.kind == TileCmdKind::Clear {
                            BlendMode::Src
                        } else {
                            blend
                        };
                        for py in ly0..ly1 {
                            let m_row =
                                clip_mask.map(|m| &m[py * TILE_SIZE..py * TILE_SIZE + TILE_SIZE]);
                            let b_row = backdrop_opt.map(|b| b.row(py));
                            composite_src_span_clipped_u16(
                                dst_buf.row_mut(py),
                                b_row,
                                m_row,
                                lx0,
                                &pat_buf.row(py)[lx0..lx1],
                                None,
                                lx0,
                                lx1,
                                eff_blend,
                                knockout,
                            );
                        }
                    }
                }
                TileCmdKind::PathFill => {
                    let params = TileFillParams::from_cmd(cmd, tg.tw, tg.th);
                    if fast_unclipped {
                        scratch.rasterize_tile_spans(params, arena, |span| match span {
                            CoverageSpan::Solid { y, x0, x1 } => {
                                blend_span_mode_u16(
                                    &mut dst_buf.row_mut(y)[x0..x1],
                                    &pat_buf.row(y)[x0..x1],
                                    blend,
                                );
                            }
                            CoverageSpan::Fractional { y, x0, cov } => {
                                let len = cov.len();
                                blend_cov_span_mode_u16(
                                    &mut dst_buf.row_mut(y)[x0..x0 + len],
                                    cov,
                                    &pat_buf.row(y)[x0..x0 + len],
                                    blend,
                                );
                            }
                        });
                    } else {
                        scratch.rasterize_tile_spans(params, arena, |span| match span {
                            CoverageSpan::Solid { y, x0, x1 } => {
                                if y < ly0 || y >= ly1 {
                                    return;
                                }
                                let sx0 = x0.max(lx0);
                                let sx1 = x1.min(lx1);
                                if sx0 < sx1 {
                                    let m_row = clip_mask
                                        .map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                                    let b_row = backdrop_opt.map(|b| b.row(y));
                                    composite_src_span_clipped_u16(
                                        dst_buf.row_mut(y),
                                        b_row,
                                        m_row,
                                        sx0,
                                        &pat_buf.row(y)[sx0..sx1],
                                        None,
                                        sx0,
                                        sx1,
                                        blend,
                                        knockout,
                                    );
                                }
                            }
                            CoverageSpan::Fractional { y, x0, cov } => {
                                if y < ly0 || y >= ly1 {
                                    return;
                                }
                                let sx0 = x0.max(lx0);
                                let sx1 = (x0 + cov.len()).min(lx1);
                                if sx0 < sx1 {
                                    let m_row = clip_mask
                                        .map(|m| &m[y * TILE_SIZE..y * TILE_SIZE + TILE_SIZE]);
                                    let b_row = backdrop_opt.map(|b| b.row(y));
                                    composite_src_span_clipped_u16(
                                        dst_buf.row_mut(y),
                                        b_row,
                                        m_row,
                                        sx0,
                                        &pat_buf.row(y)[sx0..sx1],
                                        Some(&cov[sx0 - x0..sx1 - x0]),
                                        sx0,
                                        sx1,
                                        blend,
                                        knockout,
                                    );
                                }
                            }
                        });
                    }
                }
                _ => {}
            }
        }
        DrawPaint16::LayerSurface(surf_idx, op16) => {
            let surf = &draw_surfaces[surf_idx];
            let direct_write = blend == BlendMode::Src;
            exec_span_paint_u16(
                cmd,
                direct_write,
                blend,
                tg,
                arena,
                fast_unclipped,
                lx0,
                ly0,
                lx1,
                ly1,
                clip_mask,
                knockout,
                dst_buf,
                backdrop_opt,
                scratch,
                span_buf,
                |x, y, out| eval_surface_span_u16(surf, op16, x, y, out),
            );
        }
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
