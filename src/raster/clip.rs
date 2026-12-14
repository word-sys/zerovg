#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::math::affine::IRect;
use crate::math::arena::{TILE_AREA, TILE_SIZE};
use crate::math::color::{LinearRgba16, LinearRgbaF32, mul_u16, u8_to_u16_linear, u16_to_u8_linear};
use crate::math::float::{clamp_finite_f32, round_ties_even_f32};
use crate::paint::blend::{
    BlendMode, blend_pixel_cov_f32, blend_pixel_cov_u16, blend_pixel_f32, blend_pixel_u16,
    lerp_rgba_f32, lerp_rgba16,
};
use crate::raster::simd::{TileBuffer16, TileBufferF32};

pub const CLIP_AUX_PATH: u16 = 0;
pub const CLIP_AUX_SCISSOR: u16 = 1;
pub const CLIP_AUX_PAINT_MASK: u16 = 2;

pub const TILE_FLAG_MASK_LUMINANCE: u8 = 1 << 3;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MaskMode {
    #[default]
    Alpha = 0,
    Luminance = 1,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerParams {
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub isolated: bool,
    pub knockout: bool,
    #[cfg(feature = "filters")]
    pub filter: Option<crate::raster::filter::ImageFilter>,
}

impl Default for LayerParams {
    #[inline]
    fn default() -> Self {
        Self {
            blend_mode: BlendMode::SrcOver,
            opacity: 1.0,
            isolated: true,
            knockout: false,
            #[cfg(feature = "filters")]
            filter: None,
        }
    }
}

impl LayerParams {
    #[inline]
    pub fn isolated(blend_mode: BlendMode, opacity: f32) -> Self {
        Self {
            blend_mode,
            opacity: clamp_finite_f32(opacity, 0.0, 1.0),
            isolated: true,
            knockout: false,
            #[cfg(feature = "filters")]
            filter: None,
        }
    }

    #[inline]
    pub fn knockout(blend_mode: BlendMode, opacity: f32) -> Self {
        Self {
            blend_mode,
            opacity: clamp_finite_f32(opacity, 0.0, 1.0),
            isolated: true,
            knockout: true,
            #[cfg(feature = "filters")]
            filter: None,
        }
    }

    #[inline]
    pub fn non_isolated(blend_mode: BlendMode, opacity: f32, knockout: bool) -> Self {
        Self {
            blend_mode,
            opacity: clamp_finite_f32(opacity, 0.0, 1.0),
            isolated: false,
            knockout,
            #[cfg(feature = "filters")]
            filter: None,
        }
    }

    #[cfg(feature = "filters")]
    #[inline]
    pub fn with_filter(mut self, filter: crate::raster::filter::ImageFilter) -> Self {
        self.filter = Some(filter);
        self
    }
}

// Exact normalized u8 multiply: round(a * b / 255) for all 256^2 pairs.
#[inline]
pub const fn mul_u8(a: u8, b: u8) -> u8 {
    let t = (a as u32) * (b as u32) + 128;
    ((t + (t >> 8)) >> 8) as u8
}

// Exact BT.709 linear luminance for premultiplied LinearRgba16:
// weights 13933 + 46871 + 4732 = 65536 (0.2126, 0.7152, 0.0722).
#[inline]
pub const fn pixel_mask_u8_from_u16(px: LinearRgba16, mode: MaskMode) -> u8 {
    match mode {
        MaskMode::Alpha => u16_to_u8_linear(px.a),
        MaskMode::Luminance => {
            let lum16 = (((px.r as u32) * 13_933
                + (px.g as u32) * 46_871
                + (px.b as u32) * 4_732
                + 32_768)
                >> 16) as u16;
            u16_to_u8_linear(lum16)
        }
    }
}

#[inline]
pub fn pixel_mask_u8_from_f32(px: LinearRgbaF32, mode: MaskMode) -> u8 {
    let v = match mode {
        MaskMode::Alpha => clamp_finite_f32(px.a, 0.0, 1.0),
        MaskMode::Luminance => {
            clamp_finite_f32(0.2126 * px.r + 0.7152 * px.g + 0.0722 * px.b, 0.0, 1.0)
        }
    };
    round_ties_even_f32(v * 255.0) as u8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileClipState {
    Full,
    Empty,
    Mask(u32),
}

#[derive(Debug, Clone, Copy)]
struct ClipFrame {
    scissor: IRect,
    state: TileClipState,
    owned_mask: bool,
}

/// Reusable per-tile clip stack holding an axis-aligned integer scissor and pooled 1 KB masks.
/// Zero steady-state allocations once warmed up.
#[derive(Debug, Default)]
pub struct TileClipStack {
    frames: Vec<ClipFrame>,
    masks: Vec<[u8; TILE_AREA]>,
    active_masks: usize,
    tile_rect: IRect,
}

impl TileClipStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self, ox: usize, oy: usize, tw: usize, th: usize) {
        self.frames.clear();
        self.active_masks = 0;
        let rect = IRect::new(ox as i32, oy as i32, (ox + tw) as i32, (oy + th) as i32);
        self.tile_rect = rect;
        self.frames.push(ClipFrame {
            scissor: rect,
            state: TileClipState::Full,
            owned_mask: false,
        });
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.frames.len().saturating_sub(1)
    }

    #[inline]
    pub fn state(&self) -> TileClipState {
        self.frames
            .last()
            .map(|f| f.state)
            .unwrap_or(TileClipState::Full)
    }

    #[inline]
    pub fn scissor(&self) -> IRect {
        self.frames
            .last()
            .map(|f| f.scissor)
            .unwrap_or(self.tile_rect)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self.state(), TileClipState::Empty) || self.scissor().is_empty()
    }

    #[inline]
    pub fn is_full_unclipped(&self) -> bool {
        matches!(self.state(), TileClipState::Full) && self.scissor() == self.tile_rect
    }

    #[inline]
    pub fn active_mask(&self) -> Option<&[u8; TILE_AREA]> {
        match self.state() {
            TileClipState::Mask(slot) => Some(&self.masks[slot as usize]),
            _ => None,
        }
    }

    #[inline]
    pub fn local_scissor_bounds(&self, ox: usize, oy: usize) -> Option<(usize, usize, usize, usize)> {
        if self.is_empty() {
            return None;
        }
        let sc = self.scissor();
        let lx0 = (sc.min_x - (ox as i32)).max(0) as usize;
        let ly0 = (sc.min_y - (oy as i32)).max(0) as usize;
        let lx1 = (sc.max_x - (ox as i32)).clamp(0, TILE_SIZE as i32) as usize;
        let ly1 = (sc.max_y - (oy as i32)).clamp(0, TILE_SIZE as i32) as usize;
        if lx0 >= lx1 || ly0 >= ly1 {
            None
        } else {
            Some((lx0, ly0, lx1, ly1))
        }
    }

    #[inline]
    fn alloc_mask_slot(&mut self) -> usize {
        let slot = self.active_masks;
        if slot == self.masks.len() {
            self.masks.push([0u8; TILE_AREA]);
        }
        self.active_masks += 1;
        slot
    }

    /// Pushes an integer-aligned scissor clip (zero 1 KB mask allocated).
    pub fn push_scissor(&mut self, rect: IRect) {
        let cur = *self.frames.last().expect("TileClipStack not reset");
        let next_sc = cur.scissor.intersect(rect);
        let next_state = if next_sc.is_empty() {
            TileClipState::Empty
        } else {
            cur.state
        };
        self.frames.push(ClipFrame {
            scissor: next_sc,
            state: next_state,
            owned_mask: false,
        });
    }

    /// Pushes a trivially empty clip (e.g. tile outside clip path).
    pub fn push_empty(&mut self) {
        self.frames.push(ClipFrame {
            scissor: IRect::EMPTY,
            state: TileClipState::Empty,
            owned_mask: false,
        });
    }

    /// Pushes a trivially full clip (e.g. tile strictly inside clip path; inherits parent state).
    pub fn push_inherit(&mut self) {
        let cur = *self.frames.last().expect("TileClipStack not reset");
        self.frames.push(ClipFrame {
            scissor: cur.scissor,
            state: cur.state,
            owned_mask: false,
        });
    }

    /// Starts an unmasked clip scope for a pushed layer while keeping parent scissor/empty culling,
    /// ensuring parent clip masks are applied once at `pop_layer` without double-clipping.
    pub fn push_layer_scope(&mut self) {
        let cur = *self.frames.last().expect("TileClipStack not reset");
        if matches!(cur.state, TileClipState::Empty) || cur.scissor.is_empty() {
            self.push_empty();
        } else {
            self.frames.push(ClipFrame {
                scissor: cur.scissor,
                state: TileClipState::Full,
                owned_mask: false,
            });
        }
    }

    /// Pushes a `32×32` `u8` coverage mask, multiplying it into the parent mask.
    /// Automatically collapses all-zero masks to `Empty` and all-`0xFF` masks to `Full`.
    pub fn push_mask_u8(&mut self, src_mask: &[u8; TILE_AREA], tw: usize, th: usize) {
        let cur = *self.frames.last().expect("TileClipStack not reset");
        if matches!(cur.state, TileClipState::Empty) || cur.scissor.is_empty() {
            self.push_empty();
            return;
        }

        let slot = self.alloc_mask_slot();
        let mut all_zero = true;
        let mut all_ff = true;

        match cur.state {
            TileClipState::Full => {
                let dst = &mut self.masks[slot];
                for py in 0..th {
                    let off = py * TILE_SIZE;
                    for px in 0..tw {
                        let v = src_mask[off + px];
                        dst[off + px] = v;
                        if v != 0 {
                            all_zero = false;
                        }
                        if v != 255 {
                            all_ff = false;
                        }
                    }
                }
            }
            TileClipState::Mask(parent_slot) => {
                let parent_idx = parent_slot as usize;
                for py in 0..th {
                    let off = py * TILE_SIZE;
                    for px in 0..tw {
                        let idx = off + px;
                        let p = self.masks[parent_idx][idx];
                        let v = mul_u8(p, src_mask[idx]);
                        self.masks[slot][idx] = v;
                        if v != 0 {
                            all_zero = false;
                        }
                        if v != 255 {
                            all_ff = false;
                        }
                    }
                }
            }
            TileClipState::Empty => unreachable!(),
        }

        if all_zero {
            self.active_masks -= 1;
            self.frames.push(ClipFrame {
                scissor: IRect::EMPTY,
                state: TileClipState::Empty,
                owned_mask: false,
            });
        } else if all_ff {
            self.active_masks -= 1;
            self.frames.push(ClipFrame {
                scissor: cur.scissor,
                state: TileClipState::Full,
                owned_mask: false,
            });
        } else {
            self.frames.push(ClipFrame {
                scissor: cur.scissor,
                state: TileClipState::Mask(slot as u32),
                owned_mask: true,
            });
        }
    }

    pub fn push_mask_from_u16_buf(
        &mut self,
        buf: &TileBuffer16,
        mode: MaskMode,
        tw: usize,
        th: usize,
    ) {
        let mut tmp = [0u8; TILE_AREA];
        for py in 0..th {
            let row = buf.row(py);
            let off = py * TILE_SIZE;
            for px in 0..tw {
                tmp[off + px] = pixel_mask_u8_from_u16(row[px], mode);
            }
        }
        self.push_mask_u8(&tmp, tw, th);
    }

    pub fn push_mask_from_f32_buf(
        &mut self,
        buf: &TileBufferF32,
        mode: MaskMode,
        tw: usize,
        th: usize,
    ) {
        let mut tmp = [0u8; TILE_AREA];
        for py in 0..th {
            let row = buf.row(py);
            let off = py * TILE_SIZE;
            for px in 0..tw {
                tmp[off + px] = pixel_mask_u8_from_f32(row[px], mode);
            }
        }
        self.push_mask_u8(&tmp, tw, th);
    }

    pub fn pop(&mut self) {
        if self.frames.len() <= 1 {
            return;
        }
        if let Some(frame) = self.frames.pop()
            && frame.owned_mask
        {
            self.active_masks = self.active_masks.saturating_sub(1);
        }
    }

    pub fn truncate_to(&mut self, target_depth: usize) {
        while self.depth() > target_depth {
            self.pop();
        }
    }
}

// --- Per-Tile Transparency Group Layer Stack (Isolated, Non-Isolated, PDF 1.7 Knockout, Mask Layers) ---

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerSpec {
    pub params: LayerParams,
    pub mask_mode: Option<MaskMode>,
}

#[derive(Debug, Clone, Copy)]
struct LayerFrame {
    spec: LayerSpec,
    buf_idx: usize,
    backdrop_idx: Option<usize>,
    saved_clip_depth: usize,
}

/// Reusable per-tile `u16` layer stack (`8 KB` per active layer buffer, 0 steady-state allocs).
pub(crate) struct TileLayerStack16 {
    buffers: Vec<TileBuffer16>,
    active_bufs: usize,
    frames: Vec<LayerFrame>,
}

impl Default for TileLayerStack16 {
    fn default() -> Self {
        Self::new()
    }
}

impl TileLayerStack16 {
    pub fn new() -> Self {
        Self {
            buffers: Vec::new(),
            active_bufs: 0,
            frames: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.active_bufs = 0;
        self.frames.clear();
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn is_knockout(&self) -> bool {
        self.frames.last().is_some_and(|f| f.spec.params.knockout)
    }

    #[inline]
    pub fn is_top_mask_layer(&self) -> bool {
        self.frames.last().is_some_and(|f| f.spec.mask_mode.is_some())
    }

    #[inline]
    fn alloc_buf(&mut self) -> usize {
        let idx = self.active_bufs;
        if idx == self.buffers.len() {
            self.buffers.push(TileBuffer16::new());
        }
        self.active_bufs += 1;
        idx
    }

    pub fn push(
        &mut self,
        spec: LayerSpec,
        base_buf: &TileBuffer16,
        tw: usize,
        th: usize,
        saved_clip_depth: usize,
    ) {
        let parent_idx = self.frames.last().map(|f| f.buf_idx);
        let isolated = spec.params.isolated || spec.mask_mode.is_some();

        let (buf_idx, backdrop_idx) = if isolated {
            let idx = self.alloc_buf();
            self.buffers[idx].clear_rect(tw, th, LinearRgba16::TRANSPARENT);
            (idx, None)
        } else {
            // Non-isolated group copies parent into both working buffer and saved initial backdrop B_0.
            let b0_idx = self.alloc_buf();
            let work_idx = self.alloc_buf();
            for py in 0..th {
                let row_copy = match parent_idx {
                    Some(pidx) => *self.buffers[pidx].row(py).first_chunk::<TILE_SIZE>().unwrap(),
                    None => *base_buf.row(py).first_chunk::<TILE_SIZE>().unwrap(),
                };
                self.buffers[b0_idx].row_mut(py)[..tw].copy_from_slice(&row_copy[..tw]);
                self.buffers[work_idx].row_mut(py)[..tw].copy_from_slice(&row_copy[..tw]);
            }
            (work_idx, Some(b0_idx))
        };

        self.frames.push(LayerFrame {
            spec,
            buf_idx,
            backdrop_idx,
            saved_clip_depth,
        });
    }

    #[inline]
    pub fn current_and_backdrop_mut<'a>(
        &'a mut self,
        base_buf: &'a mut TileBuffer16,
    ) -> (&'a mut TileBuffer16, Option<&'a TileBuffer16>) {
        let Some(frame) = self.frames.last() else {
            return (base_buf, None);
        };
        let work_idx = frame.buf_idx;
        if frame.spec.params.knockout
            && let Some(b0_idx) = frame.backdrop_idx
        {
            // b0_idx < work_idx always by allocation order in push()
            let (left, right) = self.buffers.split_at_mut(work_idx);
            return (&mut right[0], Some(&left[b0_idx]));
        }
        (&mut self.buffers[work_idx], None)
    }

    pub fn pop(
        &mut self,
        base_buf: &mut TileBuffer16,
        clip_stack: &mut TileClipStack,
        ox: usize,
        oy: usize,
        tw: usize,
        th: usize,
    ) {
        let Some(frame) = self.frames.pop() else {
            return;
        };
        // Restore clip stack to the state active right before PushLayer
        clip_stack.truncate_to(frame.saved_clip_depth);

        if let Some(mask_mode) = frame.spec.mask_mode {
            // Convert mask layer contents to a 1 KB tile clip mask and push onto clip_stack!
            clip_stack.push_mask_from_u16_buf(&self.buffers[frame.buf_idx], mask_mode, tw, th);
            self.active_bufs = frame.backdrop_idx.unwrap_or(frame.buf_idx);
            return;
        }

        #[cfg(feature = "filters")]
        if let Some(crate::raster::filter::ImageFilter::ColorMatrix(cm)) = frame.spec.params.filter {
            cm.apply_tile_u16(&mut self.buffers[frame.buf_idx], tw, th);
        }

        let opacity = clamp_finite_f32(frame.spec.params.opacity, 0.0, 1.0);
        let opacity_u16 = round_ties_even_f32(opacity * 65535.0) as u16;
        let blend = frame.spec.params.blend_mode;
        let isolated = frame.spec.params.isolated;

        let parent_buf_idx = self.frames.last().map(|f| f.buf_idx);
        let parent_knockout = self.frames.last().is_some_and(|f| f.spec.params.knockout);
        let parent_b0_idx = if parent_knockout {
            self.frames.last().and_then(|f| f.backdrop_idx)
        } else {
            None
        };

        if let Some((lx0, ly0, lx1, ly1)) = clip_stack.local_scissor_bounds(ox, oy) {
            let clip_mask = clip_stack.active_mask();
            let layer_idx = frame.buf_idx;

            for py in ly0..ly1 {
                let row_off = py * TILE_SIZE;
                for px in lx0..lx1 {
                    let clip_cov = match clip_mask {
                        Some(m) => u8_to_u16_linear(m[row_off + px]),
                        None => 65535,
                    };
                    if clip_cov == 0 {
                        continue;
                    }
                    let src = self.buffers[layer_idx].row(py)[px];
                    let dst = match parent_buf_idx {
                        Some(pidx) => self.buffers[pidx].row(py)[px],
                        None => base_buf.row(py)[px],
                    };
                    let out = if isolated {
                        let s = if opacity_u16 == 65535 {
                            src
                        } else {
                            src.scale_coverage(opacity_u16)
                        };
                        if parent_knockout {
                            let b0 = parent_b0_idx
                                .map(|bidx| self.buffers[bidx].row(py)[px])
                                .unwrap_or(LinearRgba16::TRANSPARENT);
                            let ct = blend_pixel_u16(s, b0, blend);
                            lerp_rgba16(dst, ct, clip_cov)
                        } else {
                            blend_pixel_cov_u16(s, dst, clip_cov, blend)
                        }
                    } else {
                        let eff = mul_u16(opacity_u16, clip_cov);
                        lerp_rgba16(dst, src, eff)
                    };
                    match parent_buf_idx {
                        Some(pidx) => self.buffers[pidx].row_mut(py)[px] = out,
                        None => base_buf.row_mut(py)[px] = out,
                    }
                }
            }
        }

        self.active_bufs = frame.backdrop_idx.unwrap_or(frame.buf_idx);
    }
}

/// Reusable per-tile `f32` HDR layer stack (`16 KB` per active layer buffer, 0 steady-state allocs).
pub(crate) struct TileLayerStackF32 {
    buffers: Vec<TileBufferF32>,
    active_bufs: usize,
    frames: Vec<LayerFrame>,
}

impl Default for TileLayerStackF32 {
    fn default() -> Self {
        Self::new()
    }
}

impl TileLayerStackF32 {
    pub fn new() -> Self {
        Self {
            buffers: Vec::new(),
            active_bufs: 0,
            frames: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.active_bufs = 0;
        self.frames.clear();
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn is_knockout(&self) -> bool {
        self.frames.last().is_some_and(|f| f.spec.params.knockout)
    }

    #[inline]
    pub fn is_top_mask_layer(&self) -> bool {
        self.frames.last().is_some_and(|f| f.spec.mask_mode.is_some())
    }

    #[inline]
    fn alloc_buf(&mut self) -> usize {
        let idx = self.active_bufs;
        if idx == self.buffers.len() {
            self.buffers.push(TileBufferF32::new());
        }
        self.active_bufs += 1;
        idx
    }

    pub fn push(
        &mut self,
        spec: LayerSpec,
        base_buf: &TileBufferF32,
        tw: usize,
        th: usize,
        saved_clip_depth: usize,
    ) {
        let parent_idx = self.frames.last().map(|f| f.buf_idx);
        let isolated = spec.params.isolated || spec.mask_mode.is_some();

        let (buf_idx, backdrop_idx) = if isolated {
            let idx = self.alloc_buf();
            self.buffers[idx].clear_rect(tw, th, LinearRgbaF32::TRANSPARENT);
            (idx, None)
        } else {
            let b0_idx = self.alloc_buf();
            let work_idx = self.alloc_buf();
            for py in 0..th {
                let row_copy = match parent_idx {
                    Some(pidx) => *self.buffers[pidx].row(py).first_chunk::<TILE_SIZE>().unwrap(),
                    None => *base_buf.row(py).first_chunk::<TILE_SIZE>().unwrap(),
                };
                self.buffers[b0_idx].row_mut(py)[..tw].copy_from_slice(&row_copy[..tw]);
                self.buffers[work_idx].row_mut(py)[..tw].copy_from_slice(&row_copy[..tw]);
            }
            (work_idx, Some(b0_idx))
        };

        self.frames.push(LayerFrame {
            spec,
            buf_idx,
            backdrop_idx,
            saved_clip_depth,
        });
    }

    #[inline]
    pub fn current_and_backdrop_mut<'a>(
        &'a mut self,
        base_buf: &'a mut TileBufferF32,
    ) -> (&'a mut TileBufferF32, Option<&'a TileBufferF32>) {
        let Some(frame) = self.frames.last() else {
            return (base_buf, None);
        };
        let work_idx = frame.buf_idx;
        if frame.spec.params.knockout
            && let Some(b0_idx) = frame.backdrop_idx
        {
            let (left, right) = self.buffers.split_at_mut(work_idx);
            return (&mut right[0], Some(&left[b0_idx]));
        }
        (&mut self.buffers[work_idx], None)
    }

    pub fn pop(
        &mut self,
        base_buf: &mut TileBufferF32,
        clip_stack: &mut TileClipStack,
        ox: usize,
        oy: usize,
        tw: usize,
        th: usize,
    ) {
        let Some(frame) = self.frames.pop() else {
            return;
        };
        clip_stack.truncate_to(frame.saved_clip_depth);

        if let Some(mask_mode) = frame.spec.mask_mode {
            clip_stack.push_mask_from_f32_buf(&self.buffers[frame.buf_idx], mask_mode, tw, th);
            self.active_bufs = frame.backdrop_idx.unwrap_or(frame.buf_idx);
            return;
        }

        #[cfg(feature = "filters")]
        if let Some(crate::raster::filter::ImageFilter::ColorMatrix(cm)) = frame.spec.params.filter {
            cm.apply_tile_f32(&mut self.buffers[frame.buf_idx], tw, th);
        }

        const INV65535: f32 = 1.0 / 65535.0;
        let opacity = clamp_finite_f32(frame.spec.params.opacity, 0.0, 1.0);
        let blend = frame.spec.params.blend_mode;
        let isolated = frame.spec.params.isolated;

        let parent_buf_idx = self.frames.last().map(|f| f.buf_idx);
        let parent_knockout = self.frames.last().is_some_and(|f| f.spec.params.knockout);
        let parent_b0_idx = if parent_knockout {
            self.frames.last().and_then(|f| f.backdrop_idx)
        } else {
            None
        };

        if let Some((lx0, ly0, lx1, ly1)) = clip_stack.local_scissor_bounds(ox, oy) {
            let clip_mask = clip_stack.active_mask();
            let layer_idx = frame.buf_idx;

            for py in ly0..ly1 {
                let row_off = py * TILE_SIZE;
                for px in lx0..lx1 {
                    let clip_cov = match clip_mask {
                        Some(m) => u8_to_u16_linear(m[row_off + px]),
                        None => 65535,
                    };
                    if clip_cov == 0 {
                        continue;
                    }
                    let src = self.buffers[layer_idx].row(py)[px];
                    let dst = match parent_buf_idx {
                        Some(pidx) => self.buffers[pidx].row(py)[px],
                        None => base_buf.row(py)[px],
                    };
                    let out = if isolated {
                        let s = if opacity >= 1.0 {
                            src
                        } else {
                            LinearRgbaF32::new(
                                src.r * opacity,
                                src.g * opacity,
                                src.b * opacity,
                                src.a * opacity,
                            )
                        };
                        if parent_knockout {
                            let b0 = parent_b0_idx
                                .map(|bidx| self.buffers[bidx].row(py)[px])
                                .unwrap_or(LinearRgbaF32::TRANSPARENT);
                            let ct = blend_pixel_f32(s, b0, blend);
                            lerp_rgba_f32(dst, ct, (clip_cov as f32) * INV65535)
                        } else {
                            blend_pixel_cov_f32(s, dst, clip_cov, blend)
                        }
                    } else {
                        let eff = opacity * ((clip_cov as f32) * INV65535);
                        lerp_rgba_f32(dst, src, eff)
                    };
                    match parent_buf_idx {
                        Some(pidx) => self.buffers[pidx].row_mut(py)[px] = out,
                        None => base_buf.row_mut(py)[px] = out,
                    }
                }
            }
        }

        self.active_bufs = frame.backdrop_idx.unwrap_or(frame.buf_idx);
    }
}

// --- Unified Clipped & Knockout Pixel/Span Compositing Helpers ---

#[inline]
pub fn composite_pixel_u16(
    src: LinearRgba16,
    dst: LinearRgba16,
    cov: u16,
    blend: BlendMode,
    knockout: bool,
    backdrop: LinearRgba16,
) -> LinearRgba16 {
    if cov == 0 || blend == BlendMode::Dst {
        return dst;
    }
    if knockout {
        let ct = blend_pixel_u16(src, backdrop, blend);
        lerp_rgba16(dst, ct, cov)
    } else {
        blend_pixel_cov_u16(src, dst, cov, blend)
    }
}

#[inline]
pub fn composite_pixel_f32(
    src: LinearRgbaF32,
    dst: LinearRgbaF32,
    cov: u16,
    blend: BlendMode,
    knockout: bool,
    backdrop: LinearRgbaF32,
) -> LinearRgbaF32 {
    if cov == 0 || blend == BlendMode::Dst {
        return dst;
    }
    if knockout {
        const INV65535: f32 = 1.0 / 65535.0;
        let ct = blend_pixel_f32(src, backdrop, blend);
        lerp_rgba_f32(dst, ct, (cov as f32) * INV65535)
    } else {
        blend_pixel_cov_f32(src, dst, cov, blend)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn composite_solid_span_clipped_u16(
    dst_row: &mut [LinearRgba16],
    backdrop_row: Option<&[LinearRgba16]>,
    clip_mask_row: Option<&[u8]>,
    x0: usize,
    x1: usize,
    src: LinearRgba16,
    blend: BlendMode,
    knockout: bool,
) {
    for px in x0..x1 {
        let cov = match clip_mask_row {
            Some(m) => u8_to_u16_linear(m[px]),
            None => 65535,
        };
        if cov == 0 {
            continue;
        }
        let b0 = backdrop_row
            .map(|r| r[px])
            .unwrap_or(LinearRgba16::TRANSPARENT);
        dst_row[px] = composite_pixel_u16(src, dst_row[px], cov, blend, knockout, b0);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn composite_cov_span_clipped_u16(
    dst_row: &mut [LinearRgba16],
    backdrop_row: Option<&[LinearRgba16]>,
    clip_mask_row: Option<&[u8]>,
    x0: usize,
    cov_slice: &[u16],
    lx0: usize,
    lx1: usize,
    src: LinearRgba16,
    blend: BlendMode,
    knockout: bool,
) {
    let start = lx0.max(x0);
    let end = lx1.min(x0 + cov_slice.len());
    for px in start..end {
        let c = cov_slice[px - x0];
        if c == 0 {
            continue;
        }
        let eff = match clip_mask_row {
            Some(m) => mul_u16(c, u8_to_u16_linear(m[px])),
            None => c,
        };
        if eff == 0 {
            continue;
        }
        let b0 = backdrop_row
            .map(|r| r[px])
            .unwrap_or(LinearRgba16::TRANSPARENT);
        dst_row[px] = composite_pixel_u16(src, dst_row[px], eff, blend, knockout, b0);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn composite_src_span_clipped_u16(
    dst_row: &mut [LinearRgba16],
    backdrop_row: Option<&[LinearRgba16]>,
    clip_mask_row: Option<&[u8]>,
    x0: usize,
    src_slice: &[LinearRgba16],
    cov_slice: Option<&[u16]>,
    lx0: usize,
    lx1: usize,
    blend: BlendMode,
    knockout: bool,
) {
    let start = lx0.max(x0);
    let end = lx1.min(x0 + src_slice.len());
    for px in start..end {
        let i = px - x0;
        let path_c = cov_slice.map(|cs| cs[i]).unwrap_or(65535);
        if path_c == 0 {
            continue;
        }
        let eff = match clip_mask_row {
            Some(m) => mul_u16(path_c, u8_to_u16_linear(m[px])),
            None => path_c,
        };
        if eff == 0 {
            continue;
        }
        let b0 = backdrop_row
            .map(|r| r[px])
            .unwrap_or(LinearRgba16::TRANSPARENT);
        dst_row[px] = composite_pixel_u16(src_slice[i], dst_row[px], eff, blend, knockout, b0);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn composite_solid_span_clipped_f32(
    dst_row: &mut [LinearRgbaF32],
    backdrop_row: Option<&[LinearRgbaF32]>,
    clip_mask_row: Option<&[u8]>,
    x0: usize,
    x1: usize,
    src: LinearRgbaF32,
    blend: BlendMode,
    knockout: bool,
) {
    for px in x0..x1 {
        let cov = match clip_mask_row {
            Some(m) => u8_to_u16_linear(m[px]),
            None => 65535,
        };
        if cov == 0 {
            continue;
        }
        let b0 = backdrop_row
            .map(|r| r[px])
            .unwrap_or(LinearRgbaF32::TRANSPARENT);
        dst_row[px] = composite_pixel_f32(src, dst_row[px], cov, blend, knockout, b0);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn composite_cov_span_clipped_f32(
    dst_row: &mut [LinearRgbaF32],
    backdrop_row: Option<&[LinearRgbaF32]>,
    clip_mask_row: Option<&[u8]>,
    x0: usize,
    cov_slice: &[u16],
    lx0: usize,
    lx1: usize,
    src: LinearRgbaF32,
    blend: BlendMode,
    knockout: bool,
) {
    let start = lx0.max(x0);
    let end = lx1.min(x0 + cov_slice.len());
    for px in start..end {
        let c = cov_slice[px - x0];
        if c == 0 {
            continue;
        }
        let eff = match clip_mask_row {
            Some(m) => mul_u16(c, u8_to_u16_linear(m[px])),
            None => c,
        };
        if eff == 0 {
            continue;
        }
        let b0 = backdrop_row
            .map(|r| r[px])
            .unwrap_or(LinearRgbaF32::TRANSPARENT);
        dst_row[px] = composite_pixel_f32(src, dst_row[px], eff, blend, knockout, b0);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn composite_src_span_clipped_f32(
    dst_row: &mut [LinearRgbaF32],
    backdrop_row: Option<&[LinearRgbaF32]>,
    clip_mask_row: Option<&[u8]>,
    x0: usize,
    src_slice: &[LinearRgbaF32],
    cov_slice: Option<&[u16]>,
    lx0: usize,
    lx1: usize,
    blend: BlendMode,
    knockout: bool,
) {
    let start = lx0.max(x0);
    let end = lx1.min(x0 + src_slice.len());
    for px in start..end {
        let i = px - x0;
        let path_c = cov_slice.map(|cs| cs[i]).unwrap_or(65535);
        if path_c == 0 {
            continue;
        }
        let eff = match clip_mask_row {
            Some(m) => mul_u16(path_c, u8_to_u16_linear(m[px])),
            None => path_c,
        };
        if eff == 0 {
            continue;
        }
        let b0 = backdrop_row
            .map(|r| r[px])
            .unwrap_or(LinearRgbaF32::TRANSPARENT);
        dst_row[px] = composite_pixel_f32(src_slice[i], dst_row[px], eff, blend, knockout, b0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{FillRule, Path, PathBuilder};
    use crate::math::affine::{Point, Rect};
    use crate::math::color::{Color, ColorSpace};
    use crate::math::dither::DitherMode;
    use crate::math::float::abs_f32;
    use crate::paint::gradient::{ColorStop, LinearGradient};
    use crate::scene::Context;
    use crate::surface::{PixelFormat, Surface};

    fn circle_path(cx: f32, cy: f32, r: f32) -> Path {
        let mut pb = PathBuilder::new();
        pb.push_circle(cx, cy, r);
        pb.finish()
    }

    fn px_rgba8(surf: &Surface, x: u32, y: u32) -> [u8; 4] {
        let row = surf.row(y).unwrap();
        let off = (x as usize) * 4;
        [row[off], row[off + 1], row[off + 2], row[off + 3]]
    }

    #[test]
    fn scissor_fast_path_zero_mask_alloc_and_save_reset_restore() {
        // Verify TileClipStack allocates 0 masks for integer scissor clips
        let mut stack = TileClipStack::new();
        stack.reset(0, 0, 32, 32);
        assert_eq!(stack.state(), TileClipState::Full);
        assert!(stack.is_full_unclipped());

        stack.push_scissor(IRect::new(4, 6, 28, 26));
        assert_eq!(stack.state(), TileClipState::Full);
        assert_eq!(stack.active_mask(), None);
        assert!(!stack.is_full_unclipped());
        assert_eq!(stack.local_scissor_bounds(0, 0), Some((4, 6, 28, 26)));

        stack.push_scissor(IRect::new(30, 0, 40, 32));
        assert!(stack.is_empty());
        assert_eq!(stack.state(), TileClipState::Empty);
        stack.pop();
        assert_eq!(stack.local_scissor_bounds(0, 0), Some((4, 6, 28, 26)));
        stack.pop();
        assert!(stack.is_full_unclipped());

        // End-to-end Context integer scissor + save/reset_clip/restore
        let mut surf = Surface::new_rgba8(96, 96).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);

            ctx.clip_rect(Rect::from_xywh(10.0, 12.0, 60.0, 56.0));
            ctx.set_paint(Color::RED);
            ctx.paint();

            // save -> reset_clip -> paint a blue corner outside scissor -> restore -> green inside scissor
            ctx.save();
            ctx.reset_clip();
            ctx.set_paint(Color::BLUE);
            ctx.rectangle(0.0, 0.0, 8.0, 8.0);
            ctx.fill_current();
            ctx.restore();

            // After restore, the original scissor [10..70, 12..68] must be active again!
            ctx.set_paint(Color::GREEN);
            ctx.rectangle(0.0, 0.0, 96.0, 20.0);
            ctx.fill_current();
        }

        // Corner (2, 2) was painted blue while reset_clip was active, NOT overwritten by green after restore
        assert_eq!(px_rgba8(&surf, 2, 2), [0, 0, 255, 255]);
        // Outside scissor (9, 15) and (70, 15) untouched black
        assert_eq!(px_rgba8(&surf, 9, 15), [0, 0, 0, 255]);
        assert_eq!(px_rgba8(&surf, 70, 15), [0, 0, 0, 255]);
        assert_eq!(px_rgba8(&surf, 30, 11), [0, 0, 0, 255]);
        assert_eq!(px_rgba8(&surf, 30, 68), [0, 0, 0, 255]);
        // Inside scissor and y < 20 -> green
        assert_eq!(px_rgba8(&surf, 10, 12), [0, 255, 0, 255]);
        assert_eq!(px_rgba8(&surf, 69, 19), [0, 255, 0, 255]);
        // Inside scissor and y >= 20 -> red
        assert_eq!(px_rgba8(&surf, 10, 20), [255, 0, 0, 255]);
        assert_eq!(px_rgba8(&surf, 69, 67), [255, 0, 0, 255]);
    }

    #[test]
    fn nested_5_deep_curved_clip_paths_and_mid_clip_flush() {
        // 5 overlapping circles arranged symmetrically around (48, 48) crossing 32px tile boundaries
        let circles = [
            (48.0f32, 36.0f32, 26.0f32),
            (60.0, 44.0, 26.0),
            (55.0, 58.0, 26.0),
            (41.0, 58.0, 26.0),
            (36.0, 44.0, 26.0),
        ];

        let mut surf = Surface::new_rgba8(96, 96).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);

            ctx.save();
            for &(cx, cy, r) in &circles {
                let p = circle_path(cx, cy, r);
                ctx.clip(&p, FillRule::NonZero);
            }
            // Explicit flush mid-clip must preserve all 5 active clips
            ctx.flush();

            ctx.set_paint(Color::RED);
            ctx.paint();
            ctx.restore();
        }

        let mut interior_count = 0usize;
        let mut aa_boundary_count = 0usize;
        let mut outside_checked = 0usize;
        for y in 0..96u32 {
            for x in 0..96u32 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let mut min_margin = f32::INFINITY;
                for &(cx, cy, r) in &circles {
                    let dx = px - cx;
                    let dy = py - cy;
                    let d = crate::math::float::sqrt_f32(dx * dx + dy * dy);
                    let margin = r - d;
                    if margin < min_margin {
                        min_margin = margin;
                    }
                }
                let p = px_rgba8(&surf, x, y);
                if min_margin > 1.5 {
                    assert_eq!(p, [255, 0, 0, 255], "interior ({x},{y}) expected pure red");
                    interior_count += 1;
                } else if min_margin < -1.5 {
                    assert_eq!(p, [0, 0, 0, 255], "outside ({x},{y}) leaked through 5-deep clip");
                    outside_checked += 1;
                } else if p[0] > 0 && p[0] < 255 {
                    aa_boundary_count += 1;
                }
            }
        }
        assert!(interior_count > 300, "interior_count={interior_count}");
        assert!(aa_boundary_count > 30, "aa_boundary_count={aa_boundary_count}");
        assert!(outside_checked > 5000);

        // Also test Cairo clip_preserve() + fill_current()
        let mut s2 = Surface::new_rgba8(64, 64).unwrap();
        {
            let mut ctx = Context::new(&mut s2);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.arc(32.0, 32.0, 16.0, 0.0, core::f32::consts::TAU);
            ctx.close_path();
            ctx.clip_preserve();
            ctx.set_paint(Color::GREEN);
            ctx.fill_current();
        }
        assert_eq!(px_rgba8(&s2, 32, 32), [0, 255, 0, 255]);
        assert_eq!(px_rgba8(&s2, 4, 4), [0, 0, 0, 255]);
    }

    #[test]
    fn disjoint_clips_produce_zero_output() {
        let mut surf = Surface::new_rgba8(96, 96).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::from_rgb(0.2, 0.3, 0.4));

            // Disjoint integer scissors
            ctx.save();
            ctx.clip_rect(Rect::from_xywh(4.0, 4.0, 20.0, 20.0));
            ctx.clip_rect(Rect::from_xywh(40.0, 40.0, 20.0, 20.0));
            ctx.set_paint(Color::RED);
            ctx.paint();
            ctx.restore();

            // Disjoint curved clip paths
            ctx.save();
            ctx.clip(&circle_path(20.0, 20.0, 12.0), FillRule::NonZero);
            ctx.clip(&circle_path(70.0, 70.0, 12.0), FillRule::NonZero);
            ctx.set_paint(Color::GREEN);
            ctx.paint();
            ctx.restore();
        }

        let expected = px_rgba8(&surf, 0, 0);
        for y in 0..96u32 {
            for x in 0..96u32 {
                assert_eq!(px_rgba8(&surf, x, y), expected, "disjoint clip leaked at ({x},{y})");
            }
        }
    }

    #[test]
    fn alpha_and_bt709_luminance_masks() {
        // 1. Horizontal alpha gradient mask via ctx.mask()
        let mut surf = Surface::new_rgba8(64, 32).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);

            let mask_grad = LinearGradient::new(Point::new(0.0, 0.0), Point::new(64.0, 0.0))
                .with_stops(&[
                    ColorStop::new(0.0, Color::new(1.0, 1.0, 1.0, 0.0)),
                    ColorStop::new(1.0, Color::new(1.0, 1.0, 1.0, 1.0)),
                ]);
            ctx.set_paint(Color::WHITE);
            ctx.mask(mask_grad);
        }
        let left_lin = surf.pixel_at_f32(0, 16).unwrap().r;
        let mid_lin = surf.pixel_at_f32(32, 16).unwrap().r;
        let right_lin = surf.pixel_at_f32(63, 16).unwrap().r;
        assert!(abs_f32(left_lin - (0.5 / 64.0)) < 0.005, "left_lin={left_lin}");
        assert!(abs_f32(mid_lin - (32.5 / 64.0)) < 0.008, "mid_lin={mid_lin}");
        assert!(abs_f32(right_lin - (63.5 / 64.0)) < 0.005, "right_lin={right_lin}");
        for x in 1..64u32 {
            assert!(
                px_rgba8(&surf, x, 16)[0] >= px_rgba8(&surf, x - 1, 16)[0],
                "non-monotonic alpha mask at x={x}"
            );
        }

        // 2. BT.709 luminance mask via begin_mask_layer(MaskMode::Luminance)
        let mut lum_surf =
            Surface::try_new(96, 32, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut lum_surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::TRANSPARENT);

            ctx.begin_mask_layer(MaskMode::Luminance);
            // Left third: pure red (Y = 0.2126)
            ctx.set_paint(Color::RED);
            ctx.rectangle(0.0, 0.0, 32.0, 32.0);
            ctx.fill_current();
            // Middle third: pure green (Y = 0.7152)
            ctx.set_paint(Color::GREEN);
            ctx.rectangle(32.0, 0.0, 32.0, 32.0);
            ctx.fill_current();
            // Right third: pure blue (Y = 0.0722)
            ctx.set_paint(Color::BLUE);
            ctx.rectangle(64.0, 0.0, 32.0, 32.0);
            ctx.fill_current();
            ctx.finish_mask_layer();

            ctx.set_paint(Color::WHITE);
            ctx.paint();
            ctx.pop_mask();
        }
        let r_lum = lum_surf.pixel_at_f32(16, 16).unwrap().a;
        let g_lum = lum_surf.pixel_at_f32(48, 16).unwrap().a;
        let b_lum = lum_surf.pixel_at_f32(80, 16).unwrap().a;
        assert!(abs_f32(r_lum - 0.2126) < 0.005, "red lum={r_lum}");
        assert!(abs_f32(g_lum - 0.7152) < 0.005, "green lum={g_lum}");
        assert!(abs_f32(b_lum - 0.0722) < 0.005, "blue lum={b_lum}");
    }

    #[test]
    fn isolated_group_half_opacity_no_internal_seam_and_no_double_clipping() {
        let c_red = circle_path(36.0, 48.0, 24.0);
        let c_blue = circle_path(56.0, 48.0, 24.0);

        let mut surf =
            Surface::try_new(96, 96, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::WHITE);

            ctx.push_layer(LayerParams::isolated(BlendMode::SrcOver, 0.5));
            ctx.fill_with_paint(&c_red, FillRule::NonZero, Color::RED);
            ctx.fill_with_paint(&c_blue, FillRule::NonZero, Color::BLUE);
            ctx.pop_layer();
        }

        // Left-only red: 50% red over white => (1.0, 0.5, 0.5, 1.0)
        let left = surf.pixel_at_f32(22, 48).unwrap();
        assert!(abs_f32(left.r - 1.0) < 0.002 && abs_f32(left.g - 0.5) < 0.002 && abs_f32(left.b - 0.5) < 0.002, "left={left:?}");

        // Right-only blue: 50% blue over white => (0.5, 0.5, 1.0, 1.0)
        let right = surf.pixel_at_f32(70, 48).unwrap();
        assert!(abs_f32(right.r - 0.5) < 0.002 && abs_f32(right.g - 0.5) < 0.002 && abs_f32(right.b - 1.0) < 0.002, "right={right:?}");

        // Overlap at (46, 48): MUST be 100% identical to right-only blue (ZERO red bleed!)
        let overlap = surf.pixel_at_f32(46, 48).unwrap();
        assert_eq!(surf.pixel_at(46, 48), surf.pixel_at(70, 48), "overlap={overlap:?} vs right={right:?}");

        // Verify clip + isolated layer (push_layer_clipped) has ZERO double-clipping and cleans up clip on pop_layer!
        let clip_c = circle_path(48.0, 48.0, 26.0);
        let mut s_direct = Surface::new_rgba8(96, 96).unwrap();
        {
            let mut ctx = Context::new(&mut s_direct);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.save();
            ctx.clip(&clip_c, FillRule::NonZero);
            ctx.set_paint(Color::RED);
            ctx.paint();
            ctx.restore();
            // Draw after clip restored to confirm pop_layer also pops clip
            ctx.set_paint(Color::GREEN);
            ctx.rectangle(2.0, 2.0, 8.0, 8.0);
            ctx.fill_current();
        }
        let mut s_layered = Surface::new_rgba8(96, 96).unwrap();
        {
            let mut ctx = Context::new(&mut s_layered);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::BLACK);
            ctx.push_layer_clipped(LayerParams::isolated(BlendMode::SrcOver, 1.0), &clip_c, FillRule::NonZero);
            ctx.set_paint(Color::RED);
            ctx.paint();
            ctx.pop_layer();
            ctx.set_paint(Color::GREEN);
            ctx.rectangle(2.0, 2.0, 8.0, 8.0);
            ctx.fill_current();
        }
        assert_eq!(s_direct.data(), s_layered.data(), "double-clipping or leaked clip detected!");
    }

    #[test]
    fn pdf17_knockout_groups_isolated_and_non_isolated() {
        let c_red = circle_path(36.0, 48.0, 24.0);
        let c_blue = circle_path(56.0, 48.0, 24.0);

        // 1. Isolated Knockout group: two 50%-alpha circles over white
        let mut s_knockout =
            Surface::try_new(96, 96, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_knockout);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::WHITE);

            ctx.push_layer(LayerParams::knockout(BlendMode::SrcOver, 1.0));
            ctx.fill_with_paint(&c_red, FillRule::NonZero, Color::new(1.0, 0.0, 0.0, 0.5));
            ctx.fill_with_paint(&c_blue, FillRule::NonZero, Color::new(0.0, 0.0, 1.0, 0.5));
            ctx.pop_layer();
        }

        // Reference: ONLY the top 50%-alpha blue circle over white
        let mut s_blue_only =
            Surface::try_new(96, 96, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_blue_only);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::WHITE);
            ctx.fill_with_paint(&c_blue, FillRule::NonZero, Color::new(0.0, 0.0, 1.0, 0.5));
        }

        // Overlap interior (46, 48): bottom red is completely knocked out -> bit-exact match to blue-only!
        assert_eq!(
            s_knockout.pixel_at(46, 48),
            s_blue_only.pixel_at(46, 48),
            "knockout overlap mismatch: got {:?}, expected {:?}",
            s_knockout.pixel_at_f32(46, 48),
            s_blue_only.pixel_at_f32(46, 48),
        );
        // Red-only interior (22, 48): 50% red over white
        let red_only = s_knockout.pixel_at_f32(22, 48).unwrap();
        assert!(
            abs_f32(red_only.r - 1.0) < 0.002
                && abs_f32(red_only.g - 0.5) < 0.002
                && abs_f32(red_only.b - 0.5) < 0.002,
            "red_only={red_only:?}"
        );

        // 2. Non-Isolated Knockout group: top circle blends with Multiply against page backdrop B_0,
        // NOT against the bottom sibling circle!
        let mut s_non_iso =
            Surface::try_new(96, 96, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut s_non_iso);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::from_rgb(0.8, 0.8, 0.8)); // linear gray backdrop

            ctx.push_layer(LayerParams::non_isolated(BlendMode::SrcOver, 1.0, true));
            // Bottom sibling: opaque red (would kill green/blue if top blended against it!)
            ctx.set_blend_mode(BlendMode::SrcOver);
            ctx.fill_with_paint(&c_red, FillRule::NonZero, Color::RED);
            // Top sibling: Multiply with cyan (0, 1, 1) -> against B_0 (0.8, 0.8, 0.8) gives (0, 0.8, 0.8),
            // whereas against red (1, 0, 0) it would have given (0, 0, 0) black!
            ctx.set_blend_mode(BlendMode::Multiply);
            ctx.fill_with_paint(&c_blue, FillRule::NonZero, Color::from_rgb(0.0, 1.0, 1.0));
            ctx.pop_layer();
        }
        // Overlap at (46, 48) must match right-only blue at (70, 48) = Multiply(cyan, B_0) = (0, g0, b0)
        let ov_ni = s_non_iso.pixel_at_f32(46, 48).unwrap();
        let rt_ni = s_non_iso.pixel_at_f32(70, 48).unwrap();
        assert_eq!(s_non_iso.pixel_at(46, 48), s_non_iso.pixel_at(70, 48), "ov={ov_ni:?} rt={rt_ni:?}");
        assert!(ov_ni.r < 0.01 && ov_ni.g > 0.5 && ov_ni.b > 0.5, "ov_ni={ov_ni:?}");
    }

    #[test]
    fn cairo_push_group_pop_group_translated_nested_and_clipped() {
        let mut surf =
            Surface::try_new(96, 96, PixelFormat::Rgba16Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::WHITE);

            // pop_group without push_group must error
            assert!(ctx.pop_group().is_err());

            // Parent clip + translated CTM before push_group
            ctx.clip_rect(Rect::from_xywh(16.0, 16.0, 64.0, 64.0));
            ctx.translate(16.0, 16.0);

            ctx.push_group().unwrap();
            // Nested push_group inside push_group
            ctx.push_group().unwrap();
            ctx.set_paint(Color::RED);
            ctx.rectangle(0.0, 0.0, 40.0, 40.0);
            ctx.fill_current();
            ctx.set_paint(Color::BLUE);
            ctx.rectangle(20.0, 0.0, 40.0, 40.0);
            ctx.fill_current();
            ctx.pop_group_to_source().unwrap();
            ctx.paint();
            ctx.pop_group_to_source().unwrap();

            // Composite group at 50% opacity through the preserved parent clip [16..80, 16..80]
            ctx.paint_with_alpha(0.5);
        }

        // Outside parent clip (8, 8): untouched white
        let out = surf.pixel_at_f32(8, 8).unwrap();
        assert!(abs_f32(out.r - 1.0) < 0.002 && abs_f32(out.g - 1.0) < 0.002 && abs_f32(out.b - 1.0) < 0.002);

        // Inside clip, device (24, 24) = user (8, 8) -> 50% red over white
        let p_red = surf.pixel_at_f32(24, 24).unwrap();
        assert!(
            abs_f32(p_red.r - 1.0) < 0.003
                && abs_f32(p_red.g - 0.5) < 0.003
                && abs_f32(p_red.b - 0.5) < 0.003,
            "p_red={p_red:?}"
        );

        // Inside clip, overlap device (44, 24) = user (28, 8) -> 50% blue over white (isolated group!)
        let p_ov = surf.pixel_at_f32(44, 24).unwrap();
        assert!(
            abs_f32(p_ov.r - 0.5) < 0.003
                && abs_f32(p_ov.g - 0.5) < 0.003
                && abs_f32(p_ov.b - 1.0) < 0.003,
            "p_ov={p_ov:?}"
        );
    }

    #[test]
    fn f32_hdr_pipeline_clips_masks_layers_knockout_and_groups() {
        let c_red = circle_path(36.0, 48.0, 24.0);
        let c_blue = circle_path(56.0, 48.0, 24.0);

        let mut surf =
            Surface::try_new(96, 96, PixelFormat::RgbaF32Linear, ColorSpace::LinearSrgb).unwrap();
        {
            let mut ctx = Context::new(&mut surf);
            ctx.set_dither_mode(DitherMode::None);
            ctx.clear(Color::WHITE);

            // Clipped knockout group on f32 pipeline
            ctx.save();
            ctx.clip_rect(Rect::from_xywh(12.0, 12.0, 72.0, 72.0));
            ctx.push_layer(LayerParams::knockout(BlendMode::SrcOver, 1.0));
            ctx.fill_with_paint(&c_red, FillRule::NonZero, Color::new(1.0, 0.0, 0.0, 0.5));
            ctx.fill_with_paint(&c_blue, FillRule::NonZero, Color::new(0.0, 0.0, 1.0, 0.5));
            ctx.pop_layer();
            ctx.restore();

            // Clipped BlendMode::Clear on top-left corner before masked push_group
            ctx.save();
            ctx.clip_rect(Rect::from_xywh(0.0, 0.0, 12.0, 12.0));
            ctx.set_blend_mode(BlendMode::Clear);
            ctx.paint();
            ctx.restore();

            // Cairo push_group on f32 pipeline
            ctx.push_group().unwrap();
            ctx.set_paint(Color::GREEN);
            ctx.rectangle(0.0, 0.0, 10.0, 10.0);
            ctx.fill_current();
            ctx.pop_group_to_source().unwrap();
            ctx.push_mask(Color::RED, MaskMode::Luminance);
            ctx.paint();
            ctx.pop_mask();
        }

        // Knockout overlap at (46, 48): 50% blue over white
        let ov = surf.pixel_at_f32(46, 48).unwrap();
        assert!(
            abs_f32(ov.r - 0.5) < 1e-4 && abs_f32(ov.g - 0.5) < 1e-4 && abs_f32(ov.b - 1.0) < 1e-4,
            "f32 knockout overlap={ov:?}"
        );

        // Top-left (4, 4): green from push_group masked by red luminance (0.2126) over transparent
        let corner = surf.pixel_at_f32(4, 4).unwrap();
        assert!(
            abs_f32(corner.r) < 1e-4
                && abs_f32(corner.g - 0.2126) < 0.005
                && abs_f32(corner.a - 0.2126) < 0.005,
            "f32 push_group + lum mask corner={corner:?}"
        );
    }
}
