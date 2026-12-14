#![forbid(unsafe_code)]

pub mod clip;
#[cfg(feature = "filters")]
pub mod filter;
pub mod simd;
pub mod strip;

pub use clip::{LayerParams, MaskMode, TileClipStack, TileClipState};
#[cfg(feature = "filters")]
pub use filter::{
    BlurMethod, ColorMatrix, FilterEdgeMode, ImageFilter, TileHaloScratch16, TileHaloScratchF32,
    apply_filter_f32, apply_filter_surface, apply_filter_tiled_f32, apply_filter_tiled_u16,
    apply_filter_u16, filter_tile_with_halo_f32, filter_tile_with_halo_u16,
};
pub use simd::{TileBuffer16, TileBufferF32, surface_uses_f32_pipeline};
pub use strip::{
    AntialiasMode, CoverageSpan, DIFF_LEN, DIFF_STRIDE, STRIP_HEIGHT, STRIPS_PER_TILE,
    TileFillParams, TileRasterScratch, acc_to_cov_u16, cov_u16_to_u8,
};
