#![forbid(unsafe_code)]

pub mod blend;
pub mod gradient;
pub mod mesh;
pub mod pattern;

use crate::math::color::Color;

pub use blend::BlendMode;
pub use gradient::{
    ColorStop, ConicGradient, GRADIENT_RAMP_LEN, GradientRamp, InterpolationSpace, LinearGradient,
    RadialGradient, SpreadMode,
};
pub use mesh::{MAX_MESH_SUBDIVS, MeshGradient, MeshPatch, MeshPatchBuilder};
pub use pattern::{ExtendMode, FilterMode, Image, ImagePattern, PatternOp, PatternScene, ScenePattern};

#[derive(Debug, Clone, PartialEq)]
pub enum Paint {
    Solid(Color),
    LinearGradient(LinearGradient),
    RadialGradient(RadialGradient),
    ConicGradient(ConicGradient),
    MeshGradient(MeshGradient),
    ImagePattern(ImagePattern),
    ScenePattern(ScenePattern),
}

impl Default for Paint {
    fn default() -> Self {
        Self::Solid(Color::BLACK)
    }
}

impl Paint {
    pub fn bake(&mut self) {
        match self {
            Self::Solid(_) => {}
            Self::LinearGradient(g) => g.bake(),
            Self::RadialGradient(g) => g.bake(),
            Self::ConicGradient(g) => g.bake(),
            Self::MeshGradient(_) => {}
            Self::ImagePattern(_) => {}
            Self::ScenePattern(_) => {}
        }
    }
}

impl From<Color> for Paint {
    #[inline]
    fn from(color: Color) -> Self {
        Self::Solid(color)
    }
}

impl From<LinearGradient> for Paint {
    #[inline]
    fn from(grad: LinearGradient) -> Self {
        Self::LinearGradient(grad)
    }
}

impl From<RadialGradient> for Paint {
    #[inline]
    fn from(grad: RadialGradient) -> Self {
        Self::RadialGradient(grad)
    }
}

impl From<ConicGradient> for Paint {
    #[inline]
    fn from(grad: ConicGradient) -> Self {
        Self::ConicGradient(grad)
    }
}

impl From<MeshGradient> for Paint {
    #[inline]
    fn from(mesh: MeshGradient) -> Self {
        Self::MeshGradient(mesh)
    }
}

impl From<ImagePattern> for Paint {
    #[inline]
    fn from(pat: ImagePattern) -> Self {
        Self::ImagePattern(pat)
    }
}

impl From<Image> for Paint {
    #[inline]
    fn from(image: Image) -> Self {
        Self::ImagePattern(ImagePattern::new(image))
    }
}

impl From<ScenePattern> for Paint {
    #[inline]
    fn from(pat: ScenePattern) -> Self {
        Self::ScenePattern(pat)
    }
}
