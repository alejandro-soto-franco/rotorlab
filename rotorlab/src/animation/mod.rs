//! Animation primitives: timeline, rate functions, stock animations.
//!
//! The module defines the [`Animation`] trait, the [`RateFunc`]
//! easing-curve enum, the [`Timeline`] scheduler and the stock animation set
//! ([`Translate`], [`Rotate`], [`Transform`], [`FadeIn`], [`FadeOut`]).

#[allow(clippy::module_inception)]
pub mod animation;
pub mod fade;
pub mod rate_func;
pub mod timeline;
pub mod transforms;

pub use animation::Animation;
pub use fade::{FadeIn, FadeOut};
pub use rate_func::RateFunc;
pub use timeline::Timeline;
pub use transforms::{Rotate, Transform, Translate};
