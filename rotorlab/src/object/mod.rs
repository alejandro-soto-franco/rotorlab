//! Drawable objects rendered by a [`Scene`](crate::scene::Scene).
//!
//! The module defines the [`Drawable`] trait and the [`Aabb`]
//! bounds type, the drawables [`Point`], [`Line`] and [`Plane`] (a wireframe),
//! the [`Color`] and [`Stroke`] visual-style primitives, and the
//! capability traits ([`Translatable`],
//! [`Rotatable`], [`MotorBacked`], [`HasOpacity`]) used by the stock
//! animation set.

pub mod capability;
pub mod drawable;
pub mod line;
pub mod plane;
pub mod point;
pub mod style;

pub use capability::{HasOpacity, MotorBacked, Rotatable, Translatable};
pub use drawable::{Aabb, Drawable};
pub use line::Line;
pub use plane::Plane;
pub use point::Point;
pub use style::{Color, Stroke};
