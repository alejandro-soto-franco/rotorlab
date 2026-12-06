//! Top-level scene orchestration: configuration, frame loop, output sink.
//!
//! The public surface is [`SceneConfig`],
//! [`Output`], [`H264Preset`], and [`Scene`] with `new`, `render`, and
//! `Drop`.

pub mod config;
pub mod descriptor_pool;
pub mod frame_context;
#[allow(clippy::module_inception)]
pub mod scene;

pub use config::{H264Preset, Output, SceneConfig};
pub use descriptor_pool::DescriptorPool;
pub use frame_context::FrameContext;
pub use scene::Scene;
