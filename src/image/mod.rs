//! Safe image intake primitives.
//!
//! This module deliberately performs a bounded header preflight only. It does
//! not decode pixels, apply EXIF orientation, or claim that an image is fully
//! valid. A successful preflight is a gate for a future decoder adapter.

mod inspect;

pub use inspect::{
    inspect_image, inspect_images, ImageBatchInspection, ImageFileResult, ImageFormat,
    ImageInspection, ImageLimits, PreflightStatus,
};
