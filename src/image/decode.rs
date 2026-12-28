//! Bounded pixel decoding for the image lab.
//!
//! `inspect` only trusts file signatures and header fields. Every function here
//! runs that preflight first, then allows the `image` crate to decode only the
//! formats compiled into this build (PNG, JPEG, BMP, GIF, WebP) under explicit
//! size limits. Animated GIF/WebP decode as their first frame only.

use std::path::Path;

use anyhow::{bail, Context, Result};
use image::{ImageFormat as DecoderFormat, ImageReader};

use super::inspect::{inspect_image, ImageFormat, ImageLimits, PreflightStatus};

/// Decoded, tightly packed RGB8 pixels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

fn decoder_format(format: ImageFormat) -> Result<DecoderFormat> {
    match format {
        ImageFormat::Png => Ok(DecoderFormat::Png),
        ImageFormat::Jpeg => Ok(DecoderFormat::Jpeg),
        ImageFormat::Bmp => Ok(DecoderFormat::Bmp),
        ImageFormat::Gif => Ok(DecoderFormat::Gif),
        ImageFormat::Webp => Ok(DecoderFormat::WebP),
        other => bail!(
            "IMAGE_DECODER_UNSUPPORTED: preflight recognizes {other:?}, but pixel decoding is only enabled for PNG, JPEG, BMP, GIF and WebP"
        ),
    }
}

/// Decode one image after the bounded header preflight succeeds.
pub fn decode_image(path: &Path, limits: ImageLimits) -> Result<DecodedImage> {
    let inspection = inspect_image(path, limits)?;
    let Some(format) = inspection.format else {
        bail!(
            "IMAGE_PREFLIGHT_FAILED: cannot decode {} ({:?})",
            path.display(),
            inspection.status
        );
    };
    let expected = decoder_format(format)?;
    match inspection.status {
        PreflightStatus::Accepted => {}
        other => bail!(
            "IMAGE_PREFLIGHT_FAILED: {} was not accepted ({other:?}): {}",
            path.display(),
            inspection.warnings.join("; ")
        ),
    }

    let mut reader = ImageReader::open(path)
        .with_context(|| format!("Cannot open image for decoding: {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("Cannot determine image format: {}", path.display()))?;
    let Some(guessed) = reader.format() else {
        bail!(
            "IMAGE_FORMAT_UNSUPPORTED: no decoder matched {}",
            path.display()
        );
    };
    if guessed != expected {
        bail!(
            "IMAGE_HEADER_MISMATCH: preflight signature {expected:?} disagrees with decoder guess {guessed:?}"
        );
    }

    let mut decoder_limits = image::Limits::default();
    decoder_limits.max_image_width = Some(limits.max_width);
    decoder_limits.max_image_height = Some(limits.max_height);
    decoder_limits.max_alloc = Some(limits.max_decoded_bytes.min(512 * 1024 * 1024));

    reader.limits(decoder_limits);
    let dynamic = reader
        .decode()
        .with_context(|| format!("IMAGE_DECODE_FAILED: cannot decode {}", path.display()))?;
    let (width, height) = (dynamic.width(), dynamic.height());
    if Some(width) != inspection.width || Some(height) != inspection.height {
        bail!(
            "IMAGE_HEADER_MISMATCH: preflight dimensions {:?}x{:?} differ from decoded {width}x{height}",
            inspection.width,
            inspection.height
        );
    }
    if width == 0
        || height == 0
        || width > limits.max_width
        || height > limits.max_height
        || u64::from(width) * u64::from(height) > limits.max_pixels
    {
        bail!(
            "IMAGE_DIMENSION_LIMIT: decoded dimensions {width}x{height} exceed configured limits"
        );
    }
    let rgb = dynamic.to_rgb8().into_raw();
    if rgb.len() != width as usize * height as usize * 3 {
        bail!("IMAGE_DECODE_FAILED: unexpected RGB buffer length");
    }
    Ok(DecodedImage { width, height, rgb })
}

/// Decode an image, resize it to `target_size x target_size`, and return
/// grayscale luma features in `[0, 1]` ordered row-major.
pub fn decode_grayscale_features(
    path: &Path,
    limits: ImageLimits,
    target_size: usize,
) -> Result<Vec<f64>> {
    if !(8..=64).contains(&target_size) {
        bail!("image_size must be between 8 and 64 pixels");
    }
    let decoded = decode_image(path, limits)?;
    let image = image::RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb)
        .context("Decoded RGB buffer does not match its dimensions")?;
    let resized;
    let source: &image::RgbImage =
        if decoded.width as usize == target_size && decoded.height as usize == target_size {
            &image
        } else {
            resized = image::imageops::resize(
                &image,
                target_size as u32,
                target_size as u32,
                image::imageops::FilterType::Triangle,
            );
            &resized
        };
    let mut features = Vec::with_capacity(target_size * target_size);
    for pixel in source.pixels() {
        let [r, g, b] = pixel.0;
        let luma = (0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b)) / 255.0;
        features.push(luma);
    }
    Ok(features)
}

/// Decode and resize an image while preserving all three RGB channels.
/// Features are channel-first (all R, then G, then B) and normalized to [0, 1].
pub fn decode_rgb_features(
    path: &Path,
    limits: ImageLimits,
    target_size: usize,
) -> Result<Vec<f64>> {
    if !(8..=64).contains(&target_size) {
        bail!("image_size must be between 8 and 64 pixels");
    }
    let decoded = decode_image(path, limits)?;
    let image = image::RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb)
        .context("Decoded RGB buffer does not match its dimensions")?;
    let resized;
    let source: &image::RgbImage =
        if decoded.width as usize == target_size && decoded.height as usize == target_size {
            &image
        } else {
            resized = image::imageops::resize(
                &image,
                target_size as u32,
                target_size as u32,
                image::imageops::FilterType::Triangle,
            );
            &resized
        };
    let plane = target_size * target_size;
    let mut features = vec![0.0; plane * 3];
    for (index, pixel) in source.pixels().enumerate() {
        features[index] = f64::from(pixel[0]) / 255.0;
        features[plane + index] = f64::from(pixel[1]) / 255.0;
        features[plane * 2 + index] = f64::from(pixel[2]) / 255.0;
    }
    Ok(features)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rejects_non_accepted_and_undecodable_inputs() {
        // Covered with real PNG fixtures in tests/image.rs; keep a cheap
        // preflight error check here so bad paths never reach the decoder.
        let missing = Path::new("definitely-not-a-real-image-file.png");
        let err = decode_image(missing, ImageLimits::default()).unwrap_err();
        assert!(format!("{err:#}").contains("Cannot open image"));
    }

    #[test]
    fn rgb_features_keep_red_green_and_blue_as_separate_channels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("color.png");
        let image = image::RgbImage::from_pixel(8, 8, image::Rgb([255, 64, 0]));
        image.save(&path).unwrap();
        let features = decode_rgb_features(&path, ImageLimits::default(), 8).unwrap();
        assert_eq!(features.len(), 8 * 8 * 3);
        assert!(features[..64]
            .iter()
            .all(|value| (*value - 1.0).abs() < 1e-9));
        assert!(features[64..128]
            .iter()
            .all(|value| (*value - 64.0 / 255.0).abs() < 1e-9));
        assert!(features[128..].iter().all(|value| value.abs() < 1e-9));
    }
}
