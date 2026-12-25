use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Formats whose signatures and dimensions can be inspected without decoding pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormat {
    Png,
    Jpeg,
    Gif,
    Bmp,
    Webp,
    Tiff,
}

/// Result of the inexpensive, bounded image preflight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreflightStatus {
    /// Signature and dimensions passed configured checks; pixels are not decoded.
    Accepted,
    /// The file is recognized but cannot be fully inspected by this preflight.
    Warning,
    /// The file violates a configured resource limit.
    Rejected,
    /// The signature is recognized but its required header fields are malformed.
    Corrupted,
    /// The file signature is not one of the formats implemented here.
    Unsupported,
}

/// Resource limits applied before any pixel decoder is allowed to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLimits {
    pub max_file_bytes: u64,
    pub max_width: u32,
    pub max_height: u32,
    pub max_pixels: u64,
    /// Conservative RGBA8 pixel-buffer estimate; excludes decoder/model buffers.
    pub max_decoded_bytes: u64,
    pub max_header_bytes: usize,
}

impl Default for ImageLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 64 * 1024 * 1024,
            max_width: 20_000,
            max_height: 20_000,
            max_pixels: 100_000_000,
            max_decoded_bytes: 256 * 1024 * 1024,
            max_header_bytes: 1024 * 1024,
        }
    }
}

impl ImageLimits {
    fn validate(self) -> Result<()> {
        const HARD_MAX_HEADER_BYTES: usize = 4 * 1024 * 1024;
        if self.max_file_bytes == 0
            || self.max_width == 0
            || self.max_height == 0
            || self.max_pixels == 0
            || self.max_decoded_bytes == 0
            || self.max_header_bytes < 32
            || self.max_header_bytes > HARD_MAX_HEADER_BYTES
        {
            bail!("Image limits must be positive; max_header_bytes must be between 32 bytes and 4 MiB");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInspection {
    pub format: Option<ImageFormat>,
    pub byte_size: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub pixel_count: Option<u64>,
    /// Estimated RGBA8 pixel-buffer size, not total process/model memory.
    pub estimated_rgba_bytes: Option<u64>,
    pub sha256: Option<String>,
    pub status: PreflightStatus,
    pub warnings: Vec<String>,
}

/// Per-file result for batch inspection. An I/O error for one path is retained
/// here and does not prevent inspection of subsequent paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageFileResult {
    pub path: PathBuf,
    pub inspection: Option<ImageInspection>,
    pub error: Option<String>,
}

/// Bounded batch result. Inputs after `max_files` are counted, not opened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBatchInspection {
    pub total_inputs: usize,
    pub inspected_count: usize,
    pub skipped_count: usize,
    pub items: Vec<ImageFileResult>,
}

/// Inspect a bounded list of files while isolating errors per file.
pub fn inspect_images<I, P>(
    paths: I,
    limits: ImageLimits,
    max_files: usize,
) -> Result<ImageBatchInspection>
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    limits.validate()?;
    if max_files == 0 {
        bail!("max_files must be greater than zero");
    }

    let mut items = Vec::new();
    let mut total_inputs = 0usize;
    for path in paths {
        total_inputs = total_inputs.saturating_add(1);
        if items.len() >= max_files {
            continue;
        }
        let path = path.as_ref().to_path_buf();
        let item = match inspect_image(&path, limits) {
            Ok(inspection) => ImageFileResult {
                path,
                inspection: Some(inspection),
                error: None,
            },
            Err(error) => ImageFileResult {
                path,
                inspection: None,
                error: Some(format!("{error:#}")),
            },
        };
        items.push(item);
    }

    let inspected_count = items.len();
    Ok(ImageBatchInspection {
        total_inputs,
        inspected_count,
        skipped_count: total_inputs.saturating_sub(inspected_count),
        items,
    })
}

/// Inspect one image without allocating a decoded pixel buffer.
///
/// The file-size limit is checked before reading the header or hashing. Header
/// parsing is bounded by `max_header_bytes`; SHA-256 is streamed in 64 KiB
/// chunks. `Accepted` means preflight passed, not that full decoding succeeded.
pub fn inspect_image(path: &Path, limits: ImageLimits) -> Result<ImageInspection> {
    limits.validate()?;
    let mut file =
        File::open(path).with_context(|| format!("Cannot open image: {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("Cannot read image metadata: {}", path.display()))?;
    if !metadata.is_file() {
        bail!("Image input is not a regular file: {}", path.display());
    }

    let byte_size = metadata.len();
    if byte_size == 0 {
        return Ok(result(
            None,
            byte_size,
            None,
            None,
            None,
            None,
            None,
            PreflightStatus::Corrupted,
            vec!["IMAGE_EMPTY: file contains no bytes".to_string()],
        ));
    }
    if byte_size > limits.max_file_bytes {
        return Ok(result(
            None,
            byte_size,
            None,
            None,
            None,
            None,
            None,
            PreflightStatus::Rejected,
            vec![format!(
                "IMAGE_FILE_SIZE_LIMIT: {byte_size} bytes exceeds {}",
                limits.max_file_bytes
            )],
        ));
    }

    let mut header = Vec::with_capacity(limits.max_header_bytes.min(byte_size as usize));
    file.by_ref()
        .take(limits.max_header_bytes as u64)
        .read_to_end(&mut header)
        .context("Cannot read bounded image header")?;

    let Some(format) = detect_format(&header) else {
        return Ok(result(
            None,
            byte_size,
            None,
            None,
            None,
            None,
            None,
            PreflightStatus::Unsupported,
            vec!["IMAGE_FORMAT_UNSUPPORTED: unknown image signature".to_string()],
        ));
    };

    let dimensions = match read_dimensions(format, &header) {
        Ok(Some(dimensions)) => dimensions,
        Ok(None) => {
            return Ok(result(Some(format), byte_size, None, None, None, None, None,
                PreflightStatus::Warning,
                vec!["IMAGE_DIMENSIONS_UNAVAILABLE: recognized signature but dimensions were not found within the bounded header".to_string()]));
        }
        Err(message) => {
            return Ok(result(
                Some(format),
                byte_size,
                None,
                None,
                None,
                None,
                None,
                PreflightStatus::Corrupted,
                vec![format!("IMAGE_HEADER_CORRUPTED: {message}")],
            ));
        }
    };

    let (width, height) = dimensions;
    if width == 0 || height == 0 {
        return Ok(result(
            Some(format),
            byte_size,
            Some(width),
            Some(height),
            None,
            None,
            None,
            PreflightStatus::Corrupted,
            vec!["IMAGE_DIMENSION_INVALID: width and height must be non-zero".to_string()],
        ));
    }
    let pixel_count = u64::from(width) * u64::from(height);
    let estimated_rgba_bytes = pixel_count.checked_mul(4);
    let mut warnings = Vec::new();
    if width > limits.max_width || height > limits.max_height {
        warnings.push(format!(
            "IMAGE_DIMENSION_LIMIT: {width}x{height} exceeds {}x{}",
            limits.max_width, limits.max_height
        ));
    }
    if pixel_count > limits.max_pixels {
        warnings.push(format!(
            "IMAGE_PIXEL_LIMIT: {pixel_count} pixels exceeds {}",
            limits.max_pixels
        ));
    }
    if estimated_rgba_bytes.map_or(true, |bytes| bytes > limits.max_decoded_bytes) {
        warnings.push(format!(
            "IMAGE_DECODED_MEMORY_LIMIT: estimated RGBA8 buffer {:?} bytes exceeds {} bytes",
            estimated_rgba_bytes, limits.max_decoded_bytes
        ));
    }
    if !warnings.is_empty() {
        return Ok(result(
            Some(format),
            byte_size,
            Some(width),
            Some(height),
            Some(pixel_count),
            estimated_rgba_bytes,
            None,
            PreflightStatus::Rejected,
            warnings,
        ));
    }

    let sha256 = hash_file(&mut file, limits.max_file_bytes)?;
    Ok(result(
        Some(format),
        byte_size,
        Some(width),
        Some(height),
        Some(pixel_count),
        estimated_rgba_bytes,
        Some(sha256),
        PreflightStatus::Accepted,
        warnings,
    ))
}

fn result(
    format: Option<ImageFormat>,
    byte_size: u64,
    width: Option<u32>,
    height: Option<u32>,
    pixel_count: Option<u64>,
    estimated_rgba_bytes: Option<u64>,
    sha256: Option<String>,
    status: PreflightStatus,
    warnings: Vec<String>,
) -> ImageInspection {
    ImageInspection {
        format,
        byte_size,
        width,
        height,
        pixel_count,
        estimated_rgba_bytes,
        sha256,
        status,
        warnings,
    }
}

fn hash_file(file: &mut File, max_bytes: u64) -> Result<String> {
    file.seek(SeekFrom::Start(0))
        .context("Cannot rewind image for hashing")?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    let mut total = 0_u64;
    loop {
        let read = file.read(&mut buffer).context("Cannot hash image file")?;
        if read == 0 {
            break;
        }
        total = total.saturating_add(read as u64);
        if total > max_bytes {
            bail!("IMAGE_FILE_SIZE_CHANGED: file grew beyond the configured limit while being inspected");
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn detect_format(bytes: &[u8]) -> Option<ImageFormat> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(ImageFormat::Png)
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some(ImageFormat::Jpeg)
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some(ImageFormat::Gif)
    } else if bytes.starts_with(b"BM") {
        Some(ImageFormat::Bmp)
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some(ImageFormat::Webp)
    } else if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        Some(ImageFormat::Tiff)
    } else {
        None
    }
}

fn read_dimensions(
    format: ImageFormat,
    bytes: &[u8],
) -> std::result::Result<Option<(u32, u32)>, String> {
    match format {
        ImageFormat::Png => {
            if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
                return Err("PNG IHDR is missing or truncated".into());
            }
            Ok(Some((be_u32(bytes, 16)?, be_u32(bytes, 20)?)))
        }
        ImageFormat::Gif => {
            if bytes.len() < 10 {
                return Err("GIF logical screen descriptor is truncated".into());
            }
            Ok(Some((
                u16::from_le_bytes([bytes[6], bytes[7]]) as u32,
                u16::from_le_bytes([bytes[8], bytes[9]]) as u32,
            )))
        }
        ImageFormat::Bmp => {
            if bytes.len() < 26 {
                return Err("BMP header is truncated".into());
            }
            let dib_size = le_u32(bytes, 14)?;
            if dib_size == 12 {
                if bytes.len() < 22 {
                    return Err("BMP core header is truncated".into());
                }
                Ok(Some((
                    u16::from_le_bytes([bytes[18], bytes[19]]) as u32,
                    u16::from_le_bytes([bytes[20], bytes[21]]) as u32,
                )))
            } else if dib_size >= 40 {
                let width =
                    i32::from_le_bytes(bytes[18..22].try_into().map_err(|_| "BMP width missing")?);
                let height =
                    i32::from_le_bytes(bytes[22..26].try_into().map_err(|_| "BMP height missing")?);
                Ok(Some((width.unsigned_abs(), height.unsigned_abs())))
            } else {
                Err(format!("unsupported BMP DIB header size {dib_size}"))
            }
        }
        ImageFormat::Jpeg => jpeg_dimensions(bytes),
        ImageFormat::Webp => webp_dimensions(bytes),
        ImageFormat::Tiff => tiff_dimensions(bytes),
    }
}

fn jpeg_dimensions(bytes: &[u8]) -> std::result::Result<Option<(u32, u32)>, String> {
    let mut pos = 2usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xff {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xff {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        if matches!(marker, 0x01 | 0xd0..=0xd7) {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err("JPEG segment length is truncated".into());
        }
        let length = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if length < 2 {
            return Err("JPEG segment length is invalid".into());
        }
        let end = pos
            .checked_add(length)
            .ok_or("JPEG segment offset overflow")?;
        if end > bytes.len() {
            return Err("JPEG segment exceeds bounded header".into());
        }
        if matches!(
            marker,
            0xc0 | 0xc1
                | 0xc2
                | 0xc3
                | 0xc5
                | 0xc6
                | 0xc7
                | 0xc9
                | 0xca
                | 0xcb
                | 0xcd
                | 0xce
                | 0xcf
        ) {
            if length < 7 {
                return Err("JPEG frame header is too short".into());
            }
            let height = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]) as u32;
            let width = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]) as u32;
            return Ok(Some((width, height)));
        }
        pos = end;
    }
    Ok(None)
}

fn webp_dimensions(bytes: &[u8]) -> std::result::Result<Option<(u32, u32)>, String> {
    if bytes.len() < 21 {
        return Err("WebP chunk header is truncated".into());
    }
    match &bytes[12..16] {
        b"VP8X" => {
            if bytes.len() < 30 {
                return Err("WebP VP8X header is truncated".into());
            }
            let w = 1
                + u32::from(bytes[24])
                + (u32::from(bytes[25]) << 8)
                + (u32::from(bytes[26]) << 16);
            let h = 1
                + u32::from(bytes[27])
                + (u32::from(bytes[28]) << 8)
                + (u32::from(bytes[29]) << 16);
            Ok(Some((w, h)))
        }
        b"VP8 " => {
            if bytes.len() < 30 || bytes[23..26] != [0x9d, 0x01, 0x2a] {
                return Err("WebP VP8 frame header is invalid or truncated".into());
            }
            let w = u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3fff;
            let h = u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3fff;
            Ok(Some((u32::from(w), u32::from(h))))
        }
        b"VP8L" => {
            if bytes.len() < 25 || bytes[20] != 0x2f {
                return Err("WebP VP8L frame header is invalid or truncated".into());
            }
            let b1 = u32::from(bytes[21]);
            let b2 = u32::from(bytes[22]);
            let b3 = u32::from(bytes[23]);
            let b4 = u32::from(bytes[24]);
            let w = 1 + b1 + ((b2 & 0x3f) << 8);
            let h = 1 + (b2 >> 6) + (b3 << 2) + ((b4 & 0x0f) << 10);
            Ok(Some((w, h)))
        }
        _ => Err("unsupported WebP chunk type".into()),
    }
}

fn tiff_dimensions(bytes: &[u8]) -> std::result::Result<Option<(u32, u32)>, String> {
    let little = if bytes.get(0..2) == Some(&b"II"[..]) {
        true
    } else if bytes.get(0..2) == Some(&b"MM"[..]) {
        false
    } else {
        return Err("TIFF byte order marker is invalid".into());
    };
    if bytes.len() < 8 {
        return Err("TIFF header is truncated".into());
    }
    let magic = read_u16(bytes, 2, little)?;
    if magic != 42 {
        return Err("unsupported TIFF magic/version".into());
    }
    let ifd = read_u32(bytes, 4, little)? as usize;
    let count = read_u16(bytes, ifd, little)? as usize;
    let start = ifd.checked_add(2).ok_or("TIFF IFD offset overflow")?;
    let end = start
        .checked_add(count.checked_mul(12).ok_or("TIFF IFD size overflow")?)
        .ok_or("TIFF IFD end overflow")?;
    if end > bytes.len() {
        return Err("TIFF IFD is outside bounded header".into());
    }
    let mut width = None;
    let mut height = None;
    for index in 0..count {
        let entry = start + index * 12;
        let tag = read_u16(bytes, entry, little)?;
        if tag != 256 && tag != 257 {
            continue;
        }
        let kind = read_u16(bytes, entry + 2, little)?;
        let values = read_u32(bytes, entry + 4, little)?;
        if values == 0 {
            return Err("TIFF dimension tag has zero values".into());
        }
        let value = match kind {
            3 if values == 1 => u32::from(read_u16(bytes, entry + 8, little)?),
            4 if values == 1 => read_u32(bytes, entry + 8, little)?,
            _ => return Err("unsupported TIFF dimension field type/count".into()),
        };
        if tag == 256 {
            width = Some(value);
        } else {
            height = Some(value);
        }
    }
    match (width, height) {
        (Some(w), Some(h)) => Ok(Some((w, h))),
        _ => Err("TIFF width/height tags are missing".into()),
    }
}

fn be_u32(bytes: &[u8], offset: usize) -> std::result::Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or("header field is truncated")?;
    Ok(u32::from_be_bytes(
        slice.try_into().map_err(|_| "invalid 32-bit field")?,
    ))
}
fn le_u32(bytes: &[u8], offset: usize) -> std::result::Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or("header field is truncated")?;
    Ok(u32::from_le_bytes(
        slice.try_into().map_err(|_| "invalid 32-bit field")?,
    ))
}
fn read_u16(bytes: &[u8], offset: usize, little: bool) -> std::result::Result<u16, String> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or("16-bit field is outside header")?;
    let array: [u8; 2] = slice.try_into().map_err(|_| "invalid 16-bit field")?;
    Ok(if little {
        u16::from_le_bytes(array)
    } else {
        u16::from_be_bytes(array)
    })
}
fn read_u32(bytes: &[u8], offset: usize, little: bool) -> std::result::Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or("32-bit field is outside header")?;
    let array: [u8; 4] = slice.try_into().map_err(|_| "invalid 32-bit field")?;
    Ok(if little {
        u32::from_le_bytes(array)
    } else {
        u32::from_be_bytes(array)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_header(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(&13_u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
        bytes.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder; preflight does not validate CRC.
        bytes
    }

    #[test]
    fn png_preflight_checks_dimensions_and_stream_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.png");
        std::fs::write(&path, png_header(32, 16)).unwrap();
        let report = inspect_image(&path, ImageLimits::default()).unwrap();
        assert_eq!(report.format, Some(ImageFormat::Png));
        assert_eq!((report.width, report.height), (Some(32), Some(16)));
        assert_eq!(report.pixel_count, Some(512));
        assert_eq!(report.status, PreflightStatus::Accepted);
        assert_eq!(report.sha256.as_ref().unwrap().len(), 64);
    }

    #[test]
    fn preflight_rejects_pixel_bomb_before_hashing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.png");
        std::fs::write(&path, png_header(10_000, 10_000)).unwrap();
        let limits = ImageLimits {
            max_pixels: 1_000_000,
            ..ImageLimits::default()
        };
        let report = inspect_image(&path, limits).unwrap();
        assert_eq!(report.status, PreflightStatus::Rejected);
        assert!(report.sha256.is_none());
        assert!(report.warnings[0].starts_with("IMAGE_PIXEL_LIMIT"));
    }

    #[test]
    fn unknown_and_truncated_files_are_not_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let unknown = dir.path().join("unknown.bin");
        std::fs::write(&unknown, b"not an image").unwrap();
        assert_eq!(
            inspect_image(&unknown, ImageLimits::default())
                .unwrap()
                .status,
            PreflightStatus::Unsupported
        );

        let truncated = dir.path().join("truncated.png");
        std::fs::write(&truncated, b"\x89PNG\r\n\x1a\n").unwrap();
        assert_eq!(
            inspect_image(&truncated, ImageLimits::default())
                .unwrap()
                .status,
            PreflightStatus::Corrupted
        );
    }

    #[test]
    fn file_size_limit_is_checked_before_reading() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversize.png");
        std::fs::write(&path, png_header(1, 1)).unwrap();
        let limits = ImageLimits {
            max_file_bytes: 8,
            ..ImageLimits::default()
        };
        let report = inspect_image(&path, limits).unwrap();
        assert_eq!(report.status, PreflightStatus::Rejected);
        assert!(report.sha256.is_none());
    }

    #[test]
    fn decoded_memory_limit_is_checked_before_hashing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.png");
        std::fs::write(&path, png_header(100, 100)).unwrap();
        let limits = ImageLimits {
            max_decoded_bytes: 10_000,
            ..ImageLimits::default()
        };
        let report = inspect_image(&path, limits).unwrap();
        assert_eq!(report.estimated_rgba_bytes, Some(40_000));
        assert_eq!(report.status, PreflightStatus::Rejected);
        assert!(report.sha256.is_none());
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.starts_with("IMAGE_DECODED_MEMORY_LIMIT")));
    }

    #[test]
    fn batch_inspection_isolates_missing_file_and_respects_file_cap() {
        let dir = tempfile::tempdir().unwrap();
        let valid = dir.path().join("valid.png");
        let missing = dir.path().join("missing.png");
        let skipped = dir.path().join("skipped.png");
        std::fs::write(&valid, png_header(2, 2)).unwrap();

        let report = inspect_images(
            [valid.clone(), missing.clone(), skipped],
            ImageLimits::default(),
            2,
        )
        .unwrap();
        assert_eq!(report.total_inputs, 3);
        assert_eq!(report.inspected_count, 2);
        assert_eq!(report.skipped_count, 1);
        assert!(report.items[0].inspection.is_some());
        assert!(report.items[0].error.is_none());
        assert!(report.items[1].inspection.is_none());
        assert!(report.items[1]
            .error
            .as_deref()
            .unwrap()
            .contains("Cannot open image"));
    }
}
