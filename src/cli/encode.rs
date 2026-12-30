//! The output formats, and the library's encoder for each.

use std::path::Path;

use super::Error;

pub const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

#[derive(Clone, Copy, PartialEq)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
    Avif,
}

impl Format {
    pub fn detect(input: &[u8]) -> Result<Self, Error> {
        if input.starts_with(PNG_SIGNATURE) {
            return Ok(Self::Png);
        }
        #[cfg(feature = "jpeg")]
        if slimdeer::jpeg::is_jpeg(input) {
            return Ok(Self::Jpeg);
        }
        #[cfg(feature = "webp")]
        if slimdeer::webp::is_webp(input) {
            return Ok(Self::Webp);
        }
        Err("not a PNG, JPEG or still WebP".into())
    }

    pub fn named(name: &str) -> Option<Format> {
        match name.to_ascii_lowercase().as_str() {
            "png" => Some(Format::Png),
            "jpeg" | "jpg" => Some(Format::Jpeg),
            "webp" => Some(Format::Webp),
            "avif" => Some(Format::Avif),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg => "jpg",
            Format::Webp => "webp",
            Format::Avif => "avif",
        }
    }
}

/// The format an output's name says, by its extension.
pub fn named_by(output: Option<&str>) -> Option<Format> {
    Format::named(&Path::new(output?).extension()?.to_string_lossy())
}

/// The file in `format`, its JSON report, and whether it is the input unchanged (nothing smaller
/// kept the quality).
pub fn encode(input: &[u8], source: Format, format: Format, settings: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    match (format, source) {
        (Format::Webp, _) => encode_webp(input, settings),
        (_, Format::Webp) => Err("a WebP input can only be written as WebP".into()),
        (Format::Avif, _) => encode_avif(input, settings),
        (Format::Jpeg, Format::Jpeg) => encode_jpeg(input, settings),
        (Format::Png, Format::Png) => {
            let result = slimdeer::compress(input, settings)?;
            let json = result.json();
            Ok((result.png, json, result.outcome == "original"))
        }
        (Format::Png, _) => Err("a JPEG becomes a JPEG, WebP or AVIF, not a PNG".into()),
        (Format::Jpeg, _) => Err("a PNG becomes a PNG, WebP or AVIF, not a JPEG".into()),
    }
}

#[cfg(feature = "webp")]
fn encode_webp(input: &[u8], settings: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    let result = slimdeer::compress_webp(input, settings)?;
    let json = result.json();
    Ok((result.webp, json, result.mode == "original"))
}

#[cfg(not(feature = "webp"))]
fn encode_webp(_: &[u8], _: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    Err("this slimdeer was built without the webp feature".into())
}

#[cfg(feature = "avif")]
fn encode_avif(input: &[u8], settings: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    let result = slimdeer::compress_avif(input, settings)?;
    let json = result.json();
    Ok((result.avif, json, false))
}

#[cfg(not(feature = "avif"))]
fn encode_avif(_: &[u8], _: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    Err("this slimdeer was built without the avif feature".into())
}

#[cfg(feature = "jpeg")]
fn encode_jpeg(input: &[u8], settings: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    let result = slimdeer::compress_jpeg(input, settings)?;
    let json = result.json();
    Ok((result.jpeg, json, result.outcome == "original"))
}

#[cfg(not(feature = "jpeg"))]
fn encode_jpeg(_: &[u8], _: &slimdeer::Settings) -> Result<(Vec<u8>, String, bool), Error> {
    Err("this slimdeer was built without the jpeg feature".into())
}
