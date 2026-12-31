//! Bounded scheduling for independent still images, with input-order results.
//! Large still WebP jobs can use separate bounded pools for nested operations.
#[cfg(all(feature = "parallel", feature = "webp", not(target_arch = "wasm32")))]
pub(crate) mod pools;
use crate::{apng, par};

/// The caller can read and release files in groups of this size.
pub const MAX_FILES: usize = 3;
/// Bound compressed data too, including profiles and ancillary chunks.
pub const MAX_BYTES: usize = 12 * 1024 * 1024;

/// Upper bound imposed by the scoring library, including padding for narrow images.
pub const MAX_SCORING_PIXELS: usize = fast_ssim2::MAX_IMAGE_PIXELS;

/// Schedule very large images separately and use bounded CPU scoring buffers.
pub const LARGE_IMAGE_PIXELS: usize = 40_000_000;

/// Accept bounded JPEGs, still WebPs and still PNGs. A failed header check sends the
/// input to the ordinary sequential decoder for its normal diagnostics.
pub fn eligible(input: &[u8]) -> bool {
    input.len() <= MAX_BYTES && still_pixels(input).is_some_and(|n| n <= par::WORKING_PIXELS)
}

/// Estimate working space without decoding. Animations and unrecognized
/// headers return None so a scheduler can run them exclusively.
pub fn still_pixels(input: &[u8]) -> Option<usize> {
    dimensions(input).and_then(pixels).filter(|_| !apng::is_animated(input))
}

/// Canvas dimensions for bounding native requests before decoding. For
/// animated PNGs these are the canvas dimensions, not a sum over frames.
pub fn dimensions(input: &[u8]) -> Option<(usize, usize)> {
    #[cfg(feature = "jpeg")]
    if crate::jpeg::is_jpeg(input) {
        return crate::jpeg::dimensions(input);
    }
    #[cfg(feature = "webp")]
    if crate::webp::is_webp(input) {
        return libwebp::still_dimensions(input);
    }
    if input.len() < 33 || !input.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") {
        return None;
    }
    let w = u32::from_be_bytes(input[16..20].try_into().unwrap()) as usize;
    let h = u32::from_be_bytes(input[20..24].try_into().unwrap()) as usize;
    Some((w, h))
}

fn pixels((w, h): (usize, usize)) -> Option<usize> {
    w.checked_mul(h).filter(|&n| n > 0)
}

/// Process PNG, JPEG or WebP output in input order. Use the ordinary
/// sequential path for oversized inputs, animations and other formats.
pub fn map<T: AsRef<[u8]> + Sync, R: Send>(inputs: &[T], process: impl Fn(&[u8]) -> R + Sync + Send) -> Vec<R> {
    let mut results = Vec::with_capacity(inputs.len());
    for group in inputs.chunks(MAX_FILES) {
        let run = |input: &T| process(input.as_ref());
        if cfg!(feature = "parallel") && group.len() > 1 && group.iter().all(|item| eligible(item.as_ref())) {
            #[cfg(all(feature = "parallel", feature = "webp", not(target_arch = "wasm32")))]
            if let Some(batch) = pools::map(group, &process) {
                results.extend(batch);
                continue;
            }
            results.extend(par::map(group, run));
        } else {
            results.extend(group.iter().map(run));
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{codec, RGBA};
    #[test]
    fn bounded_groups_keep_input_order_and_reject_animations() {
        let mut inputs: Vec<_> = (1..=7).map(|w| codec::encode_rgba(&vec![RGBA::new(1, 2, 3, 255); w], w, 1)).collect();
        assert!(inputs.iter().all(|p| eligible(p)));
        assert_eq!(map(&inputs, |b| b[19]), [1, 2, 3, 4, 5, 6, 7]);
        let mut animated = inputs.pop().unwrap();
        animated.splice(33..33, [0, 0, 0, 8, b'a', b'c', b'T', b'L']);
        assert!(!eligible(&animated));
        inputs[0][16..24].fill(255);
        assert!(!eligible(&inputs[0]));
        assert!(!eligible(b"not a png"));
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn jpeg_headers_must_fit_before_grouping() {
        let jpeg = mozjpeg::encode(&[80; 32 * 16], 32, 16, 1, &Default::default(), None, None).unwrap();
        assert!(eligible(&jpeg));
        assert!(!eligible(&jpeg[..9]));
        assert!(!eligible(&[255, 216, 255]));
        let mut large = jpeg;
        let frame = large.windows(2).position(|pair| pair == [255, 194] || pair == [255, 192]).unwrap();
        large[frame + 5..frame + 9].copy_from_slice(&[0x04, 0x00, 0x04, 0x00]);
        assert!(!eligible(&large));
    }

    #[cfg(feature = "webp")]
    #[test]
    fn still_webp_headers_must_fit_before_grouping() {
        let small = libwebp::encode_lossless(&[255; 32 * 16 * 4], 32, 16, 3).unwrap();
        assert!(eligible(&small));
        assert!(!eligible(&small[..16]));
        let large = libwebp::encode_lossless(&vec![255; 1001 * 1000 * 4], 1001, 1000, 0).unwrap();
        assert!(!eligible(&large));
        let animated = b"RIFF\x16\0\0\0WEBPVP8X\x0a\0\0\0\x02\0\0\0\x10\0\0\x10\0\0";
        assert!(!eligible(animated));
    }
}
