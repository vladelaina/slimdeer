//! Lossless WebP candidates always describe the pixels of the final PNG.
use super::{codec, par, Compressed, Error, FAST_LEVELS};
use rgb::ComponentBytes;

pub(super) struct Lossless {
    pub file: Vec<u8>,
    pub level: u8,
    pub score: f64,
}

pub(super) struct Prepared {
    bitmap: codec::Bitmap,
    candidate: Lossless,
}

impl Lossless {
    /// Speculative failure is harmless. The final PNG may even be the
    /// original image or a different, exact palette.
    pub fn prepare(searched: &[u8]) -> Option<Prepared> {
        let bitmap = codec::decode(searched).ok()?;
        let candidate = Self::encode(&bitmap).ok()?;
        Some(Prepared { bitmap, candidate })
    }

    pub fn of(png: &Compressed, prepared: Option<Prepared>) -> Result<Self, Error> {
        let bitmap = codec::decode(&png.png)?;
        let mut lossless = match prepared {
            Some(p) if p.bitmap.width == bitmap.width && p.bitmap.height == bitmap.height && p.bitmap.pixels == bitmap.pixels => p.candidate,
            _ => Self::encode(&bitmap)?,
        };
        lossless.score = if matches!(png.outcome, "hit" | "miss") { png.report.score } else { 100.0 };
        Ok(lossless)
    }

    fn encode(bitmap: &codec::Bitmap) -> Result<Self, Error> {
        let (w, h) = (bitmap.width, bitmap.height);
        let mut lossless = Self { file: Vec::new(), level: 0, score: 100.0 };
        let encode = |&level: &u8| libwebp::encode_lossless(bitmap.pixels.as_bytes(), w, h, level);
        if cfg!(feature = "parallel") && w * h <= par::WORKING_PIXELS {
            // Keep level order on ties, independent of completion order.
            for (level, file) in FAST_LEVELS.into_iter().zip(par::map(&FAST_LEVELS, encode)) {
                lossless.consider(file?, level);
            }
        } else {
            for level in FAST_LEVELS {
                lossless.consider(encode(&level)?, level);
            }
        }
        Ok(lossless)
    }

    pub fn try_level(&mut self, png: &Compressed, w: usize, h: usize, level: u8) -> Result<(), Error> {
        let pixels = codec::decode(&png.png)?.pixels;
        let file = libwebp::encode_lossless(pixels.as_bytes(), w, h, level)?;
        self.consider(file, level);
        Ok(())
    }

    fn consider(&mut self, file: Vec<u8>, level: u8) {
        if self.file.is_empty() || file.len() < self.file.len() {
            (self.file, self.level) = (file, level);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Settings, RGBA};

    #[test]
    fn reuse_depends_on_final_pixels_and_preserves_the_level() {
        let encode = |r| codec::encode_rgba(&vec![RGBA::new(r, 2, 3, 255); 64 * 37], 64, 37);
        let png = crate::compress(&encode(17), &Settings::default()).unwrap();
        let expected = Lossless::of(&png, None).unwrap();
        for early in [&png.png, &encode(42)] {
            let prepared = Lossless::prepare(early).unwrap();
            let actual = Lossless::of(&png, Some(prepared)).unwrap();
            assert_eq!(actual.file, expected.file);
            assert_eq!(actual.level, expected.level);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
        assert!(Lossless::prepare(b"invalid PNG").is_none());
    }
}
