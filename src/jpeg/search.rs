//! Prepare the reference and first encodes together. Later small candidates
//! can be scored immediately, with the same ordered quality search.
use super::{decode, is_srgb, orientation_exif, Error, Photo, FIRST_QUALITY, SCORED_AT_ONCE, SLOPE};
use crate::{
    par,
    quality::{self, Tried},
    search::Scorer,
    RGBA,
};

/// One file the search tried.
pub(super) struct Attempt {
    pub quality: u32,
    pub file: Vec<u8>,
    pub score: f64,
}

impl Tried for Attempt {
    const MIN_QUALITY: u32 = 1;

    fn quality(&self) -> u32 {
        self.quality
    }
    fn score(&self) -> f64 {
        self.score
    }
    fn size(&self) -> usize {
        self.file.len()
    }
}

pub(super) struct Encoder {
    width: usize,
    height: usize,
    components: usize,
    samples: Vec<u8>,
    icc: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
}

struct Candidate {
    quality: u32,
    file: Vec<u8>,
    pixels: Vec<RGBA>,
}

impl Candidate {
    fn decode(quality: u32, file: Vec<u8>) -> Result<Self, String> {
        let pixels = decode(&file).map_err(|e| e.to_string())?.pixels;
        Ok(Self { quality, file, pixels })
    }

    fn score(&self, scorer: &Scorer) -> Result<f64, String> {
        scorer.score_opaque(&self.pixels).map_err(|e| e.to_string())
    }

    fn finish(self, score: f64) -> Attempt {
        Attempt { quality: self.quality, file: self.file, score }
    }
}

pub(super) struct First {
    qualities: Vec<u32>,
    files: Result<Vec<Candidate>, String>,
}

impl Encoder {
    pub fn new(photo: Photo) -> (Self, Vec<RGBA>) {
        let Photo { width, height, pixels, gray, icc, orientation } = photo;
        let samples = if gray { pixels.iter().map(|p| p.r).collect() } else { pixels.iter().flat_map(|p| [p.r, p.g, p.b]).collect() };
        let icc = icc.filter(|icc| !is_srgb(icc));
        let exif = (orientation != 1).then(|| orientation_exif(orientation));
        (Self { width, height, components: if gray { 1 } else { 3 }, samples, icc, exif }, pixels)
    }

    fn encode_file(&self, quality: u32) -> Result<Vec<u8>, String> {
        let opts = mozjpeg::Options { quality: quality as u8, quant_table: Some(2), full_chroma: false, progressive: true };
        mozjpeg::encode(&self.samples, self.width, self.height, self.components, &opts, self.icc.as_deref(), self.exif.as_deref()).map_err(|e| e.to_string())
    }

    fn encode(&self, quality: u32) -> Result<Candidate, String> {
        Candidate::decode(quality, self.encode_file(quality)?)
    }

    fn candidates(&self, qualities: &[u32]) -> Result<Vec<Candidate>, String> {
        par::map(qualities, |&q| self.encode(q)).into_iter().collect()
    }

    pub fn prepare(&self, pixels: &[RGBA], device: crate::Device) -> Result<(Scorer, Option<First>), Error> {
        let reference = || Scorer::on_device(pixels, self.width, self.height, device);
        if !par::can_overlap() || pixels.len() > par::WORKING_PIXELS {
            return Ok((reference()?, None));
        }
        let (scorer, first) = par::join(
            || reference().map_err(|e| e.to_string()),
            || {
                let qualities = quality::initial(FIRST_QUALITY);
                let files = self.candidates(&qualities);
                First { qualities, files }
            },
        );
        Ok((scorer?, Some(first)))
    }

    pub fn search(&self, scorer: &Scorer, mut first: Option<First>, target: f64, limit: usize) -> Result<quality::Found<Attempt>, Error> {
        quality::search(target, limit, FIRST_QUALITY, SLOPE, Vec::new(), |qualities| {
            let pixels = scorer.scored_pixels();
            let evaluate = |candidate: Candidate| {
                let score = candidate.score(scorer)?;
                Ok::<_, String>(candidate.finish(score))
            };
            if !par::can_overlap() || pixels > crate::batch::LARGE_IMAGE_PIXELS && !scorer.uses_gpu() {
                return Ok(quality::until_hit(target, qualities.iter().map(|&q| evaluate(self.encode(q)?)))?);
            }
            if pixels > SCORED_AT_ONCE && scorer.uses_gpu() {
                // Only the compressed files overlap. Decoding one at a time
                // avoids retaining three full-resolution RGBA candidates.
                let files = par::map(qualities, |&q| self.encode_file(q));
                return Ok(quality::until_hit(target, qualities.iter().zip(files).map(|(&q, file)| evaluate(Candidate::decode(q, file?)?)))?);
            }
            let files = if let Some(saved) = first.take().filter(|f| f.qualities == qualities) {
                saved.files?
            } else if pixels <= par::WORKING_PIXELS {
                // Keep the encodes parallel, but decode and score in quality
                // order so a hit does not spend time scoring higher settings.
                let files = par::map(qualities, |&q| self.encode_file(q));
                return Ok(quality::until_hit(target, qualities.iter().zip(files).map(|(&q, file)| evaluate(Candidate::decode(q, file?)?)))?);
            } else {
                self.candidates(qualities)?
            };
            if scorer.uses_gpu() || pixels > SCORED_AT_ONCE || pixels <= par::WORKING_PIXELS {
                return Ok(quality::until_hit(target, files.into_iter().map(evaluate))?);
            }
            let at_once = (SCORED_AT_ONCE / pixels).max(1);
            let scores: Vec<_> = files.chunks(at_once).flat_map(|group| par::map(group, |c| c.score(scorer))).collect();
            files.into_iter().zip(scores).map(|(candidate, score)| Ok(candidate.finish(score?))).collect()
        })
    }
}
