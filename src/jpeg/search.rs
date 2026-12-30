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

pub(super) struct Encoder<'a> {
    photo: &'a Photo,
    samples: Vec<u8>,
    icc: Option<&'a [u8]>,
    exif: Option<Vec<u8>>,
}

struct Candidate {
    quality: u32,
    file: Vec<u8>,
    pixels: Vec<RGBA>,
}

impl Candidate {
    fn score(&self, scorer: &Scorer) -> Result<f64, String> {
        scorer.score(&self.pixels).map_err(|e| e.to_string())
    }

    fn finish(self, score: f64) -> Attempt {
        Attempt { quality: self.quality, file: self.file, score }
    }
}

pub(super) struct First {
    qualities: Vec<u32>,
    files: Result<Vec<Candidate>, String>,
}

impl<'a> Encoder<'a> {
    pub fn new(photo: &'a Photo) -> Self {
        let samples = if photo.gray { photo.pixels.iter().map(|p| p.r).collect() } else { photo.pixels.iter().flat_map(|p| [p.r, p.g, p.b]).collect() };
        let icc = photo.icc.as_deref().filter(|icc| !is_srgb(icc));
        let exif = (photo.orientation != 1).then(|| orientation_exif(photo.orientation));
        Self { photo, samples, icc, exif }
    }

    fn encode(&self, quality: u32) -> Result<Candidate, String> {
        let components = if self.photo.gray { 1 } else { 3 };
        let opts = mozjpeg::Options { quality: quality as u8, quant_table: Some(2), full_chroma: false, progressive: true };
        let file = mozjpeg::encode(&self.samples, self.photo.width, self.photo.height, components, &opts, self.icc, self.exif.as_deref())
            .map_err(|e| e.to_string())?;
        let pixels = decode(&file).map_err(|e| e.to_string())?.pixels;
        Ok(Candidate { quality, file, pixels })
    }

    fn candidates(&self, qualities: &[u32]) -> Result<Vec<Candidate>, String> {
        par::map(qualities, |&q| self.encode(q)).into_iter().collect()
    }

    pub fn prepare(&self, device: crate::Device) -> Result<(Scorer, Option<First>), Error> {
        let p = self.photo;
        let reference = || Scorer::on_device(&p.pixels, p.width, p.height, device);
        if !cfg!(feature = "parallel") || p.pixels.len() > par::WORKING_PIXELS {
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
            let files = if let Some(saved) = first.take().filter(|f| f.qualities == qualities) {
                saved.files?
            } else if scorer.scored_pixels() <= par::WORKING_PIXELS {
                let attempts = par::map(qualities, |&q| -> Result<_, String> {
                    let candidate = self.encode(q)?;
                    let score = candidate.score(scorer)?;
                    Ok(candidate.finish(score))
                });
                return Ok(attempts.into_iter().collect::<Result<_, _>>()?);
            } else {
                self.candidates(qualities)?
            };
            let at_once = (SCORED_AT_ONCE / scorer.scored_pixels()).max(1);
            let scores: Vec<_> = files.chunks(at_once).flat_map(|group| par::map(group, |c| c.score(scorer))).collect();
            files.into_iter().zip(scores).map(|(candidate, score)| Ok(candidate.finish(score?))).collect()
        })
    }
}
