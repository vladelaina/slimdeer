//! Distinct requested qualities can produce identical libaom options. Each
//! search owns one cache for one source and one setting (depth, speed, screen).
use super::{linear_quantizer, Attempt, Error, Setting, Source, IQ_QUANTIZER};
use crate::par;

#[derive(PartialEq, Eq, Debug)]
struct Key {
    color: u8,
    alpha: Option<u8>,
    lossless: bool,
}

impl Key {
    fn new(quality: u32, alpha: bool) -> Self {
        Self { color: IQ_QUANTIZER[quality as usize], alpha: alpha.then(|| linear_quantizer(quality)), lossless: quality == 100 }
    }
}

pub(super) struct Attempts<'a> {
    source: &'a Source,
    setting: Setting,
    saved: Vec<(Key, Attempt)>,
    remaining: usize,
    first: bool,
}

impl<'a> Attempts<'a> {
    pub(super) fn new(source: &'a Source, setting: Setting) -> Self {
        Self { source, setting, saved: Vec::new(), remaining: 8 * 1024 * 1024, first: true }
    }

    pub(super) fn round(&mut self, qualities: &[u32]) -> Result<Vec<Attempt>, Error> {
        if self.source.w * self.source.h > par::WORKING_PIXELS {
            return self.source.attempts(self.setting, qualities);
        }
        let key = |q| Key::new(q, self.source.alpha10.is_some());
        let mut missing = Vec::new();
        for &q in qualities {
            if !self.saved.iter().any(|(k, _)| *k == key(q)) && !missing.iter().any(|&old| key(old) == key(q)) {
                missing.push(q);
            }
        }
        // Only the first speed-8 scout on 0.5–1 MP images uses this schedule.
        // Deduplication, final encoding and the small-image settings are unchanged.
        let scout = std::mem::take(&mut self.first) && self.setting == super::SEARCH;
        let fresh = if cfg!(feature = "parallel") && scout && missing.len() > 1 && self.source.scorer.scored_pixels() <= par::WORKING_PIXELS {
            self.source.scout(&missing)?
        } else {
            self.source.attempts(self.setting, &missing)?
        };
        // Reconstruct the requested order and quality labels before the search
        // updates its bounds, tie breaks, trial count or slope estimate.
        let output = qualities
            .iter()
            .map(|&q| {
                let mut a = self
                    .saved
                    .iter()
                    .find(|(k, _)| *k == key(q))
                    .map(|(_, a)| a)
                    .or_else(|| fresh.iter().find(|a| key(a.quality) == key(q)))
                    .expect("each quantizer was cached or encoded")
                    .clone();
                a.quality = q;
                a
            })
            .collect();
        for a in fresh {
            if a.file.len() <= self.remaining {
                self.remaining -= a.file.len();
                self.saved.push((key(a.quality), a));
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_color_quantizers_can_have_distinct_alpha_settings() {
        assert_eq!(Key::new(0, false), Key::new(1, false));
        assert_ne!(Key::new(0, true), Key::new(1, true));
        assert_ne!(Key::new(99, false), Key::new(100, false));
    }
}
