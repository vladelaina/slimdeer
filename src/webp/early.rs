//! Work already determined before the PNG search finishes. Keep errors
//! with their results until the ordinary search asks for them.
use super::{par, quality, tuning, Lossies, Lossy, FIRST_QUALITY};

pub(super) struct FirstRound {
    pub qualities: Vec<u32>,
    pub result: Result<Vec<Lossy>, String>,
}

#[derive(Default)]
pub(super) struct Early {
    pub probe: Option<Result<Lossy, String>>,
    pub probe_ms: f64,
    pub first: Option<FirstRound>,
}

impl Early {
    pub fn prepare(lossies: &Lossies, reference: Option<u8>, tick: impl Fn() -> f64 + Sync) -> Self {
        let probe = || {
            let start = tick();
            let file = reference.map(|q| lossies.probe(q).map_err(|e| e.to_string()));
            (file, tick() - start)
        };
        let first = || {
            let settings = tuning(&lossies.options);
            // With matching tuning the reference counts as an already tried
            // quality, so the first round depends on its score.
            if lossies.scorer.scored_pixels() > par::WORKING_PIXELS || (reference.is_some() && settings == libwebp::Tuning::default()) {
                return None;
            }
            let qualities = quality::initial(reference.map_or(FIRST_QUALITY, f64::from));
            let result = lossies.tries(&qualities, settings).map_err(|e| e.to_string());
            Some(FirstRound { qualities, result })
        };
        let ((probe, probe_ms), first) = par::join(probe, first);
        Self { probe, probe_ms, first }
    }
}
