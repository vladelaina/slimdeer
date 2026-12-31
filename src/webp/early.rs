//! Work that can start before the PNG search finishes. Keep errors
//! with their results until the ordinary search asks for them.
use super::{par, quality, tuning, Lossies, Lossy, FIRST_QUALITY};

struct Round {
    qualities: Vec<u32>,
    result: Result<Vec<Lossy>, String>,
}

#[derive(Default)]
pub(super) struct Rounds(std::collections::VecDeque<Round>);

impl Rounds {
    pub fn take_matching(&mut self, qualities: &[u32]) -> Option<Result<Vec<Lossy>, String>> {
        let round = self.0.pop_front()?;
        if round.qualities == qualities {
            return Some(round.result);
        }
        // Later guesses depended on this one. Discard their files and errors.
        self.0.clear();
        None
    }
}

#[derive(Default)]
pub(super) struct Early {
    pub probe: Option<Result<Lossy, String>>,
    pub probe_ms: f64,
    pub rounds: Rounds,
}

// The reference and the first round sometimes differ only in loop
// filtering. Score both files and preserve the original quality order.
fn paired_round(lossies: &Lossies, q: u8, tick: &(impl Fn() -> f64 + Sync)) -> Option<(Lossy, f64, Round)> {
    if q != 70 || lossies.raw_alpha || !lossies.options.autofilter || lossies.options.method != 6 || lossies.scorer.scored_pixels() > par::WORKING_PIXELS {
        return None;
    }
    let q = u32::from(q);
    let mut qualities = quality::initial(q as f64);
    let index = qualities.iter().position(|&v| v == q)?;
    qualities.remove(index);
    let settings = tuning(&lossies.options);
    let pair = || {
        let start = tick();
        let (auto, default) = lossies.source.filter_pair(&lossies.settings(q, settings, true))?;
        let probe = lossies.evaluate(q, default, libwebp::Tuning::default()).ok()?;
        let elapsed = tick() - start;
        Some((probe, elapsed, lossies.evaluate(q, auto, settings).ok()?))
    };
    let (paired, rest) = par::join(pair, || lossies.tries(&qualities, settings).map_err(|e| e.to_string()));
    let (probe, elapsed, auto) = paired?;
    qualities.insert(index, q);
    let result = rest.map(|mut files| {
        files.insert(index, auto);
        files
    });
    Some((probe, elapsed, Round { qualities, result }))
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
            Some(Round { qualities, result })
        };
        let ((probe, probe_ms), first) = match reference.and_then(|q| paired_round(lossies, q, &tick)) {
            Some((file, ms, round)) => ((Some(Ok(file)), ms), Some(round)),
            None => par::join(probe, first),
        };
        let mut rounds = Rounds(first.into_iter().collect());
        // If the reference beats the palette, its score sets the target.
        // Predict one additional round without retaining copies of the files.
        if let (Some(Ok(reference)), Some(Round { result: Ok(files), .. })) = (&probe, rounds.0.front()) {
            let target = reference.score.min(super::AUTO_CAP);
            let qualities = quality::after_initial(files, target, reference.quality as f64, super::SLOPE);
            if !qualities.is_empty() {
                let result = lossies.tries(&qualities, tuning(&lossies.options)).map_err(|e| e.to_string());
                rounds.0.push_back(Round { qualities, result });
            }
        }
        Self { probe, probe_ms, rounds }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_errors_apply_only_to_matching_rounds() {
        let make = || {
            Rounds([Round { qualities: vec![65, 69, 73], result: Ok(Vec::new()) }, Round { qualities: vec![70, 71, 72], result: Err("unused".into()) }].into())
        };
        let mut rounds = make();
        assert!(rounds.take_matching(&[65, 69, 73]).unwrap().is_ok());
        assert!(rounds.take_matching(&[66, 67, 68]).is_none());
        let mut rounds = make();
        assert!(rounds.take_matching(&[63, 67, 71]).is_none());
        assert!(rounds.take_matching(&[70, 71, 72]).is_none());
        let mut rounds = make();
        assert!(rounds.take_matching(&[65, 69, 73]).unwrap().is_ok());
        assert!(rounds.take_matching(&[70, 71, 72]).unwrap().is_err());
    }
}
