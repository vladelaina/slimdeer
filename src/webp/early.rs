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

impl Early {
    pub fn prepare(lossies: &Lossies, reference: Option<u8>, fast: bool, tick: impl Fn() -> f64 + Sync) -> Self {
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
            let mut qualities = quality::initial(reference.map_or(FIRST_QUALITY, f64::from));
            // In fast mode Q74 is only needed if both lower qualities miss.
            if fast && par::can_overlap() && qualities == [66, 70, 74] {
                qualities.pop();
            }
            let result = lossies.tries(&qualities, settings).map_err(|e| e.to_string());
            Some(Round { qualities, result })
        };
        let ((probe, probe_ms), first) = par::join(probe, first);
        Self { probe, probe_ms, rounds: Rounds(first.into_iter().collect()) }
    }

    // Only omit Q74 if the final target is known and a lower quality
    // already meets it. Otherwise Q71–73 can run alongside Q74. They
    // are used only if the ordinary search requests that exact round.
    pub fn complete_first(&mut self, lossies: &Lossies, skip: bool) -> Vec<Lossy> {
        let rounds = &mut self.rounds.0;
        let Some(first) = rounds.front_mut().filter(|r| r.qualities == [66, 70]) else { return Vec::new() };
        if skip {
            if let (Some(Ok(probe)), Ok(files)) = (&self.probe, &mut first.result) {
                if files.iter().any(|f| f.score >= probe.score.min(super::AUTO_CAP)) {
                    let known = std::mem::take(files);
                    rounds.pop_front();
                    return known;
                }
            }
        }
        first.qualities.push(74);
        if let Ok(files) = &mut first.result {
            let encode = |qs: &[u32]| lossies.tries(qs, tuning(&lossies.options)).map_err(|e| e.to_string());
            let (upper, middle) = par::join(|| encode(&[74]), || skip.then(|| encode(&[71, 72, 73])));
            match upper {
                Ok(extra) => files.extend(extra),
                Err(e) => first.result = Err(e),
            }
            if let Some(result) = middle {
                rounds.push_back(Round { qualities: vec![71, 72, 73], result });
            }
        }
        Vec::new()
    }

    pub fn predict_next(&mut self, lossies: &Lossies) {
        self.complete_first(lossies, false);
        let rounds = &mut self.rounds.0;
        // If the reference beats the palette, its score sets the target.
        // Predict one additional round without retaining copies of the files.
        if let (Some(Ok(reference)), Some(Round { result: Ok(files), .. })) = (&self.probe, rounds.front()) {
            let target = reference.score.min(super::AUTO_CAP);
            let qualities = quality::after_initial(files, target, reference.quality as f64, super::SLOPE);
            if !qualities.is_empty() {
                let result = lossies.tries(&qualities, tuning(&lossies.options)).map_err(|e| e.to_string());
                rounds.push_back(Round { qualities, result });
            }
        }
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
