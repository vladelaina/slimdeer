//! The lossy encoders' quality search (WebP's, JPEG's): the lowest quality (0–100) whose file scores
//! at least the target, in rounds of ROUND files encoded at once.

use std::collections::BTreeMap;

/// Maximum number of qualities requested per round.
const ROUND: usize = 3;
/// How far apart a round's qualities are while the target lies to one side of all tried so far.
const SPREAD: i32 = 4;

/// A file the search tried.
pub(crate) trait Tried {
    /// WebP accepts zero, but some encoders start at one.
    const MIN_QUALITY: u32 = 0;
    fn quality(&self) -> u32;
    fn score(&self) -> f64;
    fn size(&self) -> usize;
}

pub(crate) struct Found<T> {
    /// The lowest quality reaching the target.
    pub best: Option<T>,
    /// The best score short of it.
    pub closest: Option<T>,
    /// Every file tried, `known` ones too: quality and score (AVIF output's final search aims by them).
    #[cfg_attr(not(feature = "avif"), allow(dead_code))]
    pub scores: Vec<(u32, f64)>,
    /// Newly scored candidates, excluding known results and unused encodes.
    pub tries: usize,
    pub rounds: usize,
}

/// Candidates in a round are ordered by quality. After the first hit,
/// next_round ignores every higher quality, including any later misses.
/// JPEG/WebP only use the closest miss when there is no hit. AVIF also
/// needs the full score curve, so it does not use this shortcut.
#[cfg(any(feature = "jpeg", feature = "webp"))]
pub(crate) fn until_hit<T: Tried, E>(target: f64, candidates: impl IntoIterator<Item = Result<T, E>>) -> Result<Vec<T>, E> {
    let mut tried = Vec::with_capacity(ROUND);
    for candidate in candidates {
        let candidate = candidate?;
        debug_assert!(tried.last().is_none_or(|prev: &T| prev.quality() < candidate.quality()));
        let hit = candidate.score() >= target;
        tried.push(candidate);
        if hit {
            break;
        }
    }
    Ok(tried)
}

/// The lowest quality whose file scores at least `target`, `encode` making a round's files: around
/// `estimate` while the target lies to one side of every file so far (a `slope` points per quality
/// step guiding the aim), then across the range left (see `round`), until no quality between the
/// highest falling short and the lowest reaching it is left; `known` files count as tried. A file
/// that falls short and is already `limit` bytes ends it: higher qualities only make bigger files.
/// The qualities tried don't depend on threads, so neither does the answer.
pub(crate) fn search<T: Tried, E>(
    target: f64,
    limit: usize,
    estimate: f64,
    slope: f64,
    known: Vec<T>,
    encode: impl FnMut(&[u32]) -> Result<Vec<T>, E>,
) -> Result<Found<T>, E> {
    search_spread(target, limit, estimate, slope, SPREAD, known, encode)
}

/// `search` with a round's qualities `spread` apart, rather than SPREAD, while the target lies to
/// one side of every file so far: 1 where `estimate` is known to be close (AVIF's settings, near
/// another setting's answer).
#[cfg_attr(not(feature = "avif"), allow(dead_code))]
pub(crate) fn search_spread<T: Tried, E>(
    target: f64,
    limit: usize,
    estimate: f64,
    slope: f64,
    spread: i32,
    known: Vec<T>,
    mut encode: impl FnMut(&[u32]) -> Result<Vec<T>, E>,
) -> Result<Found<T>, E> {
    let mut tried: BTreeMap<u32, T> = known.into_iter().map(|t| (t.quality(), t)).collect();
    let (mut tries, mut rounds) = (0, 0);
    loop {
        let qualities = next_round(tried.values(), target, limit, estimate, slope, spread);
        if qualities.is_empty() {
            break;
        }
        let candidates = encode(&qualities)?;
        debug_assert!(!candidates.is_empty());
        (tries, rounds) = (tries + candidates.len(), rounds + 1);
        for file in candidates {
            tried.insert(file.quality(), file);
        }
    }
    let scores = tried.values().map(|t| (t.quality(), t.score())).collect();
    let hi = tried.values().filter(|t| t.score() >= target).map(|t| t.quality()).min();
    let best = hi.and_then(|q| tried.remove(&q));
    let closest = tried.into_values().filter(|t| t.score() < target).max_by(|a, b| a.score().total_cmp(&b.score()).then(b.quality().cmp(&a.quality())));
    Ok(Found { best, closest, scores, tries, rounds })
}

// Shared with WebP's speculative round. Only the regular search can decide
// whether the actual target and size limit call for the same qualities.
fn next_round<'a, T: Tried + 'a>(tried: impl Iterator<Item = &'a T> + Clone, target: f64, limit: usize, estimate: f64, slope: f64, spread: i32) -> Vec<u32> {
    let hi = tried.clone().filter(|t| t.score() >= target).min_by_key(|t| t.quality());
    let lo = tried.clone().filter(|t| t.score() < target && hi.is_none_or(|h| t.quality() < h.quality())).max_by_key(|t| t.quality());
    if lo.is_some_and(|t| t.size() >= limit) {
        return Vec::new();
    }
    let end = |v: &T| (v.quality() as i32, Some(v.score()));
    let (lo, hi) = (lo.map(end).unwrap_or((T::MIN_QUALITY as i32 - 1, None)), hi.map(end).unwrap_or((101, None)));
    if hi.0 - lo.0 <= 1 {
        return Vec::new();
    }
    round(lo, hi, target, estimate, slope, spread).into_iter().filter(|&q| !tried.clone().any(|t| t.quality() == q)).collect()
}

#[cfg(feature = "webp")]
pub(crate) fn after_initial<T: Tried>(first: &[T], target: f64, estimate: f64, slope: f64) -> Vec<u32> {
    next_round(first.iter(), target, usize::MAX, estimate, slope, SPREAD)
}

/// With no tried qualities the first round depends only on the estimate.
#[cfg(any(feature = "webp", feature = "jpeg"))]
pub(crate) fn initial(estimate: f64) -> Vec<u32> {
    round((-1, None), (101, None), 0., estimate, 1., SPREAD)
}

/// A round's qualities, strictly between `lo` (falls short) and `hi` (reaches the target), each
/// with its score (-1 and 101: none yet): all of them when ROUND or fewer are left; while one side
/// is unknown, ROUND qualities `spread` apart around where the target should be (a `slope` step
/// from the known side, or `estimate`); otherwise spread evenly between the two.
fn round(lo: (i32, Option<f64>), hi: (i32, Option<f64>), target: f64, estimate: f64, slope: f64, spread: i32) -> Vec<u32> {
    let (n, span) = (ROUND as i32, (ROUND as i32 - 1) * spread);
    let evenly = || (1..=n).map(|i| (lo.0 + (hi.0 - lo.0) * i / (n + 1)) as u32).collect();
    if hi.0 - lo.0 - 1 <= n {
        return (lo.0 + 1..hi.0).map(|q| q as u32).collect();
    }
    let center = match (lo.1, hi.1) {
        (Some(_), Some(_)) => return evenly(),
        _ if hi.0 - lo.0 - 2 < span => return evenly(), // too few left for the spread
        (Some(a), None) => lo.0 as f64 + (target - a) / slope,
        (None, Some(b)) => hi.0 as f64 - (b - target) / slope,
        (None, None) => estimate,
    };
    let center = (center.round() as i32).clamp(lo.0 + 1 + span / 2, hi.0 - 1 - span / 2);
    (0..n).map(|i| (center + (i - n / 2) * spread) as u32).collect()
}

#[cfg(all(test, any(feature = "jpeg", feature = "webp")))]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct Probe(u32, f64, usize);

    impl Tried for Probe {
        fn quality(&self) -> u32 {
            self.0
        }
        fn score(&self) -> f64 {
            self.1
        }
        fn size(&self) -> usize {
            self.2
        }
    }

    #[test]
    fn stopping_at_first_hit_keeps_the_winner_even_with_nonmonotonic_scores() {
        let mut saved = 0;
        for seed in 0..1024u32 {
            let target = (seed % 105) as f64;
            let probe = |q: u32| {
                let noise = q.wrapping_mul(2654435761) ^ seed.wrapping_mul(7919);
                Probe(q, (q as f64 + (noise % 25) as f64 - 12.).clamp(0., 100.), (q + noise % 9) as usize)
            };
            let known = if seed % 2 == 0 { vec![probe(70)] } else { vec![] };
            let limit = if seed % 3 == 0 { 68 } else { usize::MAX };
            let run = |short| {
                search(target, limit, 64., 0.6, known.clone(), |qs| {
                    let seq = qs.iter().map(|&q| Ok::<_, ()>(probe(q)));
                    if short {
                        until_hit(target, seq)
                    } else {
                        seq.collect()
                    }
                })
                .unwrap()
            };
            let (all, pruned) = (run(false), run(true));
            assert_eq!(all.best.or(all.closest), pruned.best.or(pruned.closest));
            assert_eq!(all.rounds, pruned.rounds);
            assert_eq!(pruned.scores.len(), known.len() + pruned.tries);
            saved += all.tries - pruned.tries;
        }
        assert!(saved > 0);
    }
}
