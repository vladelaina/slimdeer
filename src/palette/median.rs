//! Weighted median cut and bounded parallel preparation of disjoint boxes.
use super::{cuts::Cuts, par, Color, Entry, DIM, MAX_ENTRIES};

const PREPARE_DEPTH: u32 = 10;
const MIN_PREPARE_ENTRIES: usize = 320;
const PARALLEL_STATS: usize = 8_000;

/// Weighted mean and squared error of a set of entries.
fn stats(entries: &[(Color, f32)]) -> (Color, f64) {
    let (mut sum, mut sq, mut total) = ([0f64; DIM], 0f64, 0f64);
    for (c, w) in entries {
        let w = *w as f64;
        total += w;
        for k in 0..DIM {
            sum[k] += w * c[k] as f64;
            sq += w * (c[k] as f64).powi(2);
        }
    }
    let mean: [f64; DIM] = sum.map(|s| s / total.max(1e-9));
    let sse = sq - total * mean.iter().map(|m| m * m).sum::<f64>();
    (mean.map(|m| m as f32), sse.max(0.0))
}

// A constant channel range lets the compiler unroll the common opaque case.
fn widest<const FIRST: usize>(entries: &[Entry], mean: &Color) -> usize {
    let mut var = [0f64; DIM];
    for (c, w) in entries {
        for ch in FIRST..DIM {
            let delta = (c[ch] - mean[ch]) as f64;
            var[ch] += *w as f64 * delta * delta;
        }
    }
    (FIRST..DIM).max_by(|&a, &b| var[a].total_cmp(&var[b])).unwrap()
}

// The root's weights can change between feedback passes. Only the channel
// permutation is reusable. Cuts and child statistics still use current weights.
pub(super) type Orders = [std::sync::OnceLock<Vec<u32>>; 3];

pub(super) fn median_cut(entries: &mut [Entry], k: usize, history: Option<&mut Cuts>) -> Vec<Color> {
    cut(entries, k, history, None)
}

/// Up to `k` box means: the box with the largest squared error splits next, along its widest
/// channel (by weighted variance), where the two halves' squared error along it is smallest.
pub(super) fn cut(entries: &mut [Entry], k: usize, mut history: Option<&mut Cuts>, orders: Option<&Orders>) -> Vec<Color> {
    // Opaque entries repeat the coordinates over the two backgrounds. max_by keeps
    // the last equal variance, so compute only the second copy in that case.
    let first = if entries.iter().all(|e| e.0[..3] == e.0[3..]) { 3 } else { 0 };
    let mut boxes: Vec<(usize, usize, Color, f64)> = Vec::new();
    let (mean, sse) = stats(entries);
    // Build a bounded number of independent branches. The serial priority
    // queue still chooses exactly which box to commit next, including ties.
    // Record history only when committing a split, so speculative sorts
    // cannot change the checkpoint or evict a range from the undo cache.
    let parallel = cfg!(feature = "parallel") && k >= 16 && (7_000..=MAX_ENTRIES).contains(&entries.len());
    let mut pending = if parallel { vec![None] } else { Vec::new() };
    boxes.push((0, entries.len(), mean, sse));
    while boxes.len() < k {
        let Some(b) = (0..boxes.len()).filter(|&b| boxes[b].1 - boxes[b].0 > 1 && boxes[b].3 > 0.0).max_by(|&a, &b| boxes[a].3.total_cmp(&boxes[b].3)) else {
            break;
        };
        let (start, end, mean, _) = boxes[b];
        let part = &mut entries[start..end];
        let original = history.as_deref_mut().and_then(|h| h.before_sort(part));
        let root = orders.filter(|_| boxes.len() == 1 && first == 3);
        let node = if parallel && root.is_none() { pending[b].take().or_else(|| Node::prepare(part, mean, first, PREPARE_DEPTH)) } else { None };
        let (choice, children) = match node {
            Some(node) => {
                part.copy_from_slice(&node.sorted);
                (node.choice, node.children)
            }
            None => {
                let choice = split_box(part, &mean, first, root);
                let children = if parallel && root.is_some() { Node::children(part, &choice, first, PREPARE_DEPTH) } else { (None, None) };
                (choice, children)
            }
        };
        let Some(Split { at, left: (lm, ls), right: (rm, rs) }) = choice else {
            if let Some(h) = history.take() {
                h.failed_sort();
            }
            boxes[b].3 = 0.;
            continue;
        };
        if parallel {
            pending[b] = children.0;
            pending.push(children.1);
        }
        if let Some(cuts) = history.as_deref_mut() {
            if !cuts.record(b, start, part, original, lm, rm) {
                history = None;
            }
        }
        boxes[b] = (start, start + at, lm, ls);
        boxes.push((start + at, end, rm, rs));
    }
    boxes.into_iter().map(|b| b.2).collect()
}

struct Split {
    at: usize,
    left: (Color, f64),
    right: (Color, f64),
}

type Children = (Option<Box<Node>>, Option<Box<Node>>);

struct Node {
    sorted: Vec<Entry>,
    choice: Option<Split>,
    children: Children,
}

impl Node {
    // Sort private copies. Unselected children must leave the parent
    // untouched because the next phase observes exact entry order.
    fn prepare(entries: &[Entry], mean: Color, first: usize, depth: u32) -> Option<Box<Self>> {
        if entries.len() < MIN_PREPARE_ENTRIES {
            return None;
        }
        let mut sorted = entries.to_vec();
        let choice = split_box(&mut sorted, &mean, first, None);
        let children = Self::children(&sorted, &choice, first, depth);
        Some(Box::new(Self { sorted, choice, children }))
    }

    fn children(sorted: &[Entry], choice: &Option<Split>, first: usize, depth: u32) -> Children {
        match choice {
            Some(split) if depth > 1 => {
                let (left, right) = sorted.split_at(split.at);
                par::join(|| Self::prepare(left, split.left.0, first, depth - 1), || Self::prepare(right, split.right.0, first, depth - 1))
            }
            _ => (None, None),
        }
    }
}

fn sort_channel(part: &mut [Entry], ch: usize, first: usize) {
    // Keep the sort and its handling of ties identical. The opaque cases
    // use a constant offset for the selected Oklab component.
    match ch {
        // For positive-sign floats the bit pattern has exactly total_cmp order.
        3 if first == 3 && part.iter().all(|e| e.0[3].is_sign_positive()) => part.sort_unstable_by(|a, b| a.0[3].to_bits().cmp(&b.0[3].to_bits())),
        3 => part.sort_unstable_by(|a, b| a.0[3].total_cmp(&b.0[3])),
        4 => part.sort_unstable_by(|a, b| a.0[4].total_cmp(&b.0[4])),
        5 => part.sort_unstable_by(|a, b| a.0[5].total_cmp(&b.0[5])),
        _ => part.sort_unstable_by(|a, b| a.0[ch].total_cmp(&b.0[ch])),
    }
}

fn split_box(part: &mut [Entry], mean: &Color, first: usize, orders: Option<&Orders>) -> Option<Split> {
    let ch = if first == 3 { widest::<3>(part, mean) } else { widest::<0>(part, mean) };
    if let Some(orders) = orders {
        let source = part.to_vec();
        let order = orders[ch - 3].get_or_init(|| {
            // Keep the exact same Entry type and comparator for unstable ties.
            // All source indices fit exactly in f32, even at MAX_ENTRIES.
            const { assert!(MAX_ENTRIES <= 1 << 24) };
            for (i, e) in part.iter_mut().enumerate() {
                e.1 = i as f32;
            }
            sort_channel(part, ch, first);
            part.iter().map(|e| e.1 as u32).collect()
        });
        for (e, &i) in part.iter_mut().zip(order) {
            *e = source[i as usize];
        }
    } else {
        sort_channel(part, ch, first);
    }
    // prefix sums along the channel: the split minimizing the halves' summed squared error
    let (mut w_all, mut x_all, mut xx_all) = (0f64, 0f64, 0f64);
    for (c, w) in part.iter() {
        let (w, x) = (*w as f64, c[ch] as f64);
        w_all += w;
        x_all += w * x;
        xx_all += w * x * x;
    }
    let (mut wl, mut xl, mut xxl) = (0f64, 0f64, 0f64);
    let (mut split, mut best) = (part.len() / 2, f64::MAX);
    for i in 1..part.len() {
        let (c, w) = &part[i - 1];
        let (w, x) = (*w as f64, c[ch] as f64);
        wl += w;
        xl += w * x;
        xxl += w * x * x;
        if part[i].0[ch] == part[i - 1].0[ch] {
            continue;
        }
        let (wr, xr, xxr) = (w_all - wl, x_all - xl, xx_all - xxl);
        let cost = (xxl - xl * xl / wl.max(1e-9)) + (xxr - xr * xr / wr.max(1e-9));
        if cost < best {
            (split, best) = (i, cost);
        }
    }
    if best == f64::MAX {
        return None;
    }
    let (a, b) = part.split_at(split);
    let (left, right) = if part.len() > PARALLEL_STATS { par::join(|| stats(a), || stats(b)) } else { (stats(a), stats(b)) };
    Some(Split { at: split, left, right })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_permutations_match_fresh_sorts_with_ties_and_changing_weights() {
        let orders = Orders::default();
        for pass in 0..4 {
            let mut entries: Vec<Entry> = (0..8192)
                .map(|i| {
                    let x = (i % 31) as f32;
                    let y = ((i / 31) % 13) as f32;
                    let z = (i % 7) as f32;
                    ([x, y, z, x, y, z], ((i * (pass + 1)) % 23 + 1) as f32)
                })
                .collect();
            let mut expected = entries.clone();
            let centers = median_cut(&mut expected, 37, None);
            assert_eq!(cut(&mut entries, 37, None, Some(&orders)), centers);
            assert_eq!(entries, expected);
        }
        assert!(orders[0].get().is_some());
    }
}
