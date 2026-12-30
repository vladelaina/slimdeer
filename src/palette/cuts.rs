//! Every palette size follows a prefix of the same median-cut sequence.
//! Restore both means and entry order so Lloyd iterations add in the original order.
use super::{Color, Entry};
use std::collections::VecDeque;

const BUDGET: usize = 12 * 1024 * 1024;
// Large histograms exhaust the budget early. Undo recent sorts from the
// existing 256-color checkpoint instead of caching only the first few.
const REVERSE_FROM: usize = 46_000;

struct Split {
    index: usize,
    left: Color,
    right: Color,
}

pub(super) struct Cuts {
    reverse: bool,
    splits: Vec<Split>,
    ranges: VecDeque<(usize, Box<[Entry]>)>,
    bytes: usize,
}

impl Cuts {
    pub fn new(entries: usize) -> Self {
        Self { reverse: entries >= REVERSE_FROM, splits: Vec::new(), ranges: VecDeque::new(), bytes: 0 }
    }

    pub fn before_sort(&mut self, part: &[Entry]) -> Option<Box<[Entry]>> {
        if !self.reverse {
            return None;
        }
        // Evict before allocating. Even a root of MAX_ENTRIES fits on its own.
        while self.bytes + std::mem::size_of_val(part) > BUDGET {
            let (_, old) = self.ranges.pop_front().expect("one split fits the cache");
            self.bytes -= std::mem::size_of_val(&*old);
        }
        Some(part.into())
    }

    pub fn record(&mut self, index: usize, start: usize, sorted: &[Entry], original: Option<Box<[Entry]>>, left: Color, right: Color) -> bool {
        let size = std::mem::size_of_val(sorted);
        if self.bytes + size > BUDGET {
            return false;
        }
        self.bytes += size;
        self.ranges.push_back((start, original.unwrap_or_else(|| sorted.into())));
        self.splits.push(Split { index, left, right });
        true
    }

    // An unsuccessful split can still permute equal entries. Forward replay
    // can stop here, but the final ordering is no longer safe to undo.
    pub fn failed_sort(&mut self) {
        if self.reverse {
            self.splits.clear();
            self.ranges.clear();
            self.bytes = 0;
        }
    }

    pub fn covers(&self, colors: usize) -> bool {
        colors > 1 && colors - 1 <= self.splits.len() && (!self.reverse || self.splits.len() - (colors - 1) <= self.ranges.len())
    }

    pub fn replay(&self, initial: &[Entry], last: &[Entry], colors: usize) -> (Vec<Entry>, Vec<Color>) {
        debug_assert!(self.covers(colors));
        let count = colors - 1;
        let mut entries = if self.reverse { last } else { initial }.to_vec();
        let mut restore = |(start, range): &(usize, Box<[Entry]>)| entries[*start..*start + range.len()].copy_from_slice(range);
        if self.reverse {
            self.ranges.iter().rev().take(self.splits.len() - count).for_each(&mut restore);
        } else {
            self.ranges.iter().take(count).for_each(&mut restore);
        }
        let mut centers = Vec::with_capacity(colors);
        centers.push(self.splits[0].left);
        for split in &self.splits[..count] {
            centers[split.index] = split.left;
            centers.push(split.right);
        }
        (entries, centers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{color::to_color, palette::median_cut, RGBA};

    #[test]
    fn undo_from_checkpoint_matches_fresh_entries_and_centers() {
        let original: Vec<_> = (0..70_000usize)
            .map(|i| {
                let p = RGBA::new(i as u8, (i >> 8) as u8, (i.wrapping_mul(13) + (i >> 16)) as u8, 255);
                (to_color(p), 1.0 + (i % 9) as f32)
            })
            .collect();
        let mut cuts = Cuts::new(original.len());
        let mut last = original.clone();
        median_cut(&mut last, 256, Some(&mut cuts));
        assert!(cuts.bytes <= BUDGET);
        assert!(!cuts.covers(2));
        for count in [143, 213, 255, 256] {
            assert!(cuts.covers(count));
            let (entries, centers) = cuts.replay(&original, &last, count);
            let mut fresh = original.clone();
            let expected = median_cut(&mut fresh, count, None);
            assert_eq!(centers, expected);
            assert!(entries == fresh);
        }
        cuts.failed_sort();
        assert!(!cuts.covers(255));
    }
}
