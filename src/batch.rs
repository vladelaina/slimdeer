//! Bounded scheduling for independent PNG inputs, with input-order results.
//! One shared pool handles both the files and their internal image operations.
use crate::{apng, par};

/// The caller can read and release files in groups of this size.
pub const MAX_FILES: usize = 3;
/// Bound compressed data too, including profiles and ancillary chunks.
pub const MAX_BYTES: usize = 12 * 1024 * 1024;

/// Only still PNGs of at most one megapixel qualify for cross-file work.
/// The normal decoder remains responsible for validating each file.
pub fn eligible(input: &[u8]) -> bool {
    if input.len() < 33 || input.len() > MAX_BYTES || !input.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") {
        return false;
    }
    let w = u32::from_be_bytes(input[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(input[20..24].try_into().unwrap());
    (1..=par::WORKING_PIXELS as u64).contains(&(u64::from(w) * u64::from(h))) && !apng::is_animated(input)
}

/// Run PNG or WebP compression on independent buffers. Use the ordinary
/// sequential path for oversized inputs, animations and other formats.
pub fn map<T: AsRef<[u8]> + Sync, R: Send>(inputs: &[T], process: impl Fn(&[u8]) -> R + Sync + Send) -> Vec<R> {
    let mut results = Vec::with_capacity(inputs.len());
    for group in inputs.chunks(MAX_FILES) {
        let run = |input: &T| process(input.as_ref());
        if cfg!(feature = "parallel") && group.len() > 1 && group.iter().all(|item| eligible(item.as_ref())) {
            results.extend(par::map(group, run));
        } else {
            results.extend(group.iter().map(run));
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{codec, RGBA};
    #[test]
    fn bounded_groups_keep_input_order_and_reject_animations() {
        let mut inputs: Vec<_> = (1..=7).map(|w| codec::encode_rgba(&vec![RGBA::new(1, 2, 3, 255); w], w, 1)).collect();
        assert!(inputs.iter().all(|p| eligible(p)));
        assert_eq!(map(&inputs, |b| b[19]), [1, 2, 3, 4, 5, 6, 7]);
        let mut animated = inputs.pop().unwrap();
        animated.splice(33..33, [0, 0, 0, 8, b'a', b'c', b'T', b'L']);
        assert!(!eligible(&animated));
        inputs[0][16..24].fill(255);
        assert!(!eligible(&inputs[0]));
        assert!(!eligible(b"not a png"));
    }
}
