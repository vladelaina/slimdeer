//! Keep nested searches for independent WebPs from delaying each other.
//! Respect the caller's Rayon budget, including RAYON_NUM_THREADS.
use super::MAX_FILES;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

// A shared Rayon pool may be running several files. Only a dedicated
// file pool can offer its whole budget to that file's nested searches.
#[cfg(feature = "gpu")]
thread_local! {
    static FILE_WORKERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "gpu")]
pub(crate) fn file_workers() -> usize {
    FILE_WORKERS.get()
}

pub(crate) fn file_pool(workers: usize) -> Result<ThreadPool, ThreadPoolBuildError> {
    let builder = ThreadPoolBuilder::new().num_threads(workers);
    #[cfg(feature = "gpu")]
    let builder = builder.start_handler(move |_| FILE_WORKERS.set(workers));
    builder.build()
}

fn allocation(pixels: &[usize], budget: usize) -> Option<Vec<usize>> {
    // Short searches are cheaper to schedule on the shared pool.
    let n = pixels.len();
    if !(2..=MAX_FILES).contains(&n) || budget < 4 * n || pixels.iter().any(|&p| p <= crate::PREVIEW_PIXELS) {
        return None;
    }
    if budget >= n * 8 {
        return Some(vec![(budget / n).min(10); n]);
    }
    // Give each file four workers, then fill the largest deficit relative
    // to its share of the input pixels.
    let total: usize = pixels.iter().sum();
    let mut workers = vec![4; n];
    for _ in 4 * n..budget {
        let i = (0..n).max_by_key(|&i| budget as i64 * pixels[i] as i64 - workers[i] as i64 * total as i64).unwrap();
        workers[i] += 1;
    }
    Some(workers)
}

pub(super) fn map<T: AsRef<[u8]> + Sync, R: Send>(group: &[T], process: &(impl Fn(&[u8]) -> R + Sync)) -> Option<Vec<R>> {
    let budget = rayon::current_num_threads();
    if budget < 4 * group.len() || rayon::current_thread_index().is_some() {
        return None;
    }
    let pixels = group
        .iter()
        .map(|input| {
            let bytes = input.as_ref();
            if !crate::webp::is_webp(bytes) {
                return None;
            }
            libwebp::still_dimensions(bytes).map(|(w, h)| w * h)
        })
        .collect::<Option<Vec<_>>>()?;
    let sizes = allocation(&pixels, budget)?;
    // Start all pools before dispatch. A failed build can safely fall
    // back to the shared pool without running any input twice.
    let pools = sizes.into_iter().map(file_pool).collect::<Result<Vec<_>, _>>().ok()?;
    let jobs: Vec<_> = group.iter().zip(&pools).collect();
    Some(crate::par::map(&jobs, |(input, pool)| pool.install(|| process(input.as_ref()))))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_worker_budget() {
        let pixels = [682890, 481140, 747266];
        assert_eq!(allocation(&pixels, 16).unwrap(), [6, 4, 6]);
        assert_eq!(allocation(&pixels, 24).unwrap(), [8, 8, 8]);
        assert_eq!(allocation(&pixels, 32).unwrap(), [10, 10, 10]);
        assert!(allocation(&pixels, 8).is_none());
        assert!(allocation(&[12, 500000], 16).is_none());
    }
}
