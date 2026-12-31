//! Overlap the initial PNG and lossy searches within the file's worker budget.
use super::PARALLEL_PIXELS;
use crate::{par, Device};

pub(super) fn initial<A: Send, B: Send>(pixels: usize, device: Device, png: impl FnOnce() -> A + Send, lossy: impl FnOnce() -> B + Send) -> (A, B) {
    if pixels > PARALLEL_PIXELS {
        return (png(), lossy());
    }

    // Isolate nested searches only for GPU batches with enough workers.
    // Build both pools before dispatch so failure can use the ordinary join.
    #[cfg(all(feature = "gpu", feature = "parallel", not(target_arch = "wasm32")))]
    if device == Device::Gpu && (crate::PREVIEW_PIXELS + 1..=par::WORKING_PIXELS).contains(&pixels) {
        let budget = crate::batch::pools::file_workers();
        if budget >= 4 {
            let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build();
            if let (Ok(a), Ok(b)) = (pool(budget - 1), pool(1)) {
                return par::join(|| a.install(png), || b.install(lossy));
            }
        }
    }
    #[cfg(not(all(feature = "gpu", feature = "parallel", not(target_arch = "wasm32"))))]
    let _ = device;
    par::join(png, lossy)
}

#[cfg(all(test, feature = "gpu", feature = "parallel", not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn split_only_bounded_gpu_searches_with_enough_workers() {
        let run = |workers, pixels, device| {
            let pool = crate::batch::pools::file_pool(workers).unwrap();
            pool.install(|| initial(pixels, device, rayon::current_num_threads, rayon::current_num_threads))
        };
        let shared = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        assert_eq!(shared.install(|| initial(500_000, Device::Gpu, rayon::current_num_threads, rayon::current_num_threads)), (4, 4));
        assert_eq!(run(6, 500_000, Device::Gpu), (5, 1));
        assert_eq!(run(3, 500_000, Device::Gpu), (3, 3));
        assert_eq!(run(4, 500_000, Device::Cpu), (4, 4));
        assert_eq!(run(4, par::WORKING_PIXELS + 1, Device::Gpu), (4, 4));
    }
}
