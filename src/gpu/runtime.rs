//! Compile once per device. Separate kernel handles keep mutable arguments
//! private to their queue. Round-robin selection only affects scheduling.
use super::{Engine, Error, BLOCK, TILE};
use opencl3::{
    context::Context,
    device::{Device, CL_DEVICE_TYPE_GPU, CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT},
    kernel::Kernel,
    platform::get_platforms,
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};

pub(super) struct Runtime {
    pub(super) name: String,
    scores: Vec<Mutex<Engine>>,
    parallel_pixels: usize,
    pub(super) global_bytes: u64,
    colors: Vec<Mutex<Engine>>,
    next_score: AtomicUsize,
    next_color: AtomicUsize,
}

pub(super) fn runtime() -> Result<&'static Runtime, Error> {
    static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
    RUNTIME.get_or_init(|| Runtime::new().map_err(|e| format!("OpenCL GPU initialization failed: {e}"))).as_ref().map_err(|e| e.clone().into())
}

impl Runtime {
    fn new() -> Result<Self, Error> {
        let device = get_platforms()?
            .iter()
            .flat_map(|p| p.get_devices(CL_DEVICE_TYPE_GPU).unwrap_or_default())
            .map(Device::new)
            .filter(|d| {
                d.double_fp_config().unwrap_or(0) != 0
                    && d.max_work_group_size().unwrap_or(0) >= BLOCK
                    && d.single_fp_config().unwrap_or(0) & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT != 0
            })
            .max_by_key(|d| (!d.host_unified_memory().unwrap_or(true), d.max_compute_units().unwrap_or(0)))
            .ok_or("no OpenCL GPU with double precision and correctly rounded float division")?;
        let context = Arc::new(Context::from_device(&device)?);
        let options = format!("-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt -DBLOCK={BLOCK}");
        // Compile only one program on the normal path. Some drivers limit
        // the kernel's work group size more strictly than the device limit.
        let build = |opts: &str| -> Result<_, Error> {
            // Optional palette kernels must not disable GPU scoring on a
            // driver that can compile only the original program.
            let program = super::cache::build(&context, &device, &format!("{opts} -DOPAQUE_MAPS")).or_else(|_| super::cache::build(&context, &device, opts))?;
            let convert = Kernel::create(&program, "convert_level")?;
            Ok((program, convert))
        };
        let tiled = device.max_work_group_size().unwrap_or(0) >= TILE * TILE
            && device.max_work_item_sizes().unwrap_or_default().first().copied().unwrap_or(0) >= TILE * TILE;
        let (program, tiled) = match tiled.then(|| build(&format!("{options} -DTILE={TILE}"))) {
            Some(Ok((program, kernel))) if kernel.get_work_group_size(device.id()).unwrap_or(0) >= TILE * TILE => (program, true),
            _ => (build(&options)?.0, false),
        };

        // Additional queues are optional. A constrained device can share
        // the first queue for both tasks, as can a single-threaded build.
        let first = Engine::new(context.clone(), &program, tiled, None)?;
        let tables = first.tables.clone();
        let engine = || Engine::new(context.clone(), &program, tiled, Some(tables.clone())).map(Mutex::new);
        let mut scores = vec![Mutex::new(first)];
        let mut colors = Vec::new();
        if crate::par::can_overlap() {
            let wide = !device.host_unified_memory().unwrap_or(true) && device.global_mem_size().unwrap_or(0) >= 4 * 1024 * 1024 * 1024;
            let count = if wide { crate::batch::MAX_FILES } else { 1 };
            colors.extend((0..count).map_while(|_| engine().ok()));
            scores.extend((1..count).map_while(|_| engine().ok()));
        }
        // Budget 256 bytes per pixel per lane for scratch and reference
        // pyramids. Leave half of device memory for other work.
        let global_bytes = device.global_mem_size().unwrap_or(0);
        let parallel_pixels = (global_bytes / (512 * scores.len() as u64)) as usize;
        Ok(Self { name: device.name()?, scores, parallel_pixels, global_bytes, colors, next_score: AtomicUsize::new(0), next_color: AtomicUsize::new(0) })
    }

    pub(super) fn score(&self, n: usize) -> &Mutex<Engine> {
        if n > self.parallel_pixels {
            return &self.scores[0];
        }
        &self.scores[self.next_score.fetch_add(1, Ordering::Relaxed) % self.scores.len()]
    }

    pub(super) fn color(&self) -> &Mutex<Engine> {
        if self.colors.is_empty() {
            return &self.scores[0];
        }
        &self.colors[self.next_color.fetch_add(1, Ordering::Relaxed) % self.colors.len()]
    }
}
