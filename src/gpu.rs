//! Native OpenCL SSIMULACRA2. Keep each reference pyramid on the device,
//! share one in-order queue and reuse scratch space across Rayon jobs.
//! No Rayon work is scheduled while the queue lock is held.
use std::{
    ptr,
    sync::{Mutex, OnceLock},
};

use fast_ssim2::pipeline::{
    self,
    gauss::create_recursive_gaussian,
    score::{score, ScaleAggregates},
    EncodedData, EncodedSrgb,
};
use opencl3::{
    command_queue::CommandQueue,
    context::Context,
    device::{Device, CL_DEVICE_TYPE_GPU, CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT},
    kernel::Kernel,
    memory::{Buffer, ClMem, CL_MEM_READ_WRITE},
    platform::get_platforms,
    program::Program,
    types::{CL_BLOCKING, CL_NON_BLOCKING},
};

use crate::codec::Error;

const BLOCK: usize = 128;
const TILE: usize = 16;

struct Runtime {
    name: String,
    queue: Mutex<Engine>,
}

fn runtime() -> Result<&'static Runtime, Error> {
    static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
    RUNTIME.get_or_init(|| Runtime::new().map_err(|e| format!("OpenCL GPU initialization failed: {e}"))).as_ref().map_err(|e| e.clone().into())
}

pub(super) fn name() -> Result<&'static str, Error> {
    Ok(&runtime()?.name)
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
        Ok(Self { name: device.name()?, queue: Mutex::new(Engine::new(device)?) })
    }
}

struct Engine {
    context: Context,
    queue: CommandQueue,
    convert: Kernel,
    tiled: bool,
    horizontal: Kernel,
    vertical: Kernel,
    maps: Kernel,
    assign: Kernel,
    lut: Buffer<f32>,
    coefficients: Buffer<f32>,
    scratch: Option<Scratch>,
}

// The two linear buffers alternate across levels. All the other scratch
// buffers hold at most the current level, even for translucent images.
struct Scratch {
    capacity: usize,
    pixels: Buffer<u8>,
    palette: Buffer<u8>,
    linear: [Buffer<f32>; 2],
    candidate: Planes,
    tmp: Buffer<f32>,
    tmp_capacity: usize,
    sums: Buffer<f64>,
}

struct Planes {
    xyb: Buffer<f32>,
    blur: Buffer<f32>,
}

fn alloc<T>(ctx: &Context, len: usize) -> Result<Buffer<T>, Error> {
    // SAFETY: no host pointer, nonzero element count bounded by the image size.
    Ok(unsafe { Buffer::create(ctx, CL_MEM_READ_WRITE, len, ptr::null_mut())? })
}

impl Planes {
    fn new(ctx: &Context, n: usize, reference: bool) -> Result<Self, Error> {
        Ok(Self { xyb: alloc(ctx, 3 * n)?, blur: alloc(ctx, if reference { 6 * n } else { 9 * n })? })
    }
}

impl Scratch {
    fn new(ctx: &Context, n: usize) -> Result<Self, Error> {
        // Give small odd-width images room for aligned rows. Keep the
        // original allocation for large images or on allocation failure.
        let extra = if n <= crate::par::WORKING_PIXELS { n.div_ceil(96) } else { 0 };
        let (tmp, tmp_capacity) = match alloc(ctx, 9 * (n + extra)) {
            Ok(buffer) => (buffer, n + extra),
            Err(_) if extra > 0 => (alloc(ctx, 9 * n)?, n),
            Err(error) => return Err(error),
        };
        Ok(Self {
            capacity: n,
            pixels: alloc(ctx, 4 * n)?,
            palette: alloc(ctx, 4 * 256)?,
            linear: [alloc(ctx, 4 * n)?, alloc(ctx, 4 * n.div_ceil(2))?],
            candidate: Planes::new(ctx, n, false)?,
            tmp,
            tmp_capacity,
            sums: alloc(ctx, 6 * 3 * 6 * groups(n))?,
        })
    }
}

// Bound the readback even for large images. Each work item can sum
// multiple pixels in a grid-stride loop.
fn groups(pixels: usize) -> usize {
    pixels.div_ceil(BLOCK * 8).min(1024)
}

struct Level {
    w: usize,
    h: usize,
    source: Planes,
}

pub(super) struct Reference {
    width: usize,
    height: usize,
    stacks: Vec<Vec<Level>>,
}

impl Reference {
    pub(super) fn new(bytes: &[u8], width: usize, height: usize, opaque: bool) -> Result<Self, Error> {
        let (w, h) = (width.max(8), height.max(8));
        // All kernel indices, including the nine contiguous blur planes, fit i32.
        let n = w.checked_mul(h).filter(|&n| n <= (i32::MAX as usize) / 9).ok_or("image too large for GPU scoring")?;
        let mut engine = runtime()?.queue.lock().map_err(|_| "GPU queue unavailable")?;
        let mut stacks = Vec::new();
        engine.upload(n, bytes, None)?;
        for bg in 0..if opaque { 1 } else { 2 } {
            let (mut sw, mut sh) = (w, h);
            let mut levels = Vec::new();
            loop {
                let source = Planes::new(&engine.context, sw * sh, true)?;
                levels.push(Level { w: sw, h: sh, source });
                // The scale gate uses the dimensions *before* downsampling.
                if levels.len() == 6 || sw.min(sh) < 8 {
                    break;
                }
                (sw, sh) = (sw.div_ceil(2), sh.div_ceil(2));
            }
            engine.pyramid(&levels, width, height, bg, true, false)?;
            stacks.push(levels);
        }
        Ok(Self { width, height, stacks })
    }

    pub(super) fn compare(&self, bytes: &[u8], opaque: bool, palette: Option<&[u8]>) -> Result<f64, Error> {
        if bytes.len() != self.width * self.height * if palette.is_some() { 1 } else { 4 } {
            return Err("images differ in size".into());
        }
        let mut engine = runtime()?.queue.lock().map_err(|_| "GPU queue unavailable")?;
        let n = self.width.max(8) * self.height.max(8);
        engine.upload(n, bytes, palette)?;
        let mut worst = f64::INFINITY;
        for bg in 0..if opaque && self.stacks.len() == 1 { 1 } else { 2 } {
            let levels = &self.stacks[bg % self.stacks.len()];
            engine.pyramid(levels, self.width, self.height, bg as i32, false, palette.is_some())?;
            let value = engine.read_score(levels)?;
            if !value.is_finite() {
                return Err("invalid GPU score".into());
            }
            worst = worst.min(value);
        }
        Ok(worst)
    }
}

// Retain small workspaces for batches. Don't pin the largest photo's
// scratch buffers in VRAM for the lifetime of a library client.
impl Drop for Reference {
    fn drop(&mut self) {
        let n = self.width.max(8) * self.height.max(8);
        if n > crate::par::WORKING_PIXELS {
            if let Ok(rt) = runtime() {
                if let Ok(mut engine) = rt.queue.lock() {
                    if engine.scratch.as_ref().is_some_and(|s| s.capacity == n) {
                        engine.scratch = None;
                    }
                }
            }
        }
    }
}

// Set arguments in declaration order. Use the fallible API instead of
// ExecuteKernel, which panics on argument errors.
macro_rules! dispatch {
    ($queue:expr, $kernel:expr, $size:expr, $block:expr, $($arg:expr),+ $(,)?) => {{
        let kernel = &$kernel;
        let (global, local): (usize,usize) = ($size, $block);
        let mut index = 0;
        // SAFETY: arguments match ssim.cl (cl_mem handles and i32 scalars).
        // All buffers live through enqueue, and the in-order queue retains
        // them for the duration of the commands. One work dimension.
        unsafe {
            $(kernel.set_arg(index, &$arg)?; index += 1;)+
            debug_assert_eq!(index, kernel.num_args()?);
            $queue.enqueue_nd_range_kernel(kernel.get(), 1, ptr::null(), &global, &local, &[])?;
        }
    }};
}

impl Engine {
    fn new(device: Device) -> Result<Self, Error> {
        let context = Context::from_device(&device)?;
        let queue = CommandQueue::create_default(&context, 0)?;
        let options = format!("-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt -DBLOCK={BLOCK}");
        // Compile only one program on the normal path. Some drivers limit
        // the kernel's work group size more strictly than the device limit.
        let build = |opts: &str| -> Result<_, Error> {
            let program = Program::create_and_build_from_source(&context, include_str!("gpu/ssim.cl"), opts)?;
            let convert = Kernel::create(&program, "convert_level")?;
            Ok((program, convert))
        };
        let tiled = device.max_work_group_size().unwrap_or(0) >= TILE * TILE
            && device.max_work_item_sizes().unwrap_or_default().first().copied().unwrap_or(0) >= TILE * TILE;
        let (program, convert, tiled) = match tiled.then(|| build(&format!("{options} -DTILE={TILE}"))) {
            Some(Ok((program, kernel))) if kernel.get_work_group_size(device.id()).unwrap_or(0) >= TILE * TILE => (program, kernel, true),
            _ => {
                let (program, kernel) = build(&options)?;
                (program, kernel, false)
            }
        };

        // Reuse the CPU's exact sRGB conversion for every (alpha, value)
        // pair, including the captured 8-bit lookup for opaque pixels.
        let encoded = EncodedSrgb {
            width: 256,
            height: 256,
            data: EncodedData::U8((0..65536).flat_map(|i| [i as u8; 3]).collect()),
            alpha: Some((0..65536).map(|i| (i / 256) as f32 * (1.0 / 255.0)).collect()),
        };
        let table = [0.1, 0.9].map(|bg| pipeline::linearize(&encoded, bg)[0].clone()).concat();
        let gaussian = create_recursive_gaussian(1.5);
        let coeff = [gaussian.mul_in, gaussian.mul_prev, gaussian.mul_prev2].concat();
        let mut lut = alloc(&context, table.len())?;
        let mut coefficients = alloc(&context, coeff.len() * 4)?;
        // SAFETY: blocking copies into buffers sized exactly as the slices.
        unsafe {
            queue.enqueue_write_buffer(&mut lut, CL_BLOCKING, 0, &table, &[])?;
            queue.enqueue_write_buffer(&mut coefficients, CL_BLOCKING, 0, coeff.as_flattened(), &[])?;
        }
        Ok(Self {
            context,
            queue,
            lut,
            coefficients,
            scratch: None,
            convert,
            tiled,
            horizontal: Kernel::create(&program, "horizontal")?,
            vertical: Kernel::create(&program, "vertical")?,
            maps: Kernel::create(&program, "maps")?,
            assign: Kernel::create(&program, "assign_colors")?,
        })
    }

    fn upload(&mut self, n: usize, bytes: &[u8], palette: Option<&[u8]>) -> Result<(), Error> {
        if self.scratch.as_ref().is_none_or(|s| s.capacity < n) {
            self.scratch = None;
            self.scratch = Some(Scratch::new(&self.context, n)?);
        }
        let scratch = self.scratch.as_mut().unwrap();
        // SAFETY: one RGBA or index per unpadded pixel, at most 256 RGBA
        // entries. Both writes complete before returning the borrowed slices.
        unsafe {
            self.queue.enqueue_write_buffer(&mut scratch.pixels, CL_BLOCKING, 0, bytes, &[])?;
            if let Some(colors) = palette {
                self.queue.enqueue_write_buffer(&mut scratch.palette, CL_BLOCKING, 0, colors, &[])?;
            }
        }
        Ok(())
    }

    fn pyramid(&self, levels: &[Level], width: usize, height: usize, bg: i32, reference: bool, indexed: bool) -> Result<(), Error> {
        let s = self.scratch.as_ref().unwrap();
        let (mut pw, mut ph) = (width as i32, height as i32);
        let mut offset = 0;
        for (i, level) in levels.iter().enumerate() {
            let (w, h) = (level.w as i32, level.h as i32);
            let n = level.w * level.h;
            let p = if reference { &level.source } else { &s.candidate };
            let planes = if reference { 6 } else { 9 };
            let input = if i == 0 { bg } else { -1 };
            let (global, local) =
                if self.tiled { (level.w.next_multiple_of(TILE) * level.h.next_multiple_of(TILE), TILE * TILE) } else { (n.next_multiple_of(BLOCK), BLOCK) };
            let aligned = level.w.next_multiple_of(4);
            let stride = if aligned * level.h <= s.tmp_capacity { aligned as i32 } else { w };
            dispatch!(
                self.queue,
                self.convert,
                global,
                local,
                s.pixels.get(),
                s.palette.get(),
                indexed as i32,
                self.lut.get(),
                s.linear[(i + 1) % 2].get(),
                s.linear[i % 2].get(),
                p.xyb.get(),
                w,
                h,
                pw,
                ph,
                input
            );
            dispatch!(
                self.queue,
                self.horizontal,
                (planes * level.h).next_multiple_of(64),
                64,
                p.xyb.get(),
                level.source.xyb.get(),
                s.tmp.get(),
                self.coefficients.get(),
                w,
                h,
                planes as i32,
                stride
            );
            dispatch!(
                self.queue,
                self.vertical,
                (planes * level.w).next_multiple_of(64),
                64,
                s.tmp.get(),
                p.blur.get(),
                self.coefficients.get(),
                w,
                h,
                planes as i32,
                stride
            );
            if !reference {
                dispatch!(
                    self.queue,
                    self.maps,
                    groups(n) * 3 * BLOCK,
                    BLOCK,
                    level.source.xyb.get(),
                    level.source.blur.get(),
                    p.xyb.get(),
                    p.blur.get(),
                    s.sums.get(),
                    w,
                    h,
                    offset as i32
                );
                offset += groups(n) * 3;
            }
            (pw, ph) = (w, h);
        }
        Ok(())
    }

    fn read_score(&self, levels: &[Level]) -> Result<f64, Error> {
        let count = levels.iter().map(|l| groups(l.w * l.h) * 3).sum::<usize>();
        let mut data = vec![0.0; count * 6];
        // SAFETY: at most six levels of three channels. Blocking read waits
        // for all kernels and completes before the host data is used.
        unsafe {
            self.queue.enqueue_read_buffer(&self.scratch.as_ref().unwrap().sums, CL_BLOCKING, 0, &mut data, &[])?;
        }
        if !data.iter().all(|x| x.is_finite()) {
            return Err("non-finite GPU comparison".into());
        }
        let mut partials = data.as_chunks::<6>().0.iter();
        let mut scales = Vec::new();
        for l in levels {
            let n = l.w * l.h;
            let mut scale = ScaleAggregates { avg_ssim: [0.; 6], avg_edgediff: [0.; 12] };
            for c in 0..3 {
                let mut sums = [0.; 6];
                for block in partials.by_ref().take(groups(n)) {
                    for (sum, x) in sums.iter_mut().zip(block) {
                        *sum += x;
                    }
                }
                let mean = |i: usize| sums[i] / n as f64;
                let norm = |i: usize| mean(i).sqrt().sqrt();
                scale.avg_ssim[2 * c..2 * c + 2].copy_from_slice(&[mean(0), norm(3)]);
                scale.avg_edgediff[4 * c..4 * c + 4].copy_from_slice(&[mean(1), norm(4), mean(2), norm(5)]);
            }
            scales.push(scale);
        }
        Ok(score(&scales))
    }
}

/// Keep the histogram resident for all iterations. Only the new centers
/// and one index per entry cross the bus each round.
pub(super) struct Assignments {
    entries: Buffer<f32>,
    centers: Buffer<f32>,
    picks: Buffer<u8>,
    count: usize,
}

struct CenterUpload {
    data: Vec<[f32; 4]>,
    pending: Option<opencl3::event::Event>,
}

impl Drop for CenterUpload {
    fn drop(&mut self) {
        if let Some(event) = &self.pending {
            if event.wait().is_err() {
                // The driver may still hold the pointer if it failed to wait.
                std::mem::forget(std::mem::take(&mut self.data));
            }
        }
    }
}

fn opaque_color(c: &crate::color::Color) -> [f32; 4] {
    [c[0], c[1], c[2], 0.]
}

impl Assignments {
    pub(super) fn new(colors: &[(crate::color::Color, f32)]) -> Result<Self, Error> {
        let data: Vec<_> = colors.iter().map(|(c, _)| opaque_color(c)).collect();
        let engine = runtime()?.queue.lock().map_err(|_| "GPU queue unavailable")?;
        let mut entries = alloc(&engine.context, 4 * data.len())?;
        // SAFETY: the host and device buffers have the same length. The copy blocks.
        unsafe {
            engine.queue.enqueue_write_buffer(&mut entries, CL_BLOCKING, 0, data.as_flattened(), &[])?;
        }
        Ok(Self { entries, centers: alloc(&engine.context, 4 * 256)?, picks: alloc(&engine.context, data.len())?, count: data.len() })
    }

    pub(super) fn pick(&mut self, centers: &[crate::color::Color], results: &mut [u8]) -> Result<(), Error> {
        assert_eq!(self.count, results.len());
        let data: Vec<_> = centers.iter().map(opaque_color).collect();
        let engine = runtime()?.queue.lock().map_err(|_| "GPU queue unavailable")?;
        let n = self.count;
        // SAFETY: the guard owns the allocation until the in-order read
        // completes, including when setting arguments or enqueueing fails.
        let event = unsafe { engine.queue.enqueue_write_buffer(&mut self.centers, CL_NON_BLOCKING, 0, data.as_flattened(), &[])? };
        let mut upload = CenterUpload { data, pending: Some(event) };
        dispatch!(
            engine.queue,
            engine.assign,
            n.next_multiple_of(BLOCK),
            BLOCK,
            self.entries.get(),
            self.centers.get(),
            self.picks.get(),
            n as i32,
            upload.data.len() as i32
        );
        unsafe {
            engine.queue.enqueue_read_buffer(&self.picks, CL_BLOCKING, 0, results, &[])?;
            upload.pending = None;
        }
        Ok(())
    }
}
