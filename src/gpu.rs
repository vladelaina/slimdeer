//! Native OpenCL SSIMULACRA2. Keep each reference pyramid on the device,
//! bind each pyramid on one in-order queue and reuse its scratch space.
//! No Rayon work is scheduled while the queue lock is held.
use std::{
    ptr,
    sync::{Arc, Mutex},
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
    kernel::Kernel,
    memory::{Buffer, ClMem, CL_MEM_READ_WRITE},
    program::Program,
    types::{CL_BLOCKING, CL_NON_BLOCKING},
};

use crate::codec::Error;

const BLOCK: usize = 128;
const TILE: usize = 16;
const STREAM_CHANNELS_ABOVE: usize = 8_000_000;

mod cache;
mod runtime;
use runtime::runtime;

pub(super) fn name() -> Result<&'static str, Error> {
    Ok(&runtime()?.name)
}

struct Engine {
    context: Arc<Context>,
    readback: Vec<f64>,
    indices: Vec<u8>,
    queue: CommandQueue,
    convert: Kernel,
    tiled: bool,
    horizontal: Kernel,
    vertical: Kernel,
    maps: Kernel,
    assign: Kernel,
    opaque: Option<opaque::Kernels>,
    tables: Arc<Tables>,
    assignments: assign::Pool,
    scratch: Option<Scratch>,
}

// The two linear buffers alternate across levels. All the other scratch
// buffers hold at most the current level, even for translucent images.
struct Scratch {
    capacity: usize,
    channels: usize,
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
    fn new(ctx: &Context, n: usize, blur_planes: usize) -> Result<Self, Error> {
        Ok(Self { xyb: alloc(ctx, 3 * n)?, blur: alloc(ctx, blur_planes * n)? })
    }
}

impl Scratch {
    fn new(ctx: &Context, n: usize) -> Result<Self, Error> {
        // Stream one XYB channel at a time on large images. This saves 48
        // bytes/pixel across tmp and candidate without changing any sums.
        let channels = if n > STREAM_CHANNELS_ABOVE { 1 } else { 3 };
        // Give small odd-width images room for aligned rows. Keep the
        // original allocation for large images or on allocation failure.
        let extra = if n <= crate::par::WORKING_PIXELS { n.div_ceil(96) } else { 0 };
        let (tmp, tmp_capacity) = match alloc(ctx, 3 * channels * (n + extra)) {
            Ok(buffer) => (buffer, n + extra),
            Err(_) if extra > 0 => (alloc(ctx, 3 * channels * n)?, n),
            Err(error) => return Err(error),
        };
        Ok(Self {
            capacity: n,
            channels,
            pixels: alloc(ctx, 4 * n)?,
            palette: alloc(ctx, 4 * 256)?,
            linear: [alloc(ctx, 4 * n)?, alloc(ctx, 4 * n.div_ceil(2))?],
            candidate: Planes::new(ctx, n, 3 * channels)?,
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
    lane: &'static Mutex<Engine>,
    width: usize,
    height: usize,
    stacks: Vec<Vec<Level>>,
}

impl Reference {
    pub(super) fn new(bytes: &[u8], width: usize, height: usize, opaque: bool) -> Result<Self, Error> {
        let (w, h) = (width.max(8), height.max(8));
        // All kernel indices, including the nine contiguous blur planes, fit i32.
        let n = w.checked_mul(h).filter(|&n| n <= (i32::MAX as usize) / 9).ok_or("image too large for GPU scoring")?;
        let rt = runtime()?;
        // Avoid allocating an entire device's worth of buffers before
        // falling back to CPU. Large scratch uses 64 bytes per pixel plus
        // about 48 per reference pyramid (two backgrounds for transparency).
        let bytes_per_pixel = if opaque { 112 } else { 160 };
        if n > STREAM_CHANNELS_ABOVE && rt.global_bytes != 0 && n as u64 * bytes_per_pixel > rt.global_bytes / 8 * 7 {
            return Err("insufficient GPU memory for full-resolution scoring".into());
        }
        let lane = rt.score(n);
        // Drop the lock before the reference, including on allocation errors,
        // so Drop can reclaim a large scratch allocation on partial failure.
        let mut reference = Self { lane, width, height, stacks: Vec::new() };
        let mut engine = lane.lock().map_err(|_| "GPU queue unavailable")?;
        engine.upload(n, bytes, None)?;
        for bg in 0..if opaque { 1 } else { 2 } {
            let (mut sw, mut sh) = (w, h);
            let mut levels = Vec::new();
            loop {
                let source = Planes::new(&engine.context, sw * sh, 6)?;
                levels.push(Level { w: sw, h: sh, source });
                // The scale gate uses the dimensions *before* downsampling.
                if levels.len() == 6 || sw.min(sh) < 8 {
                    break;
                }
                (sw, sh) = (sw.div_ceil(2), sh.div_ceil(2));
            }
            engine.pyramid(&levels, width, height, bg, true, false)?;
            reference.stacks.push(levels);
        }
        Ok(reference)
    }

    pub(super) fn compare(&self, bytes: &[u8], opaque: bool, palette: Option<&[u8]>) -> Result<f64, Error> {
        if bytes.len() != self.width * self.height * if palette.is_some() { 1 } else { 4 } {
            return Err("images differ in size".into());
        }
        let mut engine = self.lane.lock().map_err(|_| "GPU queue unavailable")?;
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
            if let Ok(mut engine) = self.lane.lock() {
                if engine.scratch.as_ref().is_some_and(|s| s.capacity == n) {
                    engine.scratch = None;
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
        // SAFETY: arguments match the OpenCL kernels (cl_mem handles and 32-bit scalars).
        // All buffers live through enqueue, and the in-order queue retains
        // them for the duration of the commands. One work dimension.
        unsafe {
            $(kernel.set_arg(index, &$arg)?; index += 1;)+
            debug_assert_eq!(index, kernel.num_args()?);
            $queue.enqueue_nd_range_kernel(kernel.get(), 1, ptr::null(), &global, &local, &[])?;
        }
    }};
}

// Immutable after the blocking uploads, so all queues in the context can share them.
struct Tables {
    lut: Buffer<f32>,
    coefficients: Buffer<f32>,
}

impl Tables {
    fn new(context: &Context, queue: &CommandQueue) -> Result<Self, Error> {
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
        let mut lut = alloc(context, table.len())?;
        let mut coefficients = alloc(context, coeff.len() * 4)?;
        // SAFETY: blocking copies into buffers sized exactly as the slices.
        unsafe {
            queue.enqueue_write_buffer(&mut lut, CL_BLOCKING, 0, &table, &[])?;
            queue.enqueue_write_buffer(&mut coefficients, CL_BLOCKING, 0, coeff.as_flattened(), &[])?;
        }
        Ok(Self { lut, coefficients })
    }
}

impl Engine {
    fn new(context: Arc<Context>, program: &Program, tiled: bool, shared: Option<Arc<Tables>>) -> Result<Self, Error> {
        let queue = CommandQueue::create_default(&context, 0)?;
        let convert = Kernel::create(program, "convert_level")?;
        let tables = match shared {
            Some(tables) => tables,
            None => Arc::new(Tables::new(&context, &queue)?),
        };
        Ok(Self {
            context,
            queue,
            tables,
            assignments: assign::Pool::default(),
            scratch: None,
            readback: Vec::new(),
            indices: Vec::new(),
            convert,
            tiled,
            horizontal: Kernel::create(program, "horizontal")?,
            vertical: Kernel::create(program, "vertical")?,
            maps: Kernel::create(program, "maps")?,
            assign: Kernel::create(program, "assign_colors")?,
            opaque: opaque::Kernels::new(program).ok(),
        })
    }

    fn upload(&mut self, n: usize, bytes: &[u8], palette: Option<&[u8]>) -> Result<(), Error> {
        if self.scratch.as_ref().is_none_or(|s| s.capacity < n) {
            self.scratch = None;
            self.scratch = Some(Scratch::new(&self.context, n)?);
        }
        let scratch = self.scratch.as_mut().unwrap();
        // Keep the borrowed palette upload blocking. On an in-order queue
        // its completion also releases the owned index staging buffer.
        unsafe {
            if let Some(colors) = palette.filter(|_| n <= crate::par::WORKING_PIXELS) {
                self.indices.clear();
                self.indices.extend_from_slice(bytes);
                let event = self.queue.enqueue_write_buffer(&mut scratch.pixels, CL_NON_BLOCKING, 0, &self.indices, &[])?;
                let mut upload = Upload { data: std::mem::take(&mut self.indices), pending: Some(event) };
                self.queue.enqueue_write_buffer(&mut scratch.palette, CL_BLOCKING, 0, colors, &[])?;
                upload.pending = None;
                self.indices = std::mem::take(&mut upload.data);
            } else {
                self.queue.enqueue_write_buffer(&mut scratch.pixels, CL_BLOCKING, 0, bytes, &[])?;
                if let Some(colors) = palette {
                    self.queue.enqueue_write_buffer(&mut scratch.palette, CL_BLOCKING, 0, colors, &[])?;
                }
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
            let planes = s.channels * if reference { 2 } else { 3 };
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
                self.tables.lut.get(),
                s.linear[(i + 1) % 2].get(),
                s.linear[i % 2].get(),
                p.xyb.get(),
                w,
                h,
                pw,
                ph,
                input
            );
            // Reference planes always keep the same layout, even if another
            // job on this lane has replaced the scratch buffers since upload.
            for first in (0..3).step_by(s.channels) {
                dispatch!(
                    self.queue,
                    self.horizontal,
                    (planes * level.h).next_multiple_of(64),
                    64,
                    p.xyb.get(),
                    level.source.xyb.get(),
                    s.tmp.get(),
                    self.tables.coefficients.get(),
                    w,
                    h,
                    planes as i32,
                    stride,
                    first as i32,
                    s.channels as i32
                );
                dispatch!(
                    self.queue,
                    self.vertical,
                    (planes * level.w).next_multiple_of(64),
                    64,
                    s.tmp.get(),
                    p.blur.get(),
                    self.tables.coefficients.get(),
                    w,
                    h,
                    planes as i32,
                    stride,
                    if reference && s.channels == 1 { first as i32 } else { -1i32 }
                );
                if !reference {
                    dispatch!(
                        self.queue,
                        self.maps,
                        groups(n) * s.channels * BLOCK,
                        BLOCK,
                        level.source.xyb.get(),
                        level.source.blur.get(),
                        p.xyb.get(),
                        p.blur.get(),
                        s.sums.get(),
                        w,
                        h,
                        offset as i32,
                        first as i32,
                        s.channels as i32
                    );
                    offset += groups(n) * s.channels;
                }
            }
            (pw, ph) = (w, h);
        }
        Ok(())
    }

    fn read_score(&mut self, levels: &[Level]) -> Result<f64, Error> {
        let count = levels.iter().map(|l| groups(l.w * l.h) * 3).sum::<usize>();
        let data = &mut self.readback;
        data.resize(count * 6, 0.);
        // SAFETY: at most six levels of three channels. Blocking read waits
        // for all kernels and completes before the host data is used.
        unsafe {
            self.queue.enqueue_read_buffer(&self.scratch.as_ref().unwrap().sums, CL_BLOCKING, 0, data, &[])?;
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

struct Upload<T> {
    data: Vec<T>,
    pending: Option<opencl3::event::Event>,
}

impl<T> Drop for Upload<T> {
    fn drop(&mut self) {
        if let Some(event) = &self.pending {
            if event.wait().is_err() {
                // The driver may still hold the pointer if it failed to wait.
                std::mem::forget(std::mem::take(&mut self.data));
            }
        }
    }
}

mod assign;
mod opaque;
pub(super) use assign::Assignments;
pub(crate) use opaque::Source;
