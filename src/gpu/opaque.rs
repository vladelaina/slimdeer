//! Per-image data for opaque palette searches. The two read-only source
//! buffers stay on the device for every feedback pass. Queue locks never
//! span host parallel work.
use super::{alloc, runtime, Assignments, Engine, Error, BLOCK};
use crate::RGBA;
use opencl3::{
    kernel::Kernel,
    memory::{Buffer, ClMem},
    program::Program,
    types::CL_BLOCKING,
};
use rgb::ComponentBytes;
use std::{ptr, sync::Mutex};

pub(super) struct Kernels {
    pub(super) closest: Kernel,
    mark: Kernel,
    rank: Kernel,
    index: Kernel,
    contrast: Kernel,
    smooth: Kernel,
    feedback: Kernel,
}

impl Kernels {
    pub(super) fn new(program: &Program) -> Result<Self, Error> {
        Ok(Self {
            closest: Kernel::create(program, "closest_two")?,
            mark: Kernel::create(program, "mark_rgb")?,
            rank: Kernel::create(program, "rank_words")?,
            index: Kernel::create(program, "index_rgb")?,
            contrast: Kernel::create(program, "contrast_rgb")?,
            smooth: Kernel::create(program, "smooth_rgb")?,
            feedback: Kernel::create(program, "feedback_rgb")?,
        })
    }
}

pub(crate) struct Source {
    lane: &'static Mutex<Engine>,
    pixels: Buffer<u8>,
    ids: Buffer<u32>,
    n: usize,
    colors: usize,
    feedback: Option<Feedback>,
}

struct Feedback {
    indices: Buffer<u8>,
    palette: Buffer<u8>,
    totals: Buffer<u32>,
}

pub(crate) struct Histogram {
    pub source: Source,
    pub counts: Vec<(RGBA, f32)>,
    pub ids: Vec<u32>,
}

impl Source {
    pub(crate) const MIN_PIXELS: usize = 100_000;

    pub(crate) fn histogram(input: &[RGBA], limit: usize) -> Result<Histogram, Error> {
        const WORDS: usize = (1 << 24) / 32;
        let n = input.len();
        if !(Self::MIN_PIXELS..=crate::par::WORKING_PIXELS).contains(&n) || !input.iter().all(|p| p.a == 255) {
            return Err("GPU histogram needs a bounded opaque source".into());
        }
        let lane = runtime()?.color();
        let engine = lane.lock().map_err(|_| "GPU queue unavailable")?;
        let ctx = &engine.context;
        let q = &engine.queue;
        let k = engine.opaque.as_ref().ok_or("GPU histogram unavailable")?;
        let mut pixels = alloc(ctx, 4 * n)?;
        let mut bits = alloc::<u32>(ctx, WORDS)?;
        let rank = alloc::<u32>(ctx, WORDS)?;
        let mut offsets = vec![0u32; WORDS / BLOCK];
        let mut blocks = alloc(ctx, offsets.len())?;
        let size = n.next_multiple_of(BLOCK);
        // SAFETY: fills are in bytes, copies block, and buffers are sized
        // for all RGB words, work groups and input pixels respectively.
        unsafe {
            q.enqueue_fill_buffer(&mut bits, &[0], 0, WORDS * 4, &[])?;
            q.enqueue_write_buffer(&mut pixels, CL_BLOCKING, 0, input.as_bytes(), &[])?;
        }
        dispatch!(q, k.mark, size, BLOCK, pixels.get(), bits.get(), n as u32);
        dispatch!(q, k.rank, WORDS, BLOCK, bits.get(), rank.get(), blocks.get());
        unsafe {
            q.enqueue_read_buffer(&blocks, CL_BLOCKING, 0, &mut offsets, &[])?;
        }
        let mut total = 0;
        for count in &mut offsets {
            let base = total;
            total += *count;
            *count = base;
        }
        let colors = total as usize;
        if !(16_384..=limit.min(n)).contains(&colors) {
            return Err("use host histogram for small or merged palettes".into());
        }

        let ids = alloc(ctx, n)?;
        let mut bins = alloc::<u32>(ctx, colors * 2)?;
        // SAFETY: each pixel has a set bit. Its rank is strictly below
        // total. The first increment writes the corresponding packed key.
        unsafe {
            q.enqueue_write_buffer(&mut blocks, CL_BLOCKING, 0, &offsets, &[])?;
            q.enqueue_fill_buffer(&mut bins, &[0], 0, colors * 8, &[])?;
        }
        dispatch!(q, k.index, size, BLOCK, pixels.get(), bits.get(), rank.get(), blocks.get(), ids.get(), bins.get(), n as u32);
        let mut host_ids = vec![0; n];
        let mut pairs = vec![[0u32; 2]; colors];
        unsafe {
            q.enqueue_read_buffer(&bins, CL_BLOCKING, 0, pairs.as_flattened_mut(), &[])?;
            q.enqueue_read_buffer(&ids, CL_BLOCKING, 0, &mut host_ids, &[])?;
        }
        drop(engine);
        let counts = pairs.into_iter().map(|[key, count]| (RGBA::new((key >> 16) as u8, (key >> 8) as u8, key as u8, 255), count as f32)).collect();
        let source = Self { lane, pixels, ids, n, colors, feedback: None };
        Ok(Histogram { source, counts, ids: host_ids })
    }

    pub(crate) fn maps(&self, entries: &Assignments, w: usize, h: usize, radius: usize, limit: f32) -> Result<(Vec<f32>, Vec<bool>), Error> {
        assert_eq!(w * h, self.n);
        let engine = self.lane.lock().map_err(|_| "GPU queue unavailable")?;
        let k = engine.opaque.as_ref().ok_or("GPU maps unavailable")?;
        let q = &engine.queue;
        let contrast = alloc(&engine.context, self.n)?;
        let smooth = alloc(&engine.context, self.n)?;
        let size = self.n.next_multiple_of(BLOCK);
        dispatch!(q, k.contrast, size, BLOCK, entries.entries(self.colors).get(), self.ids.get(), contrast.get(), w as i32, self.n as i32);
        dispatch!(q, k.smooth, size, BLOCK, contrast.get(), smooth.get(), w as i32, h as i32, radius as i32, limit);
        let mut edges = vec![0.; self.n];
        let mut flags = vec![0u8; self.n];
        // SAFETY: both outputs are one element per pixel. Read flags as
        // bytes so no driver writes directly into Rust booleans.
        unsafe {
            q.enqueue_read_buffer(&contrast, CL_BLOCKING, 0, &mut edges, &[])?;
            q.enqueue_read_buffer(&smooth, CL_BLOCKING, 0, &mut flags, &[])?;
        }
        drop(engine);
        Ok((edges, flags.into_iter().map(|v| v != 0).collect()))
    }

    pub(crate) fn weights(&mut self, indices: &[u8], palette: &[RGBA]) -> Result<Vec<u32>, Error> {
        assert_eq!(indices.len(), self.n);
        assert!((1..=256).contains(&palette.len()));
        debug_assert!(indices.iter().all(|&i| (i as usize) < palette.len()));
        let engine = self.lane.lock().map_err(|_| "GPU queue unavailable")?;
        let k = engine.opaque.as_ref().ok_or("GPU feedback unavailable")?;
        let q = &engine.queue;
        let ctx = &engine.context;
        if self.feedback.is_none() {
            self.feedback = Some(Feedback { indices: alloc(ctx, self.n)?, palette: alloc(ctx, 1024)?, totals: alloc(ctx, self.colors)? });
        }
        let f = self.feedback.as_mut().unwrap();
        // SAFETY: one index per source pixel, at most 256 RGBA entries,
        // and one 32-bit accumulator per distinct color. All copies block.
        unsafe {
            q.enqueue_fill_buffer(&mut f.totals, &[0], 0, 4 * self.colors, &[])?;
            q.enqueue_write_buffer(&mut f.palette, CL_BLOCKING, 0, palette.as_bytes(), &[])?;
            q.enqueue_write_buffer(&mut f.indices, CL_BLOCKING, 0, indices, &[])?;
        }
        dispatch!(
            q,
            k.feedback,
            self.n.next_multiple_of(BLOCK),
            BLOCK,
            self.pixels.get(),
            self.ids.get(),
            f.indices.get(),
            f.palette.get(),
            f.totals.get(),
            self.n as u32
        );
        let mut result = vec![0; self.colors];
        unsafe {
            q.enqueue_read_buffer(&f.totals, CL_BLOCKING, 0, &mut result, &[])?;
        }
        Ok(result)
    }
}
