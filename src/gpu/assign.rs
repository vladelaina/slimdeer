use super::{alloc, runtime, Engine, Error, Upload, BLOCK};
use opencl3::{
    memory::{Buffer, ClMem},
    types::{CL_BLOCKING, CL_NON_BLOCKING},
};
use std::{ptr, sync::Mutex};

/// Keep the histogram resident for all iterations. Only the new centers
/// and one index per entry cross the bus each round.
pub(crate) struct Assignments {
    lane: &'static Mutex<Engine>,
    count: usize,
    neighbors: Option<Buffer<u32>>,
    buffers: Option<Buffers>,
}

struct Buffers {
    capacity: usize,
    entries: Buffer<f32>,
    centers: Buffer<f32>,
    picks: Buffer<u8>,
}

// A queue can serve overlapping searches. Only idle buffers are in the pool.
// Two sets of 256K entries cap retained storage at about 8.5 MiB per queue.
#[derive(Default)]
pub(super) struct Pool(Vec<Buffers>);

impl Pool {
    fn acquire(&mut self, ctx: &opencl3::context::Context, count: usize) -> Result<Buffers, Error> {
        if let Some(i) = self.0.iter().position(|b| b.capacity >= count) {
            return Ok(self.0.swap_remove(i));
        }
        // All idle buffers are too small. Free them before allocating.
        self.0.clear();
        Ok(Buffers { capacity: count, entries: alloc(ctx, 4 * count)?, centers: alloc(ctx, 4 * 256)?, picks: alloc(ctx, count)? })
    }

    fn release(&mut self, buffers: Buffers) {
        if buffers.capacity > 1 << 18 {
            return;
        }
        if self.0.len() < 2 {
            self.0.push(buffers);
        } else {
            let smaller = usize::from(self.0[1].capacity < self.0[0].capacity);
            if self.0[smaller].capacity < buffers.capacity {
                self.0[smaller] = buffers;
            }
        }
    }
}

impl Drop for Assignments {
    fn drop(&mut self) {
        if let (Some(buffers), Ok(mut engine)) = (self.buffers.take(), self.lane.lock()) {
            engine.assignments.release(buffers);
        }
    }
}

fn opaque_color(c: &crate::color::Color) -> [f32; 4] {
    [c[0], c[1], c[2], 0.]
}

impl Assignments {
    pub(crate) fn new(colors: &[(crate::color::Color, f32)]) -> Result<Self, Error> {
        let data: Vec<_> = colors.iter().map(|(c, _)| opaque_color(c)).collect();
        let lane = runtime()?.color();
        let mut engine = lane.lock().map_err(|_| "GPU queue unavailable")?;
        let Engine { context, assignments, queue, .. } = &mut *engine;
        let mut buffers = assignments.acquire(context, data.len())?;
        // SAFETY: write only the active prefix. The copy blocks.
        unsafe {
            queue.enqueue_write_buffer(&mut buffers.entries, CL_BLOCKING, 0, data.as_flattened(), &[])?;
        }
        Ok(Self { lane, neighbors: None, buffers: Some(buffers), count: data.len() })
    }

    pub(super) fn entries(&self, count: usize) -> &Buffer<f32> {
        assert_eq!(self.count, count);
        &self.buffers.as_ref().expect("live assignments").entries
    }

    /// The two closest palette indices and conservative squared radii for
    /// each source color. Only remapping uses the larger readback.
    pub(crate) fn neighbors(&mut self, palette: &[crate::color::Color]) -> Result<Vec<[u32; 2]>, Error> {
        assert!((3..=256).contains(&palette.len()));
        let engine = self.lane.lock().map_err(|_| "GPU queue unavailable")?;
        let kernel = &engine.opaque.as_ref().ok_or("GPU neighbors unavailable")?.closest;
        let q = &engine.queue;
        let data: Vec<_> = palette.iter().map(opaque_color).collect();
        let b = self.buffers.as_mut().expect("live assignments");
        let n = self.count;
        if self.neighbors.is_none() {
            self.neighbors = Some(alloc(&engine.context, 2 * n)?);
        }
        let output = self.neighbors.as_ref().unwrap();
        let mut results = vec![[0u32; 2]; n];
        // SAFETY: at most 256 float4 centers and one uint2 per active
        // histogram entry. Both transfers block before returning.
        unsafe {
            q.enqueue_write_buffer(&mut b.centers, CL_BLOCKING, 0, data.as_flattened(), &[])?;
        }
        dispatch!(q, kernel, n.next_multiple_of(BLOCK), BLOCK, b.entries.get(), b.centers.get(), output.get(), n as i32, palette.len() as i32);
        unsafe {
            q.enqueue_read_buffer(output, CL_BLOCKING, 0, results.as_flattened_mut(), &[])?;
        }
        Ok(results)
    }

    pub(crate) fn lookup(&mut self, centers: &[crate::color::Color]) -> Option<Vec<u8>> {
        let mut indices = vec![0; self.count];
        self.pick(centers, &mut indices).ok()?;
        Some(indices)
    }

    pub(crate) fn pick(&mut self, centers: &[crate::color::Color], results: &mut [u8]) -> Result<(), Error> {
        assert_eq!(self.count, results.len());
        let data: Vec<_> = centers.iter().map(opaque_color).collect();
        let engine = self.lane.lock().map_err(|_| "GPU queue unavailable")?;
        let n = self.count;
        let buffers = self.buffers.as_mut().expect("buffers returned only on drop");
        // SAFETY: the guard owns the allocation until the in-order read
        // completes, including when setting arguments or enqueueing fails.
        let event = unsafe { engine.queue.enqueue_write_buffer(&mut buffers.centers, CL_NON_BLOCKING, 0, data.as_flattened(), &[])? };
        let mut upload = Upload { data, pending: Some(event) };
        dispatch!(
            engine.queue,
            engine.assign,
            n.next_multiple_of(BLOCK),
            BLOCK,
            buffers.entries.get(),
            buffers.centers.get(),
            buffers.picks.get(),
            n as i32,
            upload.data.len() as i32
        );
        unsafe {
            engine.queue.enqueue_read_buffer(&buffers.picks, CL_BLOCKING, 0, results, &[])?;
            upload.pending = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an OpenCL GPU"]
    fn lookup_defers_ties_and_last_index_to_cpu() {
        let black = [0.; 6];
        let white = [1.; 6];
        let mut assignments = Assignments::new(&[(black, 1.), (white, 1.)]).unwrap();
        assert_eq!(assignments.lookup(&[black, black, white]).unwrap(), [255, 2]);
        let mut palette = [white; 256];
        palette[255] = black;
        assert_eq!(assignments.lookup(&palette).unwrap(), [255, 255]);
        assert_eq!(assignments.lookup(&[white, black]).unwrap(), [1, 0]);
    }
}
