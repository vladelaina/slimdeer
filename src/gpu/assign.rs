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
    entries: Buffer<f32>,
    centers: Buffer<f32>,
    picks: Buffer<u8>,
    count: usize,
}

fn opaque_color(c: &crate::color::Color) -> [f32; 4] {
    [c[0], c[1], c[2], 0.]
}

impl Assignments {
    pub(crate) fn new(colors: &[(crate::color::Color, f32)]) -> Result<Self, Error> {
        let data: Vec<_> = colors.iter().map(|(c, _)| opaque_color(c)).collect();
        let lane = runtime()?.color();
        let engine = lane.lock().map_err(|_| "GPU queue unavailable")?;
        let mut entries = alloc(&engine.context, 4 * data.len())?;
        // SAFETY: the host and device buffers have the same length. The copy blocks.
        unsafe {
            engine.queue.enqueue_write_buffer(&mut entries, CL_BLOCKING, 0, data.as_flattened(), &[])?;
        }
        Ok(Self { lane, entries, centers: alloc(&engine.context, 4 * 256)?, picks: alloc(&engine.context, data.len())?, count: data.len() })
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
        // SAFETY: the guard owns the allocation until the in-order read
        // completes, including when setting arguments or enqueueing fails.
        let event = unsafe { engine.queue.enqueue_write_buffer(&mut self.centers, CL_NON_BLOCKING, 0, data.as_flattened(), &[])? };
        let mut upload = Upload { data, pending: Some(event) };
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
