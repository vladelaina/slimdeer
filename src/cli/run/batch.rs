//! Keep file I/O, name checks and diagnostics in input order. Only the
//! compression of independent in-memory image buffers runs concurrently.
use super::{destination, encode, fs, plain, Command, Error, Files, Format, Input, Instant};
use slimdeer::batch;
use std::io::{self, Read};

impl Input {
    fn read(&self) -> Result<Vec<u8>, Error> {
        if self.is_stdin() {
            let mut bytes = Vec::new();
            io::stdin().read_to_end(&mut bytes).map_err(plain)?;
            Ok(bytes)
        } else {
            Ok(fs::read(&self.path).map_err(plain)?)
        }
    }

    // Finish earlier writes before opening a pipe, an oversized file, or a
    // missing path that an earlier input could create.
    fn can_read_ahead(&self) -> bool {
        !self.is_stdin() && fs::metadata(&self.path).is_ok_and(|m| m.is_file() && m.len() <= batch::MAX_BYTES as u64)
    }
}

struct Job<'a> {
    input: &'a Input,
    start: Instant,
    bytes: Vec<u8>,
}

fn failed(input: &Input, result: Result<(), Error>) -> bool {
    if let Err(e) = result {
        eprintln!("slimdeer: {}: {e}", input.name());
        return true;
    }
    false
}

impl Command {
    pub(super) fn process_inputs(&self, inputs: &[Input], files: &mut Files) -> bool {
        let parallel = cfg!(feature = "parallel") && inputs.len() > 1 && self.output.is_none() && self.format != Some(Format::Avif);
        let mut queued = Vec::new();
        let mut errors = false;
        for input in inputs {
            if !queued.is_empty() && !input.can_read_ahead() {
                errors |= self.flush(&mut queued, files);
            }
            let start = Instant::now();
            match input.read() {
                Ok(bytes) if parallel && !input.is_stdin() && batch::eligible(&bytes) => {
                    queued.push(Job { input, start, bytes });
                    if queued.len() == batch::MAX_FILES {
                        errors |= self.flush(&mut queued, files);
                    }
                }
                bytes => {
                    errors |= self.flush(&mut queued, files);
                    errors |= failed(input, bytes.and_then(|b| self.compress(input, files, start, &b)));
                }
            }
        }
        errors |= self.flush(&mut queued, files);
        errors
    }

    fn flush(&self, queued: &mut Vec<Job<'_>>, files: &mut Files) -> bool {
        if queued.is_empty() {
            return false;
        }
        if queued.len() == 1 {
            let job = queued.pop().unwrap();
            return failed(job.input, self.compress(job.input, files, job.start, &job.bytes));
        }
        let buffers: Vec<_> = queued.iter().map(|job| job.bytes.as_slice()).collect();
        let results = batch::map(&buffers, |bytes| {
            let own = Format::detect(bytes).expect("batch::eligible checked the image header");
            let format = self.format.unwrap_or(own);
            (format, format == own, encode(bytes, own, format, &self.settings).map_err(|e| e.to_string()))
        });
        let mut errors = false;
        for (job, (format, own, encoded)) in queued.drain(..).zip(results) {
            let dest = destination(job.input, None, self.dir.as_deref(), format, own);
            // A preceding write may have just created this name.
            let result = files.check(job.input, &dest).and_then(|()| self.write(job.input, files, dest, job.start, job.bytes.len(), encoded?));
            errors |= failed(job.input, result);
        }
        errors
    }
}
