//! Running a command: each file read, compressed, written and reported.

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use super::{
    args::Command,
    encode::{encode, named_by, Format},
    files::{destination, file_id, images_under, Destination, FileId, Input},
    report::{json_line, plain, verbose_line},
    tools::{score, upscale},
    usage_error, Error,
};

mod batch;
type Encoded = (Vec<u8>, String, bool);

impl Command {
    /// Runs it; the exit code.
    pub fn run(&self) -> i32 {
        if self.settings.device == slimdeer::Device::Gpu {
            let start = Instant::now();
            match self.settings.device.name() {
                Ok(name) if self.verbose => eprintln!("slimdeer: GPU processing on {name} (OpenCL, initialized in {:.3} s)", start.elapsed().as_secs_f64()),
                Ok(_) => {}
                Err(e) => {
                    eprintln!("slimdeer: {e}. Use --device cpu to run on the CPU.");
                    return 1;
                }
            }
        }
        let helper = if let Some(other) = &self.score_against {
            Some(score(&self.files[0], other, self.settings.device))
        } else {
            self.upscale.map(|k| upscale(&self.files[0], self.output.as_deref().unwrap_or_default(), k))
        };
        if let Some(result) = helper {
            return match result {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("slimdeer: {e}");
                    1
                }
            };
        }
        if let Some(dir) = &self.dir {
            // -d's copy of a tree keeps the inputs' names, so in the tree's own folder it would
            // write over them (each file is checked again before it is written)
            if self.recursive && self.files.iter().any(|file| same_folder(Path::new(file), dir)) {
                return usage_error(&format!("-d {} is a folder -r reads: its images would be replaced", dir.display()));
            }
            if let Err(e) = fs::create_dir_all(dir) {
                eprintln!("slimdeer: {}: {}", dir.display(), plain(e));
                return 1;
            }
        }
        let (inputs, mut failed) = self.inputs();
        let mut files =
            Files { inputs: inputs.iter().filter(|input| !input.is_stdin()).filter_map(|input| file_id(&input.path)).collect(), outputs: HashMap::new() };
        failed |= self.process_inputs(&inputs, &mut files);
        failed as i32
    }

    /// The files to compress: each FILE, and with -r the images in each FILE that is a folder; and
    /// whether any FILE, or folder in one, failed (said).
    fn inputs(&self) -> (Vec<Input>, bool) {
        let (mut inputs, mut failed) = (Vec::new(), false);
        // -d's folder inside a tree holds outputs under the inputs' own names: not inputs again
        let skip = self.dir.as_deref().and_then(file_id);
        for file in &self.files {
            let path = PathBuf::from(file);
            if file == "-" || !path.is_dir() {
                inputs.push(Input { path, root: None });
                continue;
            }
            if !self.recursive {
                eprintln!("slimdeer: {file}: a folder; -r compresses the images in it");
                failed = true;
                continue;
            }
            let (found, unread) = images_under(&path, skip.as_ref());
            for (folder, e) in unread {
                eprintln!("slimdeer: {}: {}", folder.display(), plain(e));
                failed = true;
            }
            inputs.extend(found.into_iter().map(|image| Input { path: image, root: Some(path.clone()) }));
        }
        (inputs, failed)
    }

    fn compress(&self, input: &Input, files: &mut Files, start: Instant, bytes: &[u8]) -> Result<(), Error> {
        let own = Format::detect(bytes)?;
        let format = self.format.or(named_by(self.output.as_deref())).unwrap_or(own);
        let destination = destination(input, self.output.as_deref(), self.dir.as_deref(), format, format == own);
        files.check(input, &destination)?;
        let encoded = encode(bytes, own, format, &self.settings)?;
        self.write(input, files, destination, start, bytes.len(), encoded)
    }

    fn write(&self, input: &Input, files: &mut Files, destination: Destination, start: Instant, bytes: usize, encoded: Encoded) -> Result<(), Error> {
        let (output, report, unchanged) = encoded;
        match &destination {
            Destination::Stdout => io::stdout().lock().write_all(&output).map_err(plain)?,
            Destination::File(path, _) => {
                if input.root.is_some() {
                    if let Some(folder) = path.parent() {
                        fs::create_dir_all(folder).map_err(|e| format!("{}: {}", folder.display(), plain(e)))?;
                    }
                }
                fs::write(path, &output).map_err(|e| format!("{}: {}", path.display(), plain(e)))?;
                if let Some(id) = file_id(path) {
                    files.outputs.insert(id, input.name());
                }
            }
        }
        if self.verbose {
            let seconds = start.elapsed().as_secs_f64();
            eprintln!("{}", verbose_line(&input.name(), &destination.shown(), bytes, output.len(), unchanged, seconds));
        }
        if self.json {
            let name = if input.is_stdin() { "-".into() } else { input.path.display().to_string() };
            println!("{}", json_line(&report, &name, &destination.name(), bytes));
        }
        Ok(())
    }
}

/// The files a run reads, and those it has written and whose they are: a name slimdeer makes up
/// mustn't replace an input, nor any output another input's (x.png from two folders -r reads into one -d, X.png and
/// x.png where a volume ignores case, logo.png and logo.jpg as WebP).
struct Files {
    inputs: HashSet<FileId>,
    outputs: HashMap<FileId, String>,
}

/// Whether `a` and `b` are the same folder, however each is spelt; not if either doesn't exist.
fn same_folder(a: &Path, b: &Path) -> bool {
    file_id(a).is_some_and(|a| file_id(b) == Some(a))
}

impl Files {
    fn check(&self, input: &Input, destination: &Destination) -> Result<(), Error> {
        match destination {
            Destination::Stdout if io::stdout().is_terminal() => {
                return Err("an image can't go to the terminal: redirect stdout, or use -o".into());
            }
            Destination::File(path, checked) => {
                if let Some(id) = file_id(path) {
                    if let Some(owner) = self.outputs.get(&id) {
                        return Err(format!("{} is already {owner}'s output; give one of them another name or folder", path.display()).into());
                    }
                    if *checked && self.inputs.contains(&id) {
                        if file_id(&input.path).as_ref() == Some(&id) {
                            return Err(format!("{} would replace the input; name another with -o", path.display()).into());
                        }
                        return Err(format!("{} is another input, which this would replace", path.display()).into());
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}
