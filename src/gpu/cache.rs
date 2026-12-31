//! Optional on-disk cache of driver binaries. Source compilation remains
//! available when the cache is missing, stale, unwritable or rejected.
use super::Error;
use opencl3::{context::Context, device::Device, program::Program};
use std::{
    env, fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

const SOURCE: &str = concat!(include_str!("ssim.cl"), "\n", include_str!("opaque.cl"));
const LIMIT: usize = 16 * 1024 * 1024;

fn directory() -> Option<PathBuf> {
    #[cfg(windows)]
    let root = env::var_os("LOCALAPPDATA").map(PathBuf::from)?;
    #[cfg(target_os = "macos")]
    let root = env::home_dir()?.join("Library/Caches");
    #[cfg(not(any(windows, target_os = "macos")))]
    let root = env::var_os("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| Some(env::home_dir()?.join(".cache")))?;
    root.is_absolute().then(|| root.join("slimdeer/opencl"))
}

fn key(device: &Device, options: &str) -> Option<u64> {
    let mut id = DefaultHasher::new();
    (SOURCE, options, env::consts::ARCH, device.vendor().ok()?, device.name().ok()?, device.version().ok()?, device.driver_version().ok()?).hash(&mut id);
    Some(id.finish())
}

// Include the key in the file as well as its name. Reject incomplete writes
// and accidental corruption before passing any bytes to the driver.
fn decode(bytes: &[u8], key: u64) -> Option<&[u8]> {
    let (header, binary) = bytes.split_at_checked(12)?;
    (header[..8] == key.to_le_bytes() && !binary.is_empty() && binary.len() <= LIMIT && header[8..] == crc32fast::hash(binary).to_le_bytes()).then_some(binary)
}

fn load(path: &Path, id: u64, context: &Context, options: &str) -> Option<Program> {
    let mut bytes = Vec::new();
    fs::File::open(path).ok()?.take((LIMIT + 13) as u64).read_to_end(&mut bytes).ok()?;
    Program::create_and_build_from_binary(context, &[decode(&bytes, id)?], options).ok()
}

fn save(path: &Path, id: u64, binary: &[u8]) -> io::Result<()> {
    if binary.is_empty() || binary.len() > LIMIT {
        return Ok(());
    }
    let mut dirs = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut dirs, 0o700);
    dirs.recursive(true).create(path.parent().unwrap())?;
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&temp)?;
    let result = (|| {
        file.write_all(&id.to_le_bytes())?;
        file.write_all(&crc32fast::hash(binary).to_le_bytes())?;
        file.write_all(binary)?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

pub(super) fn build(context: &Context, device: &Device, options: &str) -> Result<Program, Error> {
    let cache = directory().zip(key(device, options)).map(|(root, id)| (root.join(format!("{id:016x}.bin")), id));
    if let Some((path, id)) = &cache {
        if let Some(program) = load(path, *id, context, options) {
            return Ok(program);
        }
    }
    let program = Program::create_and_build_from_source(context, SOURCE, options)?;
    if let Some((path, id)) = cache {
        if let Ok(binaries) = program.get_binaries() {
            if let [binary] = binaries.as_slice() {
                let _ = save(&path, id, binary);
            }
        }
    }
    Ok(program)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_binaries_are_cache_misses() {
        let binary = b"program";
        let mut bytes = [7u64.to_le_bytes().as_slice(), &crc32fast::hash(binary).to_le_bytes(), binary].concat();
        assert_eq!(decode(&bytes, 7), Some(binary.as_slice()));
        assert!(decode(&bytes, 8).is_none());
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n], 7).is_none());
        }
        bytes[12] ^= 1;
        assert!(decode(&bytes, 7).is_none());
    }
}
