//! The command line: where outputs go, what it says, and how it fails.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

use slimdeer::{codec, RGBA};

/// A 96×80 PNG of flat blocks with fine noise, which a palette makes much smaller.
fn sample() -> Vec<u8> {
    let (w, h) = (96, 80);
    let colors = [(200, 60, 40), (30, 120, 220), (240, 230, 210), (20, 20, 30), (90, 180, 90)];
    let mut seed = 7u32;
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let noise = ((seed >> 16) % 9) as u8;
            let (r, g, b) = colors[(x / 16 + y / 20) % colors.len()];
            pixels.push(RGBA::new(r + noise, g + noise, b - noise, 255));
        }
    }
    codec::encode_rgba(&pixels, w, h)
}

/// A fresh folder holding sample PNGs under `names`.
fn folder(test: &str, names: &[&str]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("slimdeer-cli-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for name in names {
        fs::write(dir.join(name), sample()).unwrap();
    }
    dir
}

fn slimdeer(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_slimdeer")).current_dir(dir).args(args).output().unwrap()
}

fn is_png(path: &Path) -> bool {
    fs::read(path).is_ok_and(|b| b.starts_with(b"\x89PNG"))
}

#[test]
fn writes_each_file_beside_it_and_says_nothing() {
    let dir = folder("beside", &["a.png", "b.png"]);
    let run = slimdeer(&dir, &["a.png", "b.png"]);
    assert_eq!(run.status.code(), Some(0));
    assert!(run.stdout.is_empty() && run.stderr.is_empty(), "{}", String::from_utf8_lossy(&run.stderr));
    for name in ["a.min.png", "b.min.png"] {
        assert!(is_png(&dir.join(name)), "{name}");
        assert!(fs::metadata(dir.join(name)).unwrap().len() < sample().len() as u64);
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn writes_into_a_folder_but_never_over_an_input() {
    let dir = folder("dir", &["a.png", "b.png"]);
    let run = slimdeer(&dir, &["a.png", "b.png", "-d", "out/web"]);
    assert_eq!(run.status.code(), Some(0), "{}", String::from_utf8_lossy(&run.stderr));
    assert!(is_png(&dir.join("out/web/a.png")) && is_png(&dir.join("out/web/b.png")));
    // the inputs' own folder: that name is the input's
    let run = slimdeer(&dir, &["a.png", "-d", "."]);
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).contains("would replace the input"));
    assert_eq!(fs::read(dir.join("a.png")).unwrap(), sample());
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "webp")]
#[test]
fn names_one_output_with_o_in_the_format_its_name_says() {
    let dir = folder("output", &["a.png"]);
    let run = slimdeer(&dir, &["a.png", "-o", "small.webp", "-v"]);
    assert_eq!(run.status.code(), Some(0), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(&fs::read(dir.join("small.webp")).unwrap()[8..12], b"WEBP");
    // -v: one line, on stderr
    let said = String::from_utf8(run.stderr).unwrap();
    assert!(run.stdout.is_empty() && said.starts_with("a.png \u{2192} small.webp: ") && said.lines().count() == 1, "{said}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn reads_stdin_and_writes_stdout() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_slimdeer")).arg("-").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&sample()).unwrap();
    let run = child.wait_with_output().unwrap();
    assert_eq!(run.status.code(), Some(0));
    assert!(run.stdout.starts_with(b"\x89PNG") && run.stdout.len() < sample().len());
}

#[test]
fn device_selection_is_explicit_and_defaults_to_cpu() {
    let dir = folder("device", &["a.png"]);
    let invalid = slimdeer(&dir, &["--device", "unknown", "a.png"]);
    assert_eq!(invalid.status.code(), Some(2));
    assert!(!dir.join("a.min.png").exists());
    assert!(slimdeer(&dir, &["--device=cpu", "a.png"]).status.success());
    assert_eq!(fs::read(dir.join("a.min.png")).unwrap(), slimdeer::compress(&sample(), &Default::default()).unwrap().png);
    #[cfg(not(feature = "gpu"))]
    {
        let missing = slimdeer(&dir, &["--device", "gpu", "a.png", "-o", "other.png"]);
        assert_eq!(missing.status.code(), Some(1));
        assert!(!dir.join("other.png").exists());
        assert!(String::from_utf8_lossy(&missing.stderr).contains("gpu feature"));
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "webp")]
#[test]
fn recurses_over_still_webp_without_replacing_the_source() {
    let dir = folder("webp-input", &[]);
    let input = slimdeer::compress_webp(&sample(), &Default::default()).unwrap().webp;
    fs::write(dir.join("a.WEBP"), &input).unwrap();
    let run = slimdeer(&dir, &["-r", ".", "--device", "cpu", "--json"]);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let output = fs::read(dir.join("a.min.WEBP")).unwrap();
    assert!(slimdeer::webp::is_webp(&output) && output.len() <= input.len());
    let legacy = slimdeer(&dir, &["--webp-fast", "a.WEBP", "-o", "legacy.webp"]);
    assert!(legacy.status.success());
    assert_eq!(fs::read(dir.join("legacy.webp")).unwrap(), output);
    assert_eq!(fs::read(dir.join("a.WEBP")).unwrap(), input);
    assert!(!slimdeer(&dir, &["a.WEBP", "-o", "bad.png"]).status.success());
    assert!(!dir.join("bad.png").exists());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn json_is_a_line_per_file() {
    let dir = folder("json", &["a.png", "b.png"]);
    let run = slimdeer(&dir, &["a.png", "b.png", "--json"]);
    assert_eq!(run.status.code(), Some(0));
    let lines: Vec<String> = String::from_utf8(run.stdout).unwrap().lines().map(String::from).collect();
    assert_eq!(lines.len(), 2);
    assert!(
        lines[0].starts_with('{') && lines[0].ends_with(&format!(r#""input": "a.png", "output": "a.min.png", "input_bytes": {}}}"#, sample().len())),
        "{}",
        lines[0]
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_bad_file_doesnt_stop_the_others() {
    let dir = folder("bad", &["good.png"]);
    fs::write(dir.join("notes.txt"), "not an image").unwrap();
    let run = slimdeer(&dir, &["notes.txt", "missing.png", "good.png"]);
    assert_eq!(run.status.code(), Some(1));
    let said = String::from_utf8(run.stderr).unwrap();
    assert!(said.contains("notes.txt: not a PNG, JPEG or still WebP") && said.contains("missing.png: no such file"), "{said}");
    assert!(is_png(&dir.join("good.min.png")));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_command_it_cant_run_exits_2() {
    let dir = folder("usage", &["a.png", "b.png"]);
    for args in [&[][..], &["a.png", "b.png", "-o", "x.png"], &["--quality", "80", "a.png"], &["a.png", "--target", "101"], &["-", "--json"]] {
        let run = slimdeer(&dir, args);
        assert_eq!(run.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&run.stderr).contains("slimdeer --help"), "{args:?}");
    }
    assert!(!dir.join("a.min.png").exists() && !dir.join("x.png").exists());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn recurses_into_folders_with_r() {
    let dir = folder("recursive", &[]);
    for name in ["assets/a.png", "assets/icons/b.PNG", "assets/icons/small/c.png", "assets/.cache/d.png"] {
        fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
        fs::write(dir.join(name), sample()).unwrap();
    }
    fs::write(dir.join("assets/icons/notes.txt"), "not an image").unwrap();
    // a folder needs -r
    let run = slimdeer(&dir, &["assets"]);
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).contains("assets: a folder; -r"));
    // beside each image, hidden folders and other files left alone, in the folders' order
    let run = slimdeer(&dir, &["-r", "assets", "--json"]);
    assert_eq!(run.status.code(), Some(0), "{}", String::from_utf8_lossy(&run.stderr));
    let outputs: Vec<String> = String::from_utf8(run.stdout)
        .unwrap()
        .lines()
        .map(|line| line.split(r#""output": ""#).nth(1).unwrap().split('"').next().unwrap().replace(r"\\", "/"))
        .collect();
    assert_eq!(outputs, ["assets/a.min.png", "assets/icons/b.min.PNG", "assets/icons/small/c.min.png"]);
    assert!(!dir.join("assets/.cache/d.min.png").exists());
    // again: the outputs aren't compressed a second time
    let run = slimdeer(&dir, &["-r", "assets", "--json"]);
    assert_eq!(String::from_utf8(run.stdout).unwrap().lines().count(), 3);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn copies_the_tree_into_d_and_keeps_its_images() {
    let dir = folder("tree", &[]);
    for name in ["assets/a.png", "assets/icons/b.png"] {
        fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
        fs::write(dir.join(name), sample()).unwrap();
    }
    let run = slimdeer(&dir, &["-r", "assets", "-d", "dist"]);
    assert_eq!(run.status.code(), Some(0), "{}", String::from_utf8_lossy(&run.stderr));
    assert!(is_png(&dir.join("dist/a.png")) && is_png(&dir.join("dist/icons/b.png")));
    // -d can't be the folder -r reads, whose images it would replace, however it is spelt
    for same in ["assets", "./assets", "assets/../assets", dir.join("assets").to_str().unwrap()] {
        let run = slimdeer(&dir, &["-r", "assets", "-d", same]);
        assert_eq!(run.status.code(), Some(2), "{same}");
    }
    assert_eq!(fs::read(dir.join("assets/icons/b.png")).unwrap(), sample());
    // -d inside the tree: its outputs aren't read as inputs on the next run
    for _ in 0..2 {
        assert_eq!(slimdeer(&dir, &["-r", "assets", "-d", "assets/min"]).status.code(), Some(0));
    }
    assert!(is_png(&dir.join("assets/min/icons/b.png")) && !dir.join("assets/min/min").exists());
    // nor does -r go with -o's one output
    assert_eq!(slimdeer(&dir, &["-r", "assets", "-o", "x.png"]).status.code(), Some(2));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn two_inputs_with_one_output_name_dont_overwrite_each_other() {
    let dir = folder("collide", &[]);
    for name in ["a/x.png", "b/x.png"] {
        fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
        fs::write(dir.join(name), sample()).unwrap();
    }
    let run = slimdeer(&dir, &["-r", "a", "b", "-d", "dist", "--json"]);
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).replace('\\', "/").contains("dist/x.png is already a/x.png's output"));
    assert_eq!(String::from_utf8(run.stdout).unwrap().lines().count(), 1);
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn folder_links_arent_followed_and_unreadable_folders_dont_stop_the_rest() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let dir = folder("links", &[]);
    for name in ["tree/a.png", "tree/locked/b.png", "elsewhere/c.png"] {
        fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
        fs::write(dir.join(name), sample()).unwrap();
    }
    // out of the tree, and back up it
    symlink("../elsewhere", dir.join("tree/linked")).unwrap();
    symlink("..", dir.join("tree/up")).unwrap();
    fs::set_permissions(dir.join("tree/locked"), fs::Permissions::from_mode(0o000)).unwrap();
    let locked = fs::read_dir(dir.join("tree/locked")).is_err(); // not as root, which reads it anyway
    let run = slimdeer(&dir, &["-r", "tree", "--json"]);
    fs::set_permissions(dir.join("tree/locked"), fs::Permissions::from_mode(0o755)).unwrap();
    let outputs = String::from_utf8(run.stdout).unwrap();
    assert!(outputs.contains(r#""output": "tree/a.min.png""#), "{outputs}");
    assert!(!dir.join("elsewhere/c.min.png").exists());
    if locked {
        assert_eq!(run.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&run.stderr).contains("tree/locked: permission denied"));
        assert_eq!(outputs.lines().count(), 1);
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_output_never_replaces_another_input() {
    // -d above the tree: icons/icons/b.png's output would be icons/b.png, the other input
    let dir = folder("ancestor", &[]);
    fs::create_dir_all(dir.join("assets/icons/icons")).unwrap();
    fs::write(dir.join("assets/icons/b.png"), sample()).unwrap();
    fs::write(dir.join("assets/icons/icons/b.png"), sample()).unwrap();
    let run = slimdeer(&dir, &["-r", "assets/icons", "-d", "assets"]);
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).replace('\\', "/").contains("assets/icons/b.png is another input"));
    assert_eq!(fs::read(dir.join("assets/icons/b.png")).unwrap(), sample());
    // one file given twice, spelt two ways, is each time its own input
    fs::write(dir.join("a.png"), sample()).unwrap();
    let said = String::from_utf8(slimdeer(&dir, &["-d", ".", "a.png", "./a.png"]).stderr).unwrap();
    assert_eq!(said.matches("would replace the input").count(), 2, "{said}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn outputs_differing_in_case_dont_overwrite_each_other() {
    let dir = folder("case", &[]);
    for name in ["a/X.png", "b/x.png"] {
        fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
        fs::write(dir.join(name), sample()).unwrap();
    }
    // a volume that ignores case (macOS's and Windows' by default) has one dist/x.png for both
    let ignores_case = dir.join("A/X.PNG").exists();
    let run = slimdeer(&dir, &["-r", "a", "b", "-d", "dist"]);
    if ignores_case {
        assert_eq!(run.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&run.stderr).replace('\\', "/").contains("is already a/X.png's output"));
    } else {
        assert_eq!(run.status.code(), Some(0));
        assert!(is_png(&dir.join("dist/X.png")) && is_png(&dir.join("dist/x.png")));
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn batch_keeps_report_order_and_continues_after_a_decode_error() {
    let dir = folder("batch-order", &["z.png", "broken.png", "a.png", "last.png"]);
    let mut broken = sample();
    broken.truncate(33);
    fs::write(dir.join("broken.png"), broken).unwrap();
    let run = slimdeer(&dir, &["--json", "z.png", "broken.png", "a.png", "last.png"]);
    assert_eq!(run.status.code(), Some(1));
    let stdout = String::from_utf8(run.stdout).unwrap();
    let lines: Vec<_> = stdout.lines().collect();
    assert_eq!(lines.len(), 3);
    for (line, name) in lines.iter().zip(["z.png", "a.png", "last.png"]) {
        assert!(line.contains(name), "{line}");
    }
    assert!(String::from_utf8_lossy(&run.stderr).contains("broken.png"));
    assert!(!dir.join("broken.min.png").exists());
    assert_eq!(fs::read(dir.join("z.min.png")).unwrap(), fs::read(dir.join("last.min.png")).unwrap());
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "jpeg")]
#[test]
fn mixed_batch_keeps_each_format_extension_and_report_order() {
    let dir = folder("mixed-batch", &["second.png"]);
    let jpeg = mozjpeg::encode(&[85; 32 * 32], 32, 32, 1, &Default::default(), None, None).unwrap();
    fs::write(dir.join("first.jpeg"), &jpeg).unwrap();
    fs::write(dir.join("third.jpg"), &jpeg).unwrap();
    let run = slimdeer(&dir, &["--json", "first.jpeg", "second.png", "third.jpg"]);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let reports = String::from_utf8(run.stdout).unwrap();
    assert_eq!(reports.lines().count(), 3);
    for (line, name) in reports.lines().zip(["first.min.jpeg", "second.min.png", "third.min.jpg"]) {
        assert!(line.contains(name), "{line}");
        assert!(dir.join(name).is_file());
    }
    assert!(is_png(&dir.join("second.min.png")));
    assert_eq!(fs::read(dir.join("first.min.jpeg")).unwrap(), slimdeer::compress_jpeg(&jpeg, &Default::default()).unwrap().jpeg);
    fs::remove_dir_all(dir).unwrap();
}
