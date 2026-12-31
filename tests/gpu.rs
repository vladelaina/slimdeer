//! Run explicitly on a machine with a supported OpenCL device:
//! cargo test --release --test gpu -- --ignored
#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

use slimdeer::{codec, compress, search::Scorer, Device, Settings, RGBA};

fn pixels(w: usize, h: usize, alpha: bool) -> Vec<RGBA> {
    (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            RGBA::new(x as u8, y as u8, (i * 13) as u8, if alpha { (i * 71) as u8 } else { 255 })
        })
        .collect()
}

#[test]
#[ignore = "requires OpenCL GPU"]
fn gpu_scores_match_cpu_for_odd_sizes_enlargement_padding_and_alpha() {
    eprintln!("GPU: {}", Device::Gpu.name().unwrap());
    for (w, h) in [(17, 19), (16, 16), (31, 17), (33, 32), (317, 189), (174, 131), (15, 13), (271, 3), (1, 1)] {
        for alpha in [false, true] {
            let source = pixels(w, h, alpha);
            let cpu = Scorer::new(&source, w, h).unwrap();
            let gpu = Scorer::on_device(&source, w, h, Device::Gpu).unwrap();
            let mut other = source.clone();
            for change in 0..3 {
                for p in &mut other {
                    if change == 1 {
                        p.r &= 0xf0;
                        p.g &= 0xf8;
                    }
                    if change == 2 {
                        p.a = if alpha { 255 } else { 197 };
                    }
                }
                let expected = cpu.score(&other).unwrap();
                let actual = gpu.score(&other).unwrap();
                assert!((expected - actual).abs() < 1e-6, "{w}x{h}, alpha={alpha}, change={change}: {expected} vs {actual}");
            }
            assert!(gpu.score(&other[1..]).is_err());
        }
    }
}

#[test]
#[ignore = "requires OpenCL GPU"]
fn streamed_gpu_channels_match_whole_image_scores() {
    // Just above the switch to one channel per pass, including odd rows/columns.
    let (w, h) = (3201, 2501);
    let mut image = pixels(w, h, false);
    let gpu = Scorer::on_device(&image, w, h, Device::Gpu).unwrap();
    let cpu = Scorer::new(&image, w, h).unwrap();
    for pixel in &mut image {
        pixel.b &= 0xf8;
    }
    let expected = cpu.score(&image).unwrap();
    let actual = gpu.score(&image).unwrap();
    assert!((expected - actual).abs() < 1e-6, "{expected} vs {actual}");
}

#[test]
#[ignore = "requires OpenCL GPU"]
fn opaque_palette_search_matches_cpu() {
    // The histogram is large enough to exercise GPU k-means.
    let (w, h) = (267, 143);
    let input = codec::encode_rgba(&pixels(w, h, false), w, h);
    let cpu = compress(&input, &Settings::default()).unwrap();
    let gpu = compress(&input, &Settings { device: Device::Gpu, ..Default::default() }).unwrap();
    assert_eq!(cpu.report.variant, gpu.report.variant);
    assert_eq!(cpu.report.colors, gpu.report.colors);
    assert!((cpu.report.score - gpu.report.score).abs() < 1e-6);
    assert!(cpu.png == gpu.png);
}

#[test]
#[ignore = "requires OpenCL GPU"]
fn translucent_indexed_scoring_matches_cpu() {
    let (w, h) = (271, 87);
    let input = codec::encode_rgba(&pixels(w, h, true), w, h);
    let cpu = compress(&input, &Settings::default()).unwrap();
    let gpu = compress(&input, &Settings { device: Device::Gpu, ..Default::default() }).unwrap();
    assert!((cpu.report.score - gpu.report.score).abs() < 1e-6);
    assert!(cpu.png == gpu.png);
}

#[cfg(feature = "webp")]
#[test]
#[ignore = "requires OpenCL GPU"]
fn webp_preview_is_repeatable_on_gpu() {
    let (w, h) = (701, 501);
    let settings = Settings { device: Device::Gpu, ..Default::default() };
    let input = codec::encode_rgba(&pixels(w, h, false), w, h);
    let first = slimdeer::compress_webp(&input, &settings).unwrap();
    let second = slimdeer::compress_webp(&input, &settings).unwrap();
    assert_eq!(first.json(), second.json());
    assert_eq!(first.score.to_bits(), second.score.to_bits());
    assert!(first.webp == second.webp);
    assert!(first.png.unwrap().png == second.png.unwrap().png);
}
