//! Derive x86-64's two runtime dispatch tables from the checked-in C
//! prototypes. Keep the generic headers and the ARM / wasm tables independent.
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::{env, fs};

pub fn config(generic: &Path) -> PathBuf {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("x86_64");
    let dir = out.join("config");
    fs::create_dir_all(&dir).unwrap();
    let mut kernels = BTreeMap::new();
    for symbol in include_str!("kernels.txt").lines() {
        let name = ["_avx2", "_sse4_1", "_sse2"].iter().find_map(|isa| symbol.strip_suffix(isa)).expect("unknown x86 ISA");
        assert!(kernels.insert(name, symbol).is_none(), "duplicate x86 kernel {name}");
    }
    for file in ["av1_rtcd.h", "aom_dsp_rtcd.h"] {
        let header = fs::read_to_string(generic.join("config").join(file)).unwrap();
        fs::write(dir.join(file), dispatch(&header, &mut kernels)).unwrap();
    }
    assert!(kernels.is_empty(), "missing C prototypes for {kernels:?}");

    // Only the SIMD sources should see the x86 intrinsics in aom_simd.h.
    let mut config = fs::read_to_string(generic.join("config/aom_config.h")).unwrap();
    for flag in ["AOM_ARCH_X86_64", "HAVE_SSE2", "HAVE_SSSE3", "HAVE_SSE4_1", "HAVE_AVX", "HAVE_AVX2", "CONFIG_EXCLUDE_SIMD_MISMATCH"] {
        let line = format!("#define {flag} 0");
        assert!(config.contains(&line));
        config = config.replace(&line, &format!("#ifdef SLIMDEER_AOM_SIMD\n#define {flag} 1\n#else\n{line}\n#endif"));
    }
    fs::write(dir.join("aom_config.h"), config).unwrap();
    out
}

// libaom declares each generic entry as a prototype followed by an alias.
// Replace only the allowlisted aliases with typed pointers, initialized once
// by av1_initialize_enc before the predictor tables or any workers use them.
fn dispatch(header: &str, kernels: &mut BTreeMap<&str, &str>) -> String {
    let mut result = String::new();
    let mut setup = String::new();
    let mut lines = header.lines().peekable();
    while let Some(line) = lines.next() {
        writeln!(result, "{line}").unwrap();
        let Some((ret, args)) = line.split_once("_c(") else { continue };
        let Some((ty, name)) = ret.rsplit_once(' ') else { continue };
        let Some(symbol) = kernels.remove(name) else { continue };
        assert_eq!(lines.next().unwrap(), format!("#define {name} {name}_c"));
        writeln!(result, "{ty} {symbol}({args}").unwrap();
        // The wider kernels call these narrower implementations directly.
        if name.starts_with("aom_highbd_lpf_") && name.ends_with("_dual") && symbol.ends_with("_avx2") {
            writeln!(result, "{ty} {name}_sse2({args}").unwrap();
        } else if name == "av1_highbd_inv_txfm_add" {
            writeln!(result, "{ty} {name}_sse4_1({args}").unwrap();
        }
        writeln!(result, "RTCD_EXTERN {ty} (*{name})({args}").unwrap();
        writeln!(setup, "  {name} = simd ? {symbol} : {name}_c;").unwrap();
    }
    let init = "static void setup_rtcd_internal(void)\n{\n";
    assert!(result.contains(init));
    result.replace(init, &format!("extern int slimdeer_aom_has_avx2(void);\n{init}  const int simd = slimdeer_aom_has_avx2();\n{setup}"))
}
