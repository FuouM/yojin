//! Stages the ONNX Runtime libraries (fetched by yojin's `download_ort.ps1`)
//! next to every executable a build produces. Call [`stage_runtime`] from the
//! app's `build.rs`.
//!
//! The runtime loads `onnxruntime.dll` and the WebGPU plugin EP from the
//! executable directory; Windows resolves `DirectML.dll` and `dxcompiler.dll`
//! (Dawn's shader compiler) from the same place, and Dawn opens
//! `vulkan-1.dll` (the Vulkan loader) only from there: the copy the GPU driver
//! installs in System32 fails with "DynamicLib.Open: vulkan-1.dll Windows
//! Error: 87".

use std::path::{Path, PathBuf};

/// The libraries `download_ort.ps1` fetches on Windows, in the order it fetches them.
pub const WINDOWS_LIBRARIES: [&str; 5] =
    ["onnxruntime.dll", "DirectML.dll", "onnxruntime_providers_webgpu.dll", "dxcompiler.dll", "vulkan-1.dll"];

/// The libraries `download_ort.sh` fetches on Linux, in the order it fetches them.
pub const LINUX_LIBRARIES: [&str; 2] = ["libonnxruntime.so", "libonnxruntime_providers_webgpu.so"];

/// Copies [`WINDOWS_LIBRARIES`] (or [`LINUX_LIBRARIES`] on Linux) from `dir`
/// into the directory cargo puts this build's executables in. Panics (failing
/// the build) when a library is missing.
pub fn stage_runtime(dir: &Path) {
    let (libs, script): (&[&str], &str) = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("windows") => (&WINDOWS_LIBRARIES, "download_ort.ps1"),
        Ok("linux") => (&LINUX_LIBRARIES, "download_ort.sh"),
        _ => return,
    };
    let exe_dir = exe_dir();
    for &lib in libs {
        let src = dir.join(lib);
        println!("cargo:rerun-if-changed={}", src.display());
        if !src.exists() {
            panic!("{} missing; run {script} -Dest {}", src.display(), dir.display());
        }
        copy_if_changed(&src, &exe_dir.join(lib));
    }
}

/// target/<profile>: OUT_DIR is target/<profile>/build/<pkg>-<hash>/out
/// (classic layout) or target/<profile>/build/<pkg>/<hash>/out (cargo's newer
/// build-dir layout); executables land in the parent of `build`.
fn exe_dir() -> PathBuf {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("stage_runtime runs from a build script"));
    out.ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(Path::parent)
        .expect("OUT_DIR is not under target/<profile>/build")
        .to_path_buf()
}

fn copy_if_changed(src: &Path, dst: &Path) {
    let same = match (std::fs::metadata(src), std::fs::metadata(dst)) {
        (Ok(a), Ok(b)) => a.len() == b.len() && a.modified().ok() <= b.modified().ok(),
        _ => false,
    };
    if !same {
        std::fs::copy(src, dst).unwrap_or_else(|e| panic!("copy {} -> {}: {e}", src.display(), dst.display()));
    }
}
