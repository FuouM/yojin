//! WebGPU convolutions against the CPU backend, at input channel counts that are a multiple of 3 but not of 4:
//! the WebGPU plugin EP 0.5.0 computed those wrong (about 0 dB). See README "Develop" for running it without a GPU.
//!
//! The sessions are built with `ort` directly, not with `yojin::runtime`: a software adapter is not a GPU the
//! safety ledger knows, and a proof made on one must never admit a graph on a real GPU.

use std::path::Path;

use ort::{
    environment::Environment,
    session::{Session, builder::SessionBuilder},
    value::Tensor,
};

const CHANNELS: [usize; 3] = [6, 9, 18];
const H: usize = 24;
const W: usize = 20;

/// Fixed pseudo-random input in [-1, 1).
fn noise(len: usize) -> Vec<f32> {
    let mut s = 0x2545_f491_u32;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect()
}

fn run(builder: SessionBuilder) -> Vec<Vec<f32>> {
    let mut builder = builder;
    let mut session = builder.commit_from_file(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/conv_channels.onnx")).unwrap();
    let feeds: Vec<(String, Tensor<f32>)> =
        CHANNELS.iter().map(|&c| (format!("x{c}"), Tensor::from_array(([1, c, H, W], noise(c * H * W))).unwrap())).collect();
    let out = session.run(feeds).unwrap();
    CHANNELS.iter().map(|c| out[format!("y{c}").as_str()].try_extract_tensor::<f32>().unwrap().1.to_vec()).collect()
}

fn environment(dir: &Path) -> Environment {
    let lib = |name: &str| dir.join(format!("{}{name}{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX));
    let env = ort::init_from(lib("onnxruntime")).unwrap().with_name("yojin-test").with_telemetry(false).build().unwrap();
    env.register_ep_library("webgpu", lib("onnxruntime_providers_webgpu")).unwrap();
    env
}

#[test]
#[ignore = "needs YOJIN_RUNTIME_DIR (download_ort) and a WebGPU device"]
fn convolutions_match_the_cpu() {
    let dir = std::env::var("YOJIN_RUNTIME_DIR").expect("YOJIN_RUNTIME_DIR: the folder download_ort wrote to");
    let env = environment(Path::new(&dir));
    let devices: Vec<_> = env.devices().filter(|d| d.ep().is_ok_and(|ep| ep == "WebGpuExecutionProvider")).take(1).collect();
    assert!(!devices.is_empty(), "no WebGPU device found");

    let want = run(Session::builder(&env).unwrap());
    let webgpu = Session::builder(&env).unwrap().with_disable_cpu_fallback().unwrap();
    let got = run(webgpu.with_devices(devices, None).unwrap());
    for ((c, want), got) in CHANNELS.iter().zip(&want).zip(&got) {
        let signal: f64 = want.iter().map(|&a| f64::from(a).powi(2)).sum();
        let error: f64 = want.iter().zip(got).map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
        let db = 10.0 * (signal / error.max(1e-30)).log10();
        println!("{c} input channels: {db:.1} dB");
        assert!(db > 80.0, "{c} input channels: WebGPU matches the CPU to only {db:.1} dB");
    }
}
