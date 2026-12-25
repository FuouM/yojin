# yojin

*用心: caution, vigilance.* Guarded ONNX Runtime for desktop apps on DirectML, the WebGPU plugin EP (Dawn) and CPU. Used by [Sabitori](https://github.com/FuouM/Sabitori).

- **`yojin`**
  - `runtime`: one process-wide ORT environment; sessions run on exactly the backend asked for (`directml`, `webgpu`, `cpu`; `Backend::ALL`), GPU sessions with CPU fallback disabled; free input dims pinned per session; CPU sessions without intra-op spin-waiting (`default_cpu_threads`). Telemetry is off (`ORT_DISABLE_TELEMETRY=1` on Windows before the WebGPU plugin EP loads; its 1DS client otherwise uploads at teardown and can leave the process unkillable).
    - `SessionConfig::optimized_cache`: on DirectML and WebGPU the first load saves ONNX Runtime's optimized graph and later loads read it with graph optimization off; outputs are bit-identical. Keyed by the model file, runtime libraries, adapter and session options; CPU ignores it.
    - `Runtime::sessions(models, threads, check)`: parallel session loads in input order; `check` (the memory guard) runs after each.
    - `Runtime::device_memory(backend)`: the WebGPU device's memory info, for outputs one session keeps on the GPU (`IoBinding::bind_output_to_device`) for a later session; `None` elsewhere.
  - `gpu` (Windows): DXGI adapters, per-process VRAM budget and usage, the job limit (budget minus a headroom of a quarter of it, at least 1 GB; a user cap may set any limit up to `Gpu::ceiling`, the budget minus 1 GB).
  - `guard`: `MemoryGuard`, a 2 ms sampler that terminates the in-flight ORT run (`RunOptions::terminate`) when VRAM passes the limit, comes within 256 MB of the current OS budget (other processes took VRAM), or free RAM / free commit drops under 4 GB (`check` then fails with `Tripped`). `stopper()` hands out a `Stopper` that terminates the run the same way from another thread, for a user's cancel (`check` fails with `Stopped`). The sampler also keeps the VRAM and process private-commit peaks (`take_vram_peak`, `take_commit_peak`; `process_commit()`: Windows `PrivateUsage`, Linux `VmRSS + VmSwap` as an approximation).
  - `memory`: `Graph::read` streams an ONNX file's structure (tensor data seeked over, small constants read) and `Graph::peak_live` walks it in node order for the peak live activation bytes at pinned dims. Shape inference covers the conv, transformer and RNN operators of exported audio models, evaluating shape arithmetic (`Shape`/`Gather`/`Concat`/`Reshape`, `Slice`, `Split`, ...); an unresolved tensor counts as the largest known one.
  - `plan`: bounds before loading: `base_memory(backend)` (512 MiB, WebGPU 768 MiB) + weights + `Factor` x peak live memory (`bound`), `largest_fitting` (largest batch/rows whose bound fits a budget), and `DoesNotFit`, the error context of a refused load. Pool factors are per model family and stay in the app.
  - `calibrate`: measures a pool factor: per point (pinned dims) the static peak live memory against the VRAM (GPU) or private-commit (CPU) peak of a guarded load and two runs; reports each ratio `(delta - base - weights) / live` and the largest rounded up to 0.25. Stops at the first trip or failure, keeping the points measured.
  - `safety`: GPU hang safety. A `Ledger` (a JSON file the app places) holds proofs (graph sha256, backend, adapter vendor/device, ORT build), faults, a pending first run per process and a lockout. GPU sessions need `SessionConfig::safety` (`Safety { ledger, policy, shipped }`, `shipped`: proofs the app ships beside its graphs): `Policy::Proven` admits only graphs a proof covers (`Unproven` otherwise; a proof from any machine counts), `Policy::Prove` lets a graph's first run record its proof. A device lost (DirectML 887A0005/6/7/20, WebGPU device lost, or the adapter-reset sentinel: a D3D12 device per adapter whose removed reason turns non-zero on a driver reset (TDR) from any process, checked around every run and by the guard's sampler) records a fault and a lockout (`GpuLockout` for every later GPU session, also across processes) until `Ledger::clear`; outputs of a run during which the adapter reset are discarded. A process that dies during a first run leaves its pending entry, read as a fault on the next start. `Proofs::merge`/`Ledger::import`/`forget` carry proofs between machines. Runs go through `runtime::Model` (`run`, `run_binding`), which wraps the session with the gate.
  - `probe`: load a model and run it on zeros per backend: a first run, then `ProbeIo::runs` timed warm runs (load time, first run, median and fastest run, VRAM peak, finite outputs).
- **`yojin-build`**: `stage_runtime(dir)` for `build.rs`, copying the runtime libraries next to every built executable.
- **`download_ort.ps1 -Dest <dir>`**: fetches the pinned runtime (ONNX Runtime 1.24.4 DirectML build, DirectML 1.15.4, WebGPU plugin EP 0.6.0, Vulkan loader 1.4.341.0), and each library's license and third-party notices into `<dir>\runtime-licenses\<library>\` for apps to ship with the DLLs.

## Use

```toml
[dependencies]
yojin = { git = "https://github.com/FuouM/yojin", tag = "v0.1.6" }

[build-dependencies]
yojin-build = { git = "https://github.com/FuouM/yojin", tag = "v0.1.6" }
```

```rust
// build.rs: libraries fetched into the app's repo root by download_ort.ps1 -Dest .
fn main() {
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    yojin_build::stage_runtime(&root);
}
```

## Develop

Needs a Rust toolchain with edition 2024 support.

```powershell
cargo fmt --check
cargo clippy --workspace -- -D warnings
cargo test --workspace
```

`memory::tests::coverage_on_models` (ignored) runs the shape inference over every `.onnx` under `YOJIN_MODELS_DIR`. GPU behaviour is verified in the apps (`probe` on all three backends).

`tests/webgpu_conv.rs` (ignored) compares WebGPU convolutions with the CPU backend; plugin EP 0.5.0 fails it. It needs no GPU: on Linux, Mesa's software Vulkan driver and `ORT_WEBGPU_EP_ALLOW_SOFTWARE_ADAPTER=1` run it on the CPU:

```sh
sudo apt-get install -y mesa-vulkan-drivers libvulkan1
bash download_ort.sh .runtime
ORT_DISABLE_TELEMETRY=1 ORT_WEBGPU_EP_ALLOW_SOFTWARE_ADAPTER=1 YOJIN_RUNTIME_DIR="$PWD/.runtime" cargo test -p yojin --test webgpu_conv -- --ignored
```

## License

MIT.
