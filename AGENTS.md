# yojin — agent notes

Guarded ONNX Runtime crate shared by desktop apps (Sabitori). Read README.md.

- App-agnostic: no model families, DSP or UI here. Anything model-specific stays in the app, pool factors too (`plan` takes them as data, `calibrate` measures them).
- A session runs on exactly the backend it was given; GPU sessions set `session.disable_cpu_ep_fallback`. No silent fallbacks.
- Memory safety first: every app job runs under `guard::MemoryGuard`; every `session.run` goes through `run_with_options(.., guard.run_options())`. VRAM limit = OS budget minus `gpu::Gpu::headroom` (a quarter of the budget, at least `MIN_HEADROOM` = 1 GB) or the user's cap, up to `gpu::Gpu::ceiling` (budget minus `MIN_HEADROOM`); the guard also trips when usage comes within `guard::BUDGET_MARGIN` (256 MB) of the current OS budget (other processes took VRAM); RAM/commit floor `guard::RAM_FLOOR` (4 GB).
- GPU hang safety: GPU sessions take `SessionConfig::safety`; every run goes through `runtime::Model` (`run`/`run_binding`), never the bare session, so the gate, the reset sentinel and the ledger see it. A lockout is cleared only by a person (`Ledger::clear`); code never clears it.
- Runtime versions are pinned in `download_ort.ps1`; keep `yojin_build::WINDOWS_LIBRARIES` in sync.
- No machine-specific paths in repo files; nothing written to per-user folders or C:.
- Verify: `cargo fmt --check`, `cargo clippy --workspace -- -D warnings`, `cargo test --workspace` (toolchain: see README "Develop"); then, in each app, `probe` on DirectML, WebGPU and CPU.
- Changes ship as tags (`vX.Y.Z`); apps pin a tag.
