//! Guarded ONNX Runtime for desktop apps: sessions on exactly the backend asked
//! for (DirectML, the WebGPU plugin EP, CPU; never a silent fallback), DXGI
//! adapter and VRAM accounting, a per-job memory guard that stops an
//! in-flight run before the machine pages or runs out of memory, and memory
//! plans read from the ONNX file before a model loads, and a GPU safety gate:
//! GPU backends run only graphs proven on them, and the first GPU fault locks
//! GPU work until a person clears it.

pub mod calibrate;
#[cfg(any(windows, target_os = "linux"))]
pub mod gpu;
pub mod guard;
pub mod memory;
pub mod plan;
pub mod probe;
pub mod runtime;
pub mod safety;
