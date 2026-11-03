use std::env;
#[cfg(unix)]
use std::path::PathBuf;

fn main() {
    if env::var("CARGO_FEATURE_GPU").is_err() { return; }

    // ── CUDA library search paths ────────────────────────────────────────────
    // On Linux: use CUDA_PATH (full dev toolkit).
    // On Windows: CUDA_PATH may point to a runtime-only install; scan all
    // installed CUDA versions to find the one that has cufft.lib.
    let cuda_path = env::var("CUDA_PATH")
        .or_else(|_| env::var("CUDA_HOME"))
        .unwrap_or_else(|_| "/usr/local/cuda".to_string());

    #[cfg(unix)]
    {
        println!("cargo:rustc-link-search=native={cuda_path}/lib64");
        println!("cargo:rustc-link-search=native={cuda_path}/lib");
    }
    #[cfg(windows)]
    {
        let lib_dir = find_cuda_lib_dir_windows(&cuda_path);
        println!("cargo:rustc-link-search=native={lib_dir}");
    }
    println!("cargo:rustc-link-lib=cufft");

    // ── Compile CUDA kernels to PTX (Unix only) ─────────────────────────────
    // On Windows, nvcc requires a compatible MSVC toolchain (CUDA 12.x supports
    // VS 2017-2022; VS 2025 is not supported).  The kernel is compiled at
    // runtime via NVRTC on Windows instead.
    //
    // Two variants cover the lab GPU range currently seen on Linux nodes:
    //   sm52 -- Maxwell (GTX TITAN X, the oldest GPU in the lab)
    //   sm61 -- Pascal  (GTX 1080, the previous floor before the TITAN X was
    //                    added to a SLURM node)
    // PTX is only forward-JIT-compatible, so anything older than sm52 falls
    // back to an NVRTC runtime compile targeting the exact detected
    // architecture (see select_ptx-equivalent logic in src/main.rs).
    #[cfg(unix)]
    {
        compile_kernel("xcorr", "52");
        compile_kernel("xcorr", "61");
    }
}

// On Windows: find the CUDA version that actually ships cufft.lib.
// CUDA splits runtime and dev components in some installs, so CUDA_PATH may
// point to a runtime-only package that has no .lib files.
#[cfg(windows)]
fn find_cuda_lib_dir_windows(cuda_path: &str) -> String {
    use std::path::Path;

    // Try the standard subdirs of the provided CUDA_PATH first.
    for suffix in &[r"\lib\x64", r"\lib"] {
        let dir = format!("{cuda_path}{suffix}");
        if Path::new(&format!("{dir}\\cufft.lib")).exists() {
            return dir;
        }
    }

    // Fallback: scan all installed CUDA versions under the standard root.
    let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if base.is_dir() {
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut candidates: Vec<String> = entries
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
                .map(|e| {
                    e.path().join("lib").join("x64")
                        .to_string_lossy().into_owned()
                })
                .filter(|d| Path::new(&format!("{d}\\cufft.lib")).exists())
                .collect();
            candidates.sort_by(|a, b| b.cmp(a)); // newest first
            if let Some(d) = candidates.first() {
                return d.clone();
            }
        }
    }

    format!("{cuda_path}\\lib\\x64") // last resort
}

#[cfg(unix)]
fn compile_kernel(name: &str, sm: &str) {
    use std::process::Command;

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let src_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("src").join("kernels");
    let cu  = src_dir.join(format!("{name}.cu"));
    let ptx = out_dir.join(format!("{name}_sm{sm}.ptx"));

    println!("cargo:rerun-if-changed={}", cu.display());

    let nvcc = find_nvcc();
    let status = Command::new(&nvcc)
        .args([
            "--ptx",
            "-arch", &format!("compute_{sm}"),
            "--use_fast_math",
            "-o", ptx.to_str().unwrap(),
            cu.to_str().unwrap(),
        ])
        .status()
        .unwrap_or_else(|e| panic!(
            "Failed to run nvcc ({:?}): {e}\n  \
             Install the CUDA toolkit or set CUDA_PATH / CUDA_HOME.", nvcc
        ));
    assert!(status.success(), "nvcc failed compiling {} for sm_{}", cu.display(), sm);
}

#[cfg(unix)]
fn find_nvcc() -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH").or_else(|_| env::var("CUDA_HOME")) {
        let candidate = PathBuf::from(&p).join("bin").join("nvcc");
        if candidate.exists() { return candidate; }
    }
    let default = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if default.exists() { return default; }
    PathBuf::from("nvcc")
}
