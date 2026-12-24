// SPDX-License-Identifier: Apache-2.0
//! Ahead-of-time CUDA kernel compilation, only under the `nvcc` feature.
//!
//! Every top-level `.cu` file under `kernels/` (not recursive, so the vendored
//! `kernels/thunderkittens/` tree is never compiled as a kernel) is compiled with nvcc for the
//! H100 (`sm_90a`) into one object, and the objects are archived into
//! `libscratchy_cuda_kernels.a` in `OUT_DIR`, which this crate links. Each kernel reaches Rust as
//! one `extern "C"` launcher (`src/kernels.rs`); its GPU code is the fatbin nvcc embeds in the
//! object, which the static CUDA runtime registers at program start.
//!
//! Without the `nvcc` feature this script spawns nothing and links nothing, so the crate builds on
//! any host with no CUDA toolchain. That is the build CI and the Mac use.
//!
//! The `nvcc` feature also builds the megakernel's executor (#67), the one Rust kernel the
//! runtime loads: `oxide/crates/executor`, copied with the crates it reads into `OUT_DIR` and
//! built there by `cargo oxide build` on `oxide/`'s own toolchain, then assembled by the toolkit's
//! `ptxas` into `executor.cubin`, which `runtime::executor` embeds. A kernel with stack or spills,
//! or a cubin without the executor's entry points, fails the build. This build is transitional
//! (#15): the cutover deletes nvcc and leaves `cargo oxide` and `ptxas`.
//!
//! No environment variable decides anything: the script reads only Cargo's own build-script
//! variables and `PATH`, which it searches for `nvcc` the way metal's `build.rs` runs `xcrun` from
//! `PATH`. The target arch is the `const` below, because the H100 is the only target.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The constants the kernels share with Rust: `cuda_header` is the header every kernel is
/// compiled with.
mod kernel_consts {
    include!("src/kernel_consts.rs");
}

/// The generated header's file name in `OUT_DIR`.
const CONSTS_HEADER: &str = "scratchy_consts.cuh";

/// The one compile target: Hopper with its architecture-specific instructions (WGMMA, TMA,
/// `setmaxnreg`). No `compute_90a` PTX is embedded, so the driver cannot JIT for another GPU.
const CUDA_ARCH: &str = "sm_90a";

/// Oldest CUDA toolkit (major, minor) the vendored ThunderKittens builds with.
const MIN_CUDA: (u32, u32) = (12, 8);

/// The static library the kernels are archived into.
const KERNEL_LIB: &str = "scratchy_cuda_kernels";

/// The one host-only C++ source, archived beside the kernels: the player's NVTX step ranges. It
/// lives outside `kernels/`, which holds ThunderKittens kernels only.
const HOST_SHIM: &str = "host/nvtx_step.cpp";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/kernel_consts.rs");
    println!("cargo:rerun-if-changed=../../kernels");
    println!("cargo:rerun-if-changed={HOST_SHIM}");
    println!("cargo:rerun-if-env-changed=PATH");
    for input in EXECUTOR_INPUTS {
        println!("cargo:rerun-if-changed=../../{input}");
    }

    // The toolchain-free tier: no nvcc, no GPU, nothing linked.
    if std::env::var_os("CARGO_FEATURE_NVCC").is_none() {
        return;
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernel_dir = manifest_dir.join("../../kernels");

    let nvcc = find_nvcc();
    require_min_cuda(&nvcc);
    // `<root>/bin/nvcc`: the toolkit root is the executable's grandparent.
    let cuda_root = nvcc
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| panic!("nvcc at {} has no <root>/bin/ parent", nvcc.display()));

    let mut sources: Vec<_> = std::fs::read_dir(&kernel_dir)
        .unwrap_or_else(|e| panic!("read {} failed: {e}", kernel_dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("cu"))
        .collect();
    sources.sort();

    let header = out_dir.join(CONSTS_HEADER);
    std::fs::write(&header, kernel_consts::cuda_header())
        .unwrap_or_else(|e| panic!("write {} failed: {e}", header.display()));

    let mut objects: Vec<PathBuf> = sources
        .iter()
        .map(|src| compile_kernel(&nvcc, src, (&kernel_dir, &header), &out_dir))
        .collect();
    objects.push(compile_host(
        &nvcc,
        &manifest_dir.join(HOST_SHIM),
        cuda_root,
        &out_dir,
    ));

    // Archive with nvcc itself, so no separate `ar` is needed.
    let lib = out_dir.join(format!("lib{KERNEL_LIB}.a"));
    let _ = std::fs::remove_file(&lib);
    let status = Command::new(&nvcc)
        .arg("--lib")
        .arg("-o")
        .arg(&lib)
        .args(&objects)
        .status()
        .unwrap_or_else(|e| panic!("spawn `{} --lib` failed: {e}", nvcc.display()));
    if !status.success() {
        panic!("`nvcc --lib` failed to archive {}", lib.display());
    }

    build_executor(&manifest_dir.join("../.."), cuda_root, &out_dir);

    let lib64 = cuda_root.join("lib64");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={KERNEL_LIB}");
    println!("cargo:rustc-link-search=native={}", lib64.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    // The toolkit's stub `libcuda.so` satisfies the linker; at run time the real driver library is
    // found through `LD_LIBRARY_PATH` (`/usr/local/nvidia/lib64` on GKE).
    println!(
        "cargo:rustc-link-search=native={}",
        lib64.join("stubs").display()
    );
    println!("cargo:rustc-link-lib=dylib=cuda");
    // ThunderKittens' host code uses the C++ standard library; `cudart_static` needs rt/pthread/dl.
    for lib in ["stdc++", "rt", "pthread", "dl"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}

/// What the executor's build reads, from the repository root: `oxide/`'s workspace (its manifest,
/// lock and toolchain, and its crates, which the workspace names) and the facts crate it reads.
const EXECUTOR_INPUTS: &[&str] = &[
    "oxide/Cargo.toml",
    "oxide/Cargo.lock",
    "oxide/rust-toolchain.toml",
    "oxide/crates",
    "crates/facts",
];

/// The executor's cubin in `OUT_DIR`, which `runtime::executor` embeds.
const EXECUTOR_CUBIN: &str = "executor.cubin";

/// The environment `cargo oxide` runs in: the toolchains' own variables, passed through as the
/// caller set them, and nothing of this build's (cargo's and rustup's would make it build with the
/// root workspace's toolchain and target directory).
const OXIDE_ENV: &[&str] = &[
    "HOME",
    "USER",
    "TMPDIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDA_TOOLKIT_PATH",
    "LIBCLANG_PATH",
    "LLVM_CONFIG_PATH",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
];

/// `oxide/crates/executor` built for [`CUDA_ARCH`] by `cargo oxide` into PTX, then assembled by
/// the toolkit's `ptxas` into `OUT_DIR/executor.cubin`, held to 0 bytes of stack and spills and to
/// the executor's entry points (`executor::ENTRY`, `executor::NEAR_MISS_ENTRY`).
fn build_executor(root: &Path, cuda_root: &Path, out_dir: &Path) {
    use scratchy_target_cuda_facts::executor::{ENTRY, NEAR_MISS_ENTRY};
    let src = out_dir.join("oxide-src");
    let _ = std::fs::remove_dir_all(&src);
    for input in EXECUTOR_INPUTS {
        copy_tree(&root.join(input), &src.join(input));
    }
    let ptx_dir = out_dir.join("oxide-ptx");
    let _ = std::fs::remove_dir_all(&ptx_dir);
    std::fs::create_dir_all(&ptx_dir)
        .unwrap_or_else(|e| panic!("create {} failed: {e}", ptx_dir.display()));
    let crate_dir = src.join("oxide/crates/executor");
    let mut cmd = Command::new("cargo");
    cmd.args(["oxide", "build", "--arch", CUDA_ARCH])
        .current_dir(&crate_dir)
        .env_clear()
        .env("CUDA_OXIDE_PTX_DIR", &ptx_dir)
        .env("CARGO_TARGET_DIR", out_dir.join("oxide-target"));
    // `PATH` without rustup's toolchain directories, so `oxide/rust-toolchain.toml` picks the
    // toolchain; every `CUDA_OXIDE_*` the caller set (cargo-oxide's own toolchain settings, such as
    // its `llc`) but the PTX directory, which is this build's.
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(
        std::env::split_paths(&path).filter(|p| !p.to_string_lossy().contains("/toolchains/")),
    )
    .expect("PATH's own entries join");
    cmd.env("PATH", path);
    for (k, v) in std::env::vars_os() {
        let key = k.to_string_lossy();
        let oxide = key.starts_with("CUDA_OXIDE_") && key != "CUDA_OXIDE_PTX_DIR";
        if oxide || OXIDE_ENV.contains(&key.as_ref()) {
            cmd.env(&k, v);
        }
    }
    let status = cmd.status().unwrap_or_else(|e| {
        panic!(
            "spawn `cargo oxide build` failed: {e}. The `nvcc` feature builds the megakernel's \
             executor with cargo-oxide (scripts/oxide-build.sh installs it, LLVM 21 and \
             `oxide/`'s toolchain)"
        )
    });
    if !status.success() {
        panic!(
            "`cargo oxide build` of oxide/crates/executor failed (scripts/oxide-build.sh installs \
             cargo-oxide, LLVM 21 and `oxide/`'s toolchain)"
        );
    }
    let ptx = ptx_dir.join("scratchy_target_cuda_executor.ptx");
    let cubin = out_dir.join(EXECUTOR_CUBIN);
    let ptxas = cuda_root.join("bin").join("ptxas");
    let out = Command::new(&ptxas)
        .args(["-O3", "-v"])
        .arg(format!("-arch={CUDA_ARCH}"))
        .arg(&ptx)
        .arg("-o")
        .arg(&cubin)
        .output()
        .unwrap_or_else(|e| panic!("spawn `{}` failed: {e}", ptxas.display()));
    let report = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        panic!("ptxas failed on {}: {report}", ptx.display());
    }
    for line in report.lines() {
        if line.contains("bytes stack frame")
            && !line.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
        {
            panic!("the executor uses stack or spills (want 0 bytes of each): {report}");
        }
    }
    for entry in [ENTRY, NEAR_MISS_ENTRY] {
        if !report.contains(&format!("Compiling entry function '{entry}'")) {
            panic!("the executor's cubin has no entry point `{entry}`: {report}");
        }
    }
}

/// `src` copied to `dst`, a directory recursively, without its `target` directories or the PTX
/// and LLVM IR a `cargo oxide build` in it left.
fn copy_tree(src: &Path, dst: &Path) {
    if src.is_dir() {
        std::fs::create_dir_all(dst)
            .unwrap_or_else(|e| panic!("create {} failed: {e}", dst.display()));
        let entries =
            std::fs::read_dir(src).unwrap_or_else(|e| panic!("read {} failed: {e}", src.display()));
        for entry in entries.flatten() {
            let name = entry.file_name();
            let skip = name == "target"
                || (entry.path().extension())
                    .is_some_and(|x| x == "ptx" || x == "ll" || x == "cubin");
            if !skip {
                copy_tree(&entry.path(), &dst.join(name));
            }
        }
    } else {
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("create {} failed: {e}", parent.display()));
        }
        std::fs::copy(src, dst)
            .unwrap_or_else(|e| panic!("copy {} to {} failed: {e}", src.display(), dst.display()));
    }
}

/// The first executable file named `nvcc` on `PATH`.
fn find_nvcc() -> PathBuf {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .map(|dir| dir.join("nvcc"))
        .find(|candidate| is_executable(candidate))
        .unwrap_or_else(|| {
            panic!(
                "the `nvcc` feature of scratchy-target-cuda compiles the CUDA kernels and needs \
                 nvcc from CUDA {}.{} or newer on PATH, but no nvcc is on PATH. Install the CUDA \
                 toolkit {}.{}+ and put its bin/ on PATH, or build without the `nvcc` feature \
                 (the toolchain-free build CI uses).",
                MIN_CUDA.0, MIN_CUDA.1, MIN_CUDA.0, MIN_CUDA.1
            )
        })
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Fail the build, with a clear message, when `nvcc --version` reports a toolkit older than
/// `MIN_CUDA`, or output this script cannot read.
fn require_min_cuda(nvcc: &Path) {
    let out = Command::new(nvcc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("spawn `{} --version` failed: {e}", nvcc.display()));
    let text = String::from_utf8_lossy(&out.stdout);
    let version = parse_release(&text).unwrap_or_else(|| {
        panic!(
            "cannot read the CUDA release from `{} --version`; expected a line like \
             \"Cuda compilation tools, release 12.9, V12.9.86\", got: {text:?}",
            nvcc.display()
        )
    });
    if version < MIN_CUDA {
        panic!(
            "nvcc at {} is CUDA {}.{}; the vendored ThunderKittens (67845f5f) needs CUDA {}.{} or \
             newer. Upgrade the toolkit or build without the `nvcc` feature.",
            nvcc.display(),
            version.0,
            version.1,
            MIN_CUDA.0,
            MIN_CUDA.1
        );
    }
}

/// `(X, Y)` from the `release X.Y,` of nvcc's `--version` output.
fn parse_release(text: &str) -> Option<(u32, u32)> {
    let rest = text.split("release ").nth(1)?;
    let release = rest.split([',', ' ', '\n']).next()?;
    let (major, minor) = release.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// `nvcc -c <src> -o $OUT_DIR/<stem>.o` for host-only C++: no GPU arch and no ThunderKittens,
/// only the toolkit's headers (NVTX3's among them). nvcc's stderr is inherited.
fn compile_host(nvcc: &Path, src: &Path, cuda_root: &Path, out_dir: &Path) -> PathBuf {
    let stem = src.file_stem().unwrap().to_str().unwrap();
    let obj = out_dir.join(format!("{stem}.o"));
    let status = Command::new(nvcc)
        .args(["-std=c++20", "-O3", "-Xcompiler=-fPIC", "-DNDEBUG"])
        .arg("-I")
        .arg(cuda_root.join("include"))
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("spawn `{}` failed: {e}", nvcc.display()));
    if !status.success() {
        panic!("nvcc failed to compile {}", src.display());
    }
    obj
}

/// `nvcc -c kernels/<stem>.cu -o $OUT_DIR/<stem>.o` with the flags of ThunderKittens'
/// `kernels/common.mk` (`ARCH := SM90`, `CONFIG := standalone`), minus its link-only and
/// verbose-report flags, plus `-fPIC` for a library and `-include` of the shared constants'
/// `header`. nvcc's stderr is inherited.
fn compile_kernel(
    nvcc: &Path,
    src: &Path,
    (kernel_dir, header): (&Path, &Path),
    out_dir: &Path,
) -> PathBuf {
    let stem = src.file_stem().unwrap().to_str().unwrap();
    let obj = out_dir.join(format!("{stem}.o"));
    let tk = kernel_dir.join("thunderkittens");
    let status = Command::new(nvcc)
        .args(["-std=c++20", "-O3", "--use_fast_math"])
        .args(["--expt-extended-lambda", "--expt-relaxed-constexpr"])
        .arg("-forward-unknown-to-host-compiler")
        .args(["-Xcompiler=-Wno-psabi", "-Xcompiler=-fno-strict-aliasing"])
        .arg("-Xcompiler=-fPIC")
        .args(["-DNDEBUG", "-lineinfo", "-ftemplate-backtrace-limit=0"])
        .arg("-DKITTENS_SM90")
        .arg("-gencode")
        .arg(format!(
            "arch=compute_{a},code={CUDA_ARCH}",
            a = CUDA_ARCH.trim_start_matches("sm_")
        ))
        .arg("-I")
        .arg(tk.join("include"))
        .arg("-I")
        .arg(tk.join("prototype"))
        .arg("-I")
        .arg(kernel_dir)
        .arg("-include")
        .arg(header)
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("spawn `{}` failed: {e}", nvcc.display()));
    if !status.success() {
        panic!("nvcc failed to compile {}", src.display());
    }
    obj
}
