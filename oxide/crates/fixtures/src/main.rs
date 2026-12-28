//! The tiles crate's per-primitive fixtures (#23): each primitive issue's cases run through the
//! tiles crate and through ThunderKittens (`tk/*.cu`, built by nvcc into the `--tk` library with
//! the nvcc tier's flags) on the same inputs and stream, compared byte for byte; a ported live
//! kernel runs against the tier's own build of it (`--tier`, its objects linked into one library);
//! a sync primitive TK lacks (`grid_sync`) runs litmus cases, each read checked against its write.
//!
//! Prints `FIXTURE <set>/<case> IDENTICAL|DIFFER` (a litmus case `PASS|FAIL`, its near-miss
//! `OBSERVED|UNOBSERVED`), then `FIXTURES_PASS` when every
//! gated case passes; exits non-zero otherwise.

mod broadcasts;
mod clusters;
mod grid_sync;
mod lcf;
mod live;
mod live_gemm;
mod live_maps;
mod live_rv;
mod live_sort;
mod maps;
mod masks;
mod norm_place;
mod rt;
mod rv;
mod sv_gl;
mod tma;
mod types;
mod wgmma_bf16;
mod wgmma_fp8;

use cuda_core::CudaContext;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |flag: &str| -> Result<String, Box<dyn std::error::Error>> {
        let i = args
            .iter()
            .position(|a| a == flag)
            .ok_or("usage: fixtures --tk <libtkfix.so> --tier <libtktier.so>")?;
        Ok(args
            .get(i + 1)
            .ok_or(format!("{flag} needs a path"))?
            .clone())
    };
    let (lib, tier_lib) = (arg("--tk")?, arg("--tier")?);
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let tk = unsafe { libloading::Library::new(&lib)? };
    let tier = unsafe { libloading::Library::new(&tier_lib)? };
    let failed = types::run(&ctx, &stream, &tk)?
        + tma::run(&ctx, &stream, &tk)?
        + rt::run(&ctx, &stream, &tk)?
        + rv::run(&ctx, &stream, &tk)?
        + sv_gl::run(&ctx, &stream, &tk)?
        + clusters::run(&ctx, &stream, &tk)?
        + wgmma_fp8::run(&ctx, &stream, &tk)?
        + wgmma_bf16::run(&ctx, &stream, &tk)?
        + maps::run(&ctx, &stream, &tk)?
        + broadcasts::run(&ctx, &stream, &tk)?
        + masks::run(&ctx, &stream, &tk)?
        + lcf::run(&ctx, &stream, &tk)?
        + live::run(&ctx, &stream, &tier)?
        + live_rv::run(&ctx, &stream, &tier)?
        + live_maps::run(&ctx, &stream, &tier)?
        + live_gemm::run(&ctx, &stream, &tier)?
        + live_sort::run(&ctx, &stream, &tier)?
        + grid_sync::run(&ctx, &stream)?
        + norm_place::run(&ctx, &stream, &tier)?;
    if failed > 0 {
        println!("FIXTURES_FAIL {failed}");
        std::process::exit(1);
    }
    println!("FIXTURES_PASS");
    Ok(())
}
