//! The tiles crate's per-primitive fixtures (#23): each primitive issue's cases run through the
//! tiles crate and through ThunderKittens (`tk/*.cu`, built by nvcc into the `--tk` library with
//! the nvcc tier's flags) on the same inputs and stream, compared byte for byte.
//!
//! Prints `FIXTURE <set>/<case> IDENTICAL|DIFFER`, then `FIXTURES_PASS` when every case is
//! identical; exits non-zero otherwise.

mod types;

use cuda_core::CudaContext;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let lib = match args.iter().position(|a| a == "--tk") {
        Some(i) => args.get(i + 1).ok_or("--tk needs a path")?.clone(),
        None => return Err("usage: fixtures --tk <libtkfix.so>".into()),
    };
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let tk = unsafe { libloading::Library::new(&lib)? };
    let failed = types::run(&ctx, &stream, &tk)?;
    if failed > 0 {
        println!("FIXTURES_FAIL {failed}");
        std::process::exit(1);
    }
    println!("FIXTURES_PASS");
    Ok(())
}
