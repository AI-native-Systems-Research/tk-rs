//! TK's `#pragma unroll` over a register tile's constant trip counts, in any function.
//!
//! A rolled loop indexes a tile's registers at run time, which puts the tile in local memory.
//! cuda-oxide's `#[unroll]` asks its MIR importer to unroll a loop, but only inside `#[kernel]` and
//! `#[device]` functions, and a generic `#[device]` function is not always inlined, which leaves
//! its tile arguments in local memory too. So the tile helpers are plain `#[inline(always)]`
//! functions, and `unroll!` writes the marker `#[unroll]` itself expands to
//! (`cuda_device::thread::__unroll_config`, factor 0: full unroll of a constant trip count).

/// `#pragma unroll` for `for i in 0..N`: `unroll!(N, |i| { .. })`.
#[macro_export]
macro_rules! unroll {
    ($n:expr, |$i:ident| $body:block) => {
        for $i in 0..$n {
            ::cuda_device::thread::__unroll_config(
                const { ::cuda_device::thread::__unroll_factor(0) },
            );
            $body
        }
    };
}
