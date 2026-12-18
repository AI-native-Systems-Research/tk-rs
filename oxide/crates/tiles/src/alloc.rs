//! `shared_allocator<default_alignment>` and `tma_swizzle_allocator` (TK/common/util.cuh): a bump
//! allocator over dynamic shared memory, by shared-window offset.
//!
//! A kernel starts it at its dynamic shared memory (TK: `extern __shared__ alignment_dummy __shm[]`,
//! 128-byte aligned), and each allocation first rounds the offset up to its alignment, at run time
//! as TK does. An array allocation is an array type ([`Shared`] for `[A; N]`): TK's
//! `allocate<A, WARPS, STAGES>` is `allocate::<[[A; STAGES]; WARPS]>()`.

use crate::st::Shared;

/// `shared_allocator<ALIGN>`; sm_90's default alignment is 1024.
#[derive(Clone, Copy)]
pub struct SharedAllocator<const ALIGN: u32 = 1024> {
    pub ptr: u32,
}

/// `tma_allocator` and `tma_swizzle_allocator`: swizzled TMA modes need up to 1024-byte alignment.
pub type TmaAllocator = SharedAllocator<1024>;
pub type TmaSwizzleAllocator = SharedAllocator<1024>;

impl<const ALIGN: u32> SharedAllocator<ALIGN> {
    /// `shared_allocator(int *_ptr)`, at a shared-window offset.
    #[inline(always)]
    pub fn new(ptr: u32) -> Self {
        Self { ptr }
    }

    /// `align_ptr<alignment>()`.
    #[inline(always)]
    fn align_ptr<const A: u32>(&mut self) {
        if A > 0 {
            let p = self.ptr;
            if p % A != 0 {
                self.ptr = p + (A - p % A);
            }
        }
    }

    /// `allocate<A>()` at the default alignment.
    #[inline(always)]
    pub fn allocate<S: Shared>(&mut self) -> S {
        self.align_ptr::<ALIGN>();
        let at = S::at(self.ptr);
        self.ptr += S::BYTES;
        at
    }

    /// `allocate<alignment, A>()`.
    #[inline(always)]
    pub fn allocate_aligned<const A: u32, S: Shared>(&mut self) -> S {
        self.align_ptr::<A>();
        let at = S::at(self.ptr);
        self.ptr += S::BYTES;
        at
    }
}
