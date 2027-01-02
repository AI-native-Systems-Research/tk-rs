// SPDX-License-Identifier: Apache-2.0
//! ONE FORWARD'S BATCH, BUILT AT ONE DOOR — the sequences a forward runs, laid out in the rows of
//! the bucket that holds them.
//!
//! A forward's caller describes each sequence it runs ([`Sequence`]): the tokens already in its
//! cache (`prefix_len`), its new rows, its KV block table and its GDN state slot. The door
//! ([`Layout::new`]) picks the bucket, of the worker's tapes the smallest whose `bucket_m` holds
//! every sequence's rows (by its rows, not its place in the list), and builds every fact the
//! bucket's tape reads per row and per sequence: the padded input, each row's position and KV
//! slot, and each sequence's first row, length, used block-table entries and GDN start. A
//! sequence's first forward is the one at `prefix_len` 0, so whether its GDN state starts from
//! zero is derived here, never given.
//!
//! Rows are laid out in sequence order, each sequence's rows contiguous. The padding rows after
//! them hold token id 0 (or zero hidden bits), continue the last sequence's positions, and write
//! no KV slot ([`NO_SLOT`]).
//!
//! A [`Layout`] describes any number of sequences. A [`Batch`], what a forward plays, is a layout
//! its bucket's regions hold ([`sequences_held`]): a tape's KV and GDN regions hold a row a
//! sequence, the bucket's [`sequences`] (one for a prefill bucket, one a row for a decode bucket,
//! whose sequences are then one row each, sequence `s` at row `s`), and a tape with neither takes
//! one per row. The batch writes every row of those regions ([`Batch::block_table_rows`],
//! [`Batch::kv_sequence_rows`], [`Batch::gdn_sequence_rows`]), a row past its sequences a padding
//! sequence's: no block ([`NO_SLOT`]), no rows, no GDN slot ([`NO_SLOT`]).
//!
//! The door refuses only what is runtime data ([`BatchError`]): rows no bucket holds, a position
//! past `u32`, rows of another kind or size than the tape takes, a token outside its vocab, a
//! block or a slot outside the worker's pools or shared by two sequences, more sequences than
//! the regions hold, and a sequence of more than one row in regions of a row a sequence. A
//! sequence of no rows, and a batch of no sequences, cannot be written ([`NonEmpty`],
//! [`HiddenRows`]).
//!
//! Pure Rust with no toolchain, so its tests run in CI with no GPU.

use std::fmt;
use std::num::NonZeroU32;
use std::ops::Range;

use crate::kernel_consts::NO_SLOT;
use crate::tape::{CUDA_ACT_BYTES, CudaTape, KvTape, SequenceRegion, TapeInput, sequences};

/// A slice of at least one element.
pub struct NonEmpty<'s, T>(&'s [T]);

impl<T> Clone for NonEmpty<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for NonEmpty<'_, T> {}

impl<T: fmt::Debug> fmt::Debug for NonEmpty<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("NonEmpty").field(&self.0).finish()
    }
}

impl<'s, T> NonEmpty<'s, T> {
    /// `items`, or `None` when it is empty.
    pub const fn new(items: &'s [T]) -> Option<Self> {
        match items.is_empty() {
            true => None,
            false => Some(Self(items)),
        }
    }

    /// The one element `item`.
    pub const fn one(item: &'s T) -> Self {
        Self(std::slice::from_ref(item))
    }

    /// The elements.
    pub const fn get(self) -> &'s [T] {
        self.0
    }
}

/// A sequence's new rows of the embedded hidden, for a tape whose input is the hidden
/// ([`TapeInput::Hidden`], the layer-level fixtures): `rows` rows of the tape's width, row-major
/// bf16 bits.
#[derive(Clone, Copy, Debug)]
pub struct HiddenRows<'a> {
    pub rows: NonZeroU32,
    pub bits: &'a [u16],
}

/// A sequence's new rows, of the kind its tape takes.
#[derive(Clone, Copy, Debug)]
pub enum NewRows<'a> {
    /// One token id per row, for a tape that embeds them ([`TapeInput::TokenIds`]).
    TokenIds(NonEmpty<'a, u32>),
    /// Rows of the embedded hidden ([`TapeInput::Hidden`]).
    Hidden(HiddenRows<'a>),
}

impl NewRows<'_> {
    /// How many rows: at least one.
    fn count(&self) -> u64 {
        match self {
            Self::TokenIds(ids) => ids.get().len() as u64,
            Self::Hidden(h) => u64::from(h.rows.get()),
        }
    }
}

/// One sequence of a forward, as its caller describes it.
#[derive(Clone, Copy, Debug)]
pub struct Sequence<'a> {
    /// The sequence's tokens already in the KV cache: its new rows sit at positions `prefix_len,
    /// prefix_len + 1, …`. 0 is the sequence's first forward, whose GDN state starts from zero.
    pub prefix_len: u32,
    pub rows: NewRows<'a>,
    /// The blocks of the sequence's cached and new tokens, read when the tape has a KV cache: its
    /// first `⌈(prefix_len + rows) / block_size⌉` entries are used.
    pub block_table: &'a [u32],
    /// The sequence's state slot in the GDN pool, read when the tape has GDN layers.
    pub gdn_slot: u32,
}

/// The worker's pools, which a batch's blocks and slots index: their sizes, 0 for a pool the
/// worker does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pools {
    pub kv_blocks: u32,
    pub gdn_slots: u32,
}

/// Where a sequence's GDN state starts this forward: its slot, and whether it starts from zero
/// without reading the slot (`prefix_len` 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnStart {
    pub slot: u32,
    pub fresh: bool,
}

/// One sequence as the door laid it out in the bucket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceRows {
    /// Its first row in the bucket: its rows are `first_row .. first_row + q_len`.
    pub first_row: u32,
    pub q_len: NonZeroU32,
    pub prefix_len: u32,
    /// Its GDN start, when the tape has GDN layers.
    pub gdn: Option<GdnStart>,
    /// Its used block-table entries, in [`Layout`]'s ([`Layout::blocks`]).
    blocks: Range<usize>,
}

/// A bucket's input, padded to its rows: what the forward uploads into the tape's input span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input<'b> {
    /// `bucket_m` token ids.
    TokenIds(&'b [u32]),
    /// The embedded hidden, the input span's bf16 bits.
    Hidden(&'b [u16]),
}

/// How many sequences `tape`'s regions hold: its bucket's [`sequences`] when it has a KV cache or
/// GDN layers (their regions hold a row a sequence), else one per row.
pub fn sequences_held(tape: &CudaTape) -> usize {
    match has_sequence_regions(tape) {
        true => sequences(tape.bucket_m) as usize,
        false => tape.bucket_m as usize,
    }
}

/// Whether `tape` has per-sequence regions: a KV cache or GDN layers.
fn has_sequence_regions(tape: &CudaTape) -> bool {
    tape.kv.is_some() || tape.gdn.is_some()
}

/// Why the door built no batch. Each names the sequence (its index in the caller's list) it is
/// about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchError {
    /// No bucket holds the sequences' `rows` rows; the largest holds `largest`.
    NoBucket { rows: u64, largest: u32 },
    /// There is no bucket `bucket`; the worker has `buckets`.
    Bucket { bucket: usize, buckets: usize },
    /// Bucket `bucket`'s `bucket_m` rows do not hold the sequences' `rows`.
    BucketTooSmall {
        bucket: usize,
        bucket_m: u32,
        rows: u64,
    },
    /// The sequence's rows, from `prefix_len`, or the padding rows after it, reach position
    /// `last`, past `u32`.
    Positions {
        sequence: usize,
        prefix_len: u32,
        last: u64,
    },
    /// The sequence's rows are not the kind the bucket takes (`takes`).
    InputKind {
        sequence: usize,
        takes: &'static str,
    },
    /// The sequence's hidden rows are `got` bf16; its rows of the tape's width are `want`.
    HiddenRows {
        sequence: usize,
        got: usize,
        want: u64,
    },
    /// Row `row` of the sequence is token `id`, outside the tape's `vocab`-row embedding table.
    TokenOutOfVocab {
        sequence: usize,
        row: usize,
        id: u32,
        vocab: u32,
    },
    /// The sequence is `tokens` tokens; a block table holds at most `max`.
    KvTooLong {
        sequence: usize,
        tokens: u64,
        max: u64,
    },
    /// The sequence's block table has `got` entries; its tokens need at least `need`, and the
    /// tape holds at most `max`.
    KvBlockTable {
        sequence: usize,
        got: usize,
        need: usize,
        max: usize,
    },
    /// Entry `entry` of the sequence's block table is block `block`, outside the pool's
    /// `num_blocks`.
    KvBlockOutsidePool {
        sequence: usize,
        entry: usize,
        block: u32,
        num_blocks: u32,
    },
    /// Block `block` is entries `first` and `second` of the sequence's block table.
    KvBlockRepeated {
        sequence: usize,
        block: u32,
        first: usize,
        second: usize,
    },
    /// Block `block` is in the block tables of sequences `first` and `second`.
    KvBlockShared {
        block: u32,
        first: usize,
        second: usize,
    },
    /// The sequence's GDN slot is `slot`, outside the pool's `num_slots`.
    GdnSlotOutsidePool {
        sequence: usize,
        slot: u32,
        num_slots: u32,
    },
    /// GDN slot `slot` is the state of sequences `first` and `second`.
    GdnSlotShared {
        slot: u32,
        first: usize,
        second: usize,
    },
    /// The padding rows given for a hidden input are `got` bf16; the bucket's padding rows of the
    /// tape's width are `want`.
    HiddenPadding { got: usize, want: u64 },
    /// Padding rows were given for a tape that takes token ids, whose padding rows are token 0.
    TokenIdPadding,
    /// The batch has `sequences` sequences; its bucket's regions hold `held`.
    TooManySequences { sequences: usize, held: usize },
    /// The sequence is `rows` rows, in a bucket whose regions hold `held` sequences, more than
    /// one: a decode bucket's, one row a sequence.
    OneRowSequences {
        sequence: usize,
        rows: u32,
        held: usize,
    },
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBucket { rows, largest } => write!(
                f,
                "the batch runs {rows} rows; the largest compiled CUDA bucket holds {largest}"
            ),
            Self::Bucket { bucket, buckets } => {
                write!(
                    f,
                    "bucket {bucket} does not exist; the worker has {buckets}"
                )
            }
            Self::BucketTooSmall {
                bucket,
                bucket_m,
                rows,
            } => write!(
                f,
                "the batch runs {rows} rows; bucket {bucket} holds {bucket_m}"
            ),
            Self::Positions {
                sequence,
                prefix_len,
                last,
            } => write!(
                f,
                "sequence {sequence}'s rows from position {prefix_len} reach position {last}, \
                 past u32"
            ),
            Self::InputKind { sequence, takes } => {
                write!(
                    f,
                    "sequence {sequence}'s rows are not the {takes} the bucket takes"
                )
            }
            Self::HiddenRows {
                sequence,
                got,
                want,
            } => write!(
                f,
                "sequence {sequence}'s hidden rows are {got} bf16; its rows of the tape's width \
                 are {want}"
            ),
            Self::TokenOutOfVocab {
                sequence,
                row,
                id,
                vocab,
            } => write!(
                f,
                "row {row} of sequence {sequence} is token {id}; the embedding table has {vocab} \
                 rows"
            ),
            Self::KvTooLong {
                sequence,
                tokens,
                max,
            } => write!(
                f,
                "sequence {sequence} is {tokens} tokens; a block table holds at most {max}"
            ),
            Self::KvBlockTable {
                sequence,
                got,
                need,
                max,
            } => write!(
                f,
                "sequence {sequence}'s block table has {got} entries; its tokens need {need}, and \
                 the tape holds at most {max}"
            ),
            Self::KvBlockOutsidePool {
                sequence,
                entry,
                block,
                num_blocks,
            } => write!(
                f,
                "entry {entry} of sequence {sequence}'s block table is block {block}, outside the \
                 pool's {num_blocks} blocks"
            ),
            Self::KvBlockRepeated {
                sequence,
                block,
                first,
                second,
            } => write!(
                f,
                "block {block} is entries {first} and {second} of sequence {sequence}'s block \
                 table; a block holds one range of tokens"
            ),
            Self::KvBlockShared {
                block,
                first,
                second,
            } => write!(
                f,
                "block {block} is in the block tables of sequences {first} and {second}; a block \
                 holds one sequence's tokens"
            ),
            Self::GdnSlotOutsidePool {
                sequence,
                slot,
                num_slots,
            } => write!(
                f,
                "sequence {sequence}'s GDN slot is {slot}, outside the pool's {num_slots} slots"
            ),
            Self::GdnSlotShared {
                slot,
                first,
                second,
            } => write!(
                f,
                "GDN slot {slot} is the state of sequences {first} and {second}; a slot holds one \
                 sequence's state"
            ),
            Self::HiddenPadding { got, want } => write!(
                f,
                "the padding rows are {got} bf16; the bucket's padding rows are {want}"
            ),
            Self::TokenIdPadding => write!(
                f,
                "a tape that takes token ids pads with token 0; it takes no padding rows"
            ),
            Self::TooManySequences { sequences, held } => write!(
                f,
                "the batch has {sequences} sequences; its bucket's regions hold {held}"
            ),
            Self::OneRowSequences {
                sequence,
                rows,
                held,
            } => write!(
                f,
                "sequence {sequence} is {rows} rows; its bucket's regions hold {held} sequences \
                 of one row each"
            ),
        }
    }
}

impl std::error::Error for BatchError {}

/// The index of the bucket that runs `rows` rows: of `tapes` (in whatever order), the smallest
/// whose `bucket_m` holds them, the first of equal ones.
fn choose_bucket(tapes: &[CudaTape], rows: u64) -> Result<usize, BatchError> {
    (tapes.iter().enumerate())
        .filter(|(_, t)| u64::from(t.bucket_m) >= rows)
        .min_by_key(|(_, t)| t.bucket_m)
        .map(|(ix, _)| ix)
        .ok_or(BatchError::NoBucket {
            rows,
            largest: tapes.iter().map(|t| t.bucket_m).max().unwrap_or(0),
        })
}

/// The bf16 a hidden input's row holds: the input span's over the tape's rows.
fn hidden_width(tape: &CudaTape) -> u64 {
    tape.input.span().bytes / CUDA_ACT_BYTES / u64::from(tape.bucket_m)
}

/// A bucket's input as it is laid out, row by row, and padded once every sequence is in.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Padded {
    TokenIds(Vec<u32>),
    Hidden(Vec<u16>),
}

impl Padded {
    /// `tape`'s input with no row in it yet.
    fn new(tape: &CudaTape) -> Self {
        match tape.input {
            TapeInput::TokenIds { .. } => {
                Self::TokenIds(Vec::with_capacity(tape.bucket_m as usize))
            }
            TapeInput::Hidden(span) => {
                Self::Hidden(Vec::with_capacity((span.bytes / CUDA_ACT_BYTES) as usize))
            }
        }
    }

    /// Push sequence `sequence`'s `rows`, checked to be of the kind and the size `tape` takes and,
    /// for token ids, inside its vocab.
    fn push(
        &mut self,
        tape: &CudaTape,
        sequence: usize,
        rows: &NewRows<'_>,
    ) -> Result<(), BatchError> {
        match (tape.input, rows, self) {
            (TapeInput::TokenIds { vocab, .. }, NewRows::TokenIds(ids), Self::TokenIds(out)) => {
                let ids = ids.get();
                if let Some((row, &id)) = ids.iter().enumerate().find(|&(_, &id)| id >= vocab) {
                    return Err(BatchError::TokenOutOfVocab {
                        sequence,
                        row,
                        id,
                        vocab,
                    });
                }
                out.extend_from_slice(ids);
                Ok(())
            }
            (TapeInput::Hidden(_), NewRows::Hidden(h), Self::Hidden(out)) => {
                let want = hidden_width(tape) * u64::from(h.rows.get());
                if h.bits.len() as u64 != want {
                    return Err(BatchError::HiddenRows {
                        sequence,
                        got: h.bits.len(),
                        want,
                    });
                }
                out.extend_from_slice(h.bits);
                Ok(())
            }
            (input, ..) => Err(BatchError::InputKind {
                sequence,
                takes: match input {
                    TapeInput::TokenIds { .. } => "token ids",
                    TapeInput::Hidden(_) => "hidden rows",
                },
            }),
        }
    }

    /// The input padded to `tape`'s span: token id 0 to `bucket_m` ids, or zero bits.
    fn pad(&mut self, tape: &CudaTape) {
        match self {
            Self::TokenIds(ids) => ids.resize(tape.bucket_m as usize, 0),
            Self::Hidden(rows) => {
                rows.resize((tape.input.span().bytes / CUDA_ACT_BYTES) as usize, 0)
            }
        }
    }
}

/// `s`'s used block-table entries, checked against `kv` and the pool: its tokens fit a block
/// table, the table has the entries they need and no more than the tape holds, and each used entry
/// is a distinct block inside the pool.
fn kv_blocks<'a>(
    kv: &KvTape,
    pools: Pools,
    sequence: usize,
    s: &Sequence<'a>,
    q_len: NonZeroU32,
) -> Result<&'a [u32], BatchError> {
    let tokens = u64::from(s.prefix_len) + u64::from(q_len.get());
    let max = u64::from(kv.max_blocks_per_seq) * u64::from(kv.block_size);
    if tokens > max {
        return Err(BatchError::KvTooLong {
            sequence,
            tokens,
            max,
        });
    }
    let need = tokens.div_ceil(u64::from(kv.block_size)) as usize;
    let max_entries = kv.max_blocks_per_seq as usize;
    let table = s.block_table;
    if table.len() < need || table.len() > max_entries {
        return Err(BatchError::KvBlockTable {
            sequence,
            got: table.len(),
            need,
            max: max_entries,
        });
    }
    let used = &table[..need];
    // A slot is a u32 below `u32::MAX` (the padding sentinel), so a block past the last one whose
    // slots fit is outside the pool too. A pool that large cannot be allocated on an H100.
    let num_blocks = pools.kv_blocks.min(NO_SLOT / kv.block_size);
    for (entry, &block) in used.iter().enumerate() {
        if block >= num_blocks {
            return Err(BatchError::KvBlockOutsidePool {
                sequence,
                entry,
                block,
                num_blocks,
            });
        }
        if let Some(first) = used[..entry].iter().position(|&b| b == block) {
            return Err(BatchError::KvBlockRepeated {
                sequence,
                block,
                first,
                second: entry,
            });
        }
    }
    Ok(used)
}

/// A forward's sequences laid out in the rows of their bucket, every per-row and per-sequence fact
/// built from them, for any number of sequences. Built only by [`Layout::new`] (or
/// [`Layout::in_bucket`]); it owns what it holds, so it borrows nothing of its caller's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    tapes: &'static [CudaTape],
    pools: Pools,
    bucket: usize,
    input: Padded,
    positions: Vec<u32>,
    slots: Option<Vec<u32>>,
    /// Every sequence's used block-table entries, in sequence order.
    blocks: Vec<u32>,
    sequences: Vec<SequenceRows>,
}

impl Layout {
    /// THE DOOR: lay `sequences` out in the bucket of `tapes` that holds their rows (the smallest,
    /// by its `bucket_m`), against the worker's `pools`.
    pub fn new(
        tapes: &'static [CudaTape],
        pools: Pools,
        sequences: NonEmpty<'_, Sequence<'_>>,
    ) -> Result<Self, BatchError> {
        let rows = (sequences.get().iter()).map(|s| s.rows.count()).sum();
        let bucket = choose_bucket(tapes, rows)?;
        Self::lay(tapes, bucket, pools, sequences.get())
    }

    /// [`Self::new`] in bucket `bucket` of `tapes`, which must hold the rows: for a set of tapes
    /// with twins of one `bucket_m` (a fixture's two lowerings of one canonical, a whole-arena
    /// fill), which rows cannot tell apart.
    pub fn in_bucket(
        tapes: &'static [CudaTape],
        bucket: usize,
        pools: Pools,
        sequences: NonEmpty<'_, Sequence<'_>>,
    ) -> Result<Self, BatchError> {
        let tape = tapes.get(bucket).ok_or(BatchError::Bucket {
            bucket,
            buckets: tapes.len(),
        })?;
        let rows = (sequences.get().iter()).map(|s| s.rows.count()).sum();
        if rows > u64::from(tape.bucket_m) {
            return Err(BatchError::BucketTooSmall {
                bucket,
                bucket_m: tape.bucket_m,
                rows,
            });
        }
        Self::lay(tapes, bucket, pools, sequences.get())
    }

    /// The layout of `sequences` in bucket `bucket`, which holds their rows.
    fn lay(
        tapes: &'static [CudaTape],
        bucket: usize,
        pools: Pools,
        sequences: &[Sequence<'_>],
    ) -> Result<Self, BatchError> {
        let tape = &tapes[bucket];
        let bucket_m = tape.bucket_m;
        let mut input = Padded::new(tape);
        let mut positions = Vec::with_capacity(bucket_m as usize);
        let mut slots = tape.kv.map(|_| Vec::with_capacity(bucket_m as usize));
        let mut blocks: Vec<u32> = Vec::new();
        let mut laid: Vec<SequenceRows> = Vec::with_capacity(sequences.len());
        let mut first_row = 0u32;
        for (sequence, s) in sequences.iter().enumerate() {
            // The bucket holds every row, so each sequence's count fits a u32.
            let q_len = (u32::try_from(s.rows.count()).ok().and_then(NonZeroU32::new))
                .expect("the bucket holds the sequence's rows, at least one");
            input.push(tape, sequence, &s.rows)?;
            // The last sequence's positions run on through the padding rows.
            let run = match sequence + 1 == sequences.len() {
                true => bucket_m - first_row,
                false => q_len.get(),
            };
            let last = u64::from(s.prefix_len) + u64::from(run) - 1;
            if last > u64::from(u32::MAX) {
                return Err(BatchError::Positions {
                    sequence,
                    prefix_len: s.prefix_len,
                    last,
                });
            }
            positions.extend((0..run).map(|r| s.prefix_len + r));
            let from = blocks.len();
            if let (Some(kv), Some(slots)) = (tape.kv, &mut slots) {
                let used = kv_blocks(&kv, pools, sequence, s, q_len)?;
                for &block in used {
                    let earlier = |l: &SequenceRows| blocks[l.blocks.clone()].contains(&block);
                    if let Some(first) = laid.iter().position(earlier) {
                        return Err(BatchError::KvBlockShared {
                            block,
                            first,
                            second: sequence,
                        });
                    }
                }
                let bs = u64::from(kv.block_size);
                // `pos < tokens`, so `pos / block_size` is a used entry, whose block is below
                // `NO_SLOT / block_size` (`kv_blocks`): the slot is below `NO_SLOT`.
                slots.extend((0..q_len.get()).map(|r| {
                    let pos = u64::from(s.prefix_len) + u64::from(r);
                    used[(pos / bs) as usize] * kv.block_size + (pos % bs) as u32
                }));
                blocks.extend_from_slice(used);
            }
            let gdn = match tape.gdn {
                Some(_) => {
                    let slot = s.gdn_slot;
                    if slot >= pools.gdn_slots {
                        return Err(BatchError::GdnSlotOutsidePool {
                            sequence,
                            slot,
                            num_slots: pools.gdn_slots,
                        });
                    }
                    let shared = laid
                        .iter()
                        .position(|l| l.gdn.is_some_and(|g| g.slot == slot));
                    if let Some(first) = shared {
                        return Err(BatchError::GdnSlotShared {
                            slot,
                            first,
                            second: sequence,
                        });
                    }
                    Some(GdnStart {
                        slot,
                        fresh: s.prefix_len == 0,
                    })
                }
                None => None,
            };
            laid.push(SequenceRows {
                first_row,
                q_len,
                prefix_len: s.prefix_len,
                gdn,
                blocks: from..blocks.len(),
            });
            first_row += q_len.get();
        }
        input.pad(tape);
        if let Some(slots) = &mut slots {
            slots.resize(bucket_m as usize, NO_SLOT);
        }
        Ok(Self {
            tapes,
            pools,
            bucket,
            input,
            positions,
            slots,
            blocks,
            sequences: laid,
        })
    }

    /// The layout with its padding rows' hidden `padding`, in place of zeros: for a tape whose
    /// input is the embedded hidden (the layer-level fixtures), which stands in for an embed whose
    /// padding rows hold token 0's row. `padding` is exactly the padding rows, `bucket_m` less the
    /// sequences' rows, of the tape's width. A token-id tape's padding rows are token 0
    /// ([`BatchError::TokenIdPadding`]).
    pub fn with_hidden_padding(mut self, padding: &[u16]) -> Result<Self, BatchError> {
        let tape = self.tape();
        let Padded::Hidden(bits) = &mut self.input else {
            return Err(BatchError::TokenIdPadding);
        };
        let last = self.sequences.last().expect("a layout has a sequence");
        let real = u64::from(last.first_row + last.q_len.get());
        let width = hidden_width(tape);
        let want = width * (u64::from(tape.bucket_m) - real);
        if padding.len() as u64 != want {
            return Err(BatchError::HiddenPadding {
                got: padding.len(),
                want,
            });
        }
        bits[(width * real) as usize..].copy_from_slice(padding);
        Ok(self)
    }

    /// The tapes the layout was built for: the worker's.
    pub fn tapes(&self) -> &'static [CudaTape] {
        self.tapes
    }

    /// The pools its blocks and slots were checked against: the worker's.
    pub fn pools(&self) -> Pools {
        self.pools
    }

    /// The bucket's index in [`Self::tapes`].
    pub fn bucket(&self) -> usize {
        self.bucket
    }

    /// The bucket's tape.
    pub fn tape(&self) -> &'static CudaTape {
        &self.tapes[self.bucket]
    }

    /// The input, padded to the bucket's rows: the tape's input span's bytes.
    pub fn input(&self) -> Input<'_> {
        match &self.input {
            Padded::TokenIds(ids) => Input::TokenIds(ids),
            Padded::Hidden(bits) => Input::Hidden(bits),
        }
    }

    /// Each row's position, `bucket_m` of them, padding rows included.
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }

    /// Each row's KV slot, `bucket_m` of them ([`NO_SLOT`] for a padding row), when the tape has a
    /// KV cache.
    pub fn slots(&self) -> Option<&[u32]> {
        self.slots.as_deref()
    }

    /// The sequences, in row order: at least one.
    pub fn sequences(&self) -> &[SequenceRows] {
        &self.sequences
    }

    /// Sequence `s`'s used block-table entries: the first `⌈(prefix_len + q_len) / block_size⌉`
    /// of its table, each a distinct block inside the pool that no other sequence uses; empty
    /// when the tape has no KV cache.
    pub fn blocks(&self, s: &SequenceRows) -> &[u32] {
        &self.blocks[s.blocks.clone()]
    }
}

/// What a forward plays: a [`Layout`] whose sequences its bucket's regions hold
/// ([`sequences_held`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch(Layout);

impl Batch {
    /// THE DOOR a forward's caller goes through: [`Layout::new`], held by its bucket's regions.
    pub fn build(
        tapes: &'static [CudaTape],
        pools: Pools,
        sequences: NonEmpty<'_, Sequence<'_>>,
    ) -> Result<Self, BatchError> {
        Self::of(Layout::new(tapes, pools, sequences)?)
    }

    /// [`Self::build`] in bucket `bucket`, as [`Layout::in_bucket`].
    pub fn in_bucket(
        tapes: &'static [CudaTape],
        bucket: usize,
        pools: Pools,
        sequences: NonEmpty<'_, Sequence<'_>>,
    ) -> Result<Self, BatchError> {
        Self::of(Layout::in_bucket(tapes, bucket, pools, sequences)?)
    }

    /// The batch with its padding rows' hidden `padding`: [`Layout::with_hidden_padding`].
    pub fn with_hidden_padding(self, padding: &[u16]) -> Result<Self, BatchError> {
        self.0.with_hidden_padding(padding).map(Self)
    }

    /// `layout`, when its bucket's regions hold its sequences: no more than they hold, and, in
    /// regions of more than one sequence, each one row.
    pub fn of(layout: Layout) -> Result<Self, BatchError> {
        let tape = layout.tape();
        let (sequences, held) = (layout.sequences.len(), sequences_held(tape));
        if sequences > held {
            return Err(BatchError::TooManySequences { sequences, held });
        }
        if has_sequence_regions(tape) && held > 1 {
            let many = (layout.sequences.iter().enumerate()).find(|(_, s)| s.q_len.get() != 1);
            if let Some((sequence, s)) = many {
                return Err(BatchError::OneRowSequences {
                    sequence,
                    rows: s.q_len.get(),
                    held,
                });
            }
        }
        Ok(Self(layout))
    }

    /// The batch's layout.
    pub fn layout(&self) -> &Layout {
        &self.0
    }

    /// The region rows of the batch's sequences, in order, then `None` for each padding sequence
    /// to the `rows` the region holds.
    fn region_rows(&self, rows: u32) -> impl Iterator<Item = Option<&SequenceRows>> {
        let live = self.0.sequences.iter().map(Some);
        live.chain(std::iter::repeat(None)).take(rows as usize)
    }

    /// Write the KV block table's rows into the front of `host`, [`SequenceRegion::kv_block_table`]
    /// of the bucket: row `s` sequence `s`'s used entries ([`Layout::blocks`]), then [`NO_SLOT`];
    /// a padding sequence's row all [`NO_SLOT`]. Returns the u32 written; `None`, writing nothing,
    /// when the tape has no KV cache. `host` holds at least the region (it panics otherwise).
    pub fn block_table_rows(&self, host: &mut [u32]) -> Option<usize> {
        let tape = self.0.tape();
        let region = SequenceRegion::kv_block_table(tape.bucket_m, tape.kv?.max_blocks_per_seq);
        let out = &mut host[..region.len()];
        let rows = out.chunks_exact_mut(region.entries as usize);
        for (row, s) in rows.zip(self.region_rows(region.rows)) {
            row.fill(NO_SLOT);
            if let Some(s) = s {
                let blocks = self.0.blocks(s);
                row[..blocks.len()].copy_from_slice(blocks);
            }
        }
        Some(region.len())
    }

    /// Write the KV sequence's rows into the front of `host`, [`SequenceRegion::kv_sequence`] of
    /// the bucket: row `s` sequence `s`'s `[prefix_len, q_len]`, a padding sequence's `[0, 0]`.
    /// Returns the u32 written; `None`, writing nothing, when the tape has no KV cache.
    pub fn kv_sequence_rows(&self, host: &mut [u32]) -> Option<usize> {
        let tape = self.0.tape();
        tape.kv?;
        let region = SequenceRegion::kv_sequence(tape.bucket_m);
        let out = &mut host[..region.len()];
        let rows = out.chunks_exact_mut(region.entries as usize);
        for (row, s) in rows.zip(self.region_rows(region.rows)) {
            let entries = s.map_or([0, 0], |s| [s.prefix_len, s.q_len.get()]);
            row.copy_from_slice(&entries);
        }
        Some(region.len())
    }

    /// Write the GDN sequence's rows into the front of `host`, [`SequenceRegion::gdn_sequence`] of
    /// the bucket: row `s` sequence `s`'s `[slot, q_len, fresh, 0]`, a padding sequence's
    /// `[NO_SLOT, 0, 0, 0]`. Returns the u32 written; `None`, writing nothing, when the tape has no
    /// GDN layers.
    pub fn gdn_sequence_rows(&self, host: &mut [u32]) -> Option<usize> {
        let tape = self.0.tape();
        tape.gdn?;
        let region = SequenceRegion::gdn_sequence(tape.bucket_m);
        let out = &mut host[..region.len()];
        let rows = out.chunks_exact_mut(region.entries as usize);
        for (row, s) in rows.zip(self.region_rows(region.rows)) {
            let entries = match s.and_then(|s| s.gdn.map(|g| (s, g))) {
                Some((s, g)) => [g.slot, s.q_len.get(), u32::from(g.fresh), 0],
                None => [NO_SLOT, 0, 0, 0],
            };
            row.copy_from_slice(&entries);
        }
        Some(region.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::{CUDA_KV_BLOCK_SIZE, CUDA_MAX_BLOCKS_PER_SEQ};
    use crate::tape::{ArenaLayout, ArenaOffset, ArenaSpan, GdnTape, KvClass};

    const NO_SPAN: ArenaSpan = ArenaSpan {
        offset: ArenaOffset(0),
        bytes: 0,
    };
    const VOCAB: u32 = 1000;
    /// The fixtures' hidden width.
    const W: u64 = 4;
    const POOLS: Pools = Pools {
        kv_blocks: 16,
        gdn_slots: 4,
    };

    #[derive(Clone, Copy)]
    enum Takes {
        Ids,
        Hidden,
    }

    /// A tape of `bucket_m` rows taking `takes`, with a KV cache and GDN layers as asked; nothing
    /// the door does not read is set.
    fn tape(bucket_m: u32, takes: Takes, kv: bool, gdn: bool) -> CudaTape {
        let span = |bytes| ArenaSpan {
            offset: ArenaOffset(0),
            bytes,
        };
        CudaTape {
            bucket_m,
            arena: ArenaLayout {
                colour_bytes: &[],
                colour_offsets: &[],
                total_bytes: 0,
            },
            input: match takes {
                Takes::Ids => TapeInput::TokenIds {
                    span: span(4 * u64::from(bucket_m)),
                    vocab: VOCAB,
                },
                Takes::Hidden => TapeInput::Hidden(span(2 * W * u64::from(bucket_m))),
            },
            result: NO_SPAN,
            weight_bytes: &[],
            steps: &[],
            rotary: None,
            rotary_local: None,
            kv: kv.then_some(KvTape {
                layers: &[0],
                kv_heads: 1,
                head_dim: 64,
                block_size: CUDA_KV_BLOCK_SIZE,
                max_blocks_per_seq: CUDA_MAX_BLOCKS_PER_SEQ,
                block_table: NO_SPAN,
                slot_mapping: NO_SPAN,
                sequence: NO_SPAN,
                classes: &[KvClass {
                    kv_heads: 1,
                    head_dim: 64,
                    window: None,
                }],
                layer_class: &[0],
            }),
            gdn: gdn.then_some(GdnTape {
                layers: &[1],
                num_k_heads: 1,
                num_v_heads: 1,
                head_k: 64,
                head_v: 64,
                conv_kernel: 4,
                sequence: NO_SPAN,
                scratch: NO_SPAN,
            }),
            moe: None,
            greedy: None,
            gemv_scratch: None,
            mega: &[],
        }
    }

    fn tapes(ms: &[u32], takes: Takes, kv: bool, gdn: bool) -> &'static [CudaTape] {
        Box::leak(ms.iter().map(|&m| tape(m, takes, kv, gdn)).collect())
    }

    /// A sequence of the token ids `ids` at `prefix_len`, over `table` and GDN slot `slot`.
    fn ids<'a>(ids: &'a [u32], prefix_len: u32, table: &'a [u32], slot: u32) -> Sequence<'a> {
        Sequence {
            prefix_len,
            rows: NewRows::TokenIds(NonEmpty::new(ids).expect("a row")),
            block_table: table,
            gdn_slot: slot,
        }
    }

    /// A sequence of `rows` hidden rows of `bits`, at `prefix_len`.
    fn hidden(bits: &[u16], rows: u32, prefix_len: u32) -> Sequence<'_> {
        Sequence {
            prefix_len,
            rows: NewRows::Hidden(HiddenRows {
                rows: NonZeroU32::new(rows).expect("a row"),
                bits,
            }),
            block_table: &[],
            gdn_slot: 0,
        }
    }

    fn lay(t: &'static [CudaTape], seqs: &[Sequence<'_>]) -> Result<Layout, BatchError> {
        Layout::new(t, POOLS, NonEmpty::new(seqs).expect("a sequence"))
    }

    fn batch(t: &'static [CudaTape], seqs: &[Sequence<'_>]) -> Result<Batch, BatchError> {
        Batch::build(t, POOLS, NonEmpty::new(seqs).expect("a sequence"))
    }

    /// qwen3.5-0.8b's buckets, as `CUDA_TAPES` orders them.
    const BUCKETS: [u32; 5] = [1, 512, 1024, 2048, 4096];

    #[test]
    fn a_batch_runs_in_the_smallest_bucket_that_holds_its_rows() {
        let t = tapes(&BUCKETS, Takes::Ids, false, false);
        for (n, want) in [
            (1, 1),
            (2, 512),
            (511, 512),
            (512, 512),
            (513, 1024),
            (4096, 4096),
        ] {
            let row = vec![7u32; n];
            let l = lay(t, &[ids(&row, 0, &[], 0)]).expect("a bucket holds it");
            assert_eq!(l.tape().bucket_m, want, "{n} rows");
            assert_eq!(t[l.bucket()].bucket_m, want, "{n} rows");
        }
        let row = vec![7u32; 4097];
        assert_eq!(
            lay(t, &[ids(&row, 0, &[], 0)]),
            Err(BatchError::NoBucket {
                rows: 4097,
                largest: 4096
            })
        );
    }

    /// The choice reads each tape's `bucket_m`, not its place in the list, and sums every
    /// sequence's rows.
    #[test]
    fn the_bucket_is_chosen_by_its_rows_not_its_position() {
        let t = tapes(&[2048, 1, 4096, 512, 1024], Takes::Ids, false, false);
        for (n, want) in [(1, 1), (2, 512), (513, 1024), (3000, 4096)] {
            let row = vec![7u32; n];
            let l = lay(t, &[ids(&row, 0, &[], 0)]).expect("a bucket holds it");
            assert_eq!(t[l.bucket()].bucket_m, want, "{n} rows");
        }
        let (a, b) = (vec![1u32; 300], vec![2u32; 300]);
        let l = lay(t, &[ids(&a, 0, &[], 0), ids(&b, 0, &[], 0)]).expect("two sequences");
        assert_eq!(l.tape().bucket_m, 1024, "300 + 300 rows");
    }

    /// A bucket given by its index runs the batch when it holds the rows, and the first of two
    /// twins is the one the rows choose.
    #[test]
    fn a_bucket_given_by_index_must_exist_and_hold_the_rows() {
        let t = tapes(&[1, 512, 1], Takes::Ids, false, false);
        let row = [5u32];
        let one = ids(&row, 0, &[], 0);
        assert_eq!(lay(t, &[one]).map(|l| l.bucket()), Ok(0));
        let twin = Layout::in_bucket(t, 2, POOLS, NonEmpty::one(&one)).expect("the twin");
        assert_eq!(twin.bucket(), 2);
        assert_eq!(
            Layout::in_bucket(t, 3, POOLS, NonEmpty::one(&one)),
            Err(BatchError::Bucket {
                bucket: 3,
                buckets: 3
            })
        );
        let two = [5u32, 6];
        assert_eq!(
            Layout::in_bucket(t, 0, POOLS, NonEmpty::one(&ids(&two, 0, &[], 0))),
            Err(BatchError::BucketTooSmall {
                bucket: 0,
                bucket_m: 1,
                rows: 2
            })
        );
    }

    /// Today's bytes: the ids padded with 0 to `bucket_m`, and the positions `start .. start +
    /// bucket_m`, the padding rows' included.
    #[test]
    fn inputs_are_padded_to_the_bucket_and_positions_run_through_it() {
        let t = tapes(&[1, 8], Takes::Ids, false, false);
        let b = batch(t, &[ids(&[5, 6, 7], 100, &[], 0)]).expect("a batch");
        let l = b.layout();
        assert_eq!(l.input(), Input::TokenIds(&[5, 6, 7, 0, 0, 0, 0, 0]));
        assert_eq!(l.positions(), (100..108).collect::<Vec<u32>>());
        assert_eq!(l.slots(), None, "no KV cache, no slots");
        // A decode: one row, at its own position.
        let b = batch(t, &[ids(&[42], 4095, &[], 0)]).expect("a decode");
        assert_eq!(b.layout().input(), Input::TokenIds(&[42]));
        assert_eq!(b.layout().positions(), [4095]);
        // The last row may sit at u32::MAX; one past it may not.
        assert!(batch(t, &[ids(&[1], u32::MAX, &[], 0)]).is_ok());
        assert_eq!(
            batch(t, &[ids(&[1, 2], u32::MAX, &[], 0)]),
            Err(BatchError::Positions {
                sequence: 0,
                prefix_len: u32::MAX,
                last: u64::from(u32::MAX) + 7,
            })
        );
    }

    /// Hidden rows are padded with zero bits to the input span, and must be the tape's width.
    #[test]
    fn hidden_rows_are_padded_with_zeros_and_must_be_the_tapes_width() {
        let t = tapes(&[4], Takes::Hidden, false, false);
        let bits: Vec<u16> = (1..=8).collect();
        let b = batch(t, &[hidden(&bits, 2, 0)]).expect("two rows");
        let mut want = bits.clone();
        want.resize(16, 0);
        assert_eq!(b.layout().input(), Input::Hidden(&want));
        assert_eq!(
            batch(t, &[hidden(&bits[..7], 2, 0)]),
            Err(BatchError::HiddenRows {
                sequence: 0,
                got: 7,
                want: 8
            })
        );
    }

    /// A fixture's padding rows replace the zeros, exactly the padding rows' bf16; a token-id
    /// tape's padding is token 0, given by no caller.
    #[test]
    fn a_hidden_inputs_padding_rows_may_be_given() {
        let t = tapes(&[4], Takes::Hidden, false, false);
        let bits: Vec<u16> = (1..=8).collect();
        let pad: Vec<u16> = (100..108).collect();
        let b = batch(t, &[hidden(&bits, 2, 0)]).expect("two rows");
        let padded = b
            .clone()
            .with_hidden_padding(&pad)
            .expect("two padding rows");
        let want: Vec<u16> = bits.iter().chain(&pad).copied().collect();
        assert_eq!(padded.layout().input(), Input::Hidden(&want));
        assert_eq!(
            b.clone().with_hidden_padding(&pad[..7]),
            Err(BatchError::HiddenPadding { got: 7, want: 8 })
        );
        let full: Vec<u16> = (0..16).collect();
        let b = batch(t, &[hidden(&full, 4, 0)]).expect("no padding");
        assert_eq!(b.clone().with_hidden_padding(&[]), Ok(b));
        let t = tapes(&[4], Takes::Ids, false, false);
        let b = batch(t, &[ids(&[1], 0, &[], 0)]).expect("a batch");
        assert_eq!(b.with_hidden_padding(&[]), Err(BatchError::TokenIdPadding));
    }

    /// What the worker once refused at every forward cannot be built: the input is always the
    /// span's bytes and of the tape's kind (`InputSize`, `InputKind`); there is one position per
    /// row, each `prefix_len + r` (`Positions`, `PositionsDisagree`); `q_len` is at least one and
    /// at most `bucket_m` (`KvQueryLength`, `GdnQueryLength`); the GDN start is fresh exactly at
    /// `prefix_len` 0 (`FreshDisagrees`); and a sequence has blocks and a GDN start exactly when
    /// the tape has a KV cache and GDN layers (`KvMissing`, `KvUnexpected`, `GdnMissing`,
    /// `GdnUnexpected`). The buckets past one row are prefill buckets (above
    /// [`crate::tape::DECODE_MAX_ROWS`]), which take a sequence of many rows.
    #[test]
    fn what_the_worker_refused_cannot_be_built() {
        for (kv, gdn) in [(false, false), (true, false), (false, true), (true, true)] {
            let t = tapes(&[1, 65, 128], Takes::Ids, kv, gdn);
            for (prefix_len, n) in [(0u32, 1usize), (5, 3), (0, 8), (200, 100)] {
                let row = vec![9u32; n];
                let b = batch(t, &[ids(&row, prefix_len, &[1, 2, 3, 4, 5], 2)]).expect("a batch");
                let (l, s) = (b.layout(), &b.layout().sequences()[0]);
                let m = l.tape().bucket_m as usize;
                let Input::TokenIds(input) = l.input() else {
                    panic!("a token-id tape's input is token ids");
                };
                assert_eq!(4 * input.len() as u64, l.tape().input.span().bytes);
                assert_eq!(l.positions().len(), m);
                let want: Vec<u32> = (0..m as u32).map(|r| prefix_len + r).collect();
                assert_eq!(l.positions(), want);
                assert!((1..=m).contains(&(s.q_len.get() as usize)));
                assert_eq!(s.q_len.get() as usize, n);
                assert_eq!(l.slots().map(<[u32]>::len), kv.then_some(m));
                assert_eq!(l.blocks(s).is_empty(), !kv);
                assert_eq!(
                    s.gdn,
                    gdn.then_some(GdnStart {
                        slot: 2,
                        fresh: prefix_len == 0
                    })
                );
            }
        }
        let t = tapes(&[8], Takes::Hidden, false, false);
        let bits = [0u16; 12];
        let l = lay(t, &[hidden(&bits, 3, 0)]).expect("three rows");
        let Input::Hidden(input) = l.input() else {
            panic!("a hidden tape's input is the hidden");
        };
        assert_eq!(2 * input.len() as u64, l.tape().input.span().bytes);
    }

    /// A row of the wrong kind, and a token outside the vocab, are refused naming their sequence.
    #[test]
    fn rows_of_another_kind_and_tokens_outside_the_vocab_are_refused() {
        let t = tapes(&[4], Takes::Hidden, false, false);
        assert_eq!(
            batch(t, &[ids(&[1], 0, &[], 0)]),
            Err(BatchError::InputKind {
                sequence: 0,
                takes: "hidden rows"
            })
        );
        let t = tapes(&[4], Takes::Ids, false, false);
        let bits = [0u16; 4];
        assert_eq!(
            batch(t, &[ids(&[1], 0, &[], 0), hidden(&bits, 1, 0)]),
            Err(BatchError::InputKind {
                sequence: 1,
                takes: "token ids"
            })
        );
        assert_eq!(
            batch(t, &[ids(&[1], 0, &[], 0), ids(&[2, VOCAB], 0, &[], 0)]),
            Err(BatchError::TokenOutOfVocab {
                sequence: 1,
                row: 1,
                id: VOCAB,
                vocab: VOCAB
            })
        );
    }

    /// A sequence of no rows and a batch of no sequences cannot be written.
    #[test]
    fn an_empty_sequence_or_batch_cannot_be_built() {
        assert!(NonEmpty::<u32>::new(&[]).is_none());
        assert!(NonEmpty::<Sequence<'_>>::new(&[]).is_none());
        assert!(NonZeroU32::new(0).is_none());
        assert_eq!(NonEmpty::new(&[3u32]).map(NonEmpty::get), Some(&[3u32][..]));
    }

    /// Each real row's slot is `block · block_size + pos % block_size` through the block table,
    /// each padding row's `NO_SLOT`; the sequence uses the entries its tokens need.
    #[test]
    fn each_row_has_its_slot_and_padding_rows_none() {
        let t = tapes(&[128], Takes::Ids, true, false);
        let table = [11u32, 3, 14, 9];
        let rows = vec![7u32; 100];
        let b = batch(t, &[ids(&rows, 37, &table, 0)]).expect("a batch");
        let l = b.layout();
        let slots = l.slots().expect("a KV tape has slots");
        assert_eq!(slots.len(), 128);
        for (r, &slot) in slots.iter().enumerate() {
            let want = match r < 100 {
                true => {
                    let pos = 37 + r as u32;
                    table[(pos / 64) as usize] * 64 + pos % 64
                }
                false => NO_SLOT,
            };
            assert_eq!(slot, want, "row {r}");
        }
        assert_eq!(slots[0], 11 * 64 + 37);
        assert_eq!(slots[27], 3 * 64);
        let s = &b.layout().sequences()[0];
        assert_eq!(
            (s.first_row, s.q_len.get(), s.prefix_len),
            (0, 100, 37),
            "one sequence from row 0"
        );
        assert_eq!(l.blocks(s), &table[..3], "137 tokens use three blocks");
        assert_eq!(l.positions(), (37..165).collect::<Vec<u32>>());
    }

    /// Fresh is derived: exactly a sequence's first forward, `prefix_len` 0, so the KV and GDN
    /// layers cannot be told different histories.
    #[test]
    fn fresh_is_the_first_forward() {
        let t = tapes(&[1, 128], Takes::Ids, true, true);
        let table = [2u32, 5];
        for (prefix_len, fresh) in [(0, true), (1, false), (64, false)] {
            let b = batch(t, &[ids(&[1, 2, 3], prefix_len, &table, 3)]).expect("a batch");
            assert_eq!(
                b.layout().sequences()[0].gdn,
                Some(GdnStart { slot: 3, fresh }),
                "prefix_len {prefix_len}"
            );
        }
        // A tape with no GDN layers has no start, whatever slot the caller names.
        let t = tapes(&[8], Takes::Ids, false, false);
        let b = batch(t, &[ids(&[1], 0, &[1, 2], 99)]).expect("a batch");
        assert_eq!(b.layout().sequences()[0].gdn, None);
        assert!(
            b.layout().blocks(&b.layout().sequences()[0]).is_empty(),
            "no KV, no blocks"
        );
    }

    /// Every KV refusal names its sequence: too long, a block table of too many or too few
    /// entries, a block outside the pool (or past the last whose slots fit a u32), a block twice.
    #[test]
    fn a_bad_block_table_is_refused_naming_its_sequence() {
        let t = tapes(&[128], Takes::Ids, true, false);
        let row = [1u32];
        let good = [11u32, 3];
        let long: Vec<u32> = (0..129).collect();
        let first = ids(&row, 0, &good, 0);
        let cases: [(Sequence<'_>, BatchError); 6] = [
            (
                ids(&row, 8192, &good, 0),
                BatchError::KvTooLong {
                    sequence: 1,
                    tokens: 8193,
                    max: 8192,
                },
            ),
            (
                ids(&row, 0, &long, 0),
                BatchError::KvBlockTable {
                    sequence: 1,
                    got: 129,
                    need: 1,
                    max: 128,
                },
            ),
            (
                ids(&row, 64, &[11], 0),
                BatchError::KvBlockTable {
                    sequence: 1,
                    got: 1,
                    need: 2,
                    max: 128,
                },
            ),
            (
                ids(&row, 64, &[1, 16], 0),
                BatchError::KvBlockOutsidePool {
                    sequence: 1,
                    entry: 1,
                    block: 16,
                    num_blocks: 16,
                },
            ),
            (
                ids(&row, 64, &[5, 5], 0),
                BatchError::KvBlockRepeated {
                    sequence: 1,
                    block: 5,
                    first: 0,
                    second: 1,
                },
            ),
            (
                ids(&row, 0, &[11], 0),
                BatchError::KvBlockShared {
                    block: 11,
                    first: 0,
                    second: 1,
                },
            ),
        ];
        for (second, want) in cases {
            assert_eq!(lay(t, &[first, second]), Err(want.clone()), "{want}");
        }
        // A block past `NO_SLOT / block_size` is outside any pool.
        let huge = Pools {
            kv_blocks: u32::MAX,
            gdn_slots: 0,
        };
        let past = [NO_SLOT / CUDA_KV_BLOCK_SIZE];
        let seq = ids(&row, 0, &past, 0);
        assert_eq!(
            Layout::new(t, huge, NonEmpty::one(&seq)),
            Err(BatchError::KvBlockOutsidePool {
                sequence: 0,
                entry: 0,
                block: past[0],
                num_blocks: past[0],
            })
        );
    }

    /// A GDN slot outside the pool, or two sequences' one slot, is refused.
    #[test]
    fn a_bad_gdn_slot_is_refused_naming_its_sequence() {
        let t = tapes(&[8], Takes::Ids, false, true);
        assert_eq!(
            lay(t, &[ids(&[1], 0, &[], 4)]),
            Err(BatchError::GdnSlotOutsidePool {
                sequence: 0,
                slot: 4,
                num_slots: 4
            })
        );
        assert_eq!(
            lay(t, &[ids(&[1], 0, &[], 2), ids(&[1], 5, &[], 2)]),
            Err(BatchError::GdnSlotShared {
                slot: 2,
                first: 0,
                second: 1
            })
        );
    }

    /// A tape with a KV cache or GDN layers holds its bucket's sequences: one in a prefill
    /// bucket, one a row in a decode bucket, each then of one row; one with neither, one per row.
    #[test]
    fn a_batch_holds_what_its_regions_hold() {
        let (a, b) = ([1u32, 2], [3u32]);
        let rows: Vec<u32> = (0..8).collect();
        let eight: Vec<Sequence<'_>> = (0..8)
            .map(|i| ids(&rows[i..i + 1], 0, &rows[i..i + 1], i as u32))
            .collect();
        let pools = Pools {
            kv_blocks: 16,
            gdn_slots: 8,
        };
        for (kv, gdn) in [(true, false), (false, true), (true, true)] {
            let t = tapes(&[128], Takes::Ids, kv, gdn);
            let seqs = [ids(&a, 0, &[1], 0), ids(&b, 0, &[2], 1)];
            assert!(lay(t, &seqs).is_ok(), "kv={kv} gdn={gdn}: the layout");
            assert_eq!(
                batch(t, &seqs),
                Err(BatchError::TooManySequences {
                    sequences: 2,
                    held: 1
                }),
                "kv={kv} gdn={gdn}"
            );
            assert_eq!(sequences_held(&t[0]), 1);
            // A decode bucket: a sequence a row, each of one row.
            let t = tapes(&[8], Takes::Ids, kv, gdn);
            assert_eq!(sequences_held(&t[0]), 8);
            let got = Batch::build(t, pools, NonEmpty::new(&eight).expect("eight"));
            assert!(got.is_ok(), "kv={kv} gdn={gdn}: eight one-row sequences");
        }
        let t = tapes(&[8], Takes::Ids, false, false);
        assert_eq!(sequences_held(&t[0]), 8);
        let eight: Vec<Sequence<'_>> = (0..8).map(|i| ids(&rows[i..i + 1], 0, &[], 0)).collect();
        assert!(batch(t, &eight).is_ok(), "eight one-row sequences");
    }

    /// In a decode bucket whose regions hold many sequences, a sequence of more than one row is
    /// refused, naming it; a tape with neither region takes it.
    #[test]
    fn a_decode_buckets_sequences_are_one_row_each() {
        let (one, two) = ([1u32], [2u32, 3]);
        for (kv, gdn) in [(true, false), (false, true), (true, true)] {
            let t = tapes(&[8], Takes::Ids, kv, gdn);
            let seqs = [ids(&one, 0, &[1], 0), ids(&two, 0, &[2], 1)];
            assert_eq!(
                batch(t, &seqs),
                Err(BatchError::OneRowSequences {
                    sequence: 1,
                    rows: 2,
                    held: 8
                }),
                "kv={kv} gdn={gdn}"
            );
            let e = BatchError::OneRowSequences {
                sequence: 1,
                rows: 2,
                held: 8,
            };
            assert!(e.to_string().contains("sequence 1 is 2 rows"), "{e}");
        }
        let t = tapes(&[8], Takes::Ids, false, false);
        assert!(batch(t, &[ids(&one, 0, &[], 0), ids(&two, 0, &[], 0)]).is_ok());
    }

    /// An 8-row decode bucket (`S = 8`) of three one-row sequences: rows 0..3 are theirs, the
    /// block table's, the KV sequence's and the GDN sequence's rows 0..3 theirs, rows 3..8
    /// padding sequences (no block, `[0, 0]`, `[NO_SLOT, 0, 0, 0]`); each region exactly its
    /// `SequenceRegion`.
    #[test]
    fn a_decode_bucket_writes_a_region_row_a_sequence() {
        let t = tapes(&[8], Takes::Ids, true, true);
        let seqs = [
            ids(&[5], 10, &[4], 0),
            ids(&[6], 0, &[7], 3),
            ids(&[7], 64, &[2, 9], 1),
        ];
        let b = batch(t, &seqs).expect("three one-row sequences");
        let l = b.layout();
        let firsts: Vec<u32> = l.sequences().iter().map(|s| s.first_row).collect();
        assert_eq!(firsts, [0, 1, 2], "sequence s at row s");
        assert_eq!(l.input(), Input::TokenIds(&[5, 6, 7, 0, 0, 0, 0, 0]));
        let mut want_slots = vec![4 * 64 + 10, 7 * 64, 9 * 64];
        want_slots.resize(8, NO_SLOT);
        assert_eq!(l.slots(), Some(&want_slots[..]));

        let max = CUDA_MAX_BLOCKS_PER_SEQ as usize;
        let mut table = vec![0u32; 8 * max + 5];
        assert_eq!(b.block_table_rows(&mut table), Some(8 * max));
        for (s, row) in table[..8 * max].chunks_exact(max).enumerate() {
            let used: &[u32] = match s {
                0 => &[4],
                1 => &[7],
                2 => &[2, 9],
                _ => &[],
            };
            assert_eq!(&row[..used.len()], used, "row {s}'s blocks");
            assert!(row[used.len()..].iter().all(|&e| e == NO_SLOT), "row {s}");
        }
        assert_eq!(table[8 * max..], [0; 5], "nothing past the region");

        let mut seq = vec![7u32; 16];
        assert_eq!(b.kv_sequence_rows(&mut seq), Some(16));
        let mut want = vec![10, 1, 0, 1, 64, 1];
        want.resize(16, 0);
        assert_eq!(seq, want);

        let mut gdn = vec![7u32; 32];
        assert_eq!(b.gdn_sequence_rows(&mut gdn), Some(32));
        let mut want = vec![0, 1, 0, 0, 3, 1, 1, 0, 1, 1, 0, 0];
        for _ in 3..8 {
            want.extend([NO_SLOT, 0, 0, 0]);
        }
        assert_eq!(gdn, want);
    }

    /// A bucket of one sequence writes one row of each region, today's bytes: the used
    /// block-table entries then `NO_SLOT` to `max_blocks_per_seq`, `[prefix_len, q_len]` and
    /// `[slot, q_len, fresh, 0]`; a tape without the region writes nothing.
    #[test]
    fn a_one_sequence_bucket_writes_todays_regions() {
        let max = CUDA_MAX_BLOCKS_PER_SEQ as usize;
        for m in [1, 128] {
            let t = tapes(&[m], Takes::Ids, true, true);
            let n = if m == 1 { 1 } else { 100 };
            let rows = vec![9u32; n];
            let b = batch(t, &[ids(&rows, 37, &[11, 3, 14], 2)]).expect("a batch");
            let mut table = vec![0u32; max];
            assert_eq!(b.block_table_rows(&mut table), Some(max));
            // 38 tokens use one block, 137 three.
            let used: &[u32] = if m == 1 { &[11] } else { &[11, 3, 14] };
            let mut want = used.to_vec();
            want.resize(max, NO_SLOT);
            assert_eq!(table, want, "m={m}");
            let mut seq = [0u32; 2];
            assert_eq!(b.kv_sequence_rows(&mut seq), Some(2));
            assert_eq!(seq, [37, n as u32], "m={m}");
            let mut gdn = [0u32; 4];
            assert_eq!(b.gdn_sequence_rows(&mut gdn), Some(4));
            assert_eq!(gdn, [2, n as u32, 0, 0], "m={m}");
            let fresh = batch(t, &[ids(&rows, 0, &[11, 3, 14], 2)]).expect("a first forward");
            assert_eq!(fresh.gdn_sequence_rows(&mut gdn), Some(4));
            assert_eq!(gdn, [2, n as u32, 1, 0], "m={m}: fresh");
        }
        let t = tapes(&[1], Takes::Ids, false, false);
        let b = batch(t, &[ids(&[1], 0, &[], 0)]).expect("a batch");
        let mut untouched = [7u32; 4];
        assert_eq!(b.block_table_rows(&mut untouched), None);
        assert_eq!(b.kv_sequence_rows(&mut untouched), None);
        assert_eq!(b.gdn_sequence_rows(&mut untouched), None);
        assert_eq!(untouched, [7; 4]);
    }

    /// Many sequences in one bucket: each its first row and length, its rows at its own
    /// positions and slots through its own block table, the padding after the last; and the
    /// attention gate's non-contiguous positions as one-row sequences.
    #[test]
    fn many_sequences_are_laid_out_in_order() {
        let t = tapes(&[16], Takes::Ids, true, true);
        let (a, b, c) = ([1u32, 2, 3], [4u32; 5], [6u32, 7]);
        let pools = POOLS;
        let seqs = [
            ids(&a, 10, &[4], 0),
            ids(&b, 0, &[7], 3),
            ids(&c, 64, &[2, 9], 1),
        ];
        let l = Layout::new(t, pools, NonEmpty::new(&seqs).expect("three")).expect("the layout");
        let firsts: Vec<(u32, u32, u32)> = (l.sequences().iter())
            .map(|s| (s.first_row, s.q_len.get(), s.prefix_len))
            .collect();
        assert_eq!(firsts, [(0, 3, 10), (3, 5, 0), (8, 2, 64)]);
        let gdn: Vec<Option<GdnStart>> = l.sequences().iter().map(|s| s.gdn).collect();
        assert_eq!(
            gdn,
            [
                Some(GdnStart {
                    slot: 0,
                    fresh: false
                }),
                Some(GdnStart {
                    slot: 3,
                    fresh: true
                }),
                Some(GdnStart {
                    slot: 1,
                    fresh: false
                }),
            ]
        );
        assert_eq!(
            l.input(),
            Input::TokenIds(&[1, 2, 3, 4, 4, 4, 4, 4, 6, 7, 0, 0, 0, 0, 0, 0])
        );
        let mut want_pos = vec![10, 11, 12, 0, 1, 2, 3, 4];
        want_pos.extend(64..72);
        assert_eq!(l.positions(), want_pos);
        let mut want_slots = vec![4 * 64 + 10, 4 * 64 + 11, 4 * 64 + 12];
        want_slots.extend((0..5).map(|p| 7 * 64 + p));
        want_slots.extend([9 * 64, 9 * 64 + 1]);
        want_slots.resize(16, NO_SLOT);
        assert_eq!(l.slots(), Some(&want_slots[..]));
        assert_eq!(l.blocks(&l.sequences()[2]), [2, 9]);

        // The attention gate's positions (`7 + 3t`, row 5 at 200000): one sequence a row, on a
        // tape with neither KV nor GDN.
        let t = tapes(&[8], Takes::Hidden, false, false);
        let positions: Vec<u32> = (0..8u32)
            .map(|r| if r == 5 { 200_000 } else { 7 + 3 * r })
            .collect();
        let bits: Vec<u16> = (0..32).collect();
        let rows: Vec<Sequence<'_>> = (0..8)
            .map(|r| hidden(&bits[r * 4..][..4], 1, positions[r]))
            .collect();
        let b = batch(t, &rows).expect("one sequence a row");
        assert_eq!(b.layout().positions(), positions);
        assert_eq!(b.layout().input(), Input::Hidden(&bits));
    }

    /// The refusals say what is wrong in words that name the sequence.
    #[test]
    fn the_refusals_name_their_sequence() {
        let e = BatchError::KvBlockShared {
            block: 3,
            first: 0,
            second: 2,
        };
        assert!(e.to_string().contains("sequences 0 and 2"), "{e}");
        let e = BatchError::NoBucket {
            rows: 4097,
            largest: 4096,
        };
        assert!(e.to_string().contains("4097 rows"), "{e}");
    }
}
