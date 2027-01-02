// SPDX-License-Identifier: Apache-2.0
//! The CUDA worker's step planning, with no toolchain: the one-request rule, the GDN start, the
//! greedy token, and the sampling it refuses; and the edge prompts planned step by step through
//! the batch's door (`scratchy_target_cuda::batch`, whose own tests hold the bucket choice and the
//! padding), one token and one past the largest bucket.

use std::collections::HashMap;
use std::num::NonZeroU32;

use scratchy_core_common::{RequestId, SamplingParams};
use scratchy_serving_engine::worker_factory::WorkerFactory;
use scratchy_state_decoder_gdn::slots::{GdnRow, GdnSlotAllocator};
use scratchy_target_cuda::batch::{Batch, GdnStart, Input, NewRows, NonEmpty, Pools, Sequence};
use scratchy_target_cuda::tape::{
    ArenaLayout, ArenaOffset, ArenaSpan, CudaTape, GdnTape, KvClass, KvTape, TapeInput,
};
use scratchy_target_cuda_worker::plan::{
    PlanError, QuantRefusal, block_table_u32, check_kv_cache_dtype, check_quantization_config,
    emits_token, gdn_fresh, greedy_code, greedy_token, kv_block_bytes, logits_row,
    scheduled_request,
};
use scratchy_target_cuda_worker::{CudaWorkerFactory, NO_NVCC};

/// qwen3.5-0.8b's buckets, as `CUDA_TAPES` orders them.
const BUCKETS: [u32; 5] = [1, 512, 1024, 2048, 4096];

fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    }
}

#[test]
fn the_block_table_is_the_schedulers_ids_as_u32() {
    let mut out = vec![7];
    block_table_u32(&[3, 1, 128], &mut out).unwrap();
    assert_eq!(out, [3, 1, 128]);
    let past = u32::MAX as usize + 1;
    assert_eq!(
        block_table_u32(&[1, past], &mut out),
        Err(PlanError::Block {
            entry: 1,
            block: past
        })
    );
}

#[test]
fn one_request_per_step() {
    let [a, b] = ["a", "b"].map(RequestId::named);
    let none: HashMap<RequestId, usize> = [(a, 0)].into();
    assert_eq!(scheduled_request(&none), Ok(None));
    let one: HashMap<RequestId, usize> = [(a, 0), (b, 7)].into();
    assert_eq!(scheduled_request(&one), Ok(Some((b, 7))));
    let two: HashMap<RequestId, usize> = [(b, 1), (a, 3)].into();
    let e = scheduled_request(&two).unwrap_err();
    let mut both = vec![a, b];
    both.sort();
    assert_eq!(e, PlanError::ManyRequests { req_ids: both });
    let msg = e.to_string();
    assert!(
        msg.contains("one sequence per step") && msg.contains("max_num_seqs is 1"),
        "{msg}"
    );
}

#[test]
fn only_the_step_that_reaches_the_history_end_samples() {
    // A 5000-token prompt in chunks of 4096 and 904.
    assert!(!emits_token(0, 4096, 5000));
    assert!(emits_token(4096, 904, 5000));
    // A decode of the token sampled last.
    assert!(emits_token(5000, 1, 5001));
}

#[test]
fn the_greedy_token_is_the_argmax_with_ties_to_the_lowest_id() {
    let row = [bf16(0.5), bf16(2.0), bf16(-1.0), bf16(2.0), bf16(1.0)];
    assert_eq!(greedy_token(&row), Ok(1));
    let all_equal = [bf16(3.0); 4];
    assert_eq!(greedy_token(&all_equal), Ok(0));
    let negative = [bf16(-3.0), bf16(-1.0), bf16(-1.0)];
    assert_eq!(greedy_token(&negative), Ok(1));
    let nan = [bf16(1.0), bf16(f32::NAN)];
    assert_eq!(greedy_token(&nan), Err(PlanError::NanLogit { id: 1 }));
}

/// The device argmax's code (W7, `CudaWorker::forward_greedy`) is the token id, or `−1 − i` for a
/// row whose lowest NaN id is `i`: the same `Ok` and the same `NanLogit` as `greedy_token`.
#[test]
fn the_device_greedy_code_is_the_greedy_token() {
    assert_eq!(greedy_code(0), Ok(0));
    assert_eq!(greedy_code(262_143), Ok(262_143));
    assert_eq!(greedy_code(-1), Err(PlanError::NanLogit { id: 0 }));
    assert_eq!(greedy_code(-2), Err(PlanError::NanLogit { id: 1 }));
    let nan = [bf16(1.0), bf16(f32::NAN)];
    assert_eq!(greedy_code(-2), greedy_token(&nan));
}

#[test]
fn the_sampled_row_is_the_last_real_one() {
    // Three rows of a vocab of 2.
    let result = [1, 2, 3, 4, 5, 6];
    assert_eq!(logits_row(&result, 3, 1), Ok(&[3, 4][..]));
    assert_eq!(logits_row(&result, 3, 2), Ok(&[5, 6][..]));
    assert!(logits_row(&result, 3, 3).is_err());
    assert!(logits_row(&result, 4, 0).is_err());
}

/// One K and one V block per KV layer: qwen3.5-0.8b's 6 layers of 2 heads × 64 × 256 bf16 are
/// 786,432 bytes a block.
#[test]
fn a_kv_block_costs_k_and_v_per_layer() {
    let span = ArenaSpan {
        offset: ArenaOffset(0),
        bytes: 0,
    };
    let kv = KvTape {
        layers: &[3, 7, 11, 15, 19, 23],
        kv_heads: 2,
        head_dim: 256,
        block_size: 64,
        max_blocks_per_seq: 128,
        block_table: span,
        slot_mapping: span,
        sequence: span,
        classes: &[KvClass {
            kv_heads: 2,
            head_dim: 256,
            window: None,
        }],
        layer_class: &[0, 0, 0, 0, 0, 0],
    };
    assert_eq!(kv_block_bytes(&kv, 64), Some(393_216));
}

/// Each KV layer's block at its own class: Gemma 4's 30 layers, 25 sliding of 8 heads × 256 and
/// every sixth global of 2 heads × 512, are 25 · 2 · 8 · 64 · 256 + 5 · 2 · 2 · 64 · 512 =
/// 7,208,960 e4m3 bytes a block, 112,640 a token (class 0's geometry on every layer would be
/// 7,864,320).
#[test]
fn a_kv_block_costs_each_layer_at_its_own_class() {
    let span = ArenaSpan {
        offset: ArenaOffset(0),
        bytes: 0,
    };
    const LAYERS: [u32; 30] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29,
    ];
    const CLASS: [u8; 30] = [
        0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1,
    ];
    let kv = KvTape {
        layers: &LAYERS,
        kv_heads: 8,
        head_dim: 256,
        block_size: 64,
        max_blocks_per_seq: 128,
        block_table: span,
        slot_mapping: span,
        sequence: span,
        classes: &[
            KvClass {
                kv_heads: 8,
                head_dim: 256,
                window: Some(1024),
            },
            KvClass {
                kv_heads: 2,
                head_dim: 512,
                window: None,
            },
        ],
        layer_class: &CLASS,
    };
    assert_eq!(kv_block_bytes(&kv, 64), Some(7_208_960));
    assert_eq!(kv_block_bytes(&kv, 1), Some(112_640));
}

#[test]
fn only_the_e4m3_kv_cache_is_served() {
    for dtype in ["auto", "fp8", "fp8_e4m3"] {
        assert_eq!(check_kv_cache_dtype(dtype, false), Ok(()), "{dtype}");
    }
    for dtype in ["bfloat16", "fp16", "fp8_e5m2", "turboquant"] {
        assert_eq!(
            check_kv_cache_dtype(dtype, false),
            Err(PlanError::KvCacheDtype {
                dtype: dtype.to_string()
            }),
            "{dtype}"
        );
    }
    assert_eq!(check_kv_cache_dtype("auto", true), Err(PlanError::KvScales));
}

#[test]
fn greedy_sampling_is_served() {
    let served = CudaWorkerFactory.served();
    assert_eq!(served.refusal(&greedy()), None);
    // Top-k, top-p and min-p keep the argmax at temperature 0.
    let filtered = SamplingParams {
        top_k: 20,
        top_p: 0.95,
        min_p: 0.1,
        ..greedy()
    };
    assert_eq!(served.refusal(&filtered), None);
}

/// Every refusal names what to change. `prompt_logprobs` is refused at the door by the worker's
/// `scores_prompts`, and a request with no params is checked there under the defaults.
#[test]
fn anything_but_greedy_is_refused_with_the_fix() {
    use scratchy_serving_engine::worker_factory::Unserved;
    let served = CudaWorkerFactory.served();
    let cases: Vec<(SamplingParams, Unserved, &str)> = vec![
        (
            SamplingParams {
                temperature: 0.7,
                ..greedy()
            },
            Unserved::Sampling { temperature: 0.7 },
            "--temperature 0",
        ),
        (
            SamplingParams::default(),
            Unserved::Sampling { temperature: 1.0 },
            "\"temperature\": 0",
        ),
        (
            SamplingParams { n: 2, ..greedy() },
            Unserved::Completions { n: 2 },
            "\"n\": 1",
        ),
        (
            SamplingParams {
                logprobs: Some(5),
                ..greedy()
            },
            Unserved::Logprobs,
            "drop \"logprobs\"",
        ),
        (
            SamplingParams {
                repetition_penalty: 1.1,
                ..greedy()
            },
            Unserved::Penalties,
            "\"repetition_penalty\": 1",
        ),
        (
            SamplingParams {
                logit_bias: Some([(3, 1.0)].into()),
                ..greedy()
            },
            Unserved::LogitTransform {
                field: "logit_bias",
            },
            "drop \"logit_bias\"",
        ),
        (
            SamplingParams {
                allowed_token_ids: Some(vec![1]),
                ..greedy()
            },
            Unserved::LogitTransform {
                field: "allowed_token_ids",
            },
            "drop \"allowed_token_ids\"",
        ),
    ];
    for (params, want, fix) in cases {
        let got = served.refusal(&params).expect("refused at the door");
        assert_eq!(got, want);
        let msg = got.to_string();
        assert!(msg.contains(fix), "{msg} names {fix}");
    }
}

/// The factory is named `cuda`, addresses KV in 64-token blocks, serves no cached prefix, and
/// without `nvcc` refuses to build a worker with the rebuild command.
#[test]
fn the_factory_is_named_cuda() {
    let f = CudaWorkerFactory;
    assert_eq!(f.name(), "cuda");
    assert_eq!(f.required_block_size().map(|b| b.get()), Some(64));
    assert!(!f.supports_prefix_caching());
    assert!(NO_NVCC.contains("built without the `nvcc` feature"));
    assert!(NO_NVCC.contains("--features nvcc,model/<stem>"));
}

/// One planned step of a request: its bucket's rows, whether it starts its GDN state from zero,
/// and whether it samples.
#[derive(Debug, PartialEq)]
struct Planned {
    bucket_m: u32,
    fresh: bool,
    samples: bool,
}

const NO_SPAN: ArenaSpan = ArenaSpan {
    offset: ArenaOffset(0),
    bytes: 0,
};

/// A token-id tape of `bucket_m` rows with GDN layers, as the door reads it: its input span and
/// its GDN regions' presence; nothing else is set.
fn gdn_tape(bucket_m: u32) -> CudaTape {
    CudaTape {
        bucket_m,
        arena: ArenaLayout {
            colour_bytes: &[],
            colour_offsets: &[],
            total_bytes: 0,
        },
        input: TapeInput::TokenIds {
            span: ArenaSpan {
                offset: ArenaOffset(0),
                bytes: 4 * u64::from(bucket_m),
            },
            vocab: 8,
        },
        result: NO_SPAN,
        weight_bytes: &[],
        steps: &[],
        rotary: None,
        rotary_local: None,
        kv: None,
        gdn: Some(GdnTape {
            layers: &[0],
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

/// [`BUCKETS`]' tapes.
fn bucket_tapes() -> &'static [CudaTape] {
    Box::leak(BUCKETS.iter().map(|&m| gdn_tape(m)).collect())
}

/// Plan a request of `prompt` tokens through `decodes` decode steps, chunked by the step budget
/// of 4096, through the shared GDN slot allocator and the batch's door, as the worker plans each
/// step: the door's derived start is the allocator's.
fn plan_request(prompt: usize, decodes: usize) -> Vec<Planned> {
    let tapes = bucket_tapes();
    let pools = Pools {
        kv_blocks: 0,
        gdn_slots: 1,
    };
    let mut gdn = GdnSlotAllocator::new(1, None);
    let id = RequestId::mint();
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < prompt {
        let n = (prompt - start).min(4096);
        chunks.push((start, n, prompt));
        start += n;
    }
    for d in 0..decodes {
        chunks.push((prompt + d, 1, prompt + d + 1));
    }
    (chunks.into_iter())
        .map(|(start, n, history)| {
            let (slots, codes) = gdn.step([GdnRow::new(id, 0, start as u32)]).unwrap();
            let fresh = gdn_fresh(codes[0], start as u32).unwrap();
            let tokens = vec![7; n];
            let sequence = Sequence {
                prefix_len: start as u32,
                rows: NewRows::TokenIds(NonEmpty::new(&tokens).unwrap()),
                block_table: &[],
                gdn_slot: slots[0].slot().index() as u32,
            };
            let batch = Batch::build(tapes, pools, NonEmpty::one(&sequence)).unwrap();
            let layout = batch.layout();
            let bucket_m = layout.tape().bucket_m;
            let Input::TokenIds(ids) = layout.input() else {
                panic!("a token-id tape's input");
            };
            assert_eq!(ids.len(), bucket_m as usize);
            assert_eq!(layout.positions()[0], start as u32);
            assert_eq!(
                batch.layout().sequences()[0].gdn,
                Some(GdnStart { slot: 0, fresh }),
                "the door's start is the allocator's"
            );
            assert_eq!(
                batch.layout().sequences()[0].q_len,
                NonZeroU32::new(n as u32).unwrap()
            );
            Planned {
                bucket_m,
                fresh,
                samples: emits_token(start, n, history),
            }
        })
        .collect()
}

/// A one-token prompt runs its first, fresh step on the one-row decode tape, samples from it, and
/// decodes on from the slot.
#[test]
fn a_one_token_prompt_starts_fresh_on_the_decode_tape() {
    let plan = plan_request(1, 2);
    let step = |fresh| Planned {
        bucket_m: 1,
        fresh,
        samples: true,
    };
    assert_eq!(plan, [step(true), step(false), step(false)]);
}

/// A 4097-token prompt is a full 4096 chunk that samples nothing and a one-token remainder, on the
/// decode tape, that continues the state and samples the first token.
#[test]
fn a_prompt_one_past_the_largest_bucket_ends_on_a_one_token_chunk() {
    let plan = plan_request(4097, 1);
    assert_eq!(
        plan,
        [
            Planned {
                bucket_m: 4096,
                fresh: true,
                samples: false
            },
            Planned {
                bucket_m: 1,
                fresh: false,
                samples: true
            },
            Planned {
                bucket_m: 1,
                fresh: false,
                samples: true
            },
        ]
    );
}

/// A step code that is not plain, or fresh away from token 0, is refused.
#[test]
fn a_gdn_start_other_than_fresh_at_zero_is_refused() {
    let mut gdn = GdnSlotAllocator::new(1, None);
    let id = RequestId::mint();
    let (_, codes) = gdn.step([GdnRow::new(id, 0, 0)]).unwrap();
    assert_eq!(gdn_fresh(codes[0], 0), Ok(true));
    assert_eq!(
        gdn_fresh(codes[0], 5),
        Err(PlanError::GdnStart {
            start: 5,
            code: codes[0]
        })
    );
    let (_, codes) = gdn.step([GdnRow::new(id, 0, 5)]).unwrap();
    assert_eq!(gdn_fresh(codes[0], 5), Ok(false));
    assert!(gdn_fresh(codes[0], 0).is_err());
}

/// The factory declares the greedy-only limit to the engine, which reads it when a request is
/// submitted: non-greedy sampling is refused there, before scheduling.
#[test]
fn the_factory_reports_the_greedy_only_limit() {
    use scratchy_serving_engine::worker_factory::Unserved;
    let served = CudaWorkerFactory.served();
    assert_eq!(served.refusal(&greedy()), None);
    let hot = SamplingParams {
        temperature: 0.7,
        ..greedy()
    };
    let why = served
        .refusal(&hot)
        .expect("non-greedy sampling is refused");
    assert_eq!(why, Unserved::Sampling { temperature: 0.7 });
    assert!(why.to_string().contains("--temperature 0"), "{why}");
    let found = scratchy_serving_engine::worker_factory::linked_factory()
        .expect("the one registered factory");
    assert_eq!(found.name(), "cuda");
    assert_eq!(found.served(), served, "the registered one");
}

/// The factory is in the neutral registry `linked_factory` reads.
#[test]
fn the_factory_is_registered() {
    let found = inventory::iter::<&dyn WorkerFactory>
        .into_iter()
        .any(|f| f.name() == "cuda");
    assert!(found, "no registered factory is named cuda");
}

// ── The checkpoint's quantization_config (FP8 S2) ──────────────────

/// A real FP8 dynamic per-channel config (`tests/fixtures/`), the one every case edits.
fn fp8_config() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fp8_dynamic_per_channel_config.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("the fixture")).expect("JSON")
}

/// `fp8_config` with `edit` applied, refused naming `field`.
fn quant_refused(edit: impl FnOnce(&mut serde_json::Value), field: &str) -> QuantRefusal {
    let mut c = fp8_config();
    edit(&mut c["quantization_config"]);
    let e = check_quantization_config(&c).expect_err("refused");
    assert_eq!(e.field, field, "{e}");
    assert!(e.to_string().contains(field), "{e}");
    e
}

/// The checkpoints' own config passes, and so does a bf16 one, with none.
#[test]
fn a_per_channel_dynamic_config_and_none_pass() {
    check_quantization_config(&fp8_config()).expect("the RedHatAI FP8 config");
    check_quantization_config(&serde_json::json!({ "hidden_size": 8 })).expect("no config");
    check_quantization_config(&serde_json::json!({ "quantization_config": null })).expect("null");
}

/// Block scaling, either spelling: the per-channel path never loads it.
#[test]
fn a_block_scaled_config_is_refused() {
    let e = quant_refused(
        |q| q["weight_block_size"] = serde_json::json!([128, 128]),
        "weight_block_size",
    );
    assert_eq!(e.found, "[128,128]");
    quant_refused(
        |q| q["config_groups"]["group_0"]["weights"]["block_structure"] = "128x128".into(),
        "config_groups.group_0.weights.block_structure",
    );
}

#[test]
fn a_weight_strategy_other_than_channel_is_refused() {
    let e = quant_refused(
        |q| q["config_groups"]["group_0"]["weights"]["strategy"] = "tensor".into(),
        "config_groups.group_0.weights.strategy",
    );
    assert_eq!(e.found, "\"tensor\"");
}

#[test]
fn static_or_per_tensor_activations_are_refused() {
    quant_refused(
        |q| q["config_groups"]["group_0"]["input_activations"]["strategy"] = "tensor".into(),
        "config_groups.group_0.input_activations.strategy",
    );
    quant_refused(
        |q| q["config_groups"]["group_0"]["input_activations"]["dynamic"] = false.into(),
        "config_groups.group_0.input_activations.dynamic",
    );
    let e = quant_refused(
        |q| q["config_groups"]["group_0"]["input_activations"] = serde_json::Value::Null,
        "config_groups.group_0.input_activations.strategy",
    );
    assert_eq!(e.found, "absent");
}

#[test]
fn a_kv_cache_scheme_is_refused() {
    quant_refused(
        |q| q["kv_cache_scheme"] = serde_json::json!({ "num_bits": 8, "type": "float" }),
        "kv_cache_scheme",
    );
}

#[test]
fn a_config_with_no_group_is_refused() {
    quant_refused(
        |q| q["config_groups"] = serde_json::json!({}),
        "config_groups",
    );
}
