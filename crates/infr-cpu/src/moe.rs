//! MoE expert-bank GEMM dispatch: activation-representation selection (`ActsKind` /
//! `expert_acts_kind`) and the per-o-range GEMM (`expert_gemm_range`) that fans out to the
//! quant-specific batch kernels.
use crate::bytes_to_f32;
use crate::kernels::{
    dot, dot_bf16, dot_f16, gated_act_fn, vec_dot_iq2s_batch, vec_dot_iq3s_batch,
    vec_dot_iq4nl_32_batch, vec_dot_q32_batch8, vec_dot_q4k_batch, vec_dot_q4k_batch8,
    vec_dot_q5_0_32_batch, vec_dot_q5k_batch, vec_dot_q6k_batch, vec_dot_q8_0_32_batch,
    vec_dot_q8_0_batch,
};
use crate::quant::{quantize_q8, quantize_q8_32, Q8x32, Q8};
#[cfg(target_arch = "x86_64")]
use crate::repack::q4k_gemm_group;
use crate::repack::Q4kPack;
use infr_core::graph::Activation;
use infr_core::tensor::DType;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Activation batch for [`expert_gemm_range`] — the representation the weight dtype dictates
/// (see [`expert_acts_kind`]). The staged `Op::MoeFfn` pipeline builds these ONCE per stage
/// (each distinct hidden row quantized a single time, then cloned per routed pair) and every
/// o-range task borrows a bucket's slice.
pub(crate) enum ExpertActs<'a> {
    /// 256-super-block int8 (`quantize_q8`): Q4K/Q6K/Q8_0/Q5K weights with `in_f % 256 == 0`.
    Super(&'a [Q8]),
    /// 32-block int8 (`quantize_q8_32`): Q8_0/Q5_0 weights at misaligned `in_f % 32 == 0`
    /// (e.g. DiffusionGemma's down `in_f = 704`).
    Blk32(&'a [Q8x32]),
    /// Row-major f32 `[count, in_f]`: f16/bf16/f32 weights, the dequant fallback, and ALL
    /// single-row (`int8_ok == false`) calls, which stay byte-for-byte exact (Metal parity).
    Raw(&'a [f32]),
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ActsKind {
    Super,
    Blk32,
    Raw,
}

/// Which activation representation an expert bank of this `(dtype, in_f)` uses — the SAME
/// dispatch order the old `expert_matvec_batch` fast paths had, so every (weights, activations)
/// pairing lands on the identical kernel.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn expert_acts_kind(dt: DType, in_f: usize, int8_ok: bool) -> ActsKind {
    if int8_ok
        && matches!(
            dt,
            DType::Q4K | DType::Q6K | DType::Q8_0 | DType::Q5K | DType::Iq2S | DType::Iq3S
        )
        && in_f.is_multiple_of(256)
    {
        ActsKind::Super
    } else if int8_ok
        && matches!(dt, DType::Q8_0 | DType::Q5_0 | DType::Iq4Nl)
        && in_f.is_multiple_of(32)
    {
        ActsKind::Blk32
    } else {
        ActsKind::Raw
    }
}

/// Compute output rows `[o0, o1)` of ONE expert bank into `out_t` — an o-major slice of exactly
/// `(o1-o0) * count` floats (`out_t[(o - o0) * count + r]`). `o0` MUST be 8-aligned: the
/// Q4_K / 32-block 8-row tiles are anchored at `o = 0`, so 8-aligned chunking reproduces the
/// exact tile boundaries (and therefore bit-identical per-element results) of a whole-bank call,
/// no matter how a task list splits the range. The kernels and their dispatch mirror the old
/// `expert_matvec_batch` fast paths 1/2 + fallback one-for-one.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn expert_gemm_range(
    wbytes: &[u8],
    dt: DType,
    in_f: usize,
    out_f: usize,
    acts: &ExpertActs,
    q4k_pack: Option<&Q4kPack>,
    o0: usize,
    o1: usize,
    out_t: &mut [f32],
) {
    debug_assert!(o0.is_multiple_of(8) && o0 <= o1 && o1 <= out_f);
    let bpr = wbytes.len() / out_f;
    let count = if o1 > o0 { out_t.len() / (o1 - o0) } else { 0 };
    match acts {
        ExpertActs::Super(q8s) => {
            let dot_col = |o: usize, col: &mut [f32]| {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                match dt {
                    DType::Q4K => vec_dot_q4k_batch(row, q8s, in_f, col),
                    DType::Q6K => vec_dot_q6k_batch(row, q8s, in_f, col),
                    DType::Q8_0 => vec_dot_q8_0_batch(row, q8s, in_f, col),
                    DType::Q5K => vec_dot_q5k_batch(row, q8s, in_f, col),
                    DType::Iq2S => vec_dot_iq2s_batch(row, q8s, in_f, col),
                    DType::Iq3S => vec_dot_iq3s_batch(row, q8s, in_f, col),
                    _ => unreachable!("Super acts imply a 256-super-block quant dtype"),
                }
            };
            // 8-row tiling for Q4_K only (`vec_dot_q4k_batch8` / the cached ilv pack) — the same
            // gate the old fast path 1 had; Q6K/Q8_0/Q5K run per-row.
            let tiled_end = if dt == DType::Q4K { out_f / 8 * 8 } else { 0 };
            let mut o = o0;
            while o + 8 <= o1.min(tiled_end) {
                let cols = &mut out_t[(o - o0) * count..(o - o0 + 8) * count];
                #[cfg(target_arch = "x86_64")]
                if let Some(pack) = q4k_pack {
                    // SAFETY: packs are only built when the VNNI ilv dispatch applies.
                    unsafe { q4k_gemm_group(&pack.groups[o / 8], pack.nb, q8s, cols) };
                    o += 8;
                    continue;
                }
                let rows: [&[u8]; 8] =
                    std::array::from_fn(|i| &wbytes[(o + i) * bpr..(o + i) * bpr + bpr]);
                let mut it = cols.chunks_mut(count);
                let outs: [&mut [f32]; 8] = std::array::from_fn(|_| it.next().unwrap());
                vec_dot_q4k_batch8(rows, q8s, in_f, outs);
                o += 8;
            }
            while o < o1 {
                dot_col(o, &mut out_t[(o - o0) * count..(o - o0 + 1) * count]);
                o += 1;
            }
        }
        ExpertActs::Blk32(q8s) => {
            let q5 = dt == DType::Q5_0;
            let dot_col = |o: usize, col: &mut [f32]| {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                match dt {
                    DType::Q8_0 => vec_dot_q8_0_32_batch(row, q8s, in_f, col),
                    DType::Q5_0 => vec_dot_q5_0_32_batch(row, q8s, in_f, col),
                    DType::Iq4Nl => vec_dot_iq4nl_32_batch(row, q8s, in_f, col),
                    _ => unreachable!("Blk32 acts imply Q8_0/Q5_0 or Iq4Nl"),
                }
            };
            // Q8_0 and Q5_0 ride the interleaved 8-row tile (old fast path 2);
            // Iq4Nl has no batch8 twin yet, so it stays per-row.
            let tiled_end = if dt == DType::Iq4Nl { 0 } else { out_f / 8 * 8 };
            let mut o = o0;
            while o + 8 <= o1.min(tiled_end) {
                let cols = &mut out_t[(o - o0) * count..(o - o0 + 8) * count];
                let rows: [&[u8]; 8] =
                    std::array::from_fn(|i| &wbytes[(o + i) * bpr..(o + i) * bpr + bpr]);
                let mut it = cols.chunks_mut(count);
                let outs: [&mut [f32]; 8] = std::array::from_fn(|_| it.next().unwrap());
                vec_dot_q32_batch8(rows, q8s, in_f, outs, q5);
                o += 8;
            }
            while o < o1 {
                dot_col(o, &mut out_t[(o - o0) * count..(o - o0 + 1) * count]);
                o += 1;
            }
        }
        ExpertActs::Raw(xin) => {
            // f32 dots against raw activation rows: identical math to the old fallback (the
            // weight row is dequantized ONCE, reused across all rows), o-major placement.
            for o in o0..o1 {
                let row = &wbytes[o * bpr..o * bpr + bpr];
                let col = &mut out_t[(o - o0) * count..(o - o0 + 1) * count];
                match dt {
                    DType::F32 => {
                        let w32: &[f32] = bytemuck::cast_slice(row);
                        for (r, dst) in col.iter_mut().enumerate() {
                            *dst = dot(w32, &xin[r * in_f..r * in_f + in_f]);
                        }
                    }
                    DType::F16 => {
                        for (r, dst) in col.iter_mut().enumerate() {
                            *dst = dot_f16(row, &xin[r * in_f..r * in_f + in_f]);
                        }
                    }
                    DType::Bf16 => {
                        for (r, dst) in col.iter_mut().enumerate() {
                            *dst = dot_bf16(row, &xin[r * in_f..r * in_f + in_f]);
                        }
                    }
                    _ => {
                        let wf = bytes_to_f32(row, dt);
                        for (r, dst) in col.iter_mut().enumerate() {
                            *dst = dot(&wf, &xin[r * in_f..r * in_f + in_f]);
                        }
                    }
                }
            }
        }
    }
}

/// Run one already-routed, single-token expert FFN directly from its host-resident weight slices.
/// `route_weight` is applied to the down output so callers can combine this partial result with a
/// GPU-computed subset. Router selection and weight normalization remain owned by the caller.
///
/// This small-m primitive reuses the CPU backend's expert GEMV kernels without allocating a
/// second model or invoking the full graph interpreter. Gate/up banks are separate, output-side
/// routing weights are supported, and `dst` is incremented in place.
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_ffn(
    x: &[f32],
    gate_weights: &[u8],
    gate_dtype: DType,
    up_weights: &[u8],
    up_dtype: DType,
    down_weights: &[u8],
    down_dtype: DType,
    n_ff_exp: usize,
    activation: Activation,
    swiglu_clamp: Option<f32>,
    route_weight: f32,
    q8dot: bool,
    threads: usize,
    dst: &mut [f32],
) -> infr_core::Result<bool> {
    let ne = x.len();
    if ne == 0 || n_ff_exp == 0 || dst.len() != ne {
        return Err(infr_core::error::Error::backend(
            "CPU expert FFN received an empty or mismatched shape",
        ));
    }
    if gate_weights.is_empty()
        || up_weights.is_empty()
        || down_weights.is_empty()
        || !gate_weights.len().is_multiple_of(n_ff_exp)
        || !up_weights.len().is_multiple_of(n_ff_exp)
        || !down_weights.len().is_multiple_of(ne)
    {
        return Err(infr_core::error::Error::backend(
            "CPU expert FFN weight slice does not match its output width",
        ));
    }

    fn gemv(
        weights: &[u8],
        dtype: DType,
        x: &[f32],
        out: &mut [f32],
        q8dot: bool,
        threads: usize,
    ) -> bool {
        let kind = expert_acts_kind(dtype, x.len(), q8dot);
        let q8 = (kind == ActsKind::Super).then(|| quantize_q8(x));
        let q8x32 = (kind == ActsKind::Blk32).then(|| quantize_q8_32(x));
        let acts = match kind {
            ActsKind::Super => ExpertActs::Super(std::slice::from_ref(q8.as_ref().unwrap())),
            ActsKind::Blk32 => ExpertActs::Blk32(std::slice::from_ref(q8x32.as_ref().unwrap())),
            ActsKind::Raw => ExpertActs::Raw(x),
        };
        let out_len = out.len();
        let tiled = out_len / 8 * 8;
        let mut run = || {
            out[..tiled]
                .par_chunks_mut(8)
                .enumerate()
                .for_each(|(tile, dst)| {
                    let o0 = tile * 8;
                    expert_gemm_range(
                        weights,
                        dtype,
                        x.len(),
                        out_len,
                        &acts,
                        None,
                        o0,
                        o0 + 8,
                        dst,
                    );
                });
            if tiled < out.len() {
                expert_gemm_range(
                    weights,
                    dtype,
                    x.len(),
                    out_len,
                    &acts,
                    None,
                    tiled,
                    out_len,
                    &mut out[tiled..],
                );
            }
        };
        if threads == 0 {
            run();
        } else {
            static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
            let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
            let pool = {
                let mut pools = pools.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pool) = pools.get(&threads) {
                    Arc::clone(pool)
                } else {
                    let pool = Arc::new(
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(threads.max(1))
                            .thread_name(|i| format!("infr-cpu-assist-{i}"))
                            .build()
                            .expect("CPU assist rayon pool creation failed"),
                    );
                    pools.insert(threads, Arc::clone(&pool));
                    pool
                }
            };
            pool.install(run);
        }
        if q8dot && kind == ActsKind::Raw && std::env::var_os("INFR_CPUASSIST_DBG").is_some() {
            eprintln!(
                "CPUASSIST DBG raw-fallback dtype={dtype:?} in_f={} out_f={out_len}",
                x.len()
            );
        }
        kind != ActsKind::Raw
    }

    let mut gate = vec![0.0f32; n_ff_exp];
    let mut up = vec![0.0f32; n_ff_exp];
    let gate_q8 = gemv(gate_weights, gate_dtype, x, &mut gate, q8dot, threads);
    let up_q8 = gemv(up_weights, up_dtype, x, &mut up, q8dot, threads);
    for (g, u) in gate.iter_mut().zip(up) {
        *g = gated_act_fn(activation, swiglu_clamp, *g, u);
    }

    let mut down = vec![0.0f32; ne];
    let down_q8 = gemv(down_weights, down_dtype, &gate, &mut down, q8dot, threads);
    for (dst, value) in dst.iter_mut().zip(down) {
        *dst += value * route_weight;
    }
    Ok(gate_q8 && up_q8 && down_q8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    fn q8_0_rows(rows: usize, cols: usize) -> Vec<u8> {
        assert!(cols.is_multiple_of(32));
        let mut bytes = Vec::with_capacity(rows * (cols / 32) * 34);
        for row in 0..rows {
            for block in 0..cols / 32 {
                let scale = f16::from_f32(0.01 + (row % 5) as f32 * 0.001);
                bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
                for i in 0..32 {
                    let q = ((row * 7 + block * 3 + i * 5) % 31) as i8 - 15;
                    bytes.push(q as u8);
                }
            }
        }
        bytes
    }

    fn q4k_rows(rows: usize, cols: usize) -> Vec<u8> {
        assert!(cols.is_multiple_of(256));
        let mut bytes = Vec::with_capacity(rows * (cols / 256) * 144);
        for row in 0..rows {
            for block in 0..cols / 256 {
                bytes.extend_from_slice(&f16::from_f32(0.05).to_bits().to_le_bytes());
                bytes.extend_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
                bytes.extend([0x11; 12]);
                for i in 0..128 {
                    let lo = ((row + block + i) % 16) as u8;
                    let hi = ((row * 3 + block + i * 5) % 16) as u8;
                    bytes.push(lo | (hi << 4));
                }
            }
        }
        bytes
    }

    #[test]
    fn q8dot_q4k_expert_ffn_stays_within_activation_quantization_tolerance() {
        let ne = 256;
        let nff = 256;
        let gate = q4k_rows(nff, ne);
        let up = q4k_rows(nff, ne);
        let down = q4k_rows(ne, nff);
        assert!(crate::bytes_to_f32(&gate[..144], DType::Q4K)
            .iter()
            .any(|v| *v != 0.0));
        let x: Vec<f32> = (0..ne).map(|i| (i as f32 + 1.0) / ne as f32).collect();
        let mut raw = vec![0.0f32; ne];
        let mut q8dot = vec![0.0f32; ne];
        assert!(!moe_expert_ffn(
            &x,
            &gate,
            DType::Q4K,
            &up,
            DType::Q4K,
            &down,
            DType::Q4K,
            nff,
            Activation::Silu,
            None,
            0.75,
            false,
            1,
            &mut raw,
        )
        .unwrap());
        assert!(moe_expert_ffn(
            &x,
            &gate,
            DType::Q4K,
            &up,
            DType::Q4K,
            &down,
            DType::Q4K,
            nff,
            Activation::Silu,
            None,
            0.75,
            true,
            1,
            &mut q8dot,
        )
        .unwrap());
        let reference_scale = raw.iter().copied().map(f32::abs).fold(0.0, f32::max);
        let max_error = raw
            .iter()
            .zip(&q8dot)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            reference_scale > 0.0,
            "synthetic Q4_K expert should produce a nonzero output; raw={:?}",
            &raw[..8]
        );
        assert!(
            max_error <= reference_scale * 2e-2 + 1e-5,
            "max_abs_error={max_error} ref_scale={reference_scale}"
        );
    }

    #[test]
    fn q8dot_single_expert_tracks_raw_and_reports_fallback() {
        let ne = 32;
        let nff = 32;
        let gate = q8_0_rows(nff, ne);
        let up = q8_0_rows(nff, ne);
        let down = q8_0_rows(ne, nff);
        let x: Vec<f32> = (0..ne).map(|i| (i as f32 - 15.0) / 16.0).collect();
        let mut raw = vec![0.0f32; ne];
        let mut q8 = vec![0.0f32; ne];
        let raw_fast = moe_expert_ffn(
            &x,
            &gate,
            DType::Q8_0,
            &up,
            DType::Q8_0,
            &down,
            DType::Q8_0,
            nff,
            Activation::Silu,
            None,
            0.75,
            false,
            1,
            &mut raw,
        )
        .unwrap();
        let q8_used = moe_expert_ffn(
            &x,
            &gate,
            DType::Q8_0,
            &up,
            DType::Q8_0,
            &down,
            DType::Q8_0,
            nff,
            Activation::Silu,
            None,
            0.75,
            true,
            1,
            &mut q8,
        )
        .unwrap();
        assert!(!raw_fast);
        assert!(q8_used);
        let reference_scale = raw.iter().copied().map(f32::abs).fold(0.0, f32::max);
        let max_error = raw
            .iter()
            .zip(&q8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_error <= reference_scale * 2e-2 + 1e-5,
            "max_abs_error={max_error} ref_scale={reference_scale}"
        );
    }

    #[test]
    fn q8dot_unsupported_float_dtype_falls_back_to_raw() {
        let ne = 8;
        let nff = 8;
        let weights = vec![0u8; nff * ne * 4];
        let down = vec![0u8; ne * nff * 4];
        let mut dst = vec![0.0; ne];
        let used = moe_expert_ffn(
            &vec![1.0; ne],
            &weights,
            DType::F32,
            &weights,
            DType::F32,
            &down,
            DType::F32,
            nff,
            Activation::Silu,
            None,
            1.0,
            true,
            1,
            &mut dst,
        )
        .unwrap();
        assert!(!used);
    }
}
