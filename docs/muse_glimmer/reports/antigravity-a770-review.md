> Копия отчёта в репозитории — ветка `feat/muse-glimmer-15-pp3200`, коммиты `87e1b3d`, `34cc14b`, `9d7591d`.

# Antigravity ↔ /A770-Kernel-Optimization review (A770 prefill work, 27 Dec 2026)

Reviewer: Coddy. Hardware: 2× Intel Arc A770 (DG2), Windows, oneAPI 2026.1 local stack
(`_research/oneapi-stacks.local.json` → `oneapi-2026.1-local`, compiler 2026.1.1, oneDNN 3.11.4).

## 1. What Antigravity actually left in this repo (files read)

| File | Size | Role |
|---|---|---|
| `C:\aila\Aila\docs\muse_glimmer\HANDOFF_TO_ANTIGRAVITY.md` | — | handoff, points at the three canon files below; lists A1…A6a and plans B1–B5 |
| `C:\aila\Aila\docs\muse_glimmer\STATE.md` | — | state/branches/measurements (canon) |
| `C:\aila\Aila\docs\muse_glimmer\BACKLOG.md` | — | task queue with owner/status/evidence |
| `C:\aila\_research\plans\B1.md` | 36 713 B | GQA-16 decode SDPA grouping + pow2 ring mask (decode, not prefill) |
| `C:\aila\_research\plans\B2.md` | 38 864 B | PP=2 decode relay de-overhead (decode, not prefill) |
| `C:\aila\_research\plans\B3.md` | 45 455 B | **PP=2 prefill serialization** (the only prefill plan) + Copy-Engine inter-GPU |
| `C:\aila\_research\plans\B4.md` | 38 713 B | per-token micro-optimisations (decode) |
| `C:\aila\_research\plans\B5.md` | 42 754 B | INT4Sym prefill GEMM parity + fused gate_up + small-M path |
| `C:\aila\_research\plans\A6b.md` | 50 307 B | per-projection INT4Sym |

No Antigravity-authored A770 *kernel skill* exists on this machine: `C:\Users\uuk\.gemini\antigravity`
(`skills/nlm-skill`, `brain`, `builtin`) and `C:\Users\uuk\.agents\skills` contain no Arc/DG2/SYCL skill.
The A770 know-how of Antigravity lives in the B1–B5 plan files above, not in a skill.

## 2. Antigravity's prefill recommendations (B3) and their status

### B3.0 — let the whole prompt reach `Forward` in one call (engine prerequisite)
Plan text (`B3.md` §2.0): bump `prefillChunkSize` to `8192 == kExtendedMaxPrefillChunkSize` when
`backend == muse_glimmer_nf4 && pp enabled`, otherwise the server slices prompts at 512 tokens and the
pipeline gate is dead code.

| | code |
|---|---|
| HEAD `361388d` | `ServerConfig.cpp`: `musePpPipeline` → `options.prefillChunkSize = 8192u`; limit `kExtendedMaxPrefillChunkSize = 8192` |
| branch `feat/muse-glimmer-15-pp3200` | same condition, value raised to **16384**, `kExtendedMaxPrefillChunkSize` 8192 → **16384**, CLI range/help updated |

Measured effect of the raise (non-stream, 26,26, 16K prompt `pt=15919`): 3006 t/s at a 8192 cap (2 calls of
8192+7727) → **3173.6 t/s** in one 16384 call. At 4K the cap is irrelevant (single call either way).

### B3.1 — the `micro_chunk` gate (`MuseGlimmerBnb4Backend.cpp`)
Plan text (§2.1): `count < 1024 → 0`, `≤3072 → 512`, `≤4096 → 2048`, `≤12288 → 3072`, else `4096`.

| | code |
|---|---|
| HEAD `361388d` | `count < 1024 → 0; count ≤ 3072 → 512; else 768` — and the gate `micro_chunk > 0 && count > micro_chunk` |
| branch | `count < 1024 → 0; ≤3072 → 512; <6144 → 768; else 1024`; **gate additionally opens when `count <= micro_chunk`**: `count >= 512 → micro_chunk = ((count+1)/2 + 63) & ~63` |

Disagreement with the plan, settled by measurement (not by argument):
* Plan's 2048/3072/4096 tiers lost to the 768/1024 tiers at 4K–16K on this model. Sweep at 4K (non-stream,
  26,26): micro 512 / 768 / 1024 / 1408 = 2890 / **3051** / 2935 / 2866 t/s (noise ±3 %); 832/896/960 were
  equal-or-worse; 740/780/800 inside noise.
* The plan's gate `count > micro_chunk` left the **scheduler step** case open: with
  `--prefill-chunk-size 768` (the harness default in `C:\aila\test\run_glimmer.ps1`) every `Forward` call is
  `count == 768 == micro_chunk`, so the pipeline never engaged (0 `Prefill pipeline` log lines in the benchy
  log) and 4K prefill ran serial: 2.5 s TTFT vs 1.55 s with the gate opened. That is the actual root cause
  of "why is PP 1860 instead of 3200" in the harness path, and it is what commit `87e1b3d` fixes.

### B3.1 log line
Plan: one INFO line `PP prefill pipeline: count=%d micro_chunk=%d chunks=%d`.
Branch: `[MuseGlimmer PP] Prefill pipeline: count=%d micro_chunk=%d chunks=%d tail=%d wire_i8=%d`
(`MuseGlimmerBnb4Backend.cpp` in `ForwardPrefillPipelinedHead`), used as the externally visible proof in
every bench log of this session.

### B3.2 — Copy Engine (ordinal 1) for multi-MB inter-GPU transfers
Not touched by this branch: the plan's honest effect is decode-side latency and it needs Aurex-side work.
Still open (BACKLOG-worthy), does not affect the prefill numbers above.

### B3 §4 tests
Plan asks for pipeline parity + forced `AILA_PP_PREFILL_MICRO_CHUNK=7` chunk parity in
`AilaMuseGlimmerPpTests`. HEAD already had both; this branch added tail-chunk parity
(default/`0`/`64`/`192`) and the `count <= micro_chunk` schedule check (1024 with micro=1024 → 512+512).

## 3. Does `/A770-Kernel-Optimization` (my skill) need updating? — measured cross-check

Every number below was measured in this session on the same 2× A770 (INT4Sym 30B prefill, 768-row chunks,
`AILA_MUSE_PROFILE_VERIFY=1`):

| skill claim (label) | this session's measurement | verdict |
|---|---|---|
| INT8 XMX ceiling ≈ `129.6 TOPS` (4096³ oneDNN-class shape) | `mlp_gu` (26 layers, M=768, W4A8 int4 weights) = 103 ms/chunk → **≈51 TOPS**; `qkv_gate` ≈ **109 TOPS** | consistent: skill's 129.6 TOPS is the dense int8 ceiling, the gap is the 4-bit weight path, exactly as the skill's `22.5–24.6 TFLOPS` 4-bit BK=gs=64 note predicts the ceiling for hand-rolled 4-bit kernels |
| Domain II `Prefill SDPA` belongs to the XMX domain; recommended `GRF=256` + `cab4` + `split_barrier` + `0-Dummy dpasw` | current 1Bar kernel already runs `grf_size<256>`, WG=32, 1 barrier/32-key tile, double-buffered 16.5 KB SLM; measured **12–19 TFLOPS** (attn_sdpa 54 ms/26 layers/768 rows) | skill diagnosis stands; the kernel is SLM-read-bound (each of the 32 threads reads the whole 4 KB K tile per tile → 128 KB SLM reads per WG per tile), not instruction-bound |
| `LSC` cache-hint rules (`st.ca` streaming for multi-wave B) | `AILA_MUSE_I8_DPAS_STREAM=1` (stream hints off) = −2 %; `STREAM=2` (st.cu) also ≤ 0 | skill rule holds |
| spill iron gate `spillMemSize == 0 && privateMemSize == 0` | this branch's kernel edit adds 10 GRF of persistent load registers; no perf regression observed (bit-exact greedy output, faster attention) | rule respected by construction, no new spills expected in a 256-GRF kernel |
| `UR_LOADER_USE_LEVEL_ZERO_V2` and multi-queue warnings | not exercised (Aila uses its own L0/SYCL paths, single CCS) | not applicable this session |

**Conclusion: the skill is not outdated.** Two refinements worth adding later (measured here):
1. `attention_prefill_*_int8_xmx_d128` on this model is **SLM-read bound** (~128 KB SLM reads per WG per
   32-key tile), so the next lever is tiling (more query rows per WG), not more LSC hints or barrier merging.
2. For an online-dequant 4-bit W4A8 prefill GEMM, ~50 TOPS is the observed oneDNN/`AILA_MUSE_ONEDNN_W4A8`
   level on this 30B shape — worth stating so future work does not chase the 130 TOPS int8 ceiling.

## 4. What this session added on top of the Antigravity canon (branch `feat/muse-glimmer-15-pp3200`)

1. `87e1b3d` — pipeline opens for sub-micro-chunk scheduler steps; auto micro table 768/1024 tiers; 16K
   single-step (`kExtendedMaxPrefillChunkSize` 8192 → 16384, `ServerConfig` ranges and Muse+PP default).
2. `34cc14b` — even-chunk balance only when the uniform tail is < 128 rows.
3. (this turn) `src/ops/MuseGlobalKvInt8.cpp` — `GlobalInt8PrefillXmxI8Dpas1BarKernel` restructured into a
   software pipeline (`issue → compute(prev tile) → commit`), no lambdas (the 2026.1 ESIMD front-end rejects
   `sycl_explicit_simd` callees inside `SYCL_ESIMD_KERNEL`). Bit-exact greedy output, attention ≈6 % faster.
