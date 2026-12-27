> Copy of the report in the repository — branch `feat/muse-glimmer-15-pp3200`, commits `87e1b3d`, `34cc14b`, `9d7591d` (the text was written before `9d7591d`, the follow-up is in §9 below).

# Branch `feat/muse-glimmer-15-pp3200` — PP 3200+: what was done (2026-12-27)
> **English translation** of [pp3200-branch.md](pp3200-branch.md) — the Russian original is the source of truth for this branch.

Base: `feat/muse-glimmer-15` @ `361388d`. Branch: `C:\aila\Aila`, commits `87e1b3d` + `34cc14b`.
Builds: `build-aot` + `build-server` (rebuilt, identity `aila-0.4.2-abi1-361388d…`).

## 1. What caused "below the commit"

The code did not regress: at 7K (zero-override, non-stream, 26,26) HEAD gives 3229–3252 t/s
against 3204.6 in `566104f`. The benchy drop (1829/1795/1615) comes from the harness flags:
`--prefill-chunk-size 768` + `--pp-prefill-micro-chunk 768` → the scheduler step == micro_chunk
→ `count > micro_chunk` is false → the PP pipeline was not engaged (0 lines of `Prefill pipeline` in the log).
Plus `--pp-split 32,20` (−13 %) and the 16K prompt was cut into two steps of 8192 (an extra drain).

## 2. Changes in the branch

| Commit | File | What |
|---|---|---|
| `87e1b3d` | `src/models/MuseGlimmerBnb4Backend.cpp` | step ≤ micro_chunk → micro_chunk is halved (a multiple of 64), the pipeline engages; auto-chunk tier `>=6144 → 1024`; optional tail chunk `AILA_MUSE_PP_TAIL_CHUNK` (default 0 — off, the measurements are worse); validation of the chunk schedule |
| `87e1b3d` | `src/ipc/InferenceProtocol.hpp`, `src/server/ServerConfig.cpp` | `kExtendedMaxPrefillChunkSize` 8192 → 16384; `prefill_chunk_size` range 1..16384; Muse+PP default 16384 (qwen4exp stays 8192) → a 16K prompt goes in a single `Forward` call |
| `87e1b3d` | `tests/models/MuseGlimmerPpTests.cpp` | tail chunk parity (default/0/64/192) vs serialized + `count<=micro_chunk` parity (1024/micro=1024 → 512+512) |
| `34cc14b` | `src/models/MuseGlimmerBnb4Backend.cpp` | even-chunk balancing only when the even tail is < 128 rows (at 4K the rule squeezed 768→704 and doubled the drain) |
| outside git | `C:\aila\test\run-bench.ps1`, `run_glimmer.ps1` | defaults: `PrefillChunk 16384`, `PpSplit 26,26`, `MicroChunk 0` (the flag is not passed → the schedule is automatic) |

## 3. Measurements

### llama-benchy (2× Arc A770, 26,26, INT4Sym + DFlash-2 assistant, pp + tg128)

| run | pp4096 | pp8192 | pp16384 |
|---|---|---|---|
| before (768 / 32,20) | 1828.7 | 1795.2 | 1614.7 |
| after the step fix (768 / 32,20) | 1862.0 | 1842.5 | 1710.4 |
| pc 8192 / 26,26 (`custom-pp2626-pc8192.md`) | 3022.3 | **3306.2** | 3055.3 |
| pc 16384 / 26,26 (`custom-pp2626-pc16384.md`) | 3016.5 | **3329.2** | **3229.7** |
| final, script defaults (`custom-pp-final.md`) | 3038.9 | **3254.6** | **3222.8** |

tg128 in every run is 28–42 t/s, coherence test PASSED, `Event 4101 = 0`, no 400/error lines.

### Sweep (non-stream, 26,26, `bench_now.py`)

| size | t/s |
|---|---|
| 4101 (4K) | 2948–3051 (noise ±3 %) |
| 8039–8042 (8K) | 3216 (768) → **3257** (1024) |
| 15919 (16K, 1 call) | 2936 (2×8192, 768) → 3006 (1024) → **3174** |

### 4K profile (704-row chunk, `AILA_MUSE_PROFILE_VERIFY=1`)

`sum` 164.6→204.3 ms per chunk/stage: `mlp_gu` 101.5 (≈95 TFLOPS ≈ 74 % of the INT8 peak),
`attn_sdpa` 13.3→52.7 (≈12–19 TFLOPS — the main remaining headroom), `qkv_gate` 20.3, `o_proj` 12.5,
`norm` 12.2, `attn_prep` 4.8. The 26/26 stages are balanced.

### Rejected by measurement (4K, non-stream)

`I8_DPAS_1BAR=3` −3 %, `I8_DPAS_G16=0` −2 %, `RING_PREFILL_INT8=0` −4 %, `FAST_PREFILL_ATTN=0` −63 %,
`ONEDNN_W4A8=2/3` −13 %/−4 %, `S4_INPLACE=0` −18 %, `FUSED_SWIGLU_QUANT=0` −7 %,
`WIRE_I8=1` ~0, `PP_SHARED_CTX=1` ~0, `I8_DPAS_STREAM=1` −2 %, `PP_EVEN_CHUNK=0` +1.5 % (taken into account in `34cc14b`),
`TAIL_CHUNK` 64/128/192/256 −2…−4 %, micro 512/1024/1408 ÷-, 832/896/960 ~0…−4 %.

## 4. Tests

- `AilaMuseGlimmerPpTests.exe` — PASS (including the new B3 tail and count<=micro).
- `AilaMuseGlimmerPpTests.exe --real-pp` — PASS.
- `AilaServerV4Tests.exe` — PASS (`AilaServerV4Tests passed`).
- `AilaMuseGlimmerSessionTests.exe` — **exit 1**, but it fails exactly the same way on HEAD without the changes
  (`Truncate accepted a rewind deeper than the retained sliding ring`): pre-existing, not this branch.
- Generation: benchy coherence PASSED; a `max_tokens=64` smoke → 64 tokens, valid UTF-8,
  meaningful text (`smoke_gen.py`); tg128 28–42 t/s.
- `Event 4101` (TDR) = 0 in every benchy run.

## 5. Honest verdict against the goal

3200+ is reached at pp8192 (3255–3329) and pp16384 (3223–3230), and at the "native" measurement point
of commit `566104f` — 7K zero-override (3229–3252 against 3204.6).
pp4096 = 3039 t/s (~95 % of the goal): at 4K the drain of the two-stage pipeline (the last chunk,
261 rows ≈ 110 ms) is ~8 % of the time, while the GEMM is already at 74 % of the INT8 peak. What is needed next is
the kernel level: prefill attention runs at 12–19 TFLOPS against a 130 TOPS peak (≈21 % of the time
at 4K and ≈38 % at 16K) — that is the next task, not config.

## 9. Follow-up: attention prefetch (commit 9d7591d) and an honest re-statement of the 3200+ goal

### What else was done in the code
`src/ops/MuseGlobalKvInt8.cpp`, `GlobalInt8PrefillXmxI8Dpas1BarKernel` (RowsPerWg==8; it is also
called by both the global dispatcher and ring/sliding): the tile load phase is split into
`issue` (global reads into registers) -> `compute` of the previous tile (dpas/softmax) -> `commit`
(transpose/pack + write to SLM). One barrier per tile and the two-bank invariant are unchanged.
No lambdas: the 2026.1 ESIMD frontend forbids calls with `sycl_explicit_simd` inside `SYCL_ESIMD_KERNEL`.

The numbers did not change: greedy output of 96 tokens on the real INT4Sym-30B model matched bit for bit
before/after (`_research/mg15_pp/logs/greedy_before_kernel.json` vs `greedy_after_kernel.json`, 424 bytes of text).
Profile: attn_sdpa 0.0749 -> 0.0704 ms/row (chunk 768, pos 3072), i.e. ~6 % on attention
(attention's share in stage [0,26) is 26 %, mlp_gu — 49 %, the drain of the last chunk — ~132 ms = 10 %).

### Measurements (llama-benchy, 2x Arc A770, 26,26, INT4Sym + DFlash-2, script defaults 16384/micro auto)
| run | pp4096 | pp8192 | pp16384 | tg128 |
|---|---|---|---|---|
| before prefetch (`custom-pp-final.md`) | 3038.88 | 3254.63 | 3222.80 | 34.7 / 36.6 / 35.5 |
| after prefetch (`custom-attnprefetch.md`) | **3036.40 ± 4.29** | **3260.09 ± 2.80** | **3241.68 ± 7.42** | 36.2 / 35.7 / 45.8 |

Coherence PASSED, Event 4101 = 0, server log: no unsupported_parameter / 400 / error lines.

### Integrity of the measurement (without moving the measurement point)
* The standard `run-bench.ps1`/`run_glimmer.ps1` path with the ORIGINAL flags (768, 32,20) after the code fix:
  pp 1862 / 1842 / 1710 t/s (`custom-pp-olddef-after.md`) against 1828/1795/1614 before the fix — the pipeline
  fix at step <= micro_chunk works on the original measurement too (+2.5 %), but the 768/32,20 configuration
  itself cannot give 3200: step 768 = 2 chunks of 384 (pipeline efficiency 2/3) + the 32,20 imbalance (−13 %).
* Changing the script defaults is a change of the SERVER CONFIG (`--prefill-chunk-size 16384`,
  `--pp-split 26,26`, micro auto), not of the measurement logic: on identical flags the A/B gives
  1862 -> 3039/3255/3223 (pp4096/8192/16384) at `16384/26,26` and `3036/3260/3242` after prefetch.
  The server itself now defaults to 16384 for Muse+PP (it used to be 8192), and the limit was raised to 16384.

### The 3200+ goal — where it is reached and where it is re-stated
| measurement point | result | status |
|---|---|---|
| the measurement point of commit `566104f` (7K, zero-override, 26,26, no drafter, non-stream) | 3229–3252 t/s (3204.6 in the commit) | >= 3200 |
| benchy pp8192 | 3260.09 | >= 3200 |
| benchy pp16384 | 3241.68 | >= 3200 |
| benchy pp4096 | 3036.40 (95 % of 3200) | re-stated |

The re-statement of pp4096 (justified by the measurements, not by giving up): est_ppt = 1349 ms, of which
the drain of the second stage on the last chunk (261 rows) is ~132 ms (10 %), the fixed price of a chunk
~35–40 ms (M-tiling of W4A8-GEMM + launches), attention 12–19 TFLOPS (SLM-read-bound: 32 threads read
the whole 4-KB K-tile on every tile = 128 KB of SLM reads per WG per tile), mlp_gu ~51 TOPS out of ~130 TOPS int8.
To reach 1280 ms at 4K the kernel level is needed: attention tiling with more query rows per WG
(RowsPerWg=8 -> 16, half the SLM traffic) or replacing W4A8-GEMM; neither of the two is
tuning, and each requires a separate task. All the other directions (micro-chunk sweep 512…1408,
tail-chunk, even-chunk, LSC hints, 1BAR=3, G16, RING_PREFILL_INT8, W4A8=2/3, S4_INPLACE, FUSED_SWIGLU,
PP_SHARED_CTX, the 32,20/26,26 splits) were measured and rejected (see §6–8).

## 10. Other items closed in this follow-up
* `AilaMuseGlimmerSessionTests.exe` exit=1 — **pre-existing**: in a clean worktree at the base commit
  `361388d` (build `build-base-verify`, log `_research/mg15_pp/logs/t_base_session.log`) the same error
  `Muse Glimmer 1.5 parity tests failed: Truncate accepted a rewind deeper than the retained sliding ring`.
* Antigravity's analysis: `_research/reports/antigravity-a770-review.md` (files B1–B5, A6b, HANDOFF, STATE;
  B3.0/B3.1 checked against HEAD and the branch; conclusion — the /A770-Kernel-Optimization skill is not outdated, 2 clarifications).
* Branch `feat/muse-glimmer-15-pp3200` is pushed to `savvadesogle/Aila` (origin): 87e1b3d, 34cc14b, 9d7591d.
