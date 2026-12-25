# Muse Glimmer 1.5-30B on Intel Arc A770

Aila includes a **text-only** `MuseGlimmerBnb4Backend` for the BNB NF4 and Aurex INT4Sym (`aila_int4sym`) **Muse Glimmer 1.5-30B** checkpoints (`--backend muse_glimmer_nf4` or `auto`). This note documents the integration state, memory budget, and verification workflow on Intel Arc A770 16 GB (DG2).

> **2026-12-25 Status Update (`Aila@88e9711 ↔ Aurex@f8f07aa`, see `docs/muse_glimmer/STATE.md` and `README_BUILD_AND_RUN.md`):**
> The W2 sections below contain historical notes that have been superseded by phases C1–C8:
> - **GPU mapping (Windows L0 vs Task Manager):** `level_zero:0` (PCI bus `5`) and `level_zero:1` (PCI bus `9`) are **headless**; `level_zero:3` (PCI bus `137`) drives the `3440×1440` display. Run benchmarks on `--pp-devices 0,1`.
> - **L0 Decode / Verify / Batch:** `L0Decode` (`B=1` with baked relay & tail argmax), `L0Verify` (`M=2..16`), and `L0Batch` (`B=1..16` on `PP=2`, up to **`450.15 tok/s`** at `B=32` across `2× PP=2`) are all active.
> - **DFlash 2 on `PP=2`:** Enabled (cross-stage tap relay + `Q5/int4sym-all` drafter, **`155.47 median / 156.15 peak tok/s`** at `p=80`, `p=1700 r3: 133.21 tok/s`; compatible with both `30,22` and `26,26`).
> - **Opt-in `INT8` Global KV & `oneDNN 3.11.4` W4A8 Prefill:**
>   - `AILA_MUSE_GLOBAL_KV_INT8=1` cuts 32K KV VRAM `572.0 → 370.5 MiB (−35.2%)` for the 13 NoPE layers; `AILA_MUSE_RING_PREFILL_INT8=1` pre-quantizes sliding-window chunks into scratch for `s8×s8 / u8×s8 dpas`.
>   - **C8-1 (`a719ef5`)**: fused `split_gate_up + silu(g)*u + quant_s8` (`AILA_MUSE_FUSED_SWIGLU_QUANT=1`, default on) + 1-barrier full-`D=128` `dpas<8,4>` (`AILA_MUSE_I8_DPAS_1BAR=2`).
>   - **C8-2**: balanced `26,26` split with `micro_chunk=768` maximizes prefill overlap (`7K: 2.234s / 3,184 tok/s`, `14K: 4.578s / 3,073 tok/s`, `30K: 11.67–11.89s / 2,548–2,595 tok/s`).
>   - **C6-3 v6 (`88e9711`)**: ESIMD `dp4a` 1-thread-per-Q-head decode/verify (`AILA_MUSE_GI8_DECODE_DP4A=1`) makes `INT8` global KV **faster than BF16 KV on decode too** (`7K: 24.23 vs 23.27 t/s`, `14K: 23.81 vs 22.02 t/s`, `30K: ~22.3–24.1 vs 19.32 t/s`, vs old INT8 `13.43 t/s`). Note: on `oneAPI 2026.1.1` ESIMD, `esimd::dp4a(acc, src1, src2) = acc + dot4(src1, src2)`.
>   - **Quality (`eval_quality_suite.py --max-tokens 1536`, `0 UTF-8`, `0 Event 4101`):** `bf16_ref`, `w4a8_ptok`, `w4a8_hyb`, `all_i8_g16` pass 6/6; `C6-3 v6` achieves `needle_en 8921/8921 (1.000)`, `needle_ru 0.952`, `json_strict ok (0.958)`, `code_unit 6/6`, `summary_en 4/4`, and computes both `10:24` / `154.8` in `math_exact`.

## Architecture

Muse Glimmer 1.5 is a **dense** (non-MoE) decoder stack quantized with either bitsandbytes NF4 (double quant; dequantized and computed in **BF16** regardless of `quantization_config.bnb_4bit_compute_dtype` being `"float16"` in checkpoint metadata) or Aurex symmetric INT4 (`aila_int4sym`, zero-LUT packed U8 + BF16/F32 group-64 scales), with untied BF16 embedding and `lm_head`, and BF16 norms:

- **52 decoder layers** repeating `[S, S, S, F] × 13`: three `sliding_attention` layers (sliding window `2048`, RoPE `theta 500000`) followed by one `full_attention` layer (**NoPE**, `rope_theta = 0`).
- **Gated GQA attention**: Q/K/V projection (`qkv_proj` fused), weightless QK-norm (ones vector), Q additionally scaled by `qk_scale_factor 3.87` (K is not scaled), separate `attn_gate_proj` whose `sigmoid(attn_gate)` multiplies the attention output before `o_proj`.
- **Centered RMSNorm blocks**: input and pre-FFN norms use `rms_norm_eps 1e-5`; post-attention and post-FFN norms use `post_norm_eps 1e-8`. Centered block weights are synthesized as `bf16(1 + w)` at load.
- **SwiGLU MLP** (`gate_up_proj` fused, `down_proj`), weightless RMSNorm after token embedding, final weighted RMSNorm (`1e-5`), then `lm_head` scaled by `output_multiplier` (`1 / sqrt(26)`) and `final_logit_softcapping 20`.
- **Vision tower is not part of the text backend**: `model.vision_tower.*`, `model.vision_adapter.*` and `model.vision_projection.weight` (about **3.7 GB ViT** in BF16) are erased from `ModelWeights` immediately after load in both the `InferenceEngine` and `LoadedModel` paths, and a `[MuseGlimmer] Released vision weights (...)` line is logged. Image/video inputs are not served by `muse_glimmer_nf4`; when `config.json` carries `vision_config`, the server startup log warns that the text-only backend does not load or serve vision weights.

Numeric behaviour differs from an fp32 reference by design: residual adds round in BF16, `lm_head` accumulates in fp32 and writes BF16 before the fp32 scale/softcap epilogue, and attention runs on BF16 KV with fp32 softmax accumulation (measured `|dlogit| ~0.03`, cosine `~0.9988` on the tiny parity fixture).

## Memory Budget (Arc A770 16 GB)

- **Weights**: roughly **13 GiB** for the NF4 text stack plus **5.4 GB** for the BF16 embedding / `lm_head`. That already exceeds the 16 GB of a single A770, which is why **one A770 is not sufficient** for Muse Glimmer 1.5-30B even after the ViT is released; serving the real model needs pipeline parallelism (`PP=2`) across a pair of GPUs.
- **KV cache**: shared sessions use **BF16 KV** for 52 layers (`2 KV heads × 128 head_dim × 4 B = 1024 B/token/layer`). The 13 `full_attention` (NoPE) layers keep the full `[0, capacity)` context; the 39 `sliding_attention` layers (`window 2048`) keep a **ring of `min(capacity, 2 × 2048)` rows per layer** (one live window plus one rewind window so `Truncate` up to one window replays bit-identically), instead of the full pool. Session KV bytes are therefore:

  | Context (`capacity`) | 13 full layers | 39 sliding ring layers (`2 × 2048` rows) | Total KV |
  |---|---|---|---|
  | 8 192 | 109.1 MB | 163.6 MB | 272.6 MB |
  | 32 768 | 436.2 MB | 163.6 MB | 599.8 MB |
  | 131 072 | 1 744.8 MB | 163.6 MB | 1 908.4 MB |

  The former full pool cost `53 248 B/token` (1.74 GB at 32 768, ~7.0 GB at 131 072). `muse_glimmer_session_memory` (in `src/memory/SessionMemory.hpp`) computes this per owned layer range; the model ceiling is now `1048576` tokens (`kMaxContextTokens`, matching the model `max_position_embeddings`), with 32-bit KV element-index and `max_position_embeddings` checks at load and the device reservation checked before session allocation. Sliding layers write K/V at ring slot `pos % rows` (prefill chunks overwrite only the newest `min(rows, ring_rows)` positions; the fused decode prep writes the ring slot while keeping the RoPE position at `pos`), and decode gathers the `min(pos+1, window)` visible rows oldest→newest into a dense scratch passed to `attention_decode`; prefill keeps the masked-gather slice `[q - window + 1, q]` built from ring prefix plus current chunk. The extra `window` rows keep the gathered scratch bit-identical to the former full-cache `tail_start` window decode path. A `Truncate` rewind deeper than one window is rejected with an explicit error instead of silently attending stale ring rows (use `Reset()` to re-prefill); `Truncate(0)` and rewinds up to `sliding_window` tokens are supported.
- **KV type**: Muse Glimmer shared sessions support **BF16 KV only**; INT8/quantized KV is rejected at load.

## Runtime Integration (W2)

- **Backend**: `src/models/MuseGlimmerBnb4Backend.{hpp,cpp}` — NF4 projections with fused `qkv_proj` and `gate_up_proj`, shared execution slot, per-session KV cache; sessions are independent and the backend supports batched decode entries (`B = 1..4`) when created from a shared model.
- **Model loader**: `LoadedModel::LoadMuseGlimmerNf4` (`src/inference/Model.cpp`) and the legacy `InferenceEngine` (`src/engine/EngineLoad.cpp`) both detect `model_type = "muse_glimmer"`, parse `text_config`/`vision_config`, propagate `eos_token_ids`, and release the vision weights.
- **Legacy engine (`EngineLoad` + `EngineGeneration`)**: before parsing `config.json`, `EngineLoad` performs a cheap textual pre-check so a malformed or missing Muse config produces an explicit `InvalidArgument` mentioning Muse Glimmer instead of silently falling back to Qwen3 defaults. The legacy prefill path chunks Muse prompts (default `512` tokens, reusing `AILA_Q35_PREFILL_CHUNK`), while `SessionState::ForwardLogits(...)` / `SessionState::Execute(...)` in the shared-model path submit the whole token list in one `backend->forward` call and are **not chunked** — callers must slice very long prompts themselves (the worker/server generation path and the legacy engine chunk it for them).
- **Server (`AilaServer`)**: `--backend muse_glimmer_nf4` (or `auto`) is accepted. Pipeline parallelism (`--pp-devices` / `AILA_PP_DEVICES`, `--pp-split` / `AILA_PP_SPLIT`) is supported for dense Muse stages using `HostPinnedTransport` (head relay + double-buffered micro-chunk prefill); PD (`--pd-prefill-devices` / `--pd-decode-devices`) is rejected with `Muse Glimmer: ... not supported yet`. `--dp-devices` is allowed, though each data-parallel worker loads the full model into its own GPU (the real 30B model exceeds a single 16 GB A770; use separate `PP=2` server instances on GPU pairs `(0,1)` and `(2,3)`).
- **PP KV accounting & error handling**: `muse_glimmer_session_memory` sums owned `[begin, end)` layer ranges across all stages (head + peers). `ForwardStage` advances KV lengths only after every stage succeeds; `Truncate` validates all stages before mutating, rejects rewinds deeper than `sliding_window` with `InvalidArgument` (without tripping sticky device `RuntimeFault`), and legacy `truncate_kv_cache` returns `false` so the engine falls back to `Reset()` + full prefill.
- **Internal prefill chunking**: `ForwardStage` caps per-chunk layer scratch at `kMaxPrefillRowsPerChunk = 512` (bounding the sliding-window f32 mask to ~5 MB) while sizing `buf_.hidden` to the PP boundary row count.
- **Chat template**: the checkpoint `chat_template` (ATEM markup) is **mandatory**. An empty `tokenizer.chat_template()` fails server configuration (`invalid_server_configuration`) and the `ChatFormatter` path with an explicit Muse Glimmer error instead of falling back to ChatML/tool templates.
- **Legacy C ABI / proxy**: `LegacyTextSession` and the legacy text adapter reject Muse with `Muse Glimmer is available via HTTP/worker/InferenceClient only`. Use `AilaServer --backend muse_glimmer_nf4`, `AilaWorker` (`muse_glimmer_nf4`), or the C++ `host::InferenceClient::LoadMuseGlimmer()` host API.
- **No new production environment variables or CLI flags** were introduced for Muse; the only knob reused is the existing `AILA_Q35_PREFILL_CHUNK` for legacy prefill chunking.

## Limits

- **Text only in the serving backend**: the standalone `MuseGlimmerVisionEncoder` (`src/vision/MuseGlimmerVisionEncoder.{hpp,cpp}`) now implements tiled subgroup flash attention, square letterboxing, and Lanczos-3 resizing, **but it is not yet wired into `MuseGlimmerBnb4Backend` / chat serving**; vision tower weights are still released at load and `muse_glimmer_nf4` does not advertise vision or video.
- **BF16-only KV** (quantized KV rejected). Sliding layers keep a ring of `2 × sliding_window` rows; `Truncate` rewinds deeper than one window require `Reset()` and re-prefill. The `1048576`-token ceiling matches `max_position_embeddings` for validation, but full-attention BF16 KV alone takes ~13.6 GB at 1M and exceeds a single A770.
- **Pipeline parallelism (`PP=2`) is wired without ping-pong decode overlap or PD disaggregation**; the dense backend does not yet use the Aurex L0 decode graph. `ForwardDecodeBatch` (`B=1..4`) is supported on single-stage sessions only.
- **DFlash 2** speculative decoding is wired for a **single-stage** Muse target (`AILA_DFLASH2_MODEL` / `--dflash2-model`, lossless greedy + speculative sampling); DFlash 2 combined with Muse pipeline parallelism is **explicitly rejected at load** (`DFlash 2 with Muse Glimmer pipeline parallelism is not supported yet`) because the cross-stage tap relay (capture layers `2/14/26` on stage 0, `38/50` on the tail, head embed → tail drafter) is not implemented. See the DFlash 2 section below.

## DFlash 2 Speculative Decoding (Single-Stage)

- **Wiring**: `Model.cpp` (`LoadedModel::Load` → `DFlash2Runtime::InitMuse`, `ForwardWindow` → `StepMuse`, prefill/chunk capture via `BeginAuxCapture/CommitAuxCapture`) and the legacy engine (`EngineLoad.cpp`, `EngineGeneration.cpp`). `DFlash2Runtime::InitMuse` validates the draft against the target (`hidden 6656`, `vocab 202048`, `52` layers), requires weights from `T:\models\meta-models\Muse-Glimmer-1.5-30B-assistant` (81 BF16 tensors, ~1.51 GB VRAM at `q2` + ~197 MB host codebooks) and rejects `is_pipeline_stage()` / `is_pipeline_head()` targets.
- **Target capture hooks** (`MuseGlimmerBnb4Backend::dflash2_capture_`): `ForwardStage` scatters the residual hidden stream `[rows, hidden]` after executing layer `i` into the concatenated aux buffer `[rows, taps × hidden]` when `capture_layer_indices[tap] == i + 1` (1-based, same semantics as Qwen4Exp/Qwen3.5: real Muse draft `target_layer_ids [1,13,25,37,49]` = outputs of sliding layers 1/13/25/37/49). The hook is null on the non-DFlash path (one null check, no allocation or sync).
- **Verify / rollback**: `ForwardLegacyLogits` runs all `block_size` verify rows and emits epilogued BF16 logits for every row (lazily allocated `[≥rows, vocab]` buffers; ~19 MB at `B=16`, vocab 202048, only when DFlash 2 is active). Rejected rows roll back by `Truncate(session, start_pos + commit_len)` (pure KV cache, rewind ≤ `block_size` ≤ ring window, no recurrent state to restore), then the committed target hidden rows are appended to the draft context. Greedy verified output is token-for-token identical to ordinary greedy decode; speculative sampling follows the same `target top-k/topp − draft` residual acceptance as Qwen3.5.
- **Budget**: the drafter adds its quantized weights + codebooks + draft KV (`ring` 2064 rows × 5 layers ≈ 42 MB at state creation) on top of the Muse target; the Muse 30B target itself does not fit one 16 GB A770, so single-stage DFlash 2 applies to small/quantized Muse targets (e.g. the tiny fixture and future smaller checkpoints). `--dflash2-model` with PP is rejected instead of silently ignoring the flag.
- **Enable**: CLI `--dflash2-model <draft_dir> [--dflash2-quant bf16|nf4|q1|q2|q3]` / env `AILA_DFLASH2_MODEL`, `AILA_DFLASH2_QUANT`, `AILA_DFLASH2_GPU_CODEBOOKS`; `AILA_MUSEGLIMMER_DFLASH2_PREFILL_CHUNK` (default 256, max 512) bounds the prefill capture chunk. See `docs/Environment_Variables.md`.
- **Tests**: `AilaMuseGlimmerDflash2E2ETests` (`tests/models/MuseGlimmerDflash2E2ETests.cpp`) uses the tiny Muse target (`_research/mg15_fixture/bnb_nf4`) + tiny draft (`_research/mg15_dflash/tiny_muse`): lossless greedy parity, acceptance-statistic invariants, forced-reject rollback + continuation parity, shared-model `RequestState` decode-window parity and explicit PP rejection.

## Verification (Tiny Fixture)

The deterministic tiny Muse Glimmer fixture exercises load, prompt prefill, decode, KV snapshot/rollback and batched decode parity against `golden.json`:

```powershell
# Build the test binary (target links AilaLib)
pwsh -NoProfile -File build.ps1 -BuildDir build-dg2 -Profile Dev-AOT -Targets AilaMuseGlimmerSessionTests

# Run with the fixture and golden file (defaults resolve relative to the repo root:
# ..\_research\mg15_fixture\bnb_nf4 and golden.json; or pass --model / --golden)
.\build-dg2\AilaMuseGlimmerSessionTests.exe --model ..\_research\mg15_fixture\bnb_nf4 --golden ..\_research\mg15_fixture\golden.json

# Or via environment fallbacks and CTest (label gpu; skip code 77 when no fixture is given)
$env:AILA_MUSEGLIMMER_TEST_MODEL = "..\_research\mg15_fixture\bnb_nf4"
$env:AILA_MUSEGLIMMER_GOLDEN = "..\_research\mg15_fixture\golden.json"
ctest --test-dir build-dg2 -R AilaMuseGlimmerSessionTests --output-on-failure
```

Run the GPU/operator tests with the usual sanitized SYCL/Level Zero environment (`tools/verify-q4e.ps1`): `SYCL_CACHE_PERSISTENT=0`, `SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE=1`, `SYCL_PI_LEVEL_ZERO_IMMEDIATE_COMMANDLISTS=0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`.
