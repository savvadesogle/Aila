# Muse Glimmer 1.5-30B — Intel Arc A770 artifacts

Muse Glimmer 1.5-30B is a 30B-parameter sparse-attention language model — 52 layers (39 sliding-window with
`window = 2048` and 13 global NoPE layers, `rope_theta = 0`), hidden size 6656, 32 attention heads / 2 KV heads,
head_dim 128, vocab 202048, `max_position_embeddings` 1048576 — quantized to 4-bit symmetric weights
(`quant_method: aila_int4sym`, group 64, BF16 scales) and served on **2× Intel Arc A770 (Xe-HPG / DG2, 16 GB)** by
the **Aila** SYCL/ESIMD inference engine. One card cannot hold the 30B stack, so the published configuration is
pipeline parallel across a pair: `--pp-devices 0,1 --pp-split 26,26`, with `--backend auto --model-id muse-glimmer`.
The three Hugging Face repositories published by the author hold the quantized target, an optional DFlash-2
speculative drafter and an optional sparse long-context KV adapter.

## Published Hugging Face repositories

| Repository | Role |
|---|---|
| [Muse-Glimmer-1.5-30B-INT4Sym](https://huggingface.co/savvadesogle/Muse-Glimmer-1.5-30B-INT4Sym) | The 4-bit symmetric quantized 30B weights (`quant_method: aila_int4sym`) — the model to load in Aila. 6 safetensors shards, 21.04 GiB, 1,852 tensors, 416 quantized modules (`mlp.{gate,up,down}_proj`, `self_attn.{q,k,v,o,gate}_proj`, `group_size` 64, no zero-points, `symmetric: true`); `lm_head`, `embed_tokens`, vision tower/adapter/projection, norms and biases stay BF16. |
| [Muse-Glimmer-1.5-30B-DBlaze-P8](https://huggingface.co/savvadesogle/Muse-Glimmer-1.5-30B-DBlaze-P8) | DFlash-2 speculative drafter, **safetensors only**: 2,772,159,744 trainable parameters across 5 layers (`block_size = 16`, `dflash_config.target_layer_ids = [1, 13, 25, 37, 49]`, `selector_rank = 256`, `selector_top_k = 16`), 5.16 GiB BF16, quantized at load. |
| [Muse-Glimmer-1.5-30B-KVQSA-13Global](https://huggingface.co/savvadesogle/Muse-Glimmer-1.5-30B-KVQSA-13Global) | Sparse long-context KV adapter for the **13 global layers** (`L ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51}`): 4-head × 128-dim, 4-token-block KVQSA selector, 55.38M parameters, 211.28 MiB F32 on disk. Opt-in via `AILA_MUSE_KVQSA_MODEL`; empty ⇒ dense attention. |

`aila_int4sym` is **not** a `transformers` quantization method: `AutoModelForImageTextToText.from_pretrained`
will not dequantize these weights. Pick the loader that matches `config.json → quantization_config.quant_method`.
The pack is not `meta-models/Muse-Glimmer-1.5-30B-INT4` (that release is QAT `fractional_q4`).

## Quick start — 2× Intel Arc A770

```powershell
C:\aila\Aila\build-server\AilaServer.exe `
  --model <dir of Muse-Glimmer-1.5-30B-INT4Sym> `
  --worker C:\aila\Aila\build-aot\AilaWorker.exe `
  --backend auto --model-id muse-glimmer `
  --context 32768 --sessions 1 --decode-batch-size 1 `
  --pp-devices 0,1 --pp-split 26,26 --prefill-chunk-size 16384
```

- `--prefill-chunk-size 16384` and the auto micro-chunk tiers (`<1024 → 0`, `<=3072 → 512`, `<6144 → 768`,
  else `1024`) require branch **`feat/muse-glimmer-15-pp3200`**; on plain `feat/muse-glimmer-15` the maximum is
  `--prefill-chunk-size 8192`. Leave `--pp-prefill-micro-chunk` unset to keep the auto tiers.
- Pipelined prefill is confirmed by this server log line, printed once the two-stage pipeline engages:
  `[MuseGlimmer PP] Prefill pipeline: count=%d micro_chunk=%d chunks=%d tail=%d wire_i8=%d`
  (example: `[MuseGlimmer PP] Prefill pipeline: count=16384 micro_chunk=1024 chunks=16 tail=0 wire_i8=0`).
  If the line is absent, both stages run sequentially (head-only, `micro_chunk = 0`, or a step too small).
- Optional companions: `$env:AILA_DFLASH2_MODEL='<drafter dir>'` with `AILA_DFLASH2_QUANT=nf4|q2|bf16|q1|q3`
  (`int4sym` / `int4sym-all` through the environment variable only); `$env:AILA_MUSE_KVQSA_MODEL='<adapter dir>'`
  with `AILA_MUSE_KVQSA_PREFILL=1` for the sparse `O(T)` prefill path.
- Known gotchas on this branch: pass **`--reuse-sessions 0`** — the default prefix cache hangs repeated requests
  (0 tokens until timeout); **`reasoning_effort`** — the Muse ATEM template has no `enable_thinking` and defaults to
  `xhigh` (strength 512), so the server names a level itself since `ba97229`: `low` (8) by default, `off`/`none` →
  `low`, `minimal`/`max` → `low`/`xhigh`; override with `AILA_DEFAULT_REASONING_EFFORT`.

## Documentation

Branch tree: **https://github.com/savvadesogle/Aila/tree/feat/muse-glimmer-15-pp3200** (code commits `87e1b3d`,
`34cc14b`, `9d7591d`, `7f9ff30`, `ba97229`; docs commits `46c02f8`, `0963ee0`, `29bcc4d`). Links below follow the
branch head.

| Document | Language | In repo | On GitHub |
|---|---|---|---|
| Integration notes, architecture, memory budget, limits, DFlash-2 | English | [`../MuseGlimmer_A770.md`](../MuseGlimmer_A770.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/MuseGlimmer_A770.md) · [pinned `46c02f8`](https://github.com/savvadesogle/Aila/blob/46c02f8/docs/MuseGlimmer_A770.md) |
| Build, presets, benchmarks, environment table | English | [`README_BUILD_AND_RUN.en.md`](README_BUILD_AND_RUN.en.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/muse_glimmer/README_BUILD_AND_RUN.en.md) |
| Environment variables | English | [`../Environment_Variables.md`](../Environment_Variables.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/Environment_Variables.md) · [pinned `46c02f8`](https://github.com/savvadesogle/Aila/blob/46c02f8/docs/Environment_Variables.md) |
| Project state, measurements log | English | [`STATE.en.md`](STATE.en.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/muse_glimmer/STATE.en.md) |
| Open backlog and open questions | English | [`BACKLOG.en.md`](BACKLOG.en.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/muse_glimmer/BACKLOG.en.md) |
| `feat/muse-glimmer-15-pp3200` branch report | English | [`reports/pp3200-branch.en.md`](reports/pp3200-branch.en.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/muse_glimmer/reports/pp3200-branch.en.md) |
| Prefill/decode by context length (512–256K) and KV memory (32K–1M) | English | [`CONTEXT_BENCHMARKS.en.md`](CONTEXT_BENCHMARKS.en.md) | [blob](https://github.com/savvadesogle/Aila/blob/feat/muse-glimmer-15-pp3200/docs/muse_glimmer/CONTEXT_BENCHMARKS.en.md) |

Russian originals of the translated documents (the two English-only docs above have none):
[`README_BUILD_AND_RUN.md`](README_BUILD_AND_RUN.md) **ru**,
[`STATE.md`](STATE.md) **ru**,
[`BACKLOG.md`](BACKLOG.md) **ru**,
[`reports/pp3200-branch.md`](reports/pp3200-branch.md) **ru**,
[`CONTEXT_BENCHMARKS.md`](CONTEXT_BENCHMARKS.md) **ru**.

Commits on the performance branch, on top of `feat/muse-glimmer-15`: `87e1b3d` (pipelined PP prefill, auto
micro-chunk tiers, 16K `--prefill-chunk-size`), `34cc14b` (micro-chunk balancing for a tiny uniform tail),
`9d7591d` (software-pipelined INT8 prefill attention tile feed), `7f9ff30` (DFlash-2 draft-context scratch
sized to the sliding window: one 2064-row commit instead of nine 256-row passes), `ba97229` (the server names
a `reasoning_effort` level for Muse Glimmer: `low` by default, see section 7.4 of the build guide), plus docs
commits `46c02f8`, `0963ee0`, `29bcc4d`.

## Performance — 2× Intel Arc A770

`Muse-Glimmer-1.5-30B-INT4Sym` target + `DFlash-2` assistant, `26,26`, llama-benchy (2 warmup / 1 run),
`--prefill-chunk-size 16384`, micro-chunk auto:

| Configuration | `pp4096` | `pp8192` | `pp16384` | `tg128` |
|---|---:|---:|---:|---:|
| before attention prefetch | 3038.88 | 3254.63 | 3222.80 | 34.67 / 36.57 / 35.51 t/s |
| after attention prefetch (`9d7591d`) | **3036.40 ± 4.29** | **3260.09 ± 2.80** | **3241.68 ± 7.42** | 36.16 / 35.72 / 45.82 t/s |

- **`pp8192` 3260 t/s** and **`pp16384` 3242 t/s** clear the 3200 t/s prefill goal.
- **`pp4096` ~3036 t/s is *below* 3200** (~95 % of it) and is not claimed as reached. At 4K the drain of the
  two-stage pipeline on the last chunk (261 rows, ≈132 ms) costs ~8–10 % of the step, and prefill attention runs
  at 12–19 TFLOPS against a 130 TOPS peak (≈21 % of the time at 4K, ≈38 % at 16K; SLM-read-bound), while the
  W4A8 GEMM is already at ~74 % of INT8 peak. Closing the gap needs kernel work (wider attention query tiling
  per work-group or a different W4A8 GEMM), not a configuration change.
- Decode `tg128` was ~35–46 t/s in these runs (36.16 / 35.72 / 45.82 after the prefetch commit).
- `coherence PASSED`, `Event 4101` (TDR) = 0, no `400` / `error` lines in the server log.
- The DFlash-2 drafter costs ~69 ms of TTFT at 4K: median of 5 requests with identical flags (stream, 4 095-token
  prompt) — `1.490 s` with the drafter against `1.421 s` without it (4.9 %). The cost is the drafter context
  prefill (`AppendTargetContext`) plus the aux-tap transfer, not the prefill itself.
- These are the author's measurements on 2× Intel Arc A770 with the flags above; this is **not** a third-party
  benchmark, and no other engine's numbers are compared here.

### Prefill/decode by context length and KV memory

Own measurements on the same pair, `--sessions 1`, `--context 270336`, llama-benchy 2 runs + 1 warmup
(full tables, method and caveats: [`CONTEXT_BENCHMARKS.en.md`](CONTEXT_BENCHMARKS.en.md), log
`logs/glimmer-20261227-195957.log`; `coherence PASSED`, `Event 4101` = 0):

| Prompt | `pp` t/s | `est_ppt` | | Context | `tg128` t/s |
|---|---:|---:|---|---|---:|
| `pp512` | 1 105.28 ± 5.20 | 0.33 s | | 512 | 40.63 ± 2.91 |
| `pp4096` | 3 005.73 ± 4.52 | 1.36 s | | 4 096 | 29.28 ± 1.60 |
| `pp8192` | **3 296.53 ± 8.43** | 2.49 s | | 8 192 | 30.17 ± 2.66 |
| `pp16384` | 3 276.58 ± 4.29 | 5.00 s | | | |
| `pp32768` | 2 702.38 ± 5.00 | 12.13 s | | | |
| `pp65536` | 1 989.77 ± 0.24 | 32.94 s | | | |
| `pp131072` | 1 309.10 ± 1.57 | 100.12 s | | | |
| `pp262144` | 776.71 ± 0.01 | 337.51 s | | | |

KV pool per session (`--context C`, two stages summed; **pool is per session**, `--sessions N` multiplies it):

| `--context` | KV total (VRAM) | of that global INT8 | ring (sliding, window 2048) |
|---|---:|---:|---:|
| 32 768 | 370.5 MiB | 214.5 MiB | 156.0 MiB |
| 65 536 | 585.0 MiB | 429.0 MiB | 156.0 MiB |
| 131 072 | 1 014.0 MiB | 858.0 MiB | 156.0 MiB |
| 262 144 | 1 872.0 MiB | 1 716.0 MiB | 156.0 MiB |
| 524 288 | 3 588.0 MiB | 3 432.0 MiB | 156.0 MiB |
| 1 048 576 (max) | 7 020.0 MiB | 6 864.0 MiB | 156.0 MiB |

- `KV(C) ≈ 156 MiB + 6.70 KiB × C` (6 864 B per token, global INT8); the sliding ring is constant.
- `--context 1048576` loads in VRAM with `host = 0.00 MiB` (one session); fixed items: `lm_head` 681.3 MiB,
  DFlash-2 `draft_vram 1 352.6 MB`, `runtime_scratch 77.7 MB`, `embed_tokens` on host mmap.
- Concurrent streams (1/2/4/8/16, `--context 8192`, `--pp 4096 --tg 1024`, `--sessions 16
  --decode-batch-size 16`, no drafter): aggregate `pp4096` stays **3.0–3.3 K t/s** (prefill does not scale with
  streams, only latency grows — `ttfr` 93 ms → 5.5 s), aggregate `tg1024` **24.17 → 43.91 → 51.59 → 102.40 →
  166.53 t/s** (6.9×), per-stream decode 24.17 → 22.79 → 15.77 → 14.40 → 12.96 t/s. With the DFlash-2 drafter
  decode is a speculative window excluded from batches: aggregate `tg1024` saturates at ~45 t/s from two streams.
- Prefill peaks at 8K–16K (≈3.3 K t/s); 32K −18 %, 64K −40 %, 128K −60 %, 256K −76 % (dense attention, KVQSA off).
- Decode settles at ~29–30 t/s once the context holds 4K–8K tokens (40.6 t/s on a 512-token prompt).

Long-context adapter measurements on the same pair (from the KVQSA card, not re-run here): verify step 73.39 /
75.06 / 79.95 ms at 64K / 120K / 240K, sparse prefill TTFT 282.2 → 145.9 s at 240K, decode 40.19 t/s at 240K
(44.04 t/s with sparse prefill, 47.30 t/s with host-RAM global KV), and 12/12 streaming NIAH in the
engine-independent PyTorch evaluation. DBlaze-P8 has **not** been benchmarked on Intel Arc A770 yet.

## Provenance and license

- **Base model:** `meta-models/Muse-Glimmer-1.5-30B` (Apache-2.0); the upstream `LICENSE` and `USAGE_POLICY.md`
  ship with the INT4Sym pack and apply to that redistribution. The quantized config records no calibration
  dataset, `mse_clip: false`, `mlp_only: false`; no accuracy, KL or throughput evaluation numbers are published
  with the pack.
- **Engine:** Aila fork [`savvadesogle/Aila`](https://github.com/savvadesogle/Aila/tree/feat/muse-glimmer-15-pp3200),
  branch `feat/muse-glimmer-15-pp3200` (MIT, fork of [`Blackwood416/Aila`](https://github.com/Blackwood416/Aila)),
  sitting on top of `feat/muse-glimmer-15`.
- **INT4Sym kernels:** paired with [`savvadesogle/Aurex`](https://github.com/savvadesogle/Aurex/tree/feat/int4sym-kernels)
  branch `feat/int4sym-kernels` at **`savvadesogle/Aurex@c7ab242`**.
- **KVQSA adapter:** clean-room Apache-2.0 standalone weights, author Mark Abass (`nxtlvltech`); the base weights
  are not included in that repository.
- **DBlaze-P8:** safetensors shards as published in
  [`nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8).
- The Muse-Glimmer backend is text-only: the unquantized BF16 vision tower/adapter/projection weights of the
  INT4Sym pack are released right after load, image and video inputs are not served, and `--lora` is rejected on
  `aila_int4sym` checkpoints.
