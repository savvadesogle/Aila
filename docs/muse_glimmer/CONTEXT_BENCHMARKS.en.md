# Muse Glimmer 1.5-30B — prefill/decode by context length and KV memory (2× Intel Arc A770)

> Russian original: [CONTEXT_BENCHMARKS.md](CONTEXT_BENCHMARKS.md)

Every number here is the author's own measurement on **2× Intel Arc A770** (the headless `level_zero:0,1` pair),
branch `feat/muse-glimmer-15-pp3200`, 2026-12-27.

## Setup

| Item | Value |
|---|---|
| Target | `Muse-Glimmer-1.5-30B-INT4Sym` (`aila_int4sym`, group 64, BF16 scales) |
| Drafter | `Muse-Glimmer-1.5-30B-assistant` with `AILA_DFLASH2_QUANT=int4sym-all` |
| Other env | `AILA_MUSE_LM_HEAD_INT4SYM=1`, `AILA_PP_SHARED_CTX=1` |
| Pipeline | `--pp-devices 0,1 --pp-split 26,26 --prefill-chunk-size 16384`, micro-chunk auto |
| Sessions | `--sessions 1 --decode-batch-size 1 --reuse-sessions 0` |
| Context | `--context 270336` for the PP/TG sweep; `--context C` for the memory table |
| Build | `aila-0.4.2-abi1-7f9ff30…` (branch head at measurement time: `9c6b220`) |
| Tool | llama-benchy `--runs 2 --warmup-runs 1 --latency-mode generation --no-cache --depth 0` |

`coherence PASSED`, `Event 4101` (TDR) count `0`, no `400` / `error` lines in the server log for the whole sweep.

## 1. Prefill (PP) by prompt length

Command: `llama-benchy --pp 512 4096 8192 16384 32768 65536 131072 262144 --tg 128 --depth 0`.

| Test | t/s | `est_ppt` (ms) | `ttfr` (ms) | `e2e_ttft` (ms) |
|---|---:|---:|---:|---:|
| `pp512` | 1 105.28 ± 5.20 | 325.72 ± 1.53 | 154.64 ± 0.00 | 479.87 ± 1.53 |
| `pp4096` | 3 005.73 ± 4.52 | 1 362.74 ± 2.05 | 180.73 ± 0.32 | 1 516.89 ± 2.05 |
| `pp8192` | **3 296.53 ± 8.43** | 2 485.05 ± 6.36 | 163.57 ± 2.34 | 2 639.20 ± 6.36 |
| `pp16384` | 3 276.58 ± 4.29 | 5 000.34 ± 6.55 | 154.01 ± 6.91 | 5 154.50 ± 6.55 |
| `pp32768` | 2 702.38 ± 5.00 | 12 125.63 ± 22.46 | 164.09 ± 24.85 | 12 279.78 ± 22.46 |
| `pp65536` | 1 989.77 ± 0.24 | 32 936.42 ± 4.00 | 281.37 ± 2.32 | 33 090.57 ± 4.00 |
| `pp131072` | 1 309.10 ± 1.57 | 100 124.25 ± 120.37 | 390.17 ± 32.05 | 100 278.40 ± 120.37 |
| `pp262144` | 776.71 ± 0.01 | 337 505.78 ± 3.26 | 662.97 ± 8.72 | 337 659.93 ± 3.26 |

`est_ppt` is the prefill time estimate (from the first content token), `ttfr` the time to the first response byte,
`e2e_ttft` their sum.

- The prefill curve peaks at **8K–16K (≈3.28–3.30 K t/s)** — that is the flat part where the two-stage pipeline
  is full and the attention cost is still small.
- `pp512` is only **1 105 t/s**: 512 tokens are one single step — the pipeline barely engages (the auto micro-chunk
  tier is `0` below 1 024 rows, so prefill is serial) and the fixed per-request cost dominates (325 ms of prefill).
- Beyond 16K the cost grows with the global layers: **32K −18 %**, **64K −40 %**, **128K −60 %**, **256K −76 %**
  against the 8K peak. A 256K prompt takes **5.6 minutes** of prefill (`337.5 s`), a 128K prompt **1.7 min**
  (`100.1 s`), a 64K prompt **33 s**.
- These are dense-attention numbers — the KVQSA sparse adapter (`AILA_MUSE_KVQSA_MODEL`) was **not** enabled in this
  sweep; the sparse `O(T)` prefill path (`AILA_MUSE_KVQSA_PREFILL=1`) is the lever for 64K+ (see the KVQSA card:
  240K TTFT 282.2 s → 145.9 s).

## 2. Decode (TG) up to 8K context

`tg128` (128 generated tokens) right after the prompt of that length, same sweep, sampling on (temperature 1.0 /
top_p 0.95, served defaults):

| Prompt / context | `tg128` t/s | peak t/s |
|---|---:|---:|
| 512 | **40.63 ± 2.91** | 41.00 ± 3.00 |
| 4 096 | **29.28 ± 1.60** | 29.50 ± 1.50 |
| 8 192 | **30.17 ± 2.66** | 30.50 ± 2.50 |

- Decode is ~41 t/s on a short context and settles at ~29–30 t/s once the conversation holds 4K–8K tokens.
- Per the request only the 512 / 4K / 8K rows are published here; the raw benchy table also carries `tg128` rows
  for 16K–256K, which are left out of this document.

## 3. KV memory by context capacity

`--sessions 1`, one server start per `--context C`, numbers are the engine's own allocator accounting from the
server log line `[MuseGlimmer] KV pool: … = X MiB vram (host=Y MiB)` (two stages, one line each):

| `--context` | Stage 0 (layers 0–25, 6 global) | Stage 1 (layers 26–51, 7 global) | **KV total** | of that global INT8 | ring (sliding, window 2048) |
|---|---:|---:|---:|---:|---:|
| 32 768 | 179.0 MiB | 191.5 MiB | **370.5 MiB** | 214.5 MiB | 156.0 MiB |
| 65 536 | 278.0 MiB | 307.0 MiB | **585.0 MiB** | 429.0 MiB | 156.0 MiB |
| 131 072 | 476.0 MiB | 538.0 MiB | **1 014.0 MiB** | 858.0 MiB | 156.0 MiB |
| 262 144 | 872.0 MiB | 1 000.0 MiB | **1 872.0 MiB** | 1 716.0 MiB | 156.0 MiB |
| 524 288 | 1 664.0 MiB | 1 924.0 MiB | **3 588.0 MiB** | 3 432.0 MiB | 156.0 MiB |
| 1 048 576 (max) | 3 248.0 MiB | 3 772.0 MiB | **7 020.0 MiB** | 6 864.0 MiB | 156.0 MiB |

- The global INT8 KV is exactly **6 864 B per token** (6.70 KiB/token) — `KV(C) ≈ 156 MiB + 6.70 KiB × C`.
- The sliding-window ring (`39` layers, `window = 2048`) is **constant**: 156.0 MiB (80.0 on stage 0 + 76.0 on
  stage 1) at every capacity.
- **The pool is allocated per session**: `--sessions N` multiplies these numbers by `N` (measured directly at
  128K with `--sessions 4`: 4 × 1 014 MiB = 4 056 MiB). With `--reuse-sessions 0` every request gets a fresh
  session, so the old pool is freed first.
- **1M fits in VRAM**: `--context 1048576` loads with `host = 0.00 MiB` — no `AILA_MUSE_GLOBAL_KV_HOST` needed for
  one session (7 020 MiB of KV, ≈3.25 GiB on card 0 + ≈3.77 GiB on card 1). If VRAM is tight (more sessions), the
  host-RAM global KV variant (`AILA_MUSE_GLOBAL_KV_HOST=1`, see §5.2c of the build guide) keeps those layers in
  pinned host RAM (`6.7 GiB` for 1M tokens, `0.00 MiB` of global-KV VRAM).
- Fixed footprint, independent of context (same server logs):
  `embed_tokens` kept on host mmap (saved 2 565.1 MiB VRAM) · `lm_head` INT4Sym group-64 **681.3 MiB** ·
  DFlash-2 drafter `draft_vram = 1 352.6 MB`, `draft_host = 197.3 MB`, `runtime_scratch = 77.7 MB` ·
  INT4Sym target pack 21.04 GiB split 26/26 across the pair · server start 37–45 s per context
  (`36.7 s` at 32K, `44.7 s` at the larger ones).
- One caveat for anyone re-measuring: `xpu-smi stats` `GPU Memory Used` did **not** follow the KV pool on this
  machine (it read the same 6.7 / 8.9 GiB at 32K and at 1M), so the table above uses the engine's allocator
  numbers rather than the driver counter.

## 4. Concurrent streams (1…16) at a small context

`--context 8192`, `--sessions 16 --decode-batch-size 16 --reuse-sessions 0`, `--pp 4096 --tg 1024 --exact-tg
--depth 0`, `--concurrency 1 2 4 8 16`, llama-benchy 2 runs + 1 warmup, **without DFlash-2** (`-NoDrafter`): the
requests go through batched decode. `coherence PASSED`, `Event 4101` = 0, no HTTP `429` and no errors.

| Streams | `pp4096` total, t/s | `pp4096` per request, t/s | `tg1024` total, t/s | `tg1024` per stream, t/s |
|---:|---:|---:|---:|---:|
| 1 | 3 000.17 ± 41.98 | 3 000.17 ± 41.98 | 24.17 ± 0.01 | 24.17 ± 0.01 |
| 2 | 3 093.28 ± 11.41 | 1 594.58 ± 13.23 | 43.91 ± 0.45 | 22.79 ± 0.12 |
| 4 | 3 158.78 ± 13.98 | 805.25 ± 6.12 | 51.59 ± 0.09 | 15.77 ± 0.51 |
| 8 | 3 279.04 ± 10.58 | 413.50 ± 1.48 | 102.40 ± 0.99 | 14.40 ± 0.05 |
| 16 | 3 143.48 ± 150.67 | 327.86 ± 478.47 | 166.53 ± 22.22 | 12.96 ± 1.13 |

- **Decode scales through batching**: aggregate `tg1024` 24.17 → 43.91 → 51.59 → 102.40 → **166.53 t/s** (6.9×
  one stream), per stream 24.17 → 22.79 → 15.77 → 14.40 → 12.96 t/s.
- **Prefill does not scale with streams**: aggregate `pp4096` stays at 3.0–3.3 K t/s; only latency grows (`ttfr`
  93 ms → 5.5 s at c16).
- **With the DFlash-2 drafter a different path runs**: a request holding a speculative decode window is excluded
  from decode batches (`Scheduler.cpp:657-663` → `DecodeBatchReady()`), so aggregate `tg1024` saturates at ~45 t/s
  from two streams on (drafter run: 27.73 / 45.35 / 45.72 / 46.17 / 45.36 t/s, per stream 27.73 → 3.29). For
  concurrency > 2 turn the drafter off (`-NoDrafter`).
- The CLI ceiling is `--sessions` 32 (`ServerConfig.cpp:2381`) and `--decode-batch-size` 16; the `1..8` / `1..4`
  limits belong to the config file (`restart_required`) only. A server started with `--sessions 8` answers HTTP
  `429 server_busy` to requests beyond its eight slots.
- `AILA_PP_SHARED_CTX=1` is required with ≥2 concurrent decodes: without it PP ping-pong faults
  (`runtime_fault: PP ping-pong stage0 did not advance session length by 1`). The stage0 beat is now validated with
  the head stage length (`SessionBackend::Stage0ContextLength()`), and `run_glimmer.ps1` passes
  `AILA_PP_SHARED_CTX=1` even without the drafter.
- **Cross-check against the older table** (short ~512-token prompt, `tg128`, c16, no drafter): **243.5 t/s** total
  and 15.28 t/s per stream (peak 248) — matches the previous 234–249 t/s. The gap to the 166 t/s above is prompt
  length (4K) plus the ramp: at `pp4096`/`tg128` the 16 prefills take ~21 s and the benchy aggregate drops to
  56.7 t/s; at `pp2048`/`tg128` it is 221.4 t/s; at `pp128`/`tg128` 195.9 t/s (noisy).
- `--exact-tg` in the patched llama-benchy degrades to plain `max_tokens` (AilaServer has no `ignore_eos`), so some
  requests stop on the stop token before 1024 (802 / 887 / 879 tokens observed); t/s is computed over the tokens
  actually generated.

## How to reproduce

```powershell
# 1) PP/TG sweep over prompt lengths
cd C:\aila\test
$bargs = @('--pp','512','4096','8192','16384','32768','65536','131072','262144','--tg','128','--depth','0')
& .\run-bench.ps1 -Series custom -Tag ctxpp -BenchyArgs $bargs -Runs 2 -WarmupRuns 1 -Context 270336 -Sessions 1 -DecodeBatchSize 1

# 3) concurrency sweep (1/2/4/8/16 streams) on a small context
cd C:\aila\test
$bargs = @('--pp','4096','--tg','1024','--exact-tg','--depth','0','--concurrency','1','2','4','8','16')
& .\run-bench.ps1 -Series custom -NoDrafter -Tag ctxconc-nodf2 -BenchyArgs $bargs -Runs 2 -WarmupRuns 1 -Context 8192 -Sessions 16 -DecodeBatchSize 16

# 2) KV memory per context (parses the `KV pool` lines of a fresh server per context)
python C:\aila\_research\mg15_pp\ctx_mem_probe.py
```

Raw data: `C:\aila\test\results\custom-ctxpp.md` (benchy markdown), server log
`C:\aila\test\logs\glimmer-20261227-195957.log`, memory probe `C:\aila\_research\mg15_pp\logs\bench\ctx_mem.json`.
