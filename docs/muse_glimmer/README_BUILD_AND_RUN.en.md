# Aila — Build and Run (Muse Glimmer 1.5-30B, Intel Arc A770, Windows)

> **English translation** of [README_BUILD_AND_RUN.md](README_BUILD_AND_RUN.md) — the Russian original is the source of truth for this branch.

Valid for the pairing **`Aila@7c5e82df` (`feat/mg15-pp3200-opt`) ↔ `Aurex@478d51e` (`feat/int4sym-kernels`)**.

> **Quick start (launcher included in the repo):**
> [`tools/server/start_muse_glimmer_2xa770.ps1`](../../tools/server/start_muse_glimmer_2xa770.ps1) auto-locates `build-server/AilaServer.exe` and `build-aot/AilaWorker.exe` and enables all verified flags (`DFlash-2 int4sym-all`, `draft_trees`, `VerifyBatch`, `BG=1`, `fused df_qkv_6144 m1`, `AILA_PP_SHARED_CTX=1`).
> ```powershell
> # Standard serving (c=1..4)
> powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\server\start_muse_glimmer_2xa770.ps1 `
>   -ModelDir .\models\Muse-Glimmer-1.5-30B-INT4Sym `
>   -DraftDir .\models\Muse-Glimmer-1.5-30B-assistant `
>   -PpDevices '0,1' -PpSplit '26,26' -Context 32768 -Sessions 4 -DecodeBatch 4 -Port 8080
>
> # With image inputs (opt-in 50L BF16 ViT, ~3.58 GiB VRAM on Stage 0, zero TG regression)
> powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\server\start_muse_glimmer_2xa770.ps1 `
>   -ModelDir .\models\Muse-Glimmer-1.5-30B-INT4Sym `
>   -DraftDir .\models\Muse-Glimmer-1.5-30B-assistant `
>   -Vision
>
> # Max long-context prefill PP (1 session, 93K-262K, KVQSA + tree-mask fix)
> powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\server\start_muse_glimmer_2xa770.ps1 `
>   -ModelDir .\models\Muse-Glimmer-1.5-30B-INT4Sym `
>   -DraftDir .\models\Muse-Glimmer-1.5-30B-assistant `
>   -Context 262144 -Sessions 1 -KvQsa -KvQsaTopK 256
> ```
> *Supports both the recommended BF16 drafter `Muse-Glimmer-1.5-30B-assistant` and the pre-quantized `fractional_q4` `Muse-Glimmer-1.5-30B-INT4-assistant` (`617c4898`: auto-dequantized to BF16 at load → `int4sym-all + s4_ba`).*
>
> **Latest verified benchmarks (`2× A770`, `PP=2 26,26`, `Event ID 4101` delta = `0`, `7c5e82df`):**
> - `256 tok/slot` (`AILA_PP_SHARED_CTX=1`): `c=1: 57.99` · `c=2: 73.53` · `c=3: 78.34` · **`c=4: 100.33 t/s`** (`[26.34 / 26.05 / 25.72 / 25.09]`)
> - `512 tok/slot` (`PL=0`, `9287d2de`): `c=1: 87.67` · `c=2: 78.71` · `c=3: 90.38` · **`c=4: 104.00 t/s`** (`[29.73 / 29.84 / 29.62 / 26.01]`)
> - Live `prefill` (`4K–16K`): `4K: 2,673–2,832` · `8K: 3,152` *(warm 3,342)* · `12K: 3,237` · `16K: 3,203 t/s`
> - Long-context `prefill` (`92,906t`, `-Sessions 1`, `NIAH=True`): dense `57.96 s (1,603 t/s)` → `-KvQsa` (`top_k=512`) `50.44 s (1,842 t/s)` → **`-KvQsa -KvQsaTopK 256` `42.85 s (2,168 t/s, −26.1% TTFT, 2,021 t/s @ 64–80K)`**!
> - Multimodal **`-Vision`** (`AILA_MUSE_VISION=1`, 50L BF16 ViT, 809 tensors): `448×448` (`256` tok) **`348.8 ms`**, `1024×1024` (`1296` tok) **`3.53 s`**; `DFlash-2` stays active after vision prefill (`448×448`, `256t`: **`56.80 t/s`**, Turn 1 `47t`: `1.66 s / 28.28 t/s`, **`1.88×`** faster than `L0Decode`); text-only `c=1..4`: `58.19 / 73.48 / 78.89 / 100.33 t/s` (0% regression), VRAM `11.90 / 11.14 GiB` (`~4 GiB` free per A770).
>
> **Rule of thumb for `-KvQsa` (13 global layers, 4-token blocks):**
> - everyday work & fastest long `PP` → **`-KvQsa -KvQsaTopK 256`** (`~1K` tokens + sink/recent);
> - complex full-document analysis / multi-file refactoring → **`-KvQsa`** (default `512`, `~2K` tokens + sink/recent);
> - short chats (`< 16K`) → **omit `-KvQsa`** (faster and 100% dense attention).

---

## 1. Environment and GPU map

| Component | Verified version / path |
|---|---|
| OS | Windows 10/11 x64 |
| Compiler / runtime | Intel oneAPI **2026.3** (compatible with 2026.1.1+, `C:\Program Files (x86)\Intel\oneAPI\setvars.bat`) |
| oneDNN | **3.13.2** / `dnnl 2026.1` (`C:/Program Files (x86)/Intel/oneAPI/dnnl/2026.1/lib/dnnl.lib`) |
| Level Zero SDK | **1.34.0** (`C:/Program Files/LevelZeroSDK/1.34.0`) |
| GPU driver | `32.0.101.9263` |
| CPU for builds | `2× Intel Xeon E5-2699 v3` (36C / 72T, 128 GB RAM) → **`-j 32`** |
| Models | `T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym` (target), `Muse-Glimmer-1.5-30B-assistant` (DFlash-2 Q5), `Muse-Glimmer-1.5-30B-KVQSA-13Global` (sparse 13-global adapter, `105.7 MiB` VRAM) |

### ⚠️ Critical: Level Zero vs. monitor mapping
**Windows Task Manager numbering does not match** Level Zero (`sycl-ls`).

| `level_zero` | UUID suffix | PCI bus | Purpose |
|---|---|---:|---|
| **`0`** | `0500` | `5` | **HEADLESS** (working pair) |
| **`1`** | `0900` | `9` | **HEADLESS** (working pair) |
| **`2`** | `8500` | `133` | Headless (second pair for `2× PP=2`) |
| **`3`** | `8900` | `137` | **MONITOR `3440×1440`!** Do not use it for long/heavy runs |

> Always check `Event ID 4101` (`igfxnd` TDR) in the Windows `System` log after heavy runs:
> ```powershell
> Get-WinEvent -FilterHashtable @{LogName='System'; Id=4101; StartTime=(Get-Date).AddMinutes(-10)} -ErrorAction SilentlyContinue | Measure-Object | Select-Object -ExpandProperty Count
> ```

---

## 2. Build (`AilaWorker` + tests + `AilaServer`)

Aila has two separate build trees:
1. **`build-aot`** — `AilaWorker.exe` and the tests (SYCL/ESIMD AOT for DG2, **oneAPI `icx-cl`**).
2. **`build-server`** — `AilaServer.exe` (HTTP/TUI/WebUI front end, **MSVC `cl.exe`**).

> ⚠️ **`AILA_WORKER_BUILD_ID` must match** between `AilaWorker.exe` and `AilaServer.exe`, otherwise startup fails with `Worker handshake identity/path isolation mismatch` (`/health 503`). Always rebuild `build-server` with the current `git rev-parse HEAD` after rebuilding `build-aot` on a new commit.

### 2.1 Initial configuration and build of `build-aot` (DG2 AOT + oneDNN)

```powershell
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
cmake -S C:\aila\Aila -B C:\aila\Aila\build-aot -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DAILA_AUREX_DIR=C:/aila/Aurex ^
  -DAILA_SYCL_AOT_DG2=ON ^
  -DAILA_ENABLE_ONEDNN_PREFILL=ON ^
  -DAUREX_SYCL_AOT_DG2=ON ^
  -DAUREX_SYCL_NO_RDC=ON ^
  -DAUREX_SYCL_DEVICE_CODE_SPLIT=per_source ^
  -DAUREX_SYCL_MAX_PARALLEL_LINK_JOBS=16 && ^
cmake --build C:\aila\Aila\build-aot --target AilaWorker AilaMuseGlimmerPpTests -j 32"
```

### 2.2 Incremental rebuild of `build-aot`

```powershell
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
cmake --build C:\aila\Aila\build-aot --target AilaWorker AilaMuseGlimmerPpTests -j 32"
```

> **Build speed tips:**
> - On `2× E5-2699 v3` use `-j 32` (not `-j 8`).
> - Avoid editing `Aurex/include/aurex/types.hpp` unless necessary — it rebuilds all 92 object files.
> - For quick debugging of a single kernel you can keep a separate directory with `-DAILA_SYCL_AOT_DG2=OFF`.

### 2.3 Configuration and build of `build-server` (HEAD must be kept in sync!)

```powershell
$sha = (git -C C:\aila\Aila rev-parse HEAD).Trim()
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
cmake -S C:\aila\Aila\tools\server -B C:\aila\Aila\build-server ^
  -DAILA_WORKER_BUILD_ID=""aila-0.4.2-abi1-$sha"" && ^
cmake --build C:\aila\Aila\build-server --target AilaServer -j 32"
```

### 2.4 Post-build check (headless `0,1`)

```powershell
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
C:\aila\Aila\build-aot\AilaMuseGlimmerPpTests.exe --real-pp"
```

*(There are also wrappers `C:\aila\Aila\build.ps1` and `C:\aila\Aila\tools\server\build.ps1`.)*

---

## 3. Main CLI parameters of `AilaServer.exe`

Output of `AilaServer.exe --help` (both `--opt val` and `--opt=val` are supported):

### Model, worker and backend
| Flag | Default | Description |
|---|---|---|
| `--model PATH` | — | Model directory (`Muse-Glimmer-1.5-30B-INT4Sym` or `BNB-NF4`) |
| `--worker PATH` | alongside | Path to `AilaWorker.exe` (for example `C:\aila\Aila\build-aot\AilaWorker.exe`) |
| `--backend NAME` | `auto` | `auto` (supports `aila_int4sym` and `bnb_nf4`), `muse_glimmer_nf4` and others |
| `--model-id NAME` | folder name | Model name in the HTTP API (`/v1/chat/completions`) |
| `--config PATH` | `aila-server.json` | JSON configuration file |
| `--no-warmup` | off | Skip worker warm-up at startup |
| `--env KEY=VALUE` | — | Pass an env variable to the worker (repeatable) |

### Multi-GPU and parallelism
| Flag | Default | Description |
|---|---|---|
| `--pp-devices IDS` | — | List of GPUs for pipeline parallelism, for example `0,1` *(do NOT set `ONEAPI_DEVICE_SELECTOR` together with it!)* |
| `--pp-split LAYERS` | auto | Distribution of the 52 layers across stages, for example `30,22` (with `DFlash-2` and `lm_head` on Stage 1) or `26,26` |
| `--pp-prefill-micro-chunk N` | `auto` | Micro-chunk size for PP prefill (`0`=off). Auto tiers after `87e1b3d`: `<1024→0`, `<=3072→512`, `<6144→768`, otherwise `1024`. A scheduler step `<= micro_chunk` (with `count >= 512`) is pipelined as well: the chunk is split in half, rounded up to 64 (`((count+1)/2 + 63) & ~63`), e.g. `count=1024` with `micro=1024` → `512+512` |
| `--dp-devices SPEC` | — | Data-parallel (one worker per entry) |
| `--pd-prefill-devices` / `--pd-decode-devices` | — | PD disaggregation |
| `--llm-device-selector VAL` | inherit | `ONEAPI_DEVICE_SELECTOR` for the LLM worker only (single-GPU) |

### Context, batching and DFlash-2
| Flag | Default | Description |
|---|---|---|
| `--context N` | `4096` | Max session context (`32..1048576`) |
| `--prefill-chunk-size N` | `512` (`16384` for Muse+PP) | Prefill tokens per scheduler step, **`1..16384`** (`kExtendedMaxPrefillChunkSize = 16384` after `87e1b3d`). The default for Muse+PP is **`16384`** so that a 16K prompt runs as a single pipelined prefill (two steps of 8192 added a full drain); `qwen4exp_nf4` stays at `8192`, non-PP Muse — `512` |
| `--sessions N` | `4` | Concurrent slots (`1..32` on multi-GPU PP=2 after `C9-3`) |
| `--decode-batch-size N` | `4` | Decode batch size (`1..16` on PP=2; with `PipelinePingPong`, `2×16=32` in flight) |
| `--reuse-sessions 0|1` | `1` | Prefix reuse (prefix cache; `C9-3b` intercepts `Truncate >2048` → `Truncate(0)`) |
| `--dflash2-model PATH` | — | Directory of the `DFlash-2` drafter (`Muse-Glimmer-1.5-30B-assistant`) |
| `--dflash2-quant MODE` | `nf4` | Drafter precision (`nf4`/`q2`, `bf16`, `q1`, `q3`; for `int4sym` / `int4sym-all` set it through the env `AILA_DFLASH2_QUANT`) |
| `--dflash2-gpu-codebooks` / `--no-dflash2-gpu-codebooks` | off | Keep the DFlash-2 codebooks in VRAM instead of host RAM |

### HTTP, limits and monitoring
| Flag | Default | Description |
|---|---|---|
| `--host ADDR` / `--port N` | `127.0.0.1:8080` | Listen address and port |
| `--api-key VALUE` | — | Bearer API key (or `AILA_SERVER_API_KEY`) |
| `--cors-origin VALUE` | `*` | CORS (`*`, a URL, or `none`/`off`) |
| `--default-temperature N` | `0.6` | Default temperature (`0..2`) |
| `--max-new-tokens N` | `auto` | Generation limit (`context - 1`) |
| `--log-level LEVEL` | `info` | `verbose`, `debug`, `info`, `warning`, `error` |
| `--log-file PATH` | — | Write the server log to a UTF-8 file |
| `--no-webui` / `--open` | — | Disable the WebUI / open it in the browser |
| `--tui` (`--tui-compact`, `--tui-plain`, `--attach URL`) | — | Terminal monitor (`AilaServer top`) |
| `--process-priority LEVEL` | `normal` | `normal`, `above_normal`, `high` |
| `--report PATH` / `--shutdown-file PATH` | — | JSON report on exit / soft-stop file |

---

## 4. Environment variables (Muse Glimmer 1.5)

### Prefill (`oneDNN` + `W4A8` + `INT8 KV dpas`)
| Variable | Default | Effect |
|---|---:|---|
| `AILA_MUSE_ONEDNN_PREFILL` | `1` | Enable `oneDNN` prefill (`s8/bf16 × s4 g64`) for `rows >= 64` |
| `AILA_MUSE_ONEDNN_S4_INPLACE` | `1` (with `ONEDNN=1`) | One-shot in-place weight repack into `oneDNN s4 format_tag::ba` (saves `−133 MiB/GPU`, removes the `29 GB/chunk` repack) |
| `AILA_MUSE_ONEDNN_W4A8` | `1` | `0`=`bf16×s4`; **`1`**=`s8×s4 ptok + binary_mul {M,1}` (**`~3,073–3,205 t/s`**); `2`=`pgrp64`; **`3`**=`hybrid` (`ptok` on `K==6656`, `pgrp64` on `o_proj/mlp_down`, closer to `BF16`) |
| `AILA_MUSE_FAST_PREFILL_ATTN` | `1` | Direct ring/global GQA-16 prefill (no gather/5.2 MB mask) |
| `AILA_MUSE_XMX_PREFILL_ATTN` | `1` | ESIMD `xmx::dpas` prefill attention (`grf_size<256>`) |
| `AILA_MUSE_XMX_PREFILL_4ROW` | `1` | 4 rows/WG for XMX BF16 attention |
| `AILA_MUSE_XMX_PREFILL_32KEY` | `1` | 32-key tile with VNNI `B_v` pre-packed in SLM |
| `AILA_MUSE_XMX_SINGLE_P` | `1` | Single-pass BF16 `P` (16 instead of 32 `P·V dpas` + `exp2`) |
| `AILA_MUSE_FUSED_PREFILL_NORM` | `1` | Fused prefill norms (6 → 2 kernels/layer) |
| `AILA_MUSE_FUSED_PREFILL_PREP` | `1` | Fused `split_qkv + QK-norm + RoPE + KV store` (6 → 1 kernel/layer) |
| `AILA_MUSE_GLOBAL_KV_INT8` | `1` | Symmetric `INT8` KV for the 13 NoPE layers (`572.0 → 370.5 MiB` at 32K, `−35.2%`) |
| `AILA_MUSE_GLOBAL_KV_INT8_DPAS` | `1` | Native `s8×s8 / u8×s8 dpas K=32` in `MuseGlobalKvInt8.cpp` |
| `AILA_MUSE_RING_PREFILL_INT8` | `1` | Pre-quantize the sliding window once per layer (`~2 MiB` scratch, `~0 ms`) → `s8×s8/u8×s8 dpas K=32` on all 39 sliding layers |
| `AILA_MUSE_I8_DPAS_8ROW` | `1` | 8-row / 16-thread variant of `INT8 dpas` (`24.8 KB` SLM) |
| `AILA_MUSE_I8_DPAS_G16` | `1` | **Full GQA 16:1 in 1 WG** (`4×2×2=16t`) + double-buffered SLM (`32.5 KB`, `3→2` barriers/tile) |
| `AILA_MUSE_I8_DPAS_1BAR` | `2` | **C8-1/C9-5:** `1`=4-row (`16t`), **`2`=8-row (`32t`)** full-`D=128`, `Q=4`, `dpas<8,4>`, **1 barrier/32 keys**, `16.5 KB` SLM (`attn_sdpa 110.5→90.5 ms`); `3`=64-key (`33 KB`, −0.9% at 30K, kept as opt-in) |
| `AILA_MUSE_FUSED_SWIGLU_QUANT` | `1` | **C8-1:** fused `split_gate_up + silu(g)*u + quant_s8` (`ptok`/`pgrp64`) straight into `oneDNN down_proj` (`−7.36 GB/chunk`, `mlp 183.4→160.3 ms`) |
| `AILA_MUSE_GI8_DECODE_DP4A` | `1` | **C6-3 v6:** ESIMD `dp4a` 1-thread-per-Q-head decode/verify for INT8 global KV (`30K` decode `13.4→~22.3–24.1 t/s`, faster than BF16!) |
| `AILA_MUSE_PREFILL_CHUNK` | auto | Forced prefill micro-chunk size (`64..4096`) |

### `lm_head`, PP, decode and DFlash-2
| Variable | Default | Effect |
|---|---:|---|
| `AILA_MUSE_LM_HEAD_INT4SYM` | `0` | `INT4Sym` g64 `lm_head` (`681.3 MiB`, faster than NF4/Q8) |
| `AILA_MUSE_LM_HEAD_NF4` | `0` | `NF4` `lm_head` (`~714 MiB`) |
| `AILA_PP_SHARED_CTX` | `0` | Shared SYCL context between PP stages (enables the L0 relay/argmax) |
| `AILA_MUSE_PP_TAIL_CHUNK` | `0` | **`87e1b3d`:** optional short tail chunk of PP prefill (`>= 64` and only with `count >= 1024`). At 4K it loses `2–4 %` (`M=451/128` GEMM + unchanged KV read), so it is **off**; `AILA_MUSE_PP_EVEN_CHUNK` (`1`, `34cc14b`) balances chunks only with an even tail of `< 128` rows |
| `AILA_MUSE_VERIFY_SLIDING_XMX` | `1` | **C13-1:** `xmx::dpas<8,8,float>` BF16 4-row `SplitK=16` for the 39 sliding layers of `verify(16)` (`64K attn 0.158→0.120 ms`, `o 0.140→0.100 ms`, chat **`+14.4..+19.2%`**, `6/6 PASS`) |
| `AILA_MUSE_LOOKUP_SPEC_S0` | `1` | **C10-2:** `SpecStage0` precomputation on confident `Prompt Lookup` streaks (`32,20`: `verbatim +24.0%`, `ru_free +1.3%`, exact) |
| `AILA_MUSE_RING_MULT` | `2` | **C11-4:** sliding ring multiplier (`2/4/8`); `4` allows a rewind of up to `6,000+` tok. (`+80/+76 MiB/sess`, `0.48s` instead of a re-prefill) |
| `AILA_MUSE_WIRE_I8` | `0` | **C12-4:** INT8 compression of the inter-GPU activation relay (half the PP=2 traffic, `+0.6..+1.0%` prefill, but `5/6` on `math_exact` → keep it `0`) |
| `AILA_MUSE_KVQSA_MODEL` | — | **C12-2/2b/2d/2e/C13-2:** path to `Muse-Glimmer-1.5-30B-KVQSA-13Global` (`105.7 MiB` VRAM; `64K verify 73.39 ms`, `120K 75.06 ms`, `240K 79.95 ms / 40.19 t/s`) |
| `AILA_MUSE_KVQSA_PREFILL` | `0` | **C12-2c v3/v4:** sparse `KVQSA` prefill (`O(T)` instead of `O(T²)`; `120K 85.3→66.3s`, **`240K 282.2→145.9s` (`1.93×`)**, `NIAH=True`) |
| `AILA_MUSE_KVQSA_PREFILL_MIN_POS` | `16384` | `start_pos` threshold for enabling sparse `KVQSA` prefill (below it the dense `1BAR` path runs) |
| `AILA_MUSE_GLOBAL_KV_HOST` | `0` | **C12-2c:** offload of the 13 global INT8 KV to pinned Host RAM (`0.00 MiB` global KV VRAM; with `KVQSA_PREFILL=1` it uses a `~2 MiB` gather buffer, **`1M ctx`, `240K 153.9s / 47.30 t/s`**) |
| `AILA_MUSE_PREFIX_CACHE` | `0` | **C11-2 / C11-2b:** Host-RAM chained `64t`-block Radix Prefix Cache + a `DFlash-2 ctx_kv` tail (`0.00 MiB` VRAM; `30K` **`0.76–0.79s (14.9–15.4×) / 56.7–66.6 t/s`**, `64K` **`0.78s (41.9×) / 52.9 t/s`** repeat, **`3.10s / 54.0 t/s`** diff-q) |
| `AILA_MUSE_PREFIX_CACHE_MB` | `4096` | Host RAM budget (MiB) for `AILA_MUSE_PREFIX_CACHE` (LRU leaf eviction) |
| `AILA_MUSE_VERIFY_GRAPH` | `1` *(recomm.)* | L0 Command Lists for verify `M=2..16` (`C11-5`: `kMaxSlots=16`) |
| `AILA_MUSE_ADAPTIVE_VERIFY` | `0` | Adaptive trimming of verify rows (leave `0` — after `C1m` the `M=8` vs `M=16` difference is only `1.3 ms`) |
| `AILA_DFLASH2_MODEL` | — | Path to the `DFlash-2` drafter |
| `AILA_DFLASH2_QUANT` | `nf4` | `int4sym` or **`int4sym-all`** (`Q5`, `1352.6 MB`, the fastest and lightest) |
| `AILA_MUSE_PROMPT_LOOKUP` | `1` | Prompt Lookup + DFlash-2 hybrid (0 ms draft on repeats, greedy) |
| `AILA_DFLASH2_LOG_STATS` | `0` | Print `EAL`, `pos_acc`, and the `draft`/`verify` timings |
| `AILA_DFLASH2_PROFILE_L0` | `0` | Profile of the drafter's L0 stages |
| `AILA_MUSE_PP_PINGPONG` | `1` | **C9-3:** `PP=2 PipelinePingPong` on `B >= 2` (`B=2 +34.8%`, `B=16 +4.9%`, **`B=32 411.75 tok/s`** on `2× A770`) |
| `AILA_I4_16X256_SK` | `1` | **C9-4/C9-4b (Aurex):** `2`/`4` enable `BK=256 SplitK` (`mlp_down 0.325→0.297..0.312 ms`, `L0Batch B=16 +1.7%`, `B=32 +0.8%`) |
| `AILA_I4_16X256_SK_MIN_K` | `16384` | **C9-4b (Aurex):** `K` threshold for `SplitK` (`16384` limits it to `mlp_down`, excluding L2 contention with `mlp_gu`) |
| `AILA_MUSE_VERIFY_BATCH` | `1` *(in launcher)* | Stage 2B–2K: batched `oneDNN verify + DFlash-2 draft (M=32..64)` |
| `AILA_MUSE_VERIFY_BATCH_MIN_C` | `3` | Hybrid: `c<=2` `SpecPP+Tree`, `c>=3` `VerifyBatch+Tree` |
| `AILA_MUSE_SPECPP_DRAFT_TREES` | `1` | Stage 2K-B: 16-node DFlash-2 trees on `c=1`/`c=2` (`L0VerifyPlan`, XMX+dp4a) |
| `AILA_MUSE_DRAFT_TREES` | `1` | Stage 2K: 16-node branching DFlash-2 trees in `VerifyBatch` (`EAL 3.01 → 3.74`) |
| `AILA_MUSE_DRAFT_TREE_CHILDREN` | `6` | Optimal branching balance for `c=1..4` |
| `AILA_MUSE_VB_BATCH_GREEDY` | `1` | Stage 2M (`ee7e7d39`): batched ESIMD `greedy_stats_bf16` (`verify −5.4 ms`) |
| `AILA_DFLASH2_FUSED_QKV` | `1` | Stage 2N (`9287d2de`): fused `df_qkv_6144 m1` in `ForwardBlockBatch` (`qkv 3.07 → 1.75 ms`, `c=3: +3.15%`, `c=4: 104.00 t/s`) |
| `AILA_MUSE_VERIFY_L0_PROF` | `0` | **C9-4:** zero-barrier `zeCommandListAppendWriteGlobalTimestamp` per-operation profile of `verify(16)` |
| `AILA_MUSE_PROFILE_VERIFY` | `0` | Prints `[VerifyProf]` per section *(sets `ctx.synchronize()` → **turn it off** for final measurements!)* |

### Forbidden / already-set variables
- **`SYCL_CACHE_PERSISTENT=1`** — **do not enable**: Aila force-resets it to `0` (crash in `sycl9.dll` `0xC0000005`).
- **`SYCL_UR_USE_LEVEL_ZERO_V2=1`** — **do not enable**.
- `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64`, `UR_L0_USE_COPY_ENGINE=1` are already set automatically in `EnvUtils.hpp` before UR initialization.
- `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` — needed only for single buffers `>4 GB` (contexts `128K–256K`).

---

## 5. Ready-made launch presets

### 5.1 Zero-Override Prefill + Decode (`C9-1`: `7K 3,205–3,209 t/s`, `14K 3,064–3,072 t/s`, `30K 2,582 t/s`, `−35.2%` KV VRAM, headless `0,1`)

All the verified `C8-1/C6-3 v6` optimizations are enabled **by default** in `C9-1` (`566104f`) — `--backend auto` is enough (for `INT4Sym lm_head` add `AILA_MUSE_LM_HEAD_INT4SYM=1`):

```powershell
$env:AILA_MUSE_ONEDNN_PREFILL='1'
$env:AILA_MUSE_ONEDNN_S4_INPLACE='1'
$env:AILA_MUSE_ONEDNN_W4A8='1'          # or '3' (hybrid)
$env:AILA_MUSE_FUSED_SWIGLU_QUANT='1'   # C8-1: fused split_gate_up + silu + quant_s8
$env:AILA_MUSE_LM_HEAD_INT4SYM='1'
$env:AILA_MUSE_FAST_PREFILL_ATTN='1'
$env:AILA_MUSE_XMX_PREFILL_ATTN='1'
$env:AILA_MUSE_XMX_PREFILL_4ROW='1'
$env:AILA_MUSE_XMX_PREFILL_32KEY='1'
$env:AILA_MUSE_XMX_SINGLE_P='1'
$env:AILA_MUSE_FUSED_PREFILL_NORM='1'
$env:AILA_MUSE_FUSED_PREFILL_PREP='1'
$env:AILA_MUSE_GLOBAL_KV_INT8='1'       # with DP4A=1 it beats BF16 KV on both prefill and decode!
$env:AILA_MUSE_GLOBAL_KV_INT8_DPAS='1'
$env:AILA_MUSE_RING_PREFILL_INT8='1'
$env:AILA_MUSE_I8_DPAS_G16='1'
$env:AILA_MUSE_I8_DPAS_1BAR='2'         # C8-1: 8-row full-D128, 1 barrier/32 keys
$env:AILA_MUSE_GI8_DECODE_DP4A='1'      # C6-3 v6: ESIMD dp4a decode (30K: ~22.3–24.1 t/s)
$env:AILA_MUSE_PROFILE_VERIFY='0'

C:\aila\Aila\build-server\AilaServer.exe `
  --model T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym `
  --worker C:\aila\Aila\build-aot\AilaWorker.exe `
  --backend muse_glimmer_nf4 `
  --model-id muse-glimmer `
  --host 127.0.0.1 --port 8080 `
  --context 32768 --sessions 1 --decode-batch-size 1 `
  --pp-devices 0,1 --pp-split 26,26 --prefill-chunk-size 16384
```

*(The `C9-1` above is the `decode` profile; for **prefill 3200+** add `--prefill-chunk-size 16384 --pp-split 26,26` and do **not** pass `--pp-prefill-micro-chunk` — the `87e1b3d` auto schedule picks the chunk itself, see §7.)*

### 5.2 Maximum single-stream decode (`DFlash-2 Q5` + `C13-1 XMX` + `SpecStage0`, chat **`+14..19%`**, up to `156 tok/s` on templates)

```powershell
$env:AILA_DFLASH2_MODEL='T:\models\meta-models\Muse-Glimmer-1.5-30B-assistant'
$env:AILA_DFLASH2_QUANT='int4sym-all'
$env:AILA_MUSE_VERIFY_GRAPH='1'
$env:AILA_MUSE_VERIFY_SLIDING_XMX='1'  # C13-1 (already default=1)
$env:AILA_MUSE_LOOKUP_SPEC_S0='1'      # C10-2 (already default=1)
$env:AILA_PP_SHARED_CTX='1'
$env:AILA_MUSE_LM_HEAD_INT4SYM='1'
$env:AILA_MUSE_ONEDNN_W4A8='1'         # or '3' (hybrid, closer to BF16×s4)

C:\aila\Aila\build-server\AilaServer.exe `
  --model T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym `
  --worker C:\aila\Aila\build-aot\AilaWorker.exe `
  --backend auto `
  --model-id muse-glimmer `
  --host 127.0.0.1 --port 8080 `
  --context 8192 --sessions 1 --decode-batch-size 1 `
  --pp-devices 0,1 --pp-split 32,20 --prefill-chunk-size 16384
```

*(**Why `32,20` vs `26,26`:** for a single `DFlash-2` and **`C=2` `PipelineSpecPingPong`** (`--sessions 2`, **`1.78–1.90×`** in total) **`32,20`** is ideal — Stage 1 carries `lm_head + DFlash-2 draft`; for **pure prefill, `B=32` PingPong and long context** **`26,26`** is better.)*

### 5.2b Long context **`64K–240K` (VRAM)** — `KVQSA-13Global` + `KVQSA_PREFILL=1` (`240K`: TTFT `145.9s`, `verify 79.95 ms`, `dec 44.04 t/s`)

```powershell
$env:AILA_DFLASH2_MODEL='T:\models\meta-models\Muse-Glimmer-1.5-30B-assistant'
$env:AILA_DFLASH2_QUANT='int4sym-all'
$env:AILA_MUSE_KVQSA_MODEL='T:\models\meta-models\Muse-Glimmer-1.5-30B-KVQSA-13Global'
$env:AILA_MUSE_KVQSA_PREFILL='1'
$env:AILA_MUSE_VERIFY_GRAPH='1'
$env:AILA_PP_SHARED_CTX='1'
$env:AILA_MUSE_LM_HEAD_INT4SYM='1'

C:\aila\Aila\build-server\AilaServer.exe `
  --model T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym `
  --worker C:\aila\Aila\build-aot\AilaWorker.exe `
  --backend auto `
  --model-id muse-glimmer `
  --host 127.0.0.1 --port 8080 `
  --context 262144 --sessions 1 --decode-batch-size 1 `
  --pp-devices 0,1 --pp-split 26,26
```

### 5.2c Extra-long context **`256K–1M` / many `256K` sessions (`HOST_KV=1`)** — `0.00 MiB` global KV VRAM (`240K`: TTFT `153.9s`, `dec 47.30 t/s`)

The same preset as in 5.2b plus one variable:

```powershell
$env:AILA_MUSE_GLOBAL_KV_HOST='1'      # global INT8 KV → pinned Host RAM (6.7 GiB at 1M), +33 MiB stage / +2 MiB gather
# --context 1048576                    # 1M tokens on 2× A770 (the ring in VRAM is only 80+76 MiB!)
```

*(Useful for agent edits with a rollback of >2048 tokens: `$env:AILA_MUSE_RING_MULT='4'` gives a rewind of `6,000+` tok. in `~0.48s` instead of a full re-prefill.)*

### 5.3 Maximum multithreaded throughput (`PP=2 PingPong B=32` → `411.75 tok/s` on `2× A770`, `2× PP=2` → `450 tok/s`)

On a **single** pair `PP=2 (0,1)`, after `C9-3` `--sessions 32 --decode-batch-size 16` is enough (`PipelinePingPong` is on by default, `short B=32`: **`411.75 tok/s`**, `2K B=32`: **`175.94 tok/s`**; with `AILA_I4_16X256_SK=4` — up to `236.47` at `B=16` and `409.14` at `B=32`). Benchmark: `C:\aila\_research\mg15_pp\bench_batch_c9.py`.

For maximum scale on `4× A770` launch **2 independent `AilaServer.exe` processes** on different ports and pairs (`0,1` and `2,3`). *(Remember: `GPU 3` drives the `3440×1440` monitor!)*

```powershell
# Pair 1 (headless): --pp-devices 0,1 --pp-split 30,22 --port 8084
# Pair 2 (2 and 3):  --pp-devices 2,3 --pp-split 30,22 --port 8085
```

Benchmark: `C:\aila\_research\mg15_pp\bench_4gpu_b32.py`.

---

## 6. Key notes

- **`--reuse-sessions 0`**: pass `0` for clean cold-prefill benchmarks. Normal serving via `tools/server/start_muse_glimmer_2xa770.ps1` runs with default `reuse_sessions=1`.
- **`reasoning_effort`**: the Muse ATEM template has no `enable_thinking` gate and defaults to `xhigh` (512), so the server injects `low` (8) by default (`off`/`none` → `low`, `minimal`/`max` → `low`/`xhigh`). Override via `AILA_DEFAULT_REASONING_EFFORT=medium|high|xhigh`.
- **Prefill pipeline log line**: when active, `AilaWorker` logs `[MuseGlimmer PP] Prefill pipeline: count=%d micro_chunk=%d chunks=%d tail=%d wire_i8=%d`. Keep `-MicroChunk 768` (or auto tiers) for both `4K–16K` and long `KVQSA` prompts.
- **Stability check**: after heavy runs, check Windows `System` log for `Event ID 4101` (`igfxnd` TDR) — expected delta is `0`.
