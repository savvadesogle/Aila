# Muse Glimmer 1.5 — STATE

> **English translation** of [STATE.md](STATE.md) — the Russian original is the source of truth for this branch.

The "where we are" canon. Updated by the **orchestrator** after every commit/merge. Tasks live in [BACKLOG.md](BACKLOG.md).
Rules: work only inside `C:\aila`; code and commits in English, answers in Russian.

## Where we are (updated 2026-12-27, branch `feat/muse-glimmer-15-pp3200` — **PP `3200+` cleared at `pp8192` (`3260`) and `pp16384` (`3242`), `pp4096` `3036` = ~95 % (not claimed)**, `EV4101=0`, `coherence PASSED`)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15-pp3200` | code `87e1b3d`, `34cc14b`, `9d7591d`, `7f9ff30`, `ba97229` + docs on top (base `feat/muse-glimmer-15` @ `361388d`) | origin `savvadesogle/Aila` — pushed; the branch head is the docs commit on top of \a97229\ |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `c7ab242` (`C9-4b`) | origin — pushed |

- **Commits on branch `feat/muse-glimmer-15-pp3200`:**
  - **`87e1b3d`** `perf(muse): PP prefill pipeline for sub-micro-chunk steps, long-prompt tiers, 16K single-step`
  - **`34cc14b`** `perf(muse): only balance micro-chunks when the uniform tail is tiny`
  - **`9d7591d`** `perf(muse): software-pipeline the INT8 prefill attention tile feed (issue -> compute -> commit)`
  - **`7f9ff30`** `perf(muse): size the DFlash-2 context scratch to the sliding window` (one 2064-row draft context commit instead of 9x256, `TTFT` with the drafter `1.490 -> 1.469 s`)
  - **`ba97229`** `fix(server): name a reasoning_effort level for Muse Glimmer (xhigh default spent small budgets on thinking)`
- **What changed (code):**
  - `MuseGlimmerBnb4Backend.cpp`: the scheduler step `<= micro_chunk` (`count >= 512`) is pipelined too — `micro_chunk = ((count+1)/2 + 63) & ~63`; auto tiers `count < 1024 → 0; <= 3072 → 512; < 6144 → 768; else 1024`; even-chunk balancing only when the uniform tail is `< 128` rows (`34cc14b`); optional tail chunk `AILA_MUSE_PP_TAIL_CHUNK` (default `0` — disabled); the pipeline evidence line at INFO: `[MuseGlimmer PP] Prefill pipeline: count=… micro_chunk=… chunks=… tail=… wire_i8=…`.
  - `InferenceProtocol.hpp` + `ServerConfig.cpp`: `kExtendedMaxPrefillChunkSize` `8192 → 16384`, `--prefill-chunk-size` `1..16384`, Muse+PP default `16384` (`qwen4exp_nf4` stays `8192`, non-PP Muse `512`).
  - `MuseGlobalKvInt8.cpp` (`9d7591d`): `GlobalInt8PrefillXmxI8Dpas1BarKernel` (`RowsPerWg==8`) — software pipeline `issue → compute → commit`, 1 barrier/tile unchanged, **numerics bit-for-bit** (greedy `96` tokens before/after), `attn_sdpa 0.0749 → 0.0704 ms/row`.
  - `tests/models/MuseGlimmerPpTests.cpp`: tail-chunk parity (`default`/`0`/`64`/`192`) vs serialized + `count <= micro_chunk` parity (`1024` at `micro=1024` → `512+512`).
- **Measurements (llama-benchy, `2× Arc A770`, `INT4Sym` + `DFlash-2 assistant`, `run-bench.ps1`, 2 warmup / 1 run):**

| configuration | `pp4096` | `pp8192` | `pp16384` | `tg128` |
|---|---:|---:|---:|---|
| before: harness flags `768` / `32,20` | 1828.68 | 1795.16 | 1614.71 | — |
| after the code fix, same old flags | 1862.04 | 1842.50 | 1710.40 | — |
| canon: `--prefill-chunk-size 16384 --pp-split 26,26`, micro auto | 3038.88 | 3254.63 | 3222.80 | 34.67 / 36.57 / 35.51 |
| + attention prefetch (`9d7591d`) | **3036.40 ± 4.29** | **3260.09 ± 2.80** | **3241.68 ± 7.42** | 36.16 / 35.72 / 45.82 |

  - **`pp4096` ≈ `3036 t/s` = ~95 % of `3200` — the goal is NOT claimed as reached**; `>= 3200` was taken on `pp8192` / `pp16384` (and at the "native" point `566104f`, 7K zero-override `3229–3252`).
  - `benchy`: `coherence PASSED`, `Event 4101` (TDR) = `0`, no `400`/`error` lines; the `DFlash-2` drafter does not affect TTFT (A/B 4K stream: with the drafter `1.625/1.593 s` vs `1.750/1.656 s`).
- **Tests:** `AilaMuseGlimmerPpTests.exe` — **ALL CHECKS PASSED** (including `--real-pp`); `AilaServerV4Tests.exe` — exit `0`; `AilaMuseGlimmerSessionTests.exe` — **exit `1`** with `Truncate accepted a rewind deeper than the retained sliding ring` — **pre-existing**: reproduced on a clean worktree of the base commit `361388d`, not from this branch.
- **Reports:** [`reports/pp3200-branch.md`](reports/pp3200-branch.md) (what was done, measurements, sweeps, rejected directions, an honest verdict on the `3200+` goal) and [`reports/antigravity-a770-review.md`](reports/antigravity-a770-review.md) (a cross-check of Antigravity's work and the `/A770-Kernel-Optimization` skill).

## Where we are (updated 2026-12-26, orchestrator Antigravity — **C11-2b `DFlash-2` `ctx_kv` tail in `MusePrefixCache` (`64K` repeat TTFT `32.74s → 0.78s` / `41.9×`, decode `22.6 → 52.9–66.6 t/s` / `2.34–2.90×`!, `0.00 MiB` VRAM, `EV4101=0`)**, **C11-2**, **C12-2c v3/v4**, **C13-2**, **C13-1**!)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `C11-2b` on top of `f8e3b72` (`C11-2`), `7eff37a`, `3b289cd` (`C12-2c v3/v4`), `8c82961` (`C12-2c v2`), `0c6a803` (`C13-2`), `c1a5f61` (`C13-1`), `355e0b1` (`C12-2e`), `0804a7d` (`C12-2d`), `9cdf616` (`C12-2b`), `7390946` (`C12-2 v1`), `125b755` (`C11-3b`), `3b633b0` (`C10-2`) | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `c7ab242` (`C9-4b` `SK_MIN_K=16384`, on top of `e9a40f4`, `f8f07aa`) | origin `savvadesogle/Aurex` — pushed |

- **Session 26.12:**
  - **`C11-2b` (`DFlash2DraftModel.{hpp,cpp}`, `DFlash2Runtime.{hpp,cpp}`, `MusePrefixCache.{hpp,cpp}`, `MuseGlimmerBnb4Backend.{hpp,cpp}`, `Model.cpp`):** export/import of the `DFlash-2` `ctx_kv` tail aligned to `alignedEnd = (len & ~63)` (`sw=2048`, `40.0 MiB/node` Host RAM, a callback under `mu_` without copying and without an extra `SaveSnapshot`), `lookup_tokens` restore, `activeTokenCount` in `BeginAuxCapture`/`CommitAuxCapture`, checkpoint save after `CommitAuxCapture`. `PpTests --real-pp` PASS. **`c112b_kvqsa_df2.json` (`26,26`, `(0,1)`, `--reuse-sessions 0`, `KVQSA + DFlash-2 Q5`, `23/23 df2=1`, `6/6 NIAH=True`, `utf8=0`, `EV4101=0`):**
    - **`30K (27,834t)`:** cold `11.710s / 56.44 t/s` → warm diff-q **`0.788s (14.9×) / 66.56 t/s (2.90× vs C11-2 22.94)`**, warm repeat **`0.762s (15.4×) / 56.72 t/s (2.47×)`** (`677.6 MiB` Host RAM, 4 nodes).
    - **`64K (59,843t)`:** cold `32.743s / 45.05 t/s` → warm diff-q **`3.095s (10.6×) / 54.04 t/s (2.40× vs 22.52)`**, warm repeat **`0.782s (41.9×!) / 52.89 t/s (2.34× vs 22.60)`** (`+1,386.7 MiB` across 8 nodes, `q2` added `136.7 MiB`).
  - **`C11-2` (`f8e3b72`, `MusePrefixCache.{hpp,cpp}`, `MuseGlimmerBnb4Backend.{hpp,cpp}`, `Model.cpp`, `CMakeLists.txt`, opt-in `AILA_MUSE_PREFIX_CACHE=0`, `AILA_MUSE_PREFIX_CACHE_MB=4096`):** a chained `64t`-block Host-RAM Radix Prefix Cache (`0.00 MiB` extra VRAM, global INT8 KV deltas + sliding ring `2048t` + `KVQSA` `k_blk`/`k_raw_ring`, saved on every prefill chunk of `8192t` + the final one, LRU eviction of leaves, thread-safe `VerifyChain` under `mu_`). **`c112_v2_kvqsa_df2.json`:** `30K` `11.747→0.832–0.921s (12.8–14.1×)`, `64K` `32.769→3.022s (10.8×)` diff-q / `0.946s (34.6×)` repeat (`dec 22.6 t/s` before `C11-2b`).
  - **`C12-2c v3/v4` (`MuseKvqsa13Global.{hpp,cpp}`, `MuseGlimmerBnb4Backend.cpp`, opt-in `AILA_MUSE_KVQSA_PREFILL=0`, `MIN_POS=16384`):** sparse `KVQSA` prefill (`sub=64` rows, `2×2 vec8 Q` + `128`-WG `score_hist` + parallel `compact` + ESIMD `dp4a`, `O(1)` keys per row) + a **`~2 MiB` VRAM gather buffer** under `HOST_KV=1` (removes the `[0..end_pos)` staging DMA at `>= 16K`, `host_kv_stage_ <= 33 MiB` even at `1M`!). **`0` spill, `EV4101=0`, `utf8=0`, `NIAH=True`:**
    - **VRAM (`c122cv3_sprefill_240k.json`, `3/3 NIAH=True`):** `64K` **`32.456s` (`1,843 t/s`, `dec 86.51 t/s`)** | **`120K` `66.337s` (`1,701 t/s`, `1.29×` vs dense `85.3s`)** | **`240K` `145.947s` (`1,552 t/s`, `1.93×` vs dense `282.2s`!, `dec 44.04 t/s`)**.
    - **`HOST_KV=1` at `--context 1048576` (`1M`!, `0.00 MiB` global KV VRAM, `host=3168+3696 MiB`, `33+2 MiB` stage/gather):**
      - v3 (no gather, `c122cv3_hostkv_400k.json`): `240K` TTFT `246.921s` (`dec 46.74`, `NIAH=True`); `400K (378K)` `verify 88.34 ms` (`+4.28 ms` over `240K`!), histogram collision on `10,500` identical sentences (`[473]`, `NIAH=False`).
      - **v4 (with the `~2 MiB` gather, `c122cv4_hostkv_1m_240k.json`):** **`240K` TTFT `153.941s` (`1,471.6 t/s`, `1.96×` vs `301.2s`, `+5.5%` vs VRAM `145.9s`!)**, `verify` **`82.20 ms`**, **`dec 47.30 t/s` (`3.26×` vs dense no-DF2 `14.51`!)**, **`NIAH=True`**, `pos_acc` matched v3 bit for bit.
  - **`C12-2c` (`MuseGlimmerBnb4Backend.{hpp,cpp}`, `SessionMemory.hpp`, opt-in `AILA_MUSE_GLOBAL_KV_HOST=0`):** offloading of the 13 global INT8 KV into pinned Host RAM (`Tensor::allocate_host`, accounted in `hostBytes`) + a shared lazily growing per-GPU VRAM prefill stage (`33 MiB @ 64K` → `132 MiB @ 256K` for all layers and sessions at once!). `PpTests --real-pp` PASS. **`EV4101=0`, `utf8=0`, `NIAH=True` 3/3:**
    - `64K` without the stage (v1): TTFT `99.711s`, `verify 76.91 ms`, `dec 72.78 t/s`.
    - **`64K` with the `33 MiB` stage (`c122c_v2_hostkv_64k.json`):** TTFT **`33.202s` (`3.00×` vs v1, `+1.27s / +4.0%` vs VRAM)**, `verify` **`76.73 ms` (`+3.34 ms`)**, `dec` **`73.88 t/s` (`−3.9%`)**.
    - **`--context 1048576` (`1M`!!, `host=3168+3696 MiB`, VRAM global KV=`0.00 MiB`, `ring=80+76 MiB`, `c122c_v2_1m_240k.json`):** `120K` TTFT **`91.434s` (`+6.3%`)**, `verify` **`78.90 ms` (`+5.1%`)**, `dec` **`46.09 t/s`**; **`240K`** TTFT **`301.197s` (`+5.6%`)**, `verify` **`84.06 ms` (`+5.1%`)**, `dec` **`36.89 t/s`**, `NIAH=True`.
  - **`C13-2` (`MuseKvqsa13Global.cpp`):** `kvqsa_v_proj_qk_4x1` (`4×` fewer `wqk` reads, `0` spill) + `kvqsa_v_score_hist` (`s_q` `≤16 KB` in SLM, grid `32→128` WGs = `64/64` HW threads, 100 % exact math). **`c132_kvqsa_df2_240k.json` (`26,26`, `(0,1)`, `EV4101=0`, `utf8=0`, `3/3 NIAH=True`, `pos_acc` matched `C12-2d` bit for bit):**
    - `64K (59,831t)`: TTFT **`31.930s`**, `verify(16)` `74.54→` **`73.39 ms/step`** *(vs dense `99.09 ms`, `−25.9%`)*, `dec` **`76.88 t/s`**.
    - `120K (112,859t)`: TTFT **`85.975s`**, `verify(16)` `78.90→` **`75.06 ms/step`** *(vs dense `118.36 ms`, `−36.6%`)*, `dec` **`55.23 t/s` (`2.45×` vs dense `22.57`)**.
    - **`240K (226,547t)`**: TTFT **`285.336s`** (`+1.1%` vs dense), `verify(16)` `83.42→` **`79.95 ms/step`** *(the `64K→240K` growth is only **`+6.56 ms`** = **`+0.039 ms/1K`**!)*, **`dec 40.19 t/s` (`2.77×` vs dense no-DF2 `14.51`!!)**.
  - **`C13-1` (`MusePrefillAttnXmx.cpp`, `MuseGlimmerL0Ops.{hpp,cpp}`, default `AILA_MUSE_VERIFY_SLIDING_XMX=1`):** `MuseAttnVerifyGqa16Xmx4RowStage1CtrlKernel` (`xmx::dpas<8,8,float>` BF16, `4` rows × `8` Q heads per WG, `12 KB` SLM, `SplitK=16`, `grf_size<256>`, `0` spill/priv, `EV4101=0`). **A/B (`26,26`, `(0,1)`):**
    - **`64K KVQSA + DFlash-2 Q5`** (`c131_xmx{0,1}_64k.json`, `c131_xmx1_prof200`): `L0:attn` `0.158→` **`0.120 ms (−24.1%)`**, `L0:o` `0.140→` **`0.100 ms (−28.6%, L2 bonus!)`**, `Stage 0 bb` `35.822→` **`34.255 ms (−1.57 ms)`**, `Stage 1 bb+head` `34.937+2.231=37.169 ms`; `verify(16)` `77.69→` **`74.54 ms/step (−3.15 ms)`**, `dec` `73.84→` **`80.79 t/s (+9.4%)`**, `NIAH=True`.
    - **Live chat** (`live_c131_chat_xmx{0,1}.json`): `math` `60.43→` **`70.21 (+16.2%)`**, `code` `41.89→` **`47.92 (+14.4%)`**, `ru_free` `32.08→` **`36.96 (+15.2%)`**, `tmpl_r1` `63.94→` **`74.17 (+16.0%)`**, `tmpl_r2` `69.20→` **`82.47 (+19.2%)`**; `verify(16)` `66.13→` **`63.88 ms/step (−2.25 ms)`**, `EAL` `3.798→4.188`.
    - **Quality `eval_quality_suite.py --configs all_i8_g16 --max-tokens 1536`** (`quality_c131_xmx1.json`): **6/6 PASS**, `UTF8=0`, `EV4101=0`, Jaccard vs `C6-3 v6`: `needle_en 0.990`, `needle_ru 0.932`, `json_strict 0.911`, `summary_en 0.787`, `math_exact 0.694`, `code_unit 0.604 (6/6 stop)`.
    - **`120K + 240K` full stack `C12-2d/e + C13-1`** (`c131_kvqsa_df2_240k.json`, `26,26`, `(0,1)`, `context=262144`, `EV4101=0`, `utf8=0`, `2/2 NIAH=True`): `120K (112,859t)` TTFT **`86.110s`** (`1,311 t/s`), `verify(16)` **`78.90 ms/step`** *(vs dense `118.36 ms`, `−33.3%`)*, `dec` **`45.99 t/s`** (`94t stop`); **`240K (226,547t)`** TTFT **`285.306s`** (`794 t/s`, `+3.1s / +1.1%` vs dense `282.2s`), `verify(16)` **`83.42 ms/step`** *(only `+8.88 ms` from `64K` to `240K`!)*, **`dec 34.67 t/s`** (`2.39×` vs dense no-DF2 `14.51 t/s`, `EAL=3.60`). KV pool `256K`: `872 + 1000 MiB = 1.83 GiB`.
  - **`C12-2e` (`MuseKvqsa13Global.cpp` `PrefillKeys`):** a tiled `2×2 vec8` `proj_k` (`WG=8 SGs=128`, `0` spill, `EV4101=0`, `utf8=0`, `NIAH=True`, `c122e_v2_kvqsa_128k.json`): `64K` TTFT `33.528→` **`31.913s (−1.615s, +0.208s vs dense 31.705s!)`**, `dec 74.05 t/s`; `120K` TTFT `88.302→` **`85.789s (−2.513s, +0.441s vs dense 85.348s!)`**, `dec 48.09 t/s`. *(Removed 85–89 % of the prefill overhead; `4×4` produced `86` spills and was reverted.)*
  - **`C12-2d` + `C11-5` (`MuseKvqsa13Global.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`):** built `KVQSA-13Global` into `L0VerifyPlan` (`rows 1..16`, 5 new multi-row L0 kernels + reuse of `kvqsa_compact` / `append_muse_gi8_stage2_l0`, `0` spill/priv, `rollback` is safe within `recent_pages=4`), widened `L0VerifyPlan::kMaxSlots = 4 → 16`. `PpTests --real-pp` PASS. **A/B `DFlash-2 Q5 + INT4Sym lm_head` (`26,26`, `(0,1)`, `EV4101=0`, `utf8=0`, `NIAH=True`, `c122d_df2_{dense,kvqsa}_128k.json`):**
    - `64K (59,831t)`: dense `52.41 t/s` (`verify(16) 99.09 ms`) → **`KVQSA 71.67–73.45 t/s (+36.7..+40.1%)`** (`verify(16) 79.47 ms`, `−19.6 ms`, `−19.8%`, `L0Prof bb=35.854 ms`, `attn_ring=0.158 ms`).
    - `120K (112,859t)`: dense `22.57 t/s` (`verify(16) 118.36 ms`) → **`KVQSA 51.44 t/s (2.28×!)`** (`verify(16) 81.66 ms`, `−36.7 ms`, **`−31.0%`**; the `64K→120K` growth is only **`+2.19 ms/step`** vs `+19.27 ms` for dense!).
    - *A finding for `C12-2e`:* in `PrefillKeys` the `proj_k` step runs as a scalar strided-by-16 loop (`+1.8s` at `64K`, `+3.0s` at `120K`).
  - **`C12-2b` (`MuseKvqsa13Global.{hpp,cpp}`, `MuseGlobalKvInt8.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`, opt-in `AILA_MUSE_KVQSA_MODEL`):** built `KVQSA-13Global` (`48.8+56.9=105.7 MiB`) into `L0DecodePlan` (6 graph-safe L0 kernels, `0` spill, Split-K=16 ESIMD `dp4a` with no barriers/SLM, parallel compact + auto-reset of `hist`). `PpTests --real-pp` PASS. **`c122b_kvqsa_{128k,240k}.json` (`26,26`, `(0,1)`, `EV4101=0`, `utf8=0`, `5/5 NIAH=True`):**
    - `16K`: **`22.15 t/s`** (`2.02×` vs v1) · `32K`: **`22.10 t/s`** (`2.15×`) · `64K`: **`21.82 t/s`** (`2.37×`, `> dense 21.66`) · **`120K`: `21.12 t/s` (`+15.5%` vs dense `18.29`)** · **`240K`: `20.26 t/s` (`+39.6%` vs dense `14.51`!!)** (`+4.3 ms/tok` per `+212K` of context!).
  - **`C11-3` + `C11-3b` (`125b755`, dense `INT8` global KV `32K–240K` + `st/uc` unroll):**
    - **`240K` (`226,547t`, `c113b_256k.json`, `26,26`, `(0,1)`, `EV4101=0`):** TTFT **`282.204s (802.8 t/s)`**, decode **`14.51 t/s`**, **`NIAH=True`**, `utf8=0`! KV pool `256K`: **`872 + 1000 MiB = 1.83 GiB`**! `120K (112,859t)`: TTFT `85.342→` **`84.436s (1,336.6 t/s)`**, decode **`18.29 t/s`**, **`NIAH=True`**.
    - With no code changes (`c113_128k.json`, `26,26`, `(0,1)`, `EV4101=0`): `32K (29,677t)` **`11.600s (2,558 t/s) / dec 22.44 t/s / NIAH=True`**, `64K (59,831t)` **`31.051s (1,927 t/s) / dec 20.62 t/s / NIAH=True`**, **`120K (112,859t)` `85.342s (1,322 t/s) / dec 18.06 t/s / NIAH=True`**, `utf8=0`. KV pool `128K`: **`476 + 538 MiB = 1.01 GiB`** in total (even `256K` and `512K` will fit).
    - `C11-3b` (`MuseGlobalKvInt8.cpp`, `AILA_MUSE_I8_DPAS_STREAM=2` default: `st/ca` at `<16K` and the 39 sliding layers, `st/uc` at `>=16K` global, `tile_valid==32` unrolled): `VerifyProf 64K attn_sdpa 243.15→` **`239.03 ms`** (`pos=58368: 237.02 ms`, `sum 365.53→360.68 ms`); a clean A/B (`c113b_nolazy_sm2.json` vs `c113b_sm0.json`, `EV4101=0`): `7K 2.422→` **`2.351s (+3.0%)`**, `14K 4.752→` **`4.617s (+2.9%)`**, `32K 11.783→` **`11.519s (+2.3%)`**, `64K 32.458→` **`31.008s (+4.7%)`**. *(NO-GO: `kWg=64`+`grf_size<256>` hits TDR; `if (beat)` in `1BAR` produced a `+18.5 ms` regression by breaking SWSB.)*
  - **Research into `Zero Engine` + `basalt` + `inferzero` + `b70-optimization-lab` (Gemini Notebook `2b57d6e3-fe8d-4eaa-baf6-80ca53d4032b`):**
    - **`Zero Engine`** (`920 t/s` 32s, `211.2 t/s` 1s, `2.23M KV` on `1× B70`) — a **closed-source** engine by **`u/Minute_Laugh8065`** (`r/IntelArc/comments/1ytmqmp`).
    - The **`basalt` raw-logits selector fix** was checked (`AILA_DFLASH2_RAW_LOGITS`): `live_rawlog_{0,1}.json` gave an identical `EAL=3.739` (`514` steps, `1408` accepted) — our `DFlash2DraftModel.cpp` was already reading speculators without `output_multiplier/softcap`! The flag was reverted.
    - **Next candidates (on the plan):** `ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING` (`inferzero` `+5.3–5.9%` gen), `top-65K` draft vocab (`inferzero`), **`C12-2` `KVQSA-13Global`** (we reuse the ready `QsaIndexerOps.hpp` + `QsaKvStreamOps.hpp`!), `C11-5` (`kMaxSlots 4→16`), `C12-3` (`QAT-g256`, `14.39 GB`).
  - **`C10-2` (`3b633b0`, `SpecStage0` on confident `Prompt Lookup` streaks, `AILA_MUSE_LOOKUP_SPEC_S0=1` default):** added `lookup_full_streak`/a single-slot `spec_s0_*` buffer in `DFlash2DraftModel.hpp`, overlap of Stage 1 `verify(cur_slot)` + Stage 0 `next_ids(1-cur_slot)` in `DFlash2Runtime.cpp`, `PipelineTailLength()` in `Model.cpp` (`ContextLength`/`ForwardWindow`), and **`InterGpuTransport::DiscardSlot`** (releases `Ready → Empty` on a `hit=false` miss, closing the `HostPinnedTransport` deadlock). `PpTests --real-pp` PASS. A/B `32,20`, `(0,1)` (`c102_ab_3220.json`, `PARITY=True`, `0 UTF-8`, `0 Event 4101`): **`verbatim 512t` `138.47→171.76 tok/s (1.240×, +24.0%)`** (`streak` up to `10`, 3 clean miss rollbacks, ~37 ms/16t = ~432 t/s instantaneous), **`ru_free 512t` `33.86→34.31 tok/s (1.013×)`**.
  - **`C11-4` (`3a6dbb9`, `AILA_MUSE_RING_MULT` `2/4/8`, default `2`):** `PpTests --real-pp` PASS (`mult=2/4`); 30B `mult=4` (`c114_mult4_err.log`, `Event4101=0`): `ring=160/152 MiB`, rewind `7,753→1,749` (`6,004t`) in `0.482s` (`5.2×` faster than re-prefill).
  - **`C12-4` (`b9e1f75`, opt-in `AILA_MUSE_WIRE_I8=0` + `AILA_MUSE_PP_EVEN_CHUNK=1`):** Domain I `vec8` sym INT8 + `f32` row scale in `ForwardPrefillPipelinedHead`. `PpTests --real-pp` (`WIRE_I8=0`) PASS (`WIRE_I8=1`: `max_abs_diff=0.065430`). A/B `26,26`, `0,1` (`c124_even_wire_ab.json`, `0 Event 4101`): `even_e1_w0` `7K 2.549s (3,055) / 14K 5.095s (3,025) / 30K 13.320s (2,480 t/s)`; `wire_e1_w1` **`7K 2.534s (3,074, +0.6%) / 14K 5.046s (3,055, +1.0%) / 30K 13.236s (2,496, +0.6%)`**. A quality check `eval_quality_suite.py --configs all_i8_g16 --max-tokens 1536` (`quality_c124_wire_i8.json`, `0 UTF-8`, `0 Event 4101`): **5/6 PASS** (`math_exact FAIL`: `10:24:False`, `154.8:False`) → left as **opt-in `0`**.
  - **`C12-3` probe `oneDNN 3.11.4 s8×s4 g64 vs g128 vs g256`** (`probe_c123_g256.cpp`, `level_zero:0`, `Event4101=0`): `mlp_gu M=768` `2.183→2.090→` **`1.981 ms (206.1 TOP/s, −9.3%)`**; `M=1024` `2.948→2.823→` **`2.650 ms (205.4 TOP/s, −10.1%)`**; `mlp_down M=768/1024` `1.324/1.873→` **`1.268/1.779 ms (−4.2%/−5.0%)`**; `pgrp mlp_gu M=1024` `3.738→` **`2.932 ms (−21.6%, +27.5% TOP/s)`**. *(The full A/B awaits the download of `QAT-g256`, 14.39 GB — which is also the native base for `DBlaze-P8`!)*
  - **`C12-1` (`64cf7db`, `DBlaze-P8` vs stock `assistant`):** `DBlaze-P8` (`4/4` OK) and `KVQSA-13Global` (`5/5` OK, `211.3 MB`, 65 F32 tensors, `block_size=4`, `topk=512`) were downloaded and SHA256-verified into `T:\models\meta-models\`. On `INT4Sym g64` (`Q5/int4sym-all`, `26,26`, `0,1`, `0 UTF-8`, `0 Event 4101`): `DBlaze-P8` won on **`math 64.46→71.33 (+10.7%)`** and **`ru_free 33.81→36.54 (+8.1%)`**, but lost on `code 44.48→41.55` and `tmpl_r1/r2 71.24/70.82→53.60/66.02` (`EAL 3.744 vs 3.798`, `draft 10.273 vs 10.277 ms`).
  - **`C10-1` + `C10-1b` (`64cf7db`, `d35a4e5`, `PP=2 PipelineSpecPingPong` for Muse + DFlash-2):** `exact=True` **12/12, `0 UTF-8`, `0 Event 4101`**. `32,20` (`s0=35.65 / s1=36.71 / skew=0.01 / beat=37.54 ms`): `math2` **`177.39 t/s (1.78×, +65.9% vs OFF)`**, `code2` **`80.00 (1.90×, +65.3%)`**, `ru2` **`63.06 (1.90×, +89.2%)`**, `tmpl2` **`134.89 (1.80×, +78.2%)`**! (`26,26`: `1.60–1.64×`, `30,22`: `1.74–1.81×`; log `c101b_fixed_sweep.json`.)
  - **Study of `b-line` / `nanowire.sh` / `xe-serve PR #493/#492/#480`:** `patch_bline_qat_esimd.py` — strictly Xe2 (`load_2d` + native `s4` DPAS). `attn_gate` is already fused inside prefill attention here. `UR_L0_USE_COPY_ENGINE=1` is already set in `EnvUtils.hpp:206`. For the future: `C11-3`/`C12-2` (`128K–256K` dense `INT8` + opt-in `KVQSA-13Global` + host-RAM global KV), `C11-2` (Radix/Prefix Cache 64t), `C11-5` (`L0VerifyPlan::kMaxSlots 4→16`).
  - **Known tail (not from C10/C12):** in `SessionTests` the `deepRewindRefused` check from `C9-3b` fails (`Model.cpp:990` intercepts `>2048` and does `Truncate(0)`).

---

## Where we are (C9 archive, updated 2026-12-25, orchestrator Antigravity — **Phase C9 closed** (`C9-1..C9-5`, `C9-3b`): `7K` **`3,209 t/s`**, `14K` **`3,064 t/s`**, `30K` **`2,582 t/s`**, **`2× A770 B=32` = `411.75 tok/s`**, `B=16` `236.47 tok/s` (`SK=4`), **`DFlash-2 Q5` `math 82.24 / ru_free 38.96`**, `0 UTF-8`, `0 Event 4101`!)

- **`C9-3` `PP=2 PipelinePingPong` (`AILA_MUSE_PP_PINGPONG=1` default) + `--sessions 32` (`InferenceProtocol.hpp`, `ServerConfig.cpp`, `Model.cpp`, `MuseGlimmerBnb4Backend.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`):**
  - Enabled `SupportsPipelinePingPong()` / `ForwardDecodeStage0()` / `ForwardDecodeStageTail()` (micro-batches `B/2 + B/2`, `hostTokenIds` with no extra D2H, `ops::argmax` on GPU 1 with no `6.4 MB` D2D logits copy).
  - The `--sessions` / `kExtendedMaxSessions` limit was raised `16 → 32` (`--decode-batch-size` stays `1..16`, the `Scheduler` already holds `2 × maxDecodeBatchSize = 32` → `16+16` at once on 2 GPUs!).
  - **`2× A770 (0,1)`, `26,26`, `int4sym lm_head` (`c93_pp_b32_i4head_2626.json`, `6/6` exact `sample0`/`sample1` match, `bad_utf8=0`, `0 Event 4101`):**
    - `short`: `B=1` `25.74` | `B=2` **`46.72 (+34.8%)`** | `B=4` `66.74` | `B=8` `126.48` | `B=16` **`234.57 (+4.9%)`** | **`B=32` `411.75 tok/s` (`9.95s` wall, `16.00×` vs `B=1`, `+19.5%` faster than `1× B70 344.65`!)**.
    - `2K` (`2,362` tok/req, w/ prefill): `B=1` `21.11` | `B=2` **`39.43 (+35.8%)`** | `B=4` `50.87` | `B=8` `84.99` | `B=16` `131.92` | **`B=32` `175.94 tok/s`** (`75,578` prompt + `4,096` gen tok in `23.28s`).
- **`C9-4` `verify(16)` profile + `BK=256 SplitK` (`MuseGlimmerL0Decode.cpp`, `Aurex/src/kernels/quant_nf4_gemm.cpp`):**
  - A/B `DFlash-2 Q5 + INT4Sym lm_head` (`26,26`, `0,1`, `0 Event 4101`): `INT8 dp4a` **is faster than `BF16` KV** on live chat too (`c94_df2_i8_2626` vs `c94_df2_bf16_2626`): `math 82.24 vs 61.10`, `code 44.30 vs 43.86`, `ru_free 38.96 vs 34.66`, `verify(16) 62.78 vs 63.41 ms`, `EAL 3.977 vs 3.714`.
  - An exact profile `AILA_MUSE_VERIFY_L0_PROF=1` (`c94_b256_sk1_samebin_err.log`, `26,26`, `rows=16`): `Stage 0 bb=28.404 ms`, `Stage 1 bb=28.352 + head=2.235 = 30.587 ms` → **GPU `58.992 ms`** (out of `62.49 ms` wall; `~3.50 ms` = PP `Send/Recv` + `argmax`). Per layer (L0): `mlp_gu 0.482`, `mlp_down 0.325`, `qkv_gate 0.185`, `o_proj 0.100`, `attn 0.041`, `norms 0.035`, `prep 0.013 ms`.
  - Rejected: `EsimdInt4SymGemm16x256TripleKernel` (`Q+K+V` in the `DFlash-2 draft`): neutral (`10.285→10.300 ms`), reverted.
  - Opt-in **`EsimdInt4SymGemm16x256SplitKKernel<2/4>`** (`Aurex e9a40f4`, `AILA_I4_16X256_SK=4`, `default=1`): **`mlp_down 0.325→0.297 ms (−8.6%)`**, **`o_proj 0.100→0.092 ms (−8.0%)`**, **GPU `verify(16) 58.992→57.747 ms (−1.25 ms)`**, wall `62.49→62.03 ms` (`SK=2`: `59.899 ms`). Left opt-in (because of `+0.013 ms` on `mlp_gu` from L2 contention for `splitk_part_scratch` and an `EAL 3.99→3.78` drift on `<think>`); a candidate for `K>=16384` + a dedicated buffer.
  - **`C9-4b` (`Aurex c7ab242`, `MuseGlimmerL0Decode.cpp`):** a dedicated `splitk_down_scratch` in `L0VerifyPlan` and `L0BatchPlan` + `AILA_I4_16X256_SK_MIN_K=16384`. `mlp_gu` stayed clean at **`0.482 ms`**, `mlp_down 0.325→0.312 ms (−4.0%)` (`c94b_sk4_dn_2626`); `L0Batch`: `B=16 232.52→` **`236.47 tok/s (+1.7%)`**, `B=32 405.78→` **`409.14 tok/s (+0.8%)`** (`c94b_b32_sk{1,4}.json`, `0 Event 4101`).
  - **`C9-5` (`MuseGlobalKvInt8.cpp`):** `GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel` (`AILA_MUSE_I8_DPAS_1BAR=3`, `33 KB` SLM, 1 barrier/64 keys): `7K 3,209.2→3,231.0 (+0.7%)`, `14K 3,063.6→3,062.9`, `30K 2,582.0→2,558.0 (−0.9%)` (`c95_1bar_ab.json`) — the default **`1BAR=2` (`32-key`)** was kept. Quality `W4A8=1` vs `3` (`c95_w4a8_quality.json`, `max_tokens=1536`, `0 UTF-8`, `0 Event 4101`): both **5/6 formally** (`code_unit 6/6`, `json_strict ok`, `needle_en 0.987`, `needle_ru 0.995`, `summary_en 4/4`; `math_exact` `154.8:True`, `fin=length`) → **`W4A8=1` stays the default** as the faster one.
  - **`C9-3b` (`Model.cpp:990`):** interception of `std::invalid_argument` on a deep `Truncate` (>2048) for `MuseGlimmerBnb4Backend` → `Truncate(*cache, 0)`. Verified `c93b_verify.json` (`2k 4722t → 4k 9472t` HTTP 200, `bad_utf8=0`, `0 Event 4101`).
  - **Breakdown of the `38% / 58%` utilization (Task Manager, `B=1` + `DFlash-2`):** Stage 0 `[0,26)` = `27.8 / 73.4 = 37.9%`, Stage 1 `[26,52) + lm_head + draft` = `41.3 / 73.4 = 56.3%` (the sequential bubble of `PP=2`; at `B=32` Ping-Pong both cards work at the same time). The next phases **`C10`** (`SpecPingPong` / `Lookup SpecStage0` / `13L pre-verify`) and **`C11`** (putting the free VRAM `5–7 GiB/GPU` to use: `P/D disagg`, `Radix Prefix Cache`, `128K–256K`, rewind `4×w`) are recorded in `BACKLOG.md`.

- **Binaries and test artifacts (25.12):**
  - `build-aot/AilaWorker.exe`, `AilaMuseGlimmerSessionTests.exe`, `AilaMuseGlimmerPpTests.exe` and `build-server/AilaServer.exe` are built from `c2ab495` / `c7ab242` (`build-server` `buildId = aila-0.4.2-abi1-07e1475f3d270d8d9530891ddd47dca7b10ebd65`; on the next rebuild of `build-aot` be sure to resync `AILA_WORKER_BUILD_ID`).
  - **A critical fact about `oneAPI 2026.1.1` ESIMD (`test_dp4a.cpp` on `level_zero:0`):** `esimd::dp4a<int32_t>(acc, src1, src2) = acc + dot4(src1, src2)` (and **not** `(src0, src1, acc)` — confirmed: `dp4a(a,b,100)=67307185`, `dp4a(100,a,b)=170`, `dp4a(0,a,b)=70`).
  - **The L0 dead-arg trap (`C6-3 v6`):** `GlobalInt8Stage1EsimdDp4aCtrlKernel<false>` dropped the unused `rows` (`got=13, expected=14`); solved by explicitly splitting into the 13-arg `GlobalInt8Stage1EsimdDp4a1RCtrlKernel` and the 14-arg `...2RCtrlKernel`.
  - **Defaults (`C9-1`, `566104f`):** enabled by default: `AILA_MUSE_ONEDNN_PREFILL=1`, `AILA_MUSE_ONEDNN_W4A8=1`, `AILA_MUSE_FUSED_SWIGLU_QUANT=1`, `AILA_MUSE_RING_PREFILL_INT8=1`, `AILA_MUSE_I8_DPAS_1BAR=2`, `AILA_MUSE_GLOBAL_KV_INT8=1` (including `SessionMemory.hpp:107`), `AILA_MUSE_GI8_DECODE_DP4A=1`, auto `micro_chunk`: `<=3072 → 512`, `>3072 → 768`. `Q8 lm_head` is left as the default.
- **`C9-1` zero-override smoke (`--backend auto 26,26`, `c91_defaults2_err.log`, `0 Event 4101`):**
  - `7K`: **`2.219s (3,204.6 t/s)`** / dec **`23.27 t/s`**; `14K`: **`4.578s (3,072.1 t/s)`** / dec **`22.88 t/s`**; `KV 397.3 MiB`, `mc=768`.
- **`C9-2` baseline `DFlash-2 Q5 (int4sym-all)` + `INT4Sym lm_head` (`C9-1` defaults):**
  - `30,22` (`live_c92_df2q5_3022.json`): `math 76.58`, `code 44.48`, `ru_free 38.43`, `tmpl_r1 61.75`, `tmpl_r2 62.88 t/s`.
  - `26,26` (`live_c92_df2q5_2626.json`): `math 82.16`, `code 44.19`, **`ru_free 38.94 t/s`**, `tmpl_r1 60.55`, `tmpl_r2 62.72 t/s`.
- **`C9-2` fix for `L0Batch` with `int8_kv` + ESIMD `dp4a` (`MuseGlobalKvInt8.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`):**
  - The cause of the 3.9× regression (`249.20 → 63.91 t/s` on `c92_batch_base.json`): `MuseGlimmerL0Decode.cpp:1319` did `if (int8_kv) return false;` and fell back to the eager `ForwardDecodeBatch`.
  - Added the 1D kernels `DecodePrepQkvGlobalInt8BatchCtrlKernel` and `GlobalInt8BatchStage1EsimdDp4aCtrlKernel` (`grf_size<128>`, `8.25 KB` SLM, `dp4a(zero32, q0_i32, ki)`); `GlobalInt8Stage2Kernel` (`total_qh = B * num_heads`) and the `plan.attn_partials` buffer are reused. `SessionTests` + `PpTests --real-pp` PASS (`0 Event 4101`).
  - `26,26`, `q8 lm_head` (`c92_l0batch_i8_2626.json`, `bad_utf8=0`, `0 Event 4101`): `short` `B=1/2/4/8/16` = `24.88 / 33.62 / 64.06 / 113.15 /` **`192.41 tok/s`** (`3.01×` vs `63.91`); `4K` (`ptok=4017/req` with prefill) = `15.07 / 24.26 / 40.43 / 68.44 /` **`95.24 tok/s`** (`2.71×` vs `35.19`).
  - A/B `26,26`, `int4sym lm_head` (`c92_l0batch_i8_i4head_2626.json` vs `c92_l0batch_bf16_i4head_2626.json`, **`10/10` exact `sample0`/`sample1` match**, `bad_utf8=0`, `0 Event 4101`):
    - `short`: `INT8 dp4a` `25.75 / 34.65 / 66.19 / 123.84 /` **`223.66 tok/s`** vs `BF16` `25.79 / 34.69 / 66.20 / 125.21 / 224.39` (**−0.3%**, parity).
    - `2K` (`2,017 tok/req`, `32,269` prompt tokens with prefill): `INT8 dp4a` `21.38 / 29.03 / 53.12 / 89.83 /` **`134.55 tok/s`** vs `BF16` `20.95 / 28.19 / 51.68 / 88.10 / 130.56` (**+3.1%** faster!).
    - *(Note: the `4k` in `c92_l0batch_i8_i4head_2626.json` landed in the prefix cache from `2k` and is not counted as a fresh `4k`.)*

- **Quality `eval_quality_suite.py --max-tokens 1536` (`0 UTF-8`, `0 Event 4101`):**
  - `bf16_ref`: **6/6 PASS** (`math_exact` 1253t stop, `code_unit` 6/6, `json_strict` ok, `needle_en/ru` PASS, `summary_en` 4/4).
  - `w4a8_ptok` (`W4A8=1`): **6/6 PASS** (`math_exact` 1202t stop, `needle_en` Jaccard `1.000`, `needle_ru` `0.946`).
  - `w4a8_hyb` (`W4A8=3`): **6/6 PASS** (`needle_en` `0.994`, `needle_ru` `0.951`).
  - `all_i8_g16` (`C6-3 v5`): **6/6 PASS** (`math_exact` 1475t stop, `json_strict` `0.927`, `needle_en` `0.990`, `needle_ru` `0.947`).
  - `C8-1` (`FSG=1 + 1BAR=2`): `all_i8_g16` **6/6 PASS**; `all_i8_hyb` `code_unit 6/6`, `json_strict ok`, `needle_en/ru 0.988/0.925`, `summary_en 4/4`, `math_exact` (`10:24` and `154.8` inside `reasoning`).
  - `C6-3 v6` (`dp4a(zero32, q_i32, ki)`): `code_unit 6/6 stop`, `json_strict ok stop` (`0.958`), **`needle_en 8921/8921 (1.000)`**, `needle_ru` **`0.952`**, `summary_en 4/4` (`0.811`), `math_exact` (`10:24` and `154.8` inside `reasoning`). *(An operand-order bug in `esimd::dp4a(acc, src1, src2)` was caught and fixed — confirmed on real hardware with `test_dp4a.cpp`!)*
- **`C8-2` PP=2 split and `micro_chunk` (`all-52 INT8`, `--gen-tokens 1`, `--reuse-sessions 0`):**
  - `30,22 mc=auto`: `7K 2.734s (2,603 t/s)`, `14K 5.703s (2,467 t/s)`, `30K 14.734s (2,056 t/s)` (vs `BF16g` `2.812 / 6.000 / 16.969s`).
  - `28,24 mc=auto`: `2.610 / 5.469 / 14.172s`; **`mc=768`**: `2.578 / 5.406 / 13.953s` (better than `512/1024/1536`).
  - `27,25 mc=768`: `2.516 / 5.250 / 13.328s`; **`26,26 mc=768`**: **`2.485s (2,864 t/s) / 5.141s (2,737 t/s) / 13.266s (2,284 t/s)`** *(the optimum; `DFlash-2` runs on `26,26`, `ru_free 35.33 t/s`)*.
- **`C8-1` (`a719ef5`, `26,26 mc=768`):**
  - Fused `split_gate_up + silu + quant_s8` (`AILA_MUSE_FUSED_SWIGLU_QUANT=1`, `ptok` and `pgrp64`): `7K 2.468→2.297s (3,099 t/s, +7.5%)`, `14K 5.141→4.891s`, `30K 13.266→12.672s`.
  - `GlobalInt8PrefillXmxI8Dpas1BarKernel<8>` (`AILA_MUSE_I8_DPAS_1BAR=2`, full `D=128`, `Q=4`, `dpas<8,4>`, **1 barrier/32 keys**, `16.5 KB` SLM): `7K 2.234s (3,186 t/s)`, `14K 4.609s (3,053 t/s)`, `30K 11.781s (2,572 t/s)`.
  - `PROF=1` (`Stage 0 [0,30)`, `rows=1024`): `attn_sdpa 110.53→` **`90.50 ms (−18.1%)`**, `mlp_gu+down 183.44→` **`160.25 ms (−12.6%)`**, `sum 365.28→` **`319.93 ms (−12.4%)`**.
- **`C6-3 v6` (`GlobalInt8Stage1EsimdDp4a{1R,2R}CtrlKernel`, `AILA_MUSE_GI8_DECODE_DP4A=1`, `26,26 mc=768`, `+64t`):**
  - `BF16` global KV: `7K 23.27 t/s (3,057 t/s TTFT)`, `14K 22.02 t/s (2,805 t/s)`, `30K 19.32 t/s (2,087 t/s)`.
  - The old `INT8`: `7K 20.58 t/s`, `14K 17.65 t/s`, `30K 13.43 t/s`.
  - **The new `C6-3 v6` `dp4a`:** **`7K 24.23 t/s (3,184 t/s TTFT)`**, **`14K 23.81 t/s (3,073 t/s)`**, **`30K ~22.3–24.1 t/s (2,548–2,595 t/s TTFT)`** *(the `7K→30K` scaling is nearly flat: `~+2 ms/tok` vs `+8.8` BF16 / `+25.9` old INT8!)*.

---

## Where we are (C6-3 v2 archive, updated 2026-12-25)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `C6-3 v2` (on top of `bb2b9ca`) | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `f8f07aa` | origin `savvadesogle/Aurex` — pushed |

The pair **`Aila@C6-3v2 ↔ Aurex@f8f07aa`** — always name both shas. Building on `2× Intel Xeon E5-2699 v3` (36C/72T, 128 GB): use **`-j 32`**.

### CRITICAL CORRECTION on the GPU mapping (25.12, `sycl-ls` + `Win32_VideoController` + Task Manager screenshot)

| `level_zero` (SYCL) | UUID suffix | PCI bus | Monitor |
|---|---|---|---|
| **`level_zero:0`** | `0500` | **`5`** | **HEADLESS** |
| **`level_zero:1`** | `0900` | **`9`** | **HEADLESS** |
| `level_zero:2` | `8500` | `133` | headless |
| `level_zero:3` | `8900` | **`137`** | **3440×1440 MONITOR (`1.3/16.0 GB`)** |

The earlier assumption "`(2,3)` headless" was **wrong** (Windows Task Manager numbering does not match Level Zero). From here on, run all tests and benchmarks strictly on **`--pp-devices 0,1`**.

### Results of Phase C6-1..C6-2b (25.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2 (0,1)`, `30,22`, `0 Event 4101`)

| stage | commit | what was done | `p=1700` (~1798 fresh) | `p=3400` (~1985 fresh) | `p=5100` (~1980 fresh) |
|---|---|---|---:|---:|---:|
| Baseline (`fpa=0, dnn=0`) | `aedcc46` | scalar prefill + gather/copy/`5.2 MB` mask | `3.02 s` | `4.63 s` | `4.94 s` |
| **C6-1** | `f0ec10a` | opt-in `oneDNN bf16 × s4 g64` prefill + a fix for the async UAF in `ensure_scratch()` (removed the WDDM TDR `Event 4101`) | `3.70 s` (32t, cold JIT) | `4.83 vs 5.34 s` (`−12.7%` prefill) | — |
| **C6-1b** | `696ddfe` | `dnnl::scratchpad_mode::user` + `AILA_MUSE_PREFILL_CHUNK` (`mc=512/768` keeps the PP=2 overlap; `mc=2048` loses it!) | `2.78 s` (`mc=768`) | `4.16 s` (`mc=512`, `−10.3%`) | `4.40 s` (`mc=512`, `−10.8%`) |
| **C6-2a** | `b9c0053` | direct ring/global GQA-16 prefill (`16 KB SLM`, heavy-first, `exp2`, fused gate; `AILA_MUSE_FAST_PREFILL_ATTN=1`) | `2.43 s` (`dnn=0`) / `2.45 s` (`dnn=1`) | `2.80 s` (`dnn=0`) / **`2.37 s`** (`dnn=1`, `−48.8%`) | `2.95 s` (`dnn=0`) / **`2.47 s`** (`dnn=1`, `−50.0%`) |
| **C6-1c** | `e427314` | `sycl::uint4` vectorized `Repack` + a cache of pre-transposed BF16 `scales_ab` (`~148 MiB` for 30L) + `[VerifyProf]` up to `rows<=2048` | **`2.35 s`** | `2.33 s` | `2.44 s` |
| **C6-2b** | `b682c80` | `MusePrefillAttnXmx.cpp`: ESIMD `xmx::dpas<8,8,float>` (`grf_size<256>`) + `hi+lo` BF16 `P` split (`AILA_MUSE_XMX_PREFILL_ATTN=1`) | `2.37 s` | `2.21 s` (`2.10×`) | `2.30 s` (`2.15×`) |
| **C6-2c** | `9b264fe` | `MuseAttnPrefillGqa16Xmx4RowKernel`: `4` rows × `2` `d_half` (`kWg=8`, `12 KB SLM`, K/V fetched in parallel; `AILA_MUSE_XMX_PREFILL_4ROW=1`) | `2.42 s` | `2.20 s` (`2.10×`) | `2.25 s` (`2.20×`) |
| **C6-2d** | `27b2c0c` | `MuseAttnPrefillGqa16Xmx32KeyKernel`: `32` keys/step, pre-packed VNNI `B_v` in `24 KB SLM` (`192` vs `384` barriers per 2K; `AILA_MUSE_XMX_PREFILL_32KEY=1`) | **`2.32 s`** | **`2.11 s` (`2.19×`)** | **`2.16 s` (`2.29×`)** |
| **C6-1d** | `c61d` | fix for `auto micro_chunk` (`<=3072→512`, `<=12288→1024`, `>12288→1536`): the old `3072/4096` violated `window+rows<=4096` and threw the sliding layers out of XMX! | — | `7K: 5.70→5.11 s` (`1877 tok/s`) | `14K: 6.60→6.03 s` (`1567 tok/s`) |
| **C6-3** | `a317ed6` | opt-in INT8 global KV for the 13 NoPE layers (`AILA_MUSE_GLOBAL_KV_INT8=0` default): KV `572.0→370.5 MiB` (`−35.2%`), `EAL=3.881` | — | `7K+64t`: `20.44` vs `23.15` (`int8→bf16` ALU) | `14K+64t`: `17.62` vs `21.88` |
| **C6-4a** | `c682539` | fused prefill norms (`AILA_MUSE_FUSED_PREFILL_NORM=1`, 6→2 kernels/layer) | — | `norm 29.74→17.11 ms` | `7K+16t`: `4.866→4.788 s` |
| **C6-4b** | `8dffd44` | fused prefill `attn_prep` (`AILA_MUSE_FUSED_PREFILL_PREP=1`, 6→1 kernel/layer) | — | `attn_prep 12.52→5.80 ms` | `7K+16t`: `4.788→4.727 s` |
| **C6-5** | `f081282` + `Aurex f8f07aa` | one-shot in-place `oneDNN s4 format_tag::ba` repack at load time (`AILA_MUSE_ONEDNN_S4_INPLACE=1`, −133 MiB/GPU, the `29 GB/chunk` repack is gone) | **`2.08 s`** (`1.45×`) | **`1.88 s`** (`2.46×`) / `7K: 4.378 s` | **`1.92 s`** (`2.57×`) / `14K: 5.61 s` |
| **C6-2e** | `51f3771` | `SingleP=true` in the `32-key` XMX prefill attn (`AILA_MUSE_XMX_SINGLE_P=1`, 32→16 `P·V dpas` + `exp2`) | — | `attn_sdpa 142.67→135.52 ms` | `7K+16t`: `4.336 s`, **`EAL=4.103`** |
| **C7-1** | `7fb8504` | opt-in **`oneDNN 3.11.4 s8×s4 g64`** prefill (`AILA_MUSE_ONEDNN_W4A8`, `default=0`): `f32` weight scales + fused `binary_mul {M,1}` post-op (`mode=1 ptok`, `2 pgrp64`, `3 hybrid`) | — | `mode=1`: **`3.923 s`** (`428.86 ms/chunk`, `2,139 t/s`), `EAL=3.873` | `mode=3 hybrid`: **`3.97 s`** (`436.10 ms/chunk`), **`EAL=4.019`** |
| **C7-2** | `bb2b9ca` | GRF cache for the single-pass `QuantBf16ToS8PerRowGrfKernel<2/4/5>` (0 spills, `uint16_t` max) + `reuse_quantized_src` (`qkv→attn_gate`) + a `dnnl::memory`/`args` cache (`set_data_handle`, 0 heap-alloc) | `PROF=1`: `3.63 s` (`ptok`) / `3.68 s` (`hyb`) | **`PROF=0`: `2.575 s` (`2,634 t/s`!)**, `3.349 s` w/ 16t | **`hyb`: `2.640 s` (`2,569 t/s`!)**, `3.437 s` w/ 16t |
| **C6-3 v2** | `923c49c` | native **`s8×s8` (`Q·K^T`, `K=32`) + `u8×s8` (`P·V` with `v_scale` folded into `P_u8`, `262 TOPS`)** in `GlobalInt8PrefillXmxI8DpasKernel` (`16.6 KB` SLM, `AILA_MUSE_GLOBAL_KV_INT8_DPAS=1`) | `dpas=0→1`: `3.94→` **`3.75 s`** (`PROF=1`) | **`attn_sdpa`: `159.20→130.75 ms`** (`−17.9%`, **`−3.4%` faster than `BF16` KV!**) | **`PROF=0`: `2.554 s` (`2,656 t/s`!)**, `3.441 s` w/ 16t |
| **C6-3 v3** | `b893d17` | opt-in **`AILA_MUSE_RING_PREFILL_INT8`** (`default=0`): pre-quantizing the sliding window once per layer (`PackRingBf16ToInt8SliceKernel`, `~2 MiB` scratch, `0.00 ms` in `attn_prep`!) + **`s8×s8/u8×s8 dpas K=32`** on all 39 sliding layers (0 changes in `SessionMemory`/decode/verify) | `BF16g+RingI8`: **`3.59 s`**, `3.337 s` (`PROF=0`) | `all-52 INT8`: **`attn_sdpa 128.47 ms`** (`pos=4418`), **`138.83 ms`** (`pos=5442`), `sum 383.15 ms` | **`2.544 s` (`2,666 t/s`!)** `all-52`, **`2.548 s` (`2,662 t/s`)** `BF16g+RingI8` |
| **C6-3 v4** | `0875f79` | `GlobalInt8PrefillXmxI8Dpas8RowKernel` (`kRowsPerWg=8, kWg=16, 24.8 KB SLM`, `AILA_MUSE_I8_DPAS_8ROW=1`, `2×` wider K/V reuse and a parallel Phase 0, 0 spills) | `all-52`: `3.64 s` (`PROF=1`), **`attn_sdpa 123.08 ms`** (`pos=4418`), **`132.54 ms`** (`pos=5442`) | **`sum 378.39 ms`** (`−22.4%` vs `C6-2e`) | **`all-52`: `2.498 s` (`2,715 t/s`!!)**, `BF16g+RingI8`: **`2.524 s` (`2,687 t/s`)**, `3.319 s` w/ 16t |
| **C6-3 v5** | *(current)* | **`GlobalInt8PrefillXmxI8DpasG16Kernel`** (`GQA 16:1` in 1 WG: `4×2×2=16t` + double-buffered K/V/scales SLM `32.5 KB`, `3→2` barriers/tile, `AILA_MUSE_I8_DPAS_G16=1`, 0 spills) | `all-52`: **`3.55 s`** (`PROF=1`), **`attn_sdpa 110.53 ms`** (`pos=4418`), **`119.42 ms`** (`pos=5442`) | **`sum 365.28 ms`** (`−25.1%` vs `C6-2e`) | **`all-52`: `2.427 s` (`2,795 t/s`!!)**, `BF16g+RingI8`: **`2.492 s` (`2,722 t/s`)**, **`3.290 s`** w/ 16t |

- **Quality profile `eval_quality_suite.py` (`bf16_ref` / `w4a8_ptok` / `w4a8_hyb` / `gi8_kv`, `max_tokens=512`, `0 UTF-8`, `0 Event 4101`):**
  - `json_strict` (`stop`) and `summary_en` (`4/4` facts, `Jaccard=0.995–1.000`): **4/4 PASS** in every config.
  - `math_exact`: `bf16_ref` and `w4a8_ptok` PASS (`10:24, 154.8`); `w4a8_hyb` and `gi8_kv` both reached the correct `264 / 160` and hit the `max_tokens=512` ceiling (because of the prompt echo in `<think>`).
  - `needle_en` (`1585t`) / `needle_ru` (`1480t`): all 3 new configs **matched `bf16_ref` byte for byte at `100%`** (`3038/3038`, `2292/2292`, `Jaccard=1.000`); finishing the answers after `<think>` needs a run with `max_tokens=1536`.
  - The next biggest lever (**`C6-2f`**): port this same `s8×s8 / u8×s8 dpas K=32` to the **39 `BF16` sliding layers** (`MusePrefillAttnXmx.cpp`) with on-the-fly tile quantization — right now `attn_sdpa` takes `33–35%` of a chunk!

- **The `C7-2` profile (`Stage 0 [0,30)`, `rows=1024, pos=4418`, `0 Event 4101`):**
  - `mode=1 (ptok)`: `qkv_gate 48.07→` **`29.29 ms`** (`1.69×` vs `C6-2e`), `o_proj 23.53→` **`17.90 ms`**, `mlp_gu 126.81→` **`117.82 ms`** (`1.46×`), `mlp_down 71.53→` **`65.60 ms`**, `attn_sdpa 135.38 ms` (**now `34.8%` of a chunk!**), **`sum 487.92→389.48 ms` (`−20.2%`)**;
  - `mode=3 (hybrid)`: `qkv_gate` **`29.00 ms`**, `o_proj 19.66 ms`, `mlp_gu` **`117.68 ms`**, `mlp_down 73.34 ms`, **`sum 398.42 ms`**.
  - A long greedy parity run (`w4a8_long_parity.json`, `~1850–1892t` — note: the prompt contained a repeating filler, so `math`/`code` echoed the `1263/1263` block; on `long_qa_ru` `mode=3` is closer to `mode=0`: `1152/1212` vs `1085/1212`, `Jaccard 0.927` vs `0.867`). `AILA_MUSE_ONEDNN_W4A8` is left at **`default=0`** until a non-repeating `NLL/KL` test.

- **The `C7-1` breakthrough (`oneDNN 3.11.4`, `probe2/3/4` on `level_zero:0`, `M=1024, N=39936, K=6656`):**
  - `bf16×s4 g64` (`bf16` scales): `4.630 ms` (`117.6 TOP/s`);
  - `s8×s4 g64 pgrp64` (`bf16` vs `f32` scales): `4.121 → 3.751 ms` (`145.1 TOP/s`);
  - **`s8×s4 g64` `no src_scales + binary_mul {M,1}` (`f32` scales)**: **`2.958 ms` (`184.0 TOP/s`, `1.57×`!)** (`mlp_down 1.868 ms / 145.7 TOP/s`, `qkv 0.403 ms`, `gate 0.356 ms`, `o_proj 0.366 ms`); `per-channel` — `2.585 ms` (`210.6 TOP/s`).
  - On the real 30B `mlp_gu` fell **`171.83 → 126.81 ms` (`−45.0 ms`, `1.36×`)**, `mlp_down` **`84.32 → 71.53 ms` (`−12.8 ms`)**; `qkv_gate`/`o_proj` lose `~12–13` / `~5–7 ms` to a double `Quant` of the shared `buf_.normed` and a per-call `unordered_map` (the target of **`C7-2`**).
- **Analysis of `urakozz`'s 20K prefill (`B70`):** `18,911 tok/s` — that is `2× B70 TP` on **MoE** `Qwen4-35B-A3B` (~3B active); on dense **Glimmer 30B** (`1× B70`): `~1,954 t/s` (BF16) / `~3,858 t/s` (W4A8). Our `PP=2 A770` is already at `~2,139 tok/s` (`7K`) — the next lever is **`C7-2`** (drop the double `Quant` + `unordered_map` + native `s8×s8` `dpas` in `C6-3` for 32K–256K).

- **The Stage 0 profile (`rows=512, pos=3131`, 30 layers, `C6-2d`):** `sum=339.79 ms/chunk` (`attn_sdpa 109.55→89.65→78.54→` **`67.03 ms`**, `stage=[30,52)` `67.86→59.13→` **`50.66 ms`**, `mlp_gu 114.42`, `mlp_down 64.05`, `qkv_gate 41.51`, `o_proj 22.15`, `norm 20.82`, `attn_prep 9.79`).
- **Live chat (`C6-2d` + `oneDNN=1` + `DFlash-2 Q5` + `INT4Sym lm_head`, `(0,1)`):** `math 82.44` (`len=1037`), `code 44.52`, `ru_free 34.61`, `tmpl_r1 63.14` (`len=1462`), `tmpl_r2 79.91` (`len=1462`), **`EAL=4.019`**, `PpTests EXIT=0`, **`0 Event 4101`**.
- **Audit of the environment variables (`EnvUtils.hpp`):** `SYCL_CACHE_PERSISTENT=1` — Aila **force-resets it to `0`** (`sycl9.dll` `0xC0000005` issue #4); `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64`, `UR_L0_USE_COPY_ENGINE=1`, `SYCL_UR_USE_LEVEL_ZERO_V2=0` **are already set** in `.CRT$XIU`; `GGML_SYCL_WARP_SIZE` is not read; `ZES_ENABLE_SYSMAN=1` is for telemetry only; `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` only helps with buffers `>4 GB` (`128K–256K`).
- **A code archive for ideas (`C:\aila\_research\urakozz_ref\`):** the key files of `urakozz/intel-arc-inference-server` were downloaded (`PR #35` merged + the **new `PR #36`** of `2026-12-25 03:41 MSK`: mid-prompt cancel recovery without the `broken_` latch + a `4096`-row hooked prefill stride).
- **Next steps:** `C6-2c` (4 rows/WG + a transposed `B_bf` in SLM for the XMX prefill attn — the goal is `89.6→~15–20 ms/chunk`); `C6-3` (the INT8 `dpas` global KV cache from `arclight/glimmer_attention.cpp` for the 13 NoPE layers at `16K–256K`); `C6-1d` (a zero-repack `s4` layout or `oneAPI 2026.1/2026.2` `oneDNN v3.13–3.15` `s8×u4 g64`).

*(Below is the C5 archive snapshot.)*

---

## Where we are (C5 archive, 2026-12-25, orchestrator Antigravity — C5 closed: **`Q5/int4sym-all` draft `8.66 ms` / `−157.5 MiB`, `math 85.28`, `p=1700 r3 133.21`, `C5-1` M-tail split `−16..−19%`, `arclight` `unpack+oneDNN` proved `1.24–1.33×` prefill!**)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `487a1d6` (+ docs sync) | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `1727a64` | origin `savvadesogle/Aurex` — pushed |

The pair **`Aila@487a1d6 ↔ Aurex@1727a64`** — always name both shas.

### Results of Phase C5 (25.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2`, `30,22`, `shared_ctx=1`)

- **Diagnosis of the `(0,1)` vs `(2,3)` pairs:** one of the cards in `(0,1)` drives the `3440×1440 @ 99 Hz` desktop (`Win32_VideoController`), while `(2,3)` is fully headless (that explains the steady 15–18% difference). `B=32` with `INT4Sym lm_head`: a steady **`449.79 / 443.83 tok/s`** (`B=16 247.58`, pair peak **`p1=239.17 tok/s`**).
- **`C5-1` (`Aurex 1727a64`)** — splitting the `M % 128` tails in `dispatch_4bit_{gemm,swiglu_gemm}_eager`:
  - `mlp_gu_262`: `3.673 →` **`3.070 ms (−16.4%)`**; `mlp_down_262`: `2.691 →` **`2.189 ms (−18.7%)`**; `mlp_down_170`: `1.815 →` **`1.575 ms (−13.2%)`**.
  - A fresh `p=1700` on the headless `(2,3)`: `7.44 s` (TTFT `~2.18 s` vs `B5` `7.78 s / 2.31 s`).
- **`C5-2` (`Aila 487a1d6`)** — the **`Q5/int4sym-all-linear`** mode (`AILA_DFLASH2_QUANT=int4sym-all`) for `DFlash-2`:
  - Drafter VRAM: `1510.1 →` **`1352.6 MB (−157.5 MiB)`**.
  - `L0Prof` (`(2,3)`): **`sum=8.660 ms`** (`backbone=6.474`, `L0:oth 0.567→0.478`, **`lmhead=1.992 ms`**, `host_sel=0.054 ms`).
  - `p=80` (no-lookup, `(2,3)`): `144.65 →` **`146.96 tok/s`** (pk `147.84`); **`p=1700 r3`: `133.21 tok/s`** (a new record!).
  - Live chat `(0,1)` vs `Q4`: **`math 83.10→85.28`**, **`code 47.71→49.56`**, `ru_free 35.17→34.68`, **`tmpl_r1 74.01→74.16`**, **`tmpl_r2 75.97→80.97 tok/s`**.
- **`C5-3` (`FWHT-64 + W4A8 per_row_A`)** — a math test (`0.5%` `8×` outliers):
  - Raw `per-row`: `rel_rmse=0.03799`, `max_err=0.8748` (`A max/std=26.30`).
  - **`FWHT-64 per-row` (from BF16)**: **`rel_rmse=0.01022` (`3.7×` more accurate, on a par with `g64`)**, `max_err=0.2050` (`A max/std=5.76`). Re-quantizing on top of a finished INT4 does not work (`0.1071`).
- **`C5-4` (`arclight` `unpack-once + oneDNN 2026.0`, headless GPU 2, `bench_c5_onednn.cpp`)** — `arclight`'s code was handed over by its developer for adaptation to Windows:
  - **`M=1024` (all 4 projections `17.88 → 14.42 ms`, `1.24×`):** `mlp_gu 9.55→7.89 ms (86.1 TFLOPS, 1.21×)`, `mlp_down 5.63→4.36 ms (1.29×)`, `qkv 1.44→1.09 ms (1.32×)`, `o_proj 1.26→1.08 ms (1.17×)`.
  - **`M=2048` (`33.59 → 25.22 ms`, `1.33×`):** `mlp_gu` (`2×1024` + 1 unpack) `18.65→14.21 ms (1.31×)`, `mlp_down 10.23→7.44 ms (1.38×)`, `qkv 2.49→1.76 ms (1.41×)`, `o_proj 2.22→1.82 ms (1.22×)`.
  - **The conclusion for `C6`:** wire in an optional `oneDNN 2026.0` for prefill (`M >= 1024` / unpack-once per sub-batch) and port `arclight`'s `glimmer_attention.cpp` (INT8 `dpas`, `13–14 ps/score` vs `40 ps` f16) for long contexts `16K–256K`.
  - *(Reference on `C:\sycl-tile`: on an A770 @2.0 GHz the peaks are `131.1 TFLOPS` fp16/bf16, `262.1 TOPS` int8, `524.3 TOPS` int4; `SG8` + `large GRF` + `NACC=16` gives 93.7% saturation.)*

*(Below is the C4 archive snapshot.)*

---

## Where we are (C4 archive, 2026-12-25, orchestrator Antigravity — C4-1..C4-4 closed: **p=80 155.47 tok/s without lookup, p=1700 129.27 tok/s, draft sub-9 ms, 6/6 hot L0 kernels spill=0/priv=0!**)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `ec075a6` (+ docs sync) | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `12937b9` | origin `savvadesogle/Aurex` — pushed |

The pair **`Aila@ec075a6 ↔ Aurex@12937b9`** — always name both shas.

### Results of Phase C4 (24–25.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2`, `30,22`, `shared_ctx=1`, `DFlash-2` `int4sym`)

| stage | Aila / Aurex | pair | `p=80` (no-lookup) | `p=1700` r2 | `L0Prof sum` (`backbone / lmhead / host_sel`) | key result |
|---|---|---|---|---|---|---|
| **C4-1** (unfused `gate_up` `16×256` + `SwigluRows`) | `c3f309b` / `e21135d` | `(0,1)` | `140.04` | — | `12.935` (`8.693 / 3.14 / 0.53`) | `L0:mlp 1.435→0.849 ms`, `draft −16.8%` |
| **C4-2** (dual `(Q,K)` `BK=256`) | `8aea8b8` / `e21135d` | `(0,1)` | `143.09` | — | `12.269` (`8.686 / 3.137 / 0.271`) | `L0:oth 0.724→0.701 ms`, `+2.2%` |
| **C4-2b** (single-pass BF16 NT GEMM for `conv.kernel_proj` + `selector_hidden_proj`) | `0f69841` / `e21135d` | `(0,1)` | `149.15` | `106.90` (lookup) | `11.866` (`8.071 / 3.206 / 0.057*`) | −675 MB/draft; chat `(2,3)`: `math 70.60, code 56.95, ru_free 35.69, tmpl_r2 77.63` |
| **C4-2c** (`codebooks_on_host=1` by default for Muse PP + pre-touch mmap) | `a65a00c` / `e21135d` | `(2,3)` | **`155.47`** (pk `156.15`) | — | **`9.579`** (`6.752 / 2.626 / 0.064`) | `steps=5 host_sel 3.253→0.064 ms (51×)`, +197.3 MiB VRAM; `cb=0` is `17×` faster than `cb=1` (`0.057 vs 0.970 ms`) |
| **C4-3** (opt-in `AILA_MUSE_LM_HEAD_INT4SYM=1`) | `ec075a6` / `12937b9` | `(2,3)` | `144.65` (`EAL=12.75`) | **`129.27`** (`0.99s`) | **`8.974`** (`6.729 / 2.057 / 0.059`) | `lmhead −22.5%` on `(2,3)` (`2.655→2.057`) and **`−29.2%`** on `(0,1)` (`3.206→2.269`); chat `(0,1)`: `math 83.10, ru_free 35.17, tmpl_r2 75.97`; `B=16 249.20, p1 B=16 230.42` |
| **C4-4** (audit of `spillMemSize`/`privateMemSize`) | `ec075a6` / `12937b9` | `(0)` | — | — | — | `6/6` hot Aurex L0 kernels: **`spill=0 B, priv=0 B`** (`audit_c44_props.cpp`) |

- **An honest Go/No-Go on `W4A8` prefill (`M=512`, `bench_c4_bf16_b5.cpp` vs `bench_c4_w4a8_v7.cpp`):**
  - The production `Aurex BF16 128×256`: `mlp_gu_sw 4.931 ms`, `mlp_down 2.964 ms`, `qkv 0.922 ms (34.1 TFLOPS, 2.25w tail!)`, `attn_gate 0.533 ms (52.4 TFLOPS, 2.00w!)`, `o_proj 0.716 ms`.
  - **`W4A8 g64`** (`128×128` hoisted / `128×256`): **`mlp_gu 5.069 / 5.414 ms`**, **`mlp_down 3.243 / 3.522 ms`** → **NO-GO** (slower than BF16 even before `quant` and `bias`).
  - **`W4A8 per_row_A`** (`128×128`): `3.849 / 2.212 / 0.586 / 0.494 ms` (~1.32× faster), but `rel_rmse=3.77%` on outliers → R&D only, with FWHT/SmoothQuant.
  - **NF4 `16×256` (`lm_head` `714.4 MB`):** `aurex_nf4_16x128` **`2.908 ms (245.7 GB/s)`** vs `aurex_int4sym_16x256` **`2.201 ms (324.6 GB/s)`** vs `nf4_16x256` `3.25–3.85 ms` (**NO-GO** for `NF4 16×256` because of the cost of the 16-input `merge` LUT).
- **Next levers (if we continue):** (1) **wave-tail optimization of BF16 `128×256`** for `qkv` (`72 WGs = 2.25w → 0.922 ms` vs `0.534 ms` for `n4096`) and the `M=262` tails; (2) **`Q5/int4sym-all`** for `conv.kernel_proj` in DFlash-2 (`221.5 MB → 55 MB`, +165 MiB VRAM); (3) **FWHT/SmoothQuant + `W4A8 per_row_A`** for prefill.

*(Below is the archive snapshot of 24.12 with the C2-d5 results.)*

---

## Where we are (C2-d5 archive, 2026-12-24, orchestrator Antigravity — C2-d5 closed: **B=32 = 450.15 tok/s / 5/5 clean / ctest 6/6!**)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `5d221dd` | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `e21135d` | origin `savvadesogle/Aurex` — pushed |

The pair **`Aila@5d221dd ↔ Aurex@e21135d`** — always name both shas.

### Results of C2 (batching `PP=2 (0,1)`, `30,22`, NF4 `lm_head`, `shared_ctx=1`, without DFlash-2)

| `B` | `C2-b` (`L0`) | `C2-c` (`Max=8`) | `C2-d1` (`LRU=16`) | `C2-d2` (batched QKV/SDPA) | **`C2-d3` (`Max=16`)** | wall / `ms/step` | `4× A770` (`2×PP=2`) | Scale |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `1` | `25.96` | `26.06` | `26.03` | `25.94` | **`25.95`** (`25.95`/req) | `4.93s` / `38.5 ms` | `51.9` | `1.00×` |
| `2` | `35.20` | `35.31` | `35.23` | `35.74` | **`35.85`** (`17.92`/req) | `7.14s` / `55.8 ms` | `71.7` | `1.38×` |
| `4` | `65.84` | `66.27` | `66.65` | `69.20` | **`69.27`** (`17.32`/req) | `7.39s` / `57.7 ms` | `138.5` | `2.67×` |
| `8` | — | `109.20` | `114.13` | `125.91` | **`128.44`** (`16.05`/req) | `7.97s` / `62.3 ms` | `256.9` | **`4.95×`** |
| **`16`** | — | — | — | — | **`233.79`** (`14.61`/req, r1 `209.79`) | **`8.76s` / `68.4 ms`** | **`467.6`** | **`9.01×`** |

*(Log: `logs\bench\c2d3_batch16_01.json`, `logs\bench\c2d3_4gpu_b32.json`. **A live measurement straight on 4× A770** (`(0,1)` + `(2,3)`, two independent `PP=2`, `bench_4gpu_b32.py`, `16+16 = 32` parallel requests): **C2-d4** closed the `502 Model output contains invalid UTF-8` bug (DG2 L0 v1 `32.0.101.9263` read stale/NaN L1 rows `rows 0..7` → `0xFFC0` → `sycl::tanh` `-20.0f`/`0xC1A0` → `token_id=0`/`0xC0`; without the fix, `9/10` failures). **C2-d5 (`Aurex` `props_a = L1<uncached>, L2<cached>` in the 4 `16x*` kernels + restoring the single `l0_barrier(cl)`):** removed the root of the problem at the cache-hint level (input `A` is reused from SLM anyway) and brought the speed back: **`B=16` `238.5 → 245.89 tok/s` (`+3.1%`)**, **`B=32` `435.52 → 450.15 tok/s` (`+3.4%`, `p0=225.25, p1=225.71`, `+30.6%` faster than `1× Arc Pro B70` `344.65 tok/s`!)**. **`5/5` clean runs of `bench_4gpu_b32.py` (`447.33 / 433.71 / 443.40 / 440.18 / 450.15 tok/s`, `53 120` tokens, `0` errors)**. `PpTests`, `Dflash2E2ETests`, **`ctest build-server` `6/6` (100%)** — PASS.)*

### Results of Phase C1 (24.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2 (0,1)`, `shared_ctx=1`, `DFlash-2` NF4)

| stage | Aila / Aurex | `30,22` NF4 `p=80` (241t) | `30,22` NF4 `p=1700` (2120t) r1 / r2 / med | `26,26` Q8 `p=80` (241t) | key gain |
|---|---|---|---|---|---|
| Phase B baseline (`B4`) | `857eefc` / `5ffbe2d` | `26.02 tok/s` | — | `24.96 tok/s` | without DFlash-2 |
| **C1** (PP=2 DFlash-2 + `C1b`) | `0ad73a6` / `5ffbe2d` | `59.30` (pk `61.13`) | `19.80` / — | `54.14` (pk `55.39`) | DFlash-2 unblocked on PP=2 |
| **C1c** (single-pass `lm_head` 5..16) | `22e2da0` / `e77cc19` | `61.48` (pk `63.33`) | `20.06` / — | `55.28` (pk `56.64`) | NF4/Q8 `lm_head` in 1 pass |
| **C1e-attn** (GQA-16 verify SDPA) | `7290278` / `e77cc19` | `65.64` (pk `67.44`) | `27.16` / — | — | `p=2120` `attn_sdpa` `182→14.9 ms` (`12.2×`) |
| **C1e-gemm v2** (`16×128` magic-bias) | `7290278` / `fc94254` | `75.72` (pk `77.68`) | `28.98` / `24.26` / `26.62` | `65.15` (pk `66.93`) | `M=16` `2.60×` micro (`251.7→96.9 ms`) |
| **C1e-gemm v3 + dflash-attn** | `7ed6df3` / `d3d4692` | `85.14` (pk `86.71`) | `30.11` / `24.20` / `27.15` | `74.94` (pk `77.04`) | scale-factored `INT4Sym` `1.31×` (`verify 132→112.7 ms`) |
| **C1f** (`TryRunDraftAndSelectL0` in `StepMuse`) | `498bde4` / `d3d4692` | `81.96` (pk `83.89`) | `30.83` / `24.19` / `27.51` | **`78.29`** (pk **`79.72`**) | `L0:attn = 0.140 ms` (`QTile=4`), but NF4 4×4-row |
| **C1g** (L0 `16×128` NF4 GEMM) | `8531895` / `5076860` | `87.01` (pk **`89.73`**) | `31.80` / `24.30` / `28.05` | `78.01` (pk `79.59`) | `lmhead 10.56→3.14 ms` (`3.36×`), `sum 33.7→22.0 ms` |
| **C1h** (`kv_cap=4096` + `C1-review` fixes) | `b4230a1` / `5076860` | `87.41` (pk `89.18`) | `31.72` / `75.48` / `53.60` | — | `p=1700` repeat `24.3→75.5 tok/s` (`3.11×`!) |
| **C1i-1/2/2b** (`INT4Sym`+MSE-clip drafter) | `445b2c0` / `c6fa705` | `92.08` (pk `95.24`) | `32.25` / `78.27` / `55.26` | — | `backbone 18.06→11.46 ms`, `mlp 2.53→1.39 ms (1.82×)` |
| **C1i-3** (`SplitK=4` + `Dev` `per_kernel` JIT + Should-fix #3) | `a49de5e` / `1907551` | `111.04` (pk `113.43`) | `25.59` / `94.61` / `60.10` | — | `verify 116.4→94.1 ms`, `draft 23.67 (nf4) → 16.83 ms (i4s, −28.9%)`, `L0:mlp 0.998 ms`, `L0:attn 0.092 ms` |
| **C1k** (`L0Verify` command lists `M=2..16` + 7-arg `SplitK=4` L0) | `fbc6f10` / `b4f17b6` | `126.37` (pk `129.03`) | `25.98` / `101.11` / `63.36` | — | `verify(16) 94.1→76.5–84.4 ms`, `math 48.6`, `code 64.3`, `ru_free 23.6 tok/s`! |
| **C1m** (`BK=256` 128B-burst + unfused `mlp_gu` + SwiGLU) | `2397c6f` / `913e871` | `148.48` (pk `149.26`) | `27.06` / `116.92` / `71.99` | — | `52L micro 71.7→53.1 ms (1.35×)`, `mlp_gu 340.6 GB/s`, `verify(16) 76.9→60.1–68.5 ms`, `draft 16.0 ms`! |
| **C1m-2** (`dual qkv+attn_gate` + `M=2..4` eager fix) | `b745611` / `80c46bf` | `146.83` (pk `149.52`) | `27.15` / **`117.15`** / `72.15` | — | `M=2..4 eager 117.8→52.1 ms (2.26×)`, `-52` launches/verify, `draft 15.88 ms` |
| **C1l** (`Prompt Lookup + DFlash-2`, window 4096) | **`C1l`** / **`80c46bf`** | **`151.60`** (pk **`155.62`**) | `27.09` / `111.62` / `69.35` | — | `draft=0 ms` on 15/15 repeats (`226.6 tok/s` instant!); `math=67.06`, `code=46.10`, `ru_free=32.80`, `tmpl_r1=72.00 tok/s`! |

- **Live chat after `C1k` (`L0Verify`, `30,22` NF4, `int4sym`+MSE-clip, `reasoning_effort=low`, `T=0`, all `finish=stop`, `logs\c1k_off_err.log`):**
  - `math` (`102t`): `30.66` (`C1i-2b`) → `35.30` (`C1i-3`) → **`48.61 tok/s` (`2.10s`, `+58.5%`!)**
  - `code` (`215t`): `42.26` → `49.76` → **`64.32 tok/s` (`3.34s`, `+52.2%`!)**
  - `ru_free` (`247t`): `17.54` → `19.84` → **`23.55 tok/s` (`10.49s`, `+34.3%`!)**
  - `tmpl_r2` (`128t`): `80.32` → **`92.29 tok/s` (`1.39s`)**; `bench_real p=80`: **`126.37`** (pk **`129.03`**); `p=1700` r2: **`101.11 tok/s`**.
  - `verify(16)` (steady-state steps 183→186): **`76.5 ms/step`** (`draft=16.3 ms/step`, `total=92.8 ms/step`).
- **The next main lever (`C1m`):** `EsimdInt4SymGemm16x128FactoredKernel` currently reads weights at only **`~195 GB/s`** (`attn_gate 133`, `qkv 116`, `o_proj 142`, `mlp_down 158`, `mlp_gu 236 GB/s`), while the `M=1` GEMV reaches **`348 GB/s` (`38.4 ms`)**! Raising `16×128` to `~300+ GB/s` should bring `verify(16)` down from `76.5 ms → ~48 ms` (**`~190 tok/s` template, `~95 tok/s` code, `~35+ tok/s` Russian chat**).

- **An honest control of `C1i-3` on a single binary (`Dev` `per_kernel` JIT + `Aurex@1907551`, `30,22` NF4, `EAL=13.800`):** the `nf4` drafter **`106.31 tok/s`** (`p=1700` r2 `90.59`, `draft=23.67 ms`, `verify=93.79 ms`) vs **`int4sym`+MSE-clip `111.04 tok/s`** (peak **`113.43`**, `p=1700` r2 **`94.61`**, `draft=16.83 ms`, `verify=94.14 ms`) — a net contribution of `int4sym` of **`+4.4%` (`−6.84 ms/step`, `1.41×` faster draft)**. Note: the overall jump `verify 116.4→94.1 ms` includes both `SplitK=4` and rebuilding `build-aot` in `-Profile Dev` (`AOT=OFF, per_kernel` JIT, instead of the former `build-aot`) — we will re-check `Dev-AOT` `per_kernel` on the release profile. (The separate 7-arg `EsimdInt4SymGemm16x128FactoredKernel` and the 8-arg `...SplitKKernel` ruled out different dead-arg elimination in `icx-cl`.)

- **An honest duel of live chat (`445b2c0`, `30,22` NF4, `reasoning_effort=low`, `T=0`, `max_tokens=256`, all 3 answers `finish=stop`, identical `108/243/251` tok, `logs\live_{i4s,nf4}_*.log`):**
  - Arithmetic (`108t`): **`30.66`** (`int4sym`) vs `29.19 tok/s` (`nf4`) — `+5.0%`.
  - Python code (`243t`): **`42.26`** (`int4sym`) vs `39.65 tok/s` (`nf4`) — `+6.6%`.
  - PP vs TP, free-form Russian (`251t`): **`17.54`** (`int4sym`) vs `16.80 tok/s` (`nf4`) — `+4.4%` *(below `26 tok/s` without DF2!)*.
  - In total (3 prompts): `draft` **`3190 vs 4087 ms (−21.9%)`**, `EAL` **`3.648 vs 3.562 (+2.4%)`**, `pos_acc = [70.3%, 47.9%, 31.5%, 23.0%, 20.0%, 15.8%, ..., 1.8%]`.
  - **The key conclusion for real chat:** `verify B=16` costs `117.7 ms` (`3.0×` more expensive than `B=1` `38.4 ms`), while free-form Russian accepts only `~2.4` tokens → the next main lever after `C1i-3` (`SplitK=4`) is **adaptive `verify` / `confidence cut` (`rows=4..8` at low drafter confidence)** + `C2` batching!
- **A check against Gemini Notebook (`Intel DG2 / Arc A770 Optimization Docs`, Xe-HPG PRM):** on DG2/A770 there is **no pure-BF16 vector ALU** (*"Instructions with pure bfloat16 operands are not supported"*) — only mixed-mode through FP32 with `RNDZ`, `ExecSize<=8` and no broadcast; BF16 is native only in `dpas`/`dpasw`. This explains the failure of `pure_bf16` in micro-bench `v6` and the success of the scale-factored `INT4Sym` (`d3d4692`).
- **Tests (`b4230a1`):** `SessionTests`, `Dflash2E2ETests`, `PpTests` (virtual + `--real-pp`) — **PASS**.
- **Review and research:** `C:\aila\_research\reports\C1-review.md` (Should-fix #1, #2, #4 closed in `b4230a1`), `C:\aila\_research\reports\urakozz-intel-arc-notes.md`.

### The plan ahead (priority — the speed of real chat, not just the template)

1. **C1i — Move `Muse-Glimmer-1.5-30B-assistant` to `INT4Sym` (and finish pushing `verify` `M=16`):**
   - Right now `L0Prof`: `backbone = 18.06 ms` (`mlp = 2.53 ms/layer`) on the NF4 LUT; porting the drafter to scale-factored `INT4Sym` (`d3d4692`) should give the expected `~8–10 ms` (`−8..−10 ms/step` on **any** text).
   - For `verify`: `fact_b128_sk4` (`v7`: `attn_gate 0.152→0.108`, `qkv 0.154→0.141`, `mlp_down 0.461→0.438 ms`) + a fast fused reduce; remove the remaining Should-fix #3 from `C1-review.md` (cap `BeginAuxCapture(Muse)` at `sliding_window + block_size`).
2. **C2 — Batching `B=2..4..8` on `PP=2` + `SupportsPipelinePingPong`:**
   - Independent of the drafter's `EAL`; multiplies total throughput (on an A770 `M=4` is nearly free in weight terms).
3. **C3 — CLOSED (24.12, `bench_c3_allreduce.cpp`): NO-GO for naive WDDM `Execute+Sync` TP.**
   - PCIe topology: Socket 0 = GPU `0 (05:00)` + `1 (09:00)`, Socket 1 = GPU `2 (85:00)` + `3 (89:00)`; `zeDeviceCanAccessPeer = 0` on all 6 pairs.
   - `13.3 KB` host-pinned AllReduce (`p90`): pair `167–211 us` (`COPY_ENG`) / `186–223 us` (`COMPUTE`); `all4` `237 us` (`COPY_ENG`) / `254 us` (`COMPUTE`) — ×3–4.6 above the `55 us` threshold (`18–26 ms/tok` on sync alone).
   - Conclusion: focus on **`2×PP=2` + `C2` batching + `C1i`**. TP only as R&D via a persistent host-mapped spin-wait without `Execute+Sync`.
4. **Optional R&D (per `urakozz-intel-arc-notes.md`):** Hadamard `l0-int8` prefill (FWHT on the GPU at load time), a hybrid `DFlash-2 + Prompt Lookup`, and the remainder of `Phase A` (`A2b`, `A3c`, `A6b`).

*(Below is the archive snapshot of 24.12 with the Phase B results.)*

---

## Where we are (Phase B archive, 2026-12-24, orchestrator Antigravity)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` (the receiving branch for `fix/mg15-p0`) | after the merge of `1dbf93f`+STATE | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `5ffbe2d` | origin `savvadesogle/Aurex` — pushed |

The pair `Aila` (`fix/mg15-p0` → `feat/muse-glimmer-15`) ↔ `Aurex@5ffbe2d` — **always name both shas**: Aila is built from Aurex sources.

### Results of Phase B (24.12, `INT4Sym`, `PP=2 (0,1)`, `shared_ctx=1`, `-Runs 3`)

| stage | `26,26` Q8 `p=80` | `26,26` Q8 `p=1700` | `30,22` NF4 `p=80` | `30,22` NF4 `p=1700` | prefill / TTFT |
|---|---|---|---|---|---|
| Coddy baseline (`38c50f8`+A1+A2) | `24.07` | `22.08` | `25.18` | `23.08` | warmup `14.69s`, TTFT `p=1700` `17.15s` |
| **B3** (`22085f7`, `micro_chunk=512`) | — | — | — | — | TTFT `15.10s` (`26,26`) / `15.37s` (`30,22`) |
| **B1** (`d0464dc`, GQA-16 split-K) | `23.92` | `22.41` | `24.95` | `23.23` (`16K: 19.20→19.93`) | — |
| **B5** (`Aurex 024654e` / `Aila 5ceeb3c`) | — | — | `24.97` | `23.40` | warmup **`0.96s` (15.3×)**, TTFT **`2.10s` (7.2×)** / `2.31s` (6.7×) |
| **B2** (`372ff2f` + `ec7ddec`, L0 relay+argmax) | `24.72` | `23.12` | `25.79` | `24.11` | `send=0 recv=0 d2d=0` (`−0.94..−1.08 ms/tok`) |
| **B4-5** (`Aurex 5ffbe2d`, block_store Y) | `24.87` | `23.20` | `25.91` | `24.25` | `−0.15..−0.24 ms/tok` |
| **B4-1..4+S1** (`a96ca68`, L0 micro-opts) | **`24.96`** | **`23.34`** | **`26.02`** (peak `26.11`) | **`24.35`** | warmup **`0.91s` (16.1×)** |

- **Quality of `INT4Sym (0,1)` vs `BNB-NF4 (2,3)` (`--backend auto`, `compare_quality.py`, 192 tok):** `en_math` `23.95 vs 21.46 tok/s` (prefix `0.541`), `ru_tech` `23.75 vs 22.89`, `json_code` `24.26 vs 23.11`, `fact_en` `23.77 vs 22.59` — all 4 prompts are coherent, `INT4Sym` is faster by `+3.8..+11.6%` end-to-end. Log: `logs\bench\int4sym_vs_nf4_quality.json`.
- **Reviews:** `B1-review.md` (OK), `B2-review.md` (CHANGES REQUESTED → closed in `ec7ddec`), `B3-review.md` (OK), `B4-review.md` (PASS, M2 closed in `1dbf93f`), `B5-review.md` (PASS).
- **Additionally closed (1dbf93f):** `A3d` (`!is_standard_nf4_qmap_`), `A6c` (a `--lora` guard for `aila_int4sym` + `docs/MuseGlimmer_A770.md`), a strict `read_int_raw`, `B4 M2`.
- **Gemini Notebook (`Intel DG2 / Arc A770 Optimization Docs`, 138 sources):** added `sycl_ext_oneapi_matrix.asciidoc` rev 13 + the fresh oneAPI 2025–2026 docs (`C:\aila\_research\reports\dg2-oneapi-docs-update.md`).
- **Remaining in the backlog:** Phase A (`A2b`, `A3c`, `A6b`) and Phase C (`C1–C1f` DFlash-2 on PP=2, `C2` batching `B=2..4` / ping-pong, `C3` AllReduce micro-bench).

*(Below is the archive snapshot of 23.12.)*

---

## Where we are (updated 2026-12-23, orchestrator Coddy)

| repo | branch | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `32c47d4` | origin `savvadesogle/Aila` — pushed |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `35afafb` | origin `savvadesogle/Aurex` — pushed |

The pair `Aila@32c47d4 ↔ Aurex@35afafb` — **always name both shas**: Aila is built from Aurex sources
(`build.ps1 -AurexDir C:\aila\Aurex`), so "Aila is green" without the Aurex sha means nothing.

Coddy's working branches for this pass (created from `32c47d4`): `fix/mg15-p0` (correctness A1–A6),
`perf/mg15-b` (optimizations B1–B5). `feat/muse-glimmer-15` is the receiving branch and the user's PR branch.

Models: `T:\models\meta-models\Muse-Glimmer-1.5-30B` (BNB NF4, the base one),
`T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym` (21.04 GiB, converted on 23.12, `mean_rmse=0.000649`).

## Builds and tests

- Bench harness: `C:\aila\_research\mg15_pp\bench_real.ps1` (by default `build-server\AilaServer.exe` +
  `build-aot\AilaWorker.exe`, `--backend muse_glimmer_nf4`, `--pp-devices 0,1 --pp-split 26,26`, port 8080).
  Logs: `C:\aila\_research\mg15_pp\logs\bench\<name>_<ts>.json|log`.
- Building the server/worker: `pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT`
  and `pwsh -NoProfile -File tools\server\build.ps1` (see `AGENTS.md`).
- **B0 done (23.12, 20:15 UTC)**: `build-aot` and `build-server` were rebuilt from `38c50f8` / `Aurex@35afafb`
  on the `oneapi-2026.1-local` stack; `build_info.json` → `buildId = aila-0.4.2-abi1-38c50f8…`,
  `AilaServer.exe` expects exactly this worker identity. `build-w5-g5fix` (20:22 local) is older — do not rely on it.
  Logs: `_research\mg15_pp\logs\build_aot_baseline.log`, `build_server_baseline.log`.
- **Baseline tests are green** (`_research\mg15_pp\logs\baseline_tests.log`, 23.12 20:15 UTC):
  `AilaMuseGlimmerSessionTests.exe` → «Muse Glimmer 1.5 parity tests passed», exit 0;
  `AilaMuseGlimmerPpTests.exe` and `--real-pp` → «ALL MuseGlimmerPpTests CHECKS PASSED», exit 0.
  How to run it: `. _research\mg15_pp\env.ps1`, env `AILA_MUSEGLIMMER_TEST_MODEL=C:\aila\_research\mg15_fixture\bnb_nf4`,
  `AILA_MUSEGLIMMER_GOLDEN=C:\aila\_research\mg15_fixture\golden.json`, then the exe from `build-aot`; exit 77 = skip (pass).
  PP defaults to the virtual split `AILA_PP_DEVICES=0,0 AILA_ALLOW_VIRTUAL_PP=1 AILA_PP_SPLIT=4,4`; `--real-pp` runs on 2 GPUs.

## Measurements (last known, 23.12)

| model / split | prompt | tok/s | source |
|---|---|---|---|
| NF4, `26,26`, Q8 lm_head (Phase 2.1) | 80 | 23.29 | Neon's report (`_research\reviews\2026-12-23\neon-rev.md`) |
| NF4, `30,22`, NF4 lm_head, `shared_ctx=1` | 80 | 24.23 | ibid. |
| INT4Sym, `26,26`, Q8 lm_head | 80 / 1700 | 23.95 / 22.07 | `_research\mg15_pp\logs\bench\bench_p22_i4s_01_26_26_q8_20261223_215815.*` |
| INT4Sym, `30,22`, NF4 lm_head, `shared_ctx=1` | 80 | 25.03 | `..._30_22_nf4_sc_20261223_215943.*` |
| **Coddy baseline** INT4Sym, `26,26`, Q8 head (binaries `38c50f8`+A1+A2) | 80 / 1700 | **24.07 / 22.08** | `logs\bench\bench_coddy_base_i4s_26_26_q8_20261224_001441.json` |
| **Coddy baseline** INT4Sym, `30,22`, NF4 head + `shared_ctx` | 80 / 1700 | **25.18 / 23.08** | `logs\bench\bench_coddy_base_i4s_30_22_nf4_sc_20261224_001611.json` |

Conclusion: **INT4Sym as it stands gives ≈+3 %**, not +10–45 % — the lever is not here; the bulk of the ms lies in the GQA-16 SDPA,
the PP relay and prefill serialization (see BACKLOG, phase B).

Compare every phase B A/B against the **Coddy baseline** (24.12 00:14, worker identity `bbb0f8b0`); the earlier numbers
of the session matched it within noise. Bench order: `-PromptWords 80,1700 -GenTokens 128 -Context 8192
-Runs 3`, splits in sequence (`26,26` → `30,22`), do not benchmark while a build is running, and do not forget
to rebuild `build-server` after rebuilding `build-aot` (otherwise a handshake mismatch, `/health` 503).

## What was verified against the code (23.12, a cross-check of Antigravity's reports)

- **Confirmed**: `EngineLoad.cpp:139-141` (an early `return true` that bypasses the Muse dimension check
  `:205-219`), `:388/395` (Muse loads eagerly), `:439` (`!is_bitsandbytes_4bit()` → the dense path);
  `ServerConfig.cpp:314` (only `is_bitsandbytes_4bit()`, but only under `--backend auto`, `:2424`);
  `MuseGlimmerBnb4Backend.cpp:639` (the `layers.0.self_attn.q_proj.scales` probe), `:943-949` (a null deref
  of `*embed_weight_` in the tied fallback), `:1861` (`micro_chunk=0` at `count<=3072`), `:1926` (D2D of the logits),
  `:2087-2093` (`SupportsDecodeBatch` without PP and without INT4Sym), `.hpp:227` (ping-pong = false);
  `MuseGlimmerL0Decode.cpp:122` (a raw `aurex::Context*`), `:153` (a 5 s timeout), `:204`
  (`gemv_weight().valid()`), `:525-528` (4-byte D2H), `:543` (`ctx.synchronize()`);
  `MuseGlimmerL0Ops.cpp:49-77` (a global `static s_cache` + a race for `ze_kernel_handle_t`),
  `:427/466/547/574` (`sycl::pow`), `:652` (`% ring_rows`), `:2194/2213` (`sycl::exp`);
  `Context.hpp:743` (`synchronize()` = SYCL `q_` only, `ze_compute_queue()` is not drained);
  `Linear.cpp:99/104-106` (`gemv_weight_` is empty when `preprocessed=false`);
  Aurex `quant_int4_nf4.cpp:822-850` (`overaligned<64>/<16>` with no pointer check),
  `:2765` (`fast_ok` without alignment), `:2903-2904` (a hardcoded `<1>` in the F32-absmax fallback).
- **Outdated / not confirmed**: "the 4 guards on loading `aila_int4sym`" — two were closed by the coordinator's patch
  (`MuseGlimmerBnb4Backend.cpp:359`, `Model.cpp:2445-2447`), one only matters for `--backend auto`, one is not a blocker;
  "`load()` does not reset `runtime_hidden_capacity_`" — it does reset it (`:479-481`);
  "the scratch buffers swell to `micro_chunk`" — the calls pass scratch explicitly (`:1719`, `:1964`).
- **Confirmed by a pre-check (23.12, `_research\reports\precheck-tests-and-int4sym.md`)**: `CanUseL0DecodeStage`
  (`MuseGlimmerL0Decode.cpp:217-224`) requires **all 5 INT4Sym projections on every layer** — one bad
  projection turns off the L0 plan for the whole stage; there is no per-projection fallback at the gate (although `BuildL0DecodePlan`
  is written per-projection). The loader requires all 9 INT4Sym tensors per layer (`MuseGlimmerBnb4Backend.cpp:785-802`).
  Conclusion: an asymmetric `INT4Sym MLP + NF4 Attn` is impossible without changing the gate and the loader.
- **Not checked line by line**: `DFlash2L0Ops.cpp:33-38` (`KernelCacheKey` without `zdev`).

## Antigravity

The swarm board of the 23.12 session (coordinator `51cd6380…`, `neon-rev`, `carbon-rev`) — all three were listed
`RUNNING`, and the coordinator `gemini-helium-high` hit its quota (reset 21:56Z 23.12). **Before Coddy's pass
the swarm has to be stopped** — otherwise it may wake up and write into `C:\aila\Aila`. Its reports were extracted into
`C:\aila\_research\reviews\2026-12-23\` (Neon, Carbon, 3 research, swarm board) + the script
`C:\aila\_research\tools\extract_agy_reviews.py`. The old `C:\aila\_research\HANDOFF_STATE.md` is marked
SUPERSEDED (it describes HEAD `d2ec189`).

## Plans and reports (23–24.12)

- Patch plans (ready, read-only, implementable without a fresh design):
  `_research\plans\B1.md` (GQA-16 split), `B2.md` (the PP relay, 670 lines), `B3.md` (prefill: **B3.0**
  `prefillChunkSize=8192` → B3.1 `micro_chunk=512` → B3.2 Copy Engine), `B4.md` (micro-optimizations, 6 commits),
  `B5.md` (INT4Sym prefill via the `QuantKind` template), `A6b.md` (per-projection INT4Sym).
- Audits: `_research\reports\audit-dflash2.md` (4 TRUE / 3 PARTIAL / 1 FALSE on the DFlash-2 blockers),
  `audit-bench-harness.md` (the identity gate, the bench commands, the traps), `precheck-tests-and-int4sym.md`.
- Task reports: `_research\reports\A1.md` (+`A1-review.md`), `A2.md` (+`A2-review.md`), `A3-A4.md`, `A5.md`, `A6a.md`.
- Important audit conclusions: (1) the server cuts the prompt at `prefillChunkSize=512`, so `micro_chunk` is inert unless
  that limit is raised; (2) on the 30B the INT4Sym-GEMM gate reduces to `M%64==0`, i.e. the `M=72/164` and `M=16` tails
  take the 1.74-TFLOPS path; (3) `AilaServer` compares the worker identity strictly (by commit) — after rebuilding
  `build-aot` you must rebuild `build-server`, otherwise a handshake mismatch and `/health` 503.

## The next three steps

1. **A2** (a BF16 head turns L0Decode off) → **A3/A4** (alignment gate, `rows` dispatch) → **A5**
   (L0 hygiene) → **A6** (`aila_int4sym` + `--backend auto`; and decide along the way whether to relax the
   "5 projections" gate to per-projection) — one subagent per task, with a review and a commit per task.
   (A1 is closed: `7744025`, review OK.)
2. A performance baseline of `bench_real.ps1` on the two splits (INT4Sym and NF4) — every phase B A/B is counted from it.
3. **B1** (GQA-16 SDPA grouping) — the biggest gain of phase B.
