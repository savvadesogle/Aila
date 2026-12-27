# Muse Glimmer 1.5 — STATE

> **English version:** [STATE.en.md](STATE.en.md)

Канон «где мы». Обновляет **оркестратор** после каждого коммита/мержа. Задачи — в [BACKLOG.md](BACKLOG.md).
Правила: работать только внутри `C:\aila`; код и коммиты — по-английски, ответы — по-русски.

## Где мы (обновлено 2026-12-27, ветка `feat/muse-glimmer-15-pp3200` — **PP `3200+` взят на `pp8192` (`3260`) и `pp16384` (`3242`), `pp4096` `3036` = ~95 % (не заявляется)**, `EV4101=0`, `coherence PASSED`)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15-pp3200` | код `87e1b3d`, `34cc14b`, `9d7591d`, `7f9ff30`, `ba97229` + доки поверх (база `feat/muse-glimmer-15` @ `361388d`) | origin `savvadesogle/Aila` — запушено; голова ветки = docs-коммит поверх `ba97229` |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `c7ab242` (`C9-4b`) | origin — запушено |

- **Коммиты ветки `feat/muse-glimmer-15-pp3200`:**
  - **`87e1b3d`** `perf(muse): PP prefill pipeline for sub-micro-chunk steps, long-prompt tiers, 16K single-step`
  - **`34cc14b`** `perf(muse): only balance micro-chunks when the uniform tail is tiny`
  - **`9d7591d`** `perf(muse): software-pipeline the INT8 prefill attention tile feed (issue -> compute -> commit)`
  - **`7f9ff30`** `perf(muse): size the DFlash-2 context scratch to the sliding window` (коммит контекста драфтера одним проходом 2064 строки вместо 9×256, `TTFT` с драфтером `1.490 → 1.469 s`)
  - **`ba97229`** `fix(server): name a reasoning_effort level for Muse Glimmer (xhigh default spent small budgets on thinking)`
- **Что изменилось (код):**
  - `MuseGlimmerBnb4Backend.cpp`: шаг планировщика `<= micro_chunk` (`count >= 512`) тоже пайплинится — `micro_chunk = ((count+1)/2 + 63) & ~63`; авто-тиры `count < 1024 → 0; <= 3072 → 512; < 6144 → 768; else 1024`; even-chunk балансировка только при равномерном хвосте `< 128` строк (`34cc14b`); опциональный хвостовой чанк `AILA_MUSE_PP_TAIL_CHUNK` (дефолт `0` — выключен); строка-доказательство пайплайна на INFO: `[MuseGlimmer PP] Prefill pipeline: count=… micro_chunk=… chunks=… tail=… wire_i8=…`.
  - `InferenceProtocol.hpp` + `ServerConfig.cpp`: `kExtendedMaxPrefillChunkSize` `8192 → 16384`, `--prefill-chunk-size` `1..16384`, дефолт Muse+PP `16384` (`qwen4exp_nf4` остаётся `8192`, non-PP Muse `512`).
  - `MuseGlobalKvInt8.cpp` (`9d7591d`): `GlobalInt8PrefillXmxI8Dpas1BarKernel` (`RowsPerWg==8`) — software pipeline `issue → compute → commit`, 1 барьер/тайл без изменений, **numerics бит-в-бит** (greedy `96` токенов до/после), `attn_sdpa 0.0749 → 0.0704 ms/row`.
  - `tests/models/MuseGlimmerPpTests.cpp`: паритет хвостового чанка (`default`/`0`/`64`/`192`) vs serialized + паритет `count <= micro_chunk` (`1024` при `micro=1024` → `512+512`).
- **Замеры (llama-benchy, `2× Arc A770`, `INT4Sym` + `DFlash-2 assistant`, `run-bench.ps1`, 2 warmup / 1 run):**

| конфигурация | `pp4096` | `pp8192` | `pp16384` | `tg128` |
|---|---:|---:|---:|---|
| было: флаги harness `768` / `32,20` | 1828.68 | 1795.16 | 1614.71 | — |
| после код-фикса, те же старые флаги | 1862.04 | 1842.50 | 1710.40 | — |
| канон: `--prefill-chunk-size 16384 --pp-split 26,26`, micro auto | 3038.88 | 3254.63 | 3222.80 | 34.67 / 36.57 / 35.51 |
| + attention prefetch (`9d7591d`) | **3036.40 ± 4.29** | **3260.09 ± 2.80** | **3241.68 ± 7.42** | 36.16 / 35.72 / 45.82 |

  - **`pp4096` ≈ `3036 t/s` = ~95 % от `3200` — цель НЕ заявляется достигнутой**; `>= 3200` взято на `pp8192` / `pp16384` (и на «родной» точке `566104f`, 7K zero-override `3229–3252`).
  - `benchy`: `coherence PASSED`, `Event 4101` (TDR) = `0`, строк `400`/`error` нет; `DFlash-2` драфтер на TTFT не влияет (A/B 4K stream: с драфтером `1.625/1.593 s` vs `1.750/1.656 s`).
- **Тесты:** `AilaMuseGlimmerPpTests.exe` — **ALL CHECKS PASSED** (включая `--real-pp`); `AilaServerV4Tests.exe` — exit `0`; `AilaMuseGlimmerSessionTests.exe` — **exit `1`** с `Truncate accepted a rewind deeper than the retained sliding ring` — **pre-existing**: воспроизведено на чистом worktree базового коммита `361388d`, не от этой ветки.
- **Отчёты:** [`reports/pp3200-branch.md`](reports/pp3200-branch.md) (что сделано, замеры, свипы, отвергнутые направления, честный итог по цели `3200+`) и [`reports/antigravity-a770-review.md`](reports/antigravity-a770-review.md) (сверка работы Antigravity и навыка `/A770-Kernel-Optimization`).

## Где мы (обновлено 2026-12-26, оркестратор Antigravity — **C11-2b `DFlash-2` `ctx_kv` tail в `MusePrefixCache` (`64K` repeat TTFT `32.74s → 0.78s` / `41.9×`, decode `22.6 → 52.9–66.6 t/s` / `2.34–2.90×`!, `0.00 MiB` VRAM, `EV4101=0`)**, **C11-2**, **C12-2c v3/v4**, **C13-2**, **C13-1**!)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `C11-2b` поверх `f8e3b72` (`C11-2`), `7eff37a`, `3b289cd` (`C12-2c v3/v4`), `8c82961` (`C12-2c v2`), `0c6a803` (`C13-2`), `c1a5f61` (`C13-1`), `355e0b1` (`C12-2e`), `0804a7d` (`C12-2d`), `9cdf616` (`C12-2b`), `7390946` (`C12-2 v1`), `125b755` (`C11-3b`), `3b633b0` (`C10-2`) | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `c7ab242` (`C9-4b` `SK_MIN_K=16384`, поверх `e9a40f4`, `f8f07aa`) | origin `savvadesogle/Aurex` — запушено |

- **Сессия 26.12:**
  - **`C11-2b` (`DFlash2DraftModel.{hpp,cpp}`, `DFlash2Runtime.{hpp,cpp}`, `MusePrefixCache.{hpp,cpp}`, `MuseGlimmerBnb4Backend.{hpp,cpp}`, `Model.cpp`):** экспорт/импорт выровненного по `alignedEnd = (len & ~63)` хвоста `DFlash-2` `ctx_kv` (`sw=2048`, `40.0 MiB/ноду` Host RAM, callback под `mu_` без копирования и без лишнего `SaveSnapshot`), восстановление `lookup_tokens`, `activeTokenCount` в `BeginAuxCapture`/`CommitAuxCapture`, сохранение чекпоинта после `CommitAuxCapture`. `PpTests --real-pp` PASS. **`c112b_kvqsa_df2.json` (`26,26`, `(0,1)`, `--reuse-sessions 0`, `KVQSA + DFlash-2 Q5`, `23/23 df2=1`, `6/6 NIAH=True`, `utf8=0`, `EV4101=0`):**
    - **`30K (27,834t)`:** cold `11.710s / 56.44 t/s` → warm diff-q **`0.788s (14.9×) / 66.56 t/s (2.90× vs C11-2 22.94)`**, warm repeat **`0.762s (15.4×) / 56.72 t/s (2.47×)`** (`677.6 MiB` Host RAM, 4 ноды).
    - **`64K (59,843t)`:** cold `32.743s / 45.05 t/s` → warm diff-q **`3.095s (10.6×) / 54.04 t/s (2.40× vs 22.52)`**, warm repeat **`0.782s (41.9×!) / 52.89 t/s (2.34× vs 22.60)`** (`+1,386.7 MiB` на 8 нод, `q2` добавил `136.7 MiB`).
  - **`C11-2` (`f8e3b72`, `MusePrefixCache.{hpp,cpp}`, `MuseGlimmerBnb4Backend.{hpp,cpp}`, `Model.cpp`, `CMakeLists.txt`, opt-in `AILA_MUSE_PREFIX_CACHE=0`, `AILA_MUSE_PREFIX_CACHE_MB=4096`):** цепочечный `64t`-блочный Host-RAM Radix Prefix Cache (`0.00 MiB` доп. VRAM, глобальные INT8 KV дельты + sliding ring `2048t` + `KVQSA` `k_blk`/`k_raw_ring`, сохранение на каждом чанке префилла `8192t` + финале, LRU-вытеснение листьев, thread-safe `VerifyChain` под `mu_`). **`c112_v2_kvqsa_df2.json`:** `30K` `11.747→0.832–0.921s (12.8–14.1×)`, `64K` `32.769→3.022s (10.8×)` diff-q / `0.946s (34.6×)` repeat (`dec 22.6 t/s` до `C11-2b`).
  - **`C12-2c v3/v4` (`MuseKvqsa13Global.{hpp,cpp}`, `MuseGlimmerBnb4Backend.cpp`, opt-in `AILA_MUSE_KVQSA_PREFILL=0`, `MIN_POS=16384`):** sparse `KVQSA` prefill (`sub=64` строк, `2×2 vec8 Q` + `128`-WG `score_hist` + параллельный `compact` + ESIMD `dp4a`, `O(1)` ключей на строку) + **`~2 MiB` VRAM gather-буфер** при `HOST_KV=1` (убирает `[0..end_pos)` staging-DMA на `>= 16K`, `host_kv_stage_ <= 33 MiB` даже на `1M`!). **`0` spill, `EV4101=0`, `utf8=0`, `NIAH=True`:**
    - **VRAM (`c122cv3_sprefill_240k.json`, `3/3 NIAH=True`):** `64K` **`32.456s` (`1,843 t/s`, `dec 86.51 t/s`)** | **`120K` `66.337s` (`1,701 t/s`, `1.29×` к dense `85.3s`)** | **`240K` `145.947s` (`1,552 t/s`, `1.93×` к dense `282.2s`!, `dec 44.04 t/s`)**.
    - **`HOST_KV=1` на `--context 1048576` (`1M`!, `0.00 MiB` global KV VRAM, `host=3168+3696 MiB`, `33+2 MiB` stage/gather):**
      - v3 (без gather, `c122cv3_hostkv_400k.json`): `240K` TTFT `246.921s` (`dec 46.74`, `NIAH=True`); `400K (378K)` `verify 88.34 ms` (`+4.28 ms` от `240K`!), коллизия гистограммы на `10,500` одинаковых предложениях (`[473]`, `NIAH=False`).
      - **v4 (с `~2 MiB` gather, `c122cv4_hostkv_1m_240k.json`):** **`240K` TTFT `153.941s` (`1,471.6 t/s`, `1.96×` к `301.2s`, `+5.5%` к VRAM `145.9s`!)**, `verify` **`82.20 ms`**, **`dec 47.30 t/s` (`3.26×` к dense no-DF2 `14.51`!)**, **`NIAH=True`**, `pos_acc` совпал побитово с v3.
  - **`C12-2c` (`MuseGlimmerBnb4Backend.{hpp,cpp}`, `SessionMemory.hpp`, opt-in `AILA_MUSE_GLOBAL_KV_HOST=0`):** выгрузка 13 global INT8 KV в pinned Host RAM (`Tensor::allocate_host`, учёт `hostBytes`) + общий лениво-растущий per-GPU VRAM prefill-stage (`33 MiB @ 64K` → `132 MiB @ 256K` на все слои и сессии сразу!). `PpTests --real-pp` PASS. **`EV4101=0`, `utf8=0`, `NIAH=True` 3/3:**
    - `64K` без stage (v1): TTFT `99.711s`, `verify 76.91 ms`, `dec 72.78 t/s`.
    - **`64K` с `33 MiB` stage (`c122c_v2_hostkv_64k.json`):** TTFT **`33.202s` (`3.00×` к v1, `+1.27s / +4.0%` к VRAM)**, `verify` **`76.73 ms` (`+3.34 ms`)**, `dec` **`73.88 t/s` (`−3.9%`)**.
    - **`--context 1048576` (`1M`!!, `host=3168+3696 MiB`, VRAM global KV=`0.00 MiB`, `ring=80+76 MiB`, `c122c_v2_1m_240k.json`):** `120K` TTFT **`91.434s` (`+6.3%`)**, `verify` **`78.90 ms` (`+5.1%`)**, `dec` **`46.09 t/s`**; **`240K`** TTFT **`301.197s` (`+5.6%`)**, `verify` **`84.06 ms` (`+5.1%`)**, `dec` **`36.89 t/s`**, `NIAH=True`.
  - **`C13-2` (`MuseKvqsa13Global.cpp`):** `kvqsa_v_proj_qk_4x1` (`4×` меньше чтений `wqk`, `0` spill) + `kvqsa_v_score_hist` (`s_q` `≤16 KB` в SLM, сетка `32→128` WGs = `64/64` HW threads, 100% точная математика). **`c132_kvqsa_df2_240k.json` (`26,26`, `(0,1)`, `EV4101=0`, `utf8=0`, `3/3 NIAH=True`, `pos_acc` совпал побитово с `C12-2d`):**
    - `64K (59,831t)`: TTFT **`31.930s`**, `verify(16)` `74.54→` **`73.39 ms/step`** *(vs dense `99.09 ms`, `−25.9%`)*, `dec` **`76.88 t/s`**.
    - `120K (112,859t)`: TTFT **`85.975s`**, `verify(16)` `78.90→` **`75.06 ms/step`** *(vs dense `118.36 ms`, `−36.6%`)*, `dec` **`55.23 t/s` (`2.45×` к dense `22.57`)**.
    - **`240K (226,547t)`**: TTFT **`285.336s`** (`+1.1%` к dense), `verify(16)` `83.42→` **`79.95 ms/step`** *(рост `64K→240K` всего **`+6.56 ms`** = **`+0.039 ms/1K`**!)*, **`dec 40.19 t/s` (`2.77×` к dense no-DF2 `14.51`!!)**.
  - **`C13-1` (`MusePrefillAttnXmx.cpp`, `MuseGlimmerL0Ops.{hpp,cpp}`, default `AILA_MUSE_VERIFY_SLIDING_XMX=1`):** `MuseAttnVerifyGqa16Xmx4RowStage1CtrlKernel` (`xmx::dpas<8,8,float>` BF16, `4` строки × `8` Q-голов на WG, `12 KB` SLM, `SplitK=16`, `grf_size<256>`, `0` spill/priv, `EV4101=0`). **A/B (`26,26`, `(0,1)`):**
    - **`64K KVQSA + DFlash-2 Q5`** (`c131_xmx{0,1}_64k.json`, `c131_xmx1_prof200`): `L0:attn` `0.158→` **`0.120 ms (−24.1%)`**, `L0:o` `0.140→` **`0.100 ms (−28.6%, L2-бонус!)`**, `Stage 0 bb` `35.822→` **`34.255 ms (−1.57 ms)`**, `Stage 1 bb+head` `34.937+2.231=37.169 ms`; `verify(16)` `77.69→` **`74.54 ms/step (−3.15 ms)`**, `dec` `73.84→` **`80.79 t/s (+9.4%)`**, `NIAH=True`.
    - **Живой чат** (`live_c131_chat_xmx{0,1}.json`): `math` `60.43→` **`70.21 (+16.2%)`**, `code` `41.89→` **`47.92 (+14.4%)`**, `ru_free` `32.08→` **`36.96 (+15.2%)`**, `tmpl_r1` `63.94→` **`74.17 (+16.0%)`**, `tmpl_r2` `69.20→` **`82.47 (+19.2%)`**; `verify(16)` `66.13→` **`63.88 ms/step (−2.25 ms)`**, `EAL` `3.798→4.188`.
    - **Качество `eval_quality_suite.py --configs all_i8_g16 --max-tokens 1536`** (`quality_c131_xmx1.json`): **6/6 PASS**, `UTF8=0`, `EV4101=0`, Jaccard vs `C6-3 v6`: `needle_en 0.990`, `needle_ru 0.932`, `json_strict 0.911`, `summary_en 0.787`, `math_exact 0.694`, `code_unit 0.604 (6/6 stop)`.
    - **`120K + 240K` полный стек `C12-2d/e + C13-1`** (`c131_kvqsa_df2_240k.json`, `26,26`, `(0,1)`, `context=262144`, `EV4101=0`, `utf8=0`, `2/2 NIAH=True`): `120K (112,859t)` TTFT **`86.110s`** (`1,311 t/s`), `verify(16)` **`78.90 ms/step`** *(vs dense `118.36 ms`, `−33.3%`)*, `dec` **`45.99 t/s`** (`94t stop`); **`240K (226,547t)`** TTFT **`285.306s`** (`794 t/s`, `+3.1s / +1.1%` к dense `282.2s`), `verify(16)` **`83.42 ms/step`** *(всего `+8.88 ms` от `64K` до `240K`!)*, **`dec 34.67 t/s`** (`2.39×` к dense no-DF2 `14.51 t/s`, `EAL=3.60`). KV-пул `256K`: `872 + 1000 MiB = 1.83 GiB`.
  - **`C12-2e` (`MuseKvqsa13Global.cpp` `PrefillKeys`):** `2×2 vec8` тайловый `proj_k` (`WG=8 SGs=128`, `0` spill, `EV4101=0`, `utf8=0`, `NIAH=True`, `c122e_v2_kvqsa_128k.json`): `64K` TTFT `33.528→` **`31.913s (−1.615s, +0.208s к dense 31.705s!)`**, `dec 74.05 t/s`; `120K` TTFT `88.302→` **`85.789s (−2.513s, +0.441s к dense 85.348s!)`**, `dec 48.09 t/s`. *(Убрано 85–89% оверхеда prefill; `4×4` давал `86` спиллов и откачен.)*
  - **`C12-2d` + `C11-5` (`MuseKvqsa13Global.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`):** встроил `KVQSA-13Global` в `L0VerifyPlan` (`rows 1..16`, 5 новых многострочных L0-ядер + переиспользование `kvqsa_compact` / `append_muse_gi8_stage2_l0`, `0` spill/priv, `rollback` безопасен внутри `recent_pages=4`), расширил `L0VerifyPlan::kMaxSlots = 4 → 16`. `PpTests --real-pp` PASS. **A/B `DFlash-2 Q5 + INT4Sym lm_head` (`26,26`, `(0,1)`, `EV4101=0`, `utf8=0`, `NIAH=True`, `c122d_df2_{dense,kvqsa}_128k.json`):**
    - `64K (59,831t)`: dense `52.41 t/s` (`verify(16) 99.09 ms`) → **`KVQSA 71.67–73.45 t/s (+36.7..+40.1%)`** (`verify(16) 79.47 ms`, `−19.6 ms`, `−19.8%`, `L0Prof bb=35.854 ms`, `attn_ring=0.158 ms`).
    - `120K (112,859t)`: dense `22.57 t/s` (`verify(16) 118.36 ms`) → **`KVQSA 51.44 t/s (2.28×!)`** (`verify(16) 81.66 ms`, `−36.7 ms`, **`−31.0%`**; рост `64K→120K` всего **`+2.19 ms/step`** vs `+19.27 ms` у dense!).
    - *Находка для `C12-2e`:* в `PrefillKeys` шаг `proj_k` идёт скалярным strided-by-16 циклом (`+1.8s` на `64K`, `+3.0s` на `120K`).
  - **`C12-2b` (`MuseKvqsa13Global.{hpp,cpp}`, `MuseGlobalKvInt8.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`, opt-in `AILA_MUSE_KVQSA_MODEL`):** встроил `KVQSA-13Global` (`48.8+56.9=105.7 MiB`) внутрь `L0DecodePlan` (6 граф-безопасных L0-ядер, `0` spill, Split-K=16 ESIMD `dp4a` без барьеров/SLM, параллельный compact + авто-сброс `hist`). `PpTests --real-pp` PASS. **`c122b_kvqsa_{128k,240k}.json` (`26,26`, `(0,1)`, `EV4101=0`, `utf8=0`, `5/5 NIAH=True`):**
    - `16K`: **`22.15 t/s`** (`2.02×` к v1) · `32K`: **`22.10 t/s`** (`2.15×`) · `64K`: **`21.82 t/s`** (`2.37×`, `> dense 21.66`) · **`120K`: `21.12 t/s` (`+15.5%` к dense `18.29`)** · **`240K`: `20.26 t/s` (`+39.6%` к dense `14.51`!!)** (`+4.3 ms/tok` на `+212K` контекста!).
  - **`C11-3` + `C11-3b` (`125b755`, плотный `INT8` global KV `32K–240K` + `st/uc` unroll):**
    - **`240K` (`226,547t`, `c113b_256k.json`, `26,26`, `(0,1)`, `EV4101=0`):** TTFT **`282.204s (802.8 t/s)`**, decode **`14.51 t/s`**, **`NIAH=True`**, `utf8=0`! KV-пул `256K`: **`872 + 1000 MiB = 1.83 GiB`**! `120K (112,859t)`: TTFT `85.342→` **`84.436s (1,336.6 t/s)`**, decode **`18.29 t/s`**, **`NIAH=True`**.
    - Без правок кода (`c113_128k.json`, `26,26`, `(0,1)`, `EV4101=0`): `32K (29,677t)` **`11.600s (2,558 t/s) / dec 22.44 t/s / NIAH=True`**, `64K (59,831t)` **`31.051s (1,927 t/s) / dec 20.62 t/s / NIAH=True`**, **`120K (112,859t)` `85.342s (1,322 t/s) / dec 18.06 t/s / NIAH=True`**, `utf8=0`. KV-пул `128K`: **`476 + 538 MiB = 1.01 GiB`** суммарно (влезут даже `256K` и `512K`).
    - `C11-3b` (`MuseGlobalKvInt8.cpp`, `AILA_MUSE_I8_DPAS_STREAM=2` default: `st/ca` на `<16K` и 39 sliding-слоях, `st/uc` на `>=16K` global, развёрнутый `tile_valid==32`): `VerifyProf 64K attn_sdpa 243.15→` **`239.03 ms`** (`pos=58368: 237.02 ms`, `sum 365.53→360.68 ms`); чистый A/B (`c113b_nolazy_sm2.json` vs `c113b_sm0.json`, `EV4101=0`): `7K 2.422→` **`2.351s (+3.0%)`**, `14K 4.752→` **`4.617s (+2.9%)`**, `32K 11.783→` **`11.519s (+2.3%)`**, `64K 32.458→` **`31.008s (+4.7%)`**. *(NO-GO: `kWg=64`+`grf_size<256>` ловит TDR; `if (beat)` в `1BAR` дал `+18.5 ms` регресс из-за слома SWSB.)*
  - **Исследование `Zero Engine` + `basalt` + `inferzero` + `b70-optimization-lab` (Gemini Notebook `2b57d6e3-fe8d-4eaa-baf6-80ca53d4032b`):**
    - **`Zero Engine`** (`920 t/s` 32s, `211.2 t/s` 1s, `2.23M KV` на `1× B70`) — **закрытый** движок **`u/Minute_Laugh8065`** (`r/IntelArc/comments/1ytmqmp`).
    - **`basalt` raw-logits selector fix** проверен (`AILA_DFLASH2_RAW_LOGITS`): `live_rawlog_{0,1}.json` дали идентичный `EAL=3.739` (`514` шагов, `1408` принято) — наш `DFlash2DraftModel.cpp` уже читал speculators без `output_multiplier/softcap`! Флаг откачен.
    - **Следующие кандидаты (в плане):** `ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING` (`inferzero` `+5.3–5.9%` gen), `top-65K` draft vocab (`inferzero`), **`C12-2` `KVQSA-13Global`** (переиспользуем готовые `QsaIndexerOps.hpp` + `QsaKvStreamOps.hpp`!), `C11-5` (`kMaxSlots 4→16`), `C12-3` (`QAT-g256`, `14.39 GB`).
  - **`C10-2` (`3b633b0`, `SpecStage0` на уверенных `Prompt Lookup` стриках, `AILA_MUSE_LOOKUP_SPEC_S0=1` default):** добавлены `lookup_full_streak`/однослотовый буфер `spec_s0_*` в `DFlash2DraftModel.hpp`, перекрытие Stage 1 `verify(cur_slot)` + Stage 0 `next_ids(1-cur_slot)` в `DFlash2Runtime.cpp`, `PipelineTailLength()` в `Model.cpp` (`ContextLength`/`ForwardWindow`), и **`InterGpuTransport::DiscardSlot`** (освобождает `Ready → Empty` на промахе `hit=false`, закрыв дедлок `HostPinnedTransport`). `PpTests --real-pp` PASS. A/B `32,20`, `(0,1)` (`c102_ab_3220.json`, `PARITY=True`, `0 UTF-8`, `0 Event 4101`): **`verbatim 512t` `138.47→171.76 tok/s (1.240×, +24.0%)`** (`streak` до `10`, 3 чистых miss-отката, ~37 ms/16t = ~432 t/s мгновенной), **`ru_free 512t` `33.86→34.31 tok/s (1.013×)`**.
  - **`C11-4` (`3a6dbb9`, `AILA_MUSE_RING_MULT` `2/4/8`, default `2`):** `PpTests --real-pp` PASS (`mult=2/4`); 30B `mult=4` (`c114_mult4_err.log`, `Event4101=0`): `ring=160/152 MiB`, rewind `7,753→1,749` (`6,004t`) за `0.482s` (`5.2×` быстрее re-prefill).
  - **`C12-4` (`b9e1f75`, opt-in `AILA_MUSE_WIRE_I8=0` + `AILA_MUSE_PP_EVEN_CHUNK=1`):** Domain I `vec8` sym INT8 + `f32` row scale в `ForwardPrefillPipelinedHead`. `PpTests --real-pp` (`WIRE_I8=0`) PASS (`WIRE_I8=1`: `max_abs_diff=0.065430`). A/B `26,26`, `0,1` (`c124_even_wire_ab.json`, `0 Event 4101`): `even_e1_w0` `7K 2.549s (3,055) / 14K 5.095s (3,025) / 30K 13.320s (2,480 t/s)`; `wire_e1_w1` **`7K 2.534s (3,074, +0.6%) / 14K 5.046s (3,055, +1.0%) / 30K 13.236s (2,496, +0.6%)`**. Проверка качества `eval_quality_suite.py --configs all_i8_g16 --max-tokens 1536` (`quality_c124_wire_i8.json`, `0 UTF-8`, `0 Event 4101`): **5/6 PASS** (`math_exact FAIL`: `10:24:False`, `154.8:False`) → оставлен **opt-in `0`**.
  - **`C12-3` зонд `oneDNN 3.11.4 s8×s4 g64 vs g128 vs g256`** (`probe_c123_g256.cpp`, `level_zero:0`, `Event4101=0`): `mlp_gu M=768` `2.183→2.090→` **`1.981 ms (206.1 TOP/s, −9.3%)`**; `M=1024` `2.948→2.823→` **`2.650 ms (205.4 TOP/s, −10.1%)`**; `mlp_down M=768/1024` `1.324/1.873→` **`1.268/1.779 ms (−4.2%/−5.0%)`**; `pgrp mlp_gu M=1024` `3.738→` **`2.932 ms (−21.6%, +27.5% TOP/s)`**. *(Полный A/B ждёт скачивания `QAT-g256`, 14.39 GB — заодно родная база для `DBlaze-P8`!)*
  - **`C12-1` (`64cf7db`, `DBlaze-P8` vs stock `assistant`):** скачаны и проверены SHA256 `DBlaze-P8` (`4/4` OK) и `KVQSA-13Global` (`5/5` OK, `211.3 MB`, 65 F32 тензоров, `block_size=4`, `topk=512`) в `T:\models\meta-models\`. На `INT4Sym g64` (`Q5/int4sym-all`, `26,26`, `0,1`, `0 UTF-8`, `0 Event 4101`): `DBlaze-P8` выиграл **`math 64.46→71.33 (+10.7%)`** и **`ru_free 33.81→36.54 (+8.1%)`**, но уступил на `code 44.48→41.55` и `tmpl_r1/r2 71.24/70.82→53.60/66.02` (`EAL 3.744 vs 3.798`, `draft 10.273 vs 10.277 ms`).
  - **`C10-1` + `C10-1b` (`64cf7db`, `d35a4e5`, `PP=2 PipelineSpecPingPong` для Muse + DFlash-2):** `exact=True` **12/12, `0 UTF-8`, `0 Event 4101`**. `32,20` (`s0=35.65 / s1=36.71 / skew=0.01 / beat=37.54 ms`): `math2` **`177.39 t/s (1.78×, +65.9% vs OFF)`**, `code2` **`80.00 (1.90×, +65.3%)`**, `ru2` **`63.06 (1.90×, +89.2%)`**, `tmpl2` **`134.89 (1.80×, +78.2%)`**! (`26,26`: `1.60–1.64×`, `30,22`: `1.74–1.81×`; лог `c101b_fixed_sweep.json`.)
  - **Изучение `b-line` / `nanowire.sh` / `xe-serve PR #493/#492/#480`:** `patch_bline_qat_esimd.py` — строго Xe2 (`load_2d` + native `s4` DPAS). `attn_gate` у нас уже сфьюжен внутри prefill attention. `UR_L0_USE_COPY_ENGINE=1` уже выставлен в `EnvUtils.hpp:206`. На будущее: `C11-3`/`C12-2` (`128K–256K` dense `INT8` + opt-in `KVQSA-13Global` + host-RAM global KV), `C11-2` (Radix/Prefix Cache 64t), `C11-5` (`L0VerifyPlan::kMaxSlots 4→16`).
  - **Известный хвост (не от C10/C12):** в `SessionTests` падает проверка `deepRewindRefused` из `C9-3b` (`Model.cpp:990` перехватывает `>2048` и делает `Truncate(0)`).

---

## Где мы (архив C9, обновлено 2026-12-25, оркестратор Antigravity — **Фаза C9 закрыта** (`C9-1..C9-5`, `C9-3b`): `7K` **`3,209 t/s`**, `14K` **`3,064 t/s`**, `30K` **`2,582 t/s`**, **`2× A770 B=32` = `411.75 tok/s`**, `B=16` `236.47 tok/s` (`SK=4`), **`DFlash-2 Q5` `math 82.24 / ru_free 38.96`**, `0 UTF-8`, `0 Event 4101`!)

- **`C9-3` `PP=2 PipelinePingPong` (`AILA_MUSE_PP_PINGPONG=1` default) + `--sessions 32` (`InferenceProtocol.hpp`, `ServerConfig.cpp`, `Model.cpp`, `MuseGlimmerBnb4Backend.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`):**
  - Включены `SupportsPipelinePingPong()` / `ForwardDecodeStage0()` / `ForwardDecodeStageTail()` (микробатчи `B/2 + B/2`, `hostTokenIds` без лишнего D2H, `ops::argmax` на GPU 1 без `6.4 MB` D2D logits copy).
  - Лимит `--sessions` / `kExtendedMaxSessions` поднят `16 → 32` (`--decode-batch-size` остаётся `1..16`, `Scheduler` уже держит `2 × maxDecodeBatchSize = 32` → `16+16` одновременно на 2 GPU!).
  - **`2× A770 (0,1)`, `26,26`, `int4sym lm_head` (`c93_pp_b32_i4head_2626.json`, `6/6` exact `sample0`/`sample1` match, `bad_utf8=0`, `0 Event 4101`):**
    - `short`: `B=1` `25.74` | `B=2` **`46.72 (+34.8%)`** | `B=4` `66.74` | `B=8` `126.48` | `B=16` **`234.57 (+4.9%)`** | **`B=32` `411.75 tok/s` (`9.95s` wall, `16.00×` к `B=1`, `+19.5%` быстрее `1× B70 344.65`!)**.
    - `2K` (`2,362` tok/req, w/ prefill): `B=1` `21.11` | `B=2` **`39.43 (+35.8%)`** | `B=4` `50.87` | `B=8` `84.99` | `B=16` `131.92` | **`B=32` `175.94 tok/s`** (`75,578` prompt + `4,096` gen tok за `23.28s`).
- **`C9-4` Профиль `verify(16)` + `BK=256 SplitK` (`MuseGlimmerL0Decode.cpp`, `Aurex/src/kernels/quant_nf4_gemm.cpp`):**
  - A/B `DFlash-2 Q5 + INT4Sym lm_head` (`26,26`, `0,1`, `0 Event 4101`): `INT8 dp4a` **быстрее `BF16` KV** и на живом чате (`c94_df2_i8_2626` vs `c94_df2_bf16_2626`): `math 82.24 vs 61.10`, `code 44.30 vs 43.86`, `ru_free 38.96 vs 34.66`, `verify(16) 62.78 vs 63.41 ms`, `EAL 3.977 vs 3.714`.
  - Точный профиль `AILA_MUSE_VERIFY_L0_PROF=1` (`c94_b256_sk1_samebin_err.log`, `26,26`, `rows=16`): `Stage 0 bb=28.404 ms`, `Stage 1 bb=28.352 + head=2.235 = 30.587 ms` → **GPU `58.992 ms`** (из `62.49 ms` wall; `~3.50 ms` = PP `Send/Recv` + `argmax`). По слою (L0): `mlp_gu 0.482`, `mlp_down 0.325`, `qkv_gate 0.185`, `o_proj 0.100`, `attn 0.041`, `norms 0.035`, `prep 0.013 ms`.
  - Отбраковано: `EsimdInt4SymGemm16x256TripleKernel` (`Q+K+V` в `DFlash-2 draft`): нейтрально (`10.285→10.300 ms`), откачено.
  - Opt-in **`EsimdInt4SymGemm16x256SplitKKernel<2/4>`** (`Aurex e9a40f4`, `AILA_I4_16X256_SK=4`, `default=1`): **`mlp_down 0.325→0.297 ms (−8.6%)`**, **`o_proj 0.100→0.092 ms (−8.0%)`**, **GPU `verify(16) 58.992→57.747 ms (−1.25 ms)`**, wall `62.49→62.03 ms` (`SK=2`: `59.899 ms`). Оставлено opt-in (из-за `+0.013 ms` на `mlp_gu` от L2-конкуренции за `splitk_part_scratch` и дрейфа `EAL 3.99→3.78` на `<think>`); кандидат на `K>=16384` + отдельный буфер.
  - **`C9-4b` (`Aurex c7ab242`, `MuseGlimmerL0Decode.cpp`):** выделенный `splitk_down_scratch` в `L0VerifyPlan` и `L0BatchPlan` + `AILA_I4_16X256_SK_MIN_K=16384`. `mlp_gu` остался чисто **`0.482 ms`**, `mlp_down 0.325→0.312 ms (−4.0%)` (`c94b_sk4_dn_2626`); `L0Batch`: `B=16 232.52→` **`236.47 tok/s (+1.7%)`**, `B=32 405.78→` **`409.14 tok/s (+0.8%)`** (`c94b_b32_sk{1,4}.json`, `0 Event 4101`).
  - **`C9-5` (`MuseGlobalKvInt8.cpp`):** `GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel` (`AILA_MUSE_I8_DPAS_1BAR=3`, `33 KB` SLM, 1 барьер/64 ключа): `7K 3,209.2→3,231.0 (+0.7%)`, `14K 3,063.6→3,062.9`, `30K 2,582.0→2,558.0 (−0.9%)` (`c95_1bar_ab.json`) — оставлен дефолт **`1BAR=2` (`32-key`)**. Качество `W4A8=1` vs `3` (`c95_w4a8_quality.json`, `max_tokens=1536`, `0 UTF-8`, `0 Event 4101`): оба **5/6 формально** (`code_unit 6/6`, `json_strict ok`, `needle_en 0.987`, `needle_ru 0.995`, `summary_en 4/4`; `math_exact` `154.8:True`, `fin=length`) → **`W4A8=1` остаётся дефолтом** как более быстрый.
  - **`C9-3b` (`Model.cpp:990`):** перехват `std::invalid_argument` на глубоком `Truncate` (>2048) для `MuseGlimmerBnb4Backend` → `Truncate(*cache, 0)`. Проверено `c93b_verify.json` (`2k 4722t → 4k 9472t` HTTP 200, `bad_utf8=0`, `0 Event 4101`).
  - **Разбор утилизации `38% / 58%` (Task Manager, `B=1` + `DFlash-2`):** Stage 0 `[0,26)` = `27.8 / 73.4 = 37.9%`, Stage 1 `[26,52) + lm_head + draft` = `41.3 / 73.4 = 56.3%` (последовательный бабл `PP=2`; при `B=32` Ping-Pong обе карты работают одновременно). Следующие фазы **`C10`** (`SpecPingPong` / `Lookup SpecStage0` / `13L pre-verify`) и **`C11`** (использование свободной VRAM `5–7 GiB/GPU`: `P/D disagg`, `Radix Prefix Cache`, `128K–256K`, rewind `4×w`) записаны в `BACKLOG.md`.

- **Бинари и тестовые артефакты (25.12):**
  - `build-aot/AilaWorker.exe`, `AilaMuseGlimmerSessionTests.exe`, `AilaMuseGlimmerPpTests.exe` и `build-server/AilaServer.exe` собраны от `c2ab495` / `c7ab242` (`build-server` `buildId = aila-0.4.2-abi1-07e1475f3d270d8d9530891ddd47dca7b10ebd65`; при следующей пересборке `build-aot` обязательно пересинхронизировать `AILA_WORKER_BUILD_ID`).
  - **Критический факт по `oneAPI 2026.1.1` ESIMD (`test_dp4a.cpp` на `level_zero:0`):** `esimd::dp4a<int32_t>(acc, src1, src2) = acc + dot4(src1, src2)` (а **не** `(src0, src1, acc)` — подтверждено: `dp4a(a,b,100)=67307185`, `dp4a(100,a,b)=170`, `dp4a(0,a,b)=70`).
  - **L0 dead-arg ловушка (`C6-3 v6`):** `GlobalInt8Stage1EsimdDp4aCtrlKernel<false>` отбросил неиспользуемый `rows` (`got=13, expected=14`); решено явным разделением на 13-arg `GlobalInt8Stage1EsimdDp4a1RCtrlKernel` и 14-arg `...2RCtrlKernel`.
  - **Дефолты (`C9-1`, `566104f`):** включены по умолчанию `AILA_MUSE_ONEDNN_PREFILL=1`, `AILA_MUSE_ONEDNN_W4A8=1`, `AILA_MUSE_FUSED_SWIGLU_QUANT=1`, `AILA_MUSE_RING_PREFILL_INT8=1`, `AILA_MUSE_I8_DPAS_1BAR=2`, `AILA_MUSE_GLOBAL_KV_INT8=1` (включая `SessionMemory.hpp:107`), `AILA_MUSE_GI8_DECODE_DP4A=1`, `auto micro_chunk`: `<=3072 → 512`, `>3072 → 768`. `Q8 lm_head` оставлен по умолчанию.
- **`C9-1` zero-override smoke (`--backend auto 26,26`, `c91_defaults2_err.log`, `0 Event 4101`):**
  - `7K`: **`2.219s (3,204.6 t/s)`** / dec **`23.27 t/s`**; `14K`: **`4.578s (3,072.1 t/s)`** / dec **`22.88 t/s`**; `KV 397.3 MiB`, `mc=768`.
- **`C9-2` базлайн `DFlash-2 Q5 (int4sym-all)` + `INT4Sym lm_head` (`C9-1` defaults):**
  - `30,22` (`live_c92_df2q5_3022.json`): `math 76.58`, `code 44.48`, `ru_free 38.43`, `tmpl_r1 61.75`, `tmpl_r2 62.88 t/s`.
  - `26,26` (`live_c92_df2q5_2626.json`): `math 82.16`, `code 44.19`, **`ru_free 38.94 t/s`**, `tmpl_r1 60.55`, `tmpl_r2 62.72 t/s`.
- **`C9-2` фикс `L0Batch` для `int8_kv` + ESIMD `dp4a` (`MuseGlobalKvInt8.{hpp,cpp}`, `MuseGlimmerL0Decode.cpp`):**
  - Причина 3.9× отката (`249.20 → 63.91 t/s` на `c92_batch_base.json`): `MuseGlimmerL0Decode.cpp:1319` делал `if (int8_kv) return false;` и уходил в eager `ForwardDecodeBatch`.
  - Добавлены 1D-ядра `DecodePrepQkvGlobalInt8BatchCtrlKernel` и `GlobalInt8BatchStage1EsimdDp4aCtrlKernel` (`grf_size<128>`, `8.25 KB` SLM, `dp4a(zero32, q0_i32, ki)`), переиспользуется `GlobalInt8Stage2Kernel` (`total_qh = B * num_heads`) и буфер `plan.attn_partials`. `SessionTests` + `PpTests --real-pp` PASS (`0 Event 4101`).
  - `26,26`, `q8 lm_head` (`c92_l0batch_i8_2626.json`, `bad_utf8=0`, `0 Event 4101`): `short` `B=1/2/4/8/16` = `24.88 / 33.62 / 64.06 / 113.15 /` **`192.41 tok/s`** (`3.01×` vs `63.91`); `4K` (`ptok=4017/req` с prefill) = `15.07 / 24.26 / 40.43 / 68.44 /` **`95.24 tok/s`** (`2.71×` vs `35.19`).
  - A/B `26,26`, `int4sym lm_head` (`c92_l0batch_i8_i4head_2626.json` vs `c92_l0batch_bf16_i4head_2626.json`, **`10/10` exact `sample0`/`sample1` match**, `bad_utf8=0`, `0 Event 4101`):
    - `short`: `INT8 dp4a` `25.75 / 34.65 / 66.19 / 123.84 /` **`223.66 tok/s`** vs `BF16` `25.79 / 34.69 / 66.20 / 125.21 / 224.39` (**−0.3%**, паритет).
    - `2K` (`2,017 tok/req`, `32,269` prompt tokens с prefill): `INT8 dp4a` `21.38 / 29.03 / 53.12 / 89.83 /` **`134.55 tok/s`** vs `BF16` `20.95 / 28.19 / 51.68 / 88.10 / 130.56` (**+3.1%** быстрее!).
    - *(Примечание: `4k` в `c92_l0batch_i8_i4head_2626.json` попал в prefix cache от `2k` и не учитывается как свежий `4k`.)*

- **Качество `eval_quality_suite.py --max-tokens 1536` (`0 UTF-8`, `0 Event 4101`):**
  - `bf16_ref`: **6/6 PASS** (`math_exact` 1253t stop, `code_unit` 6/6, `json_strict` ok, `needle_en/ru` PASS, `summary_en` 4/4).
  - `w4a8_ptok` (`W4A8=1`): **6/6 PASS** (`math_exact` 1202t stop, `needle_en` Jaccard `1.000`, `needle_ru` `0.946`).
  - `w4a8_hyb` (`W4A8=3`): **6/6 PASS** (`needle_en` `0.994`, `needle_ru` `0.951`).
  - `all_i8_g16` (`C6-3 v5`): **6/6 PASS** (`math_exact` 1475t stop, `json_strict` `0.927`, `needle_en` `0.990`, `needle_ru` `0.947`).
  - `C8-1` (`FSG=1 + 1BAR=2`): `all_i8_g16` **6/6 PASS**; `all_i8_hyb` `code_unit 6/6`, `json_strict ok`, `needle_en/ru 0.988/0.925`, `summary_en 4/4`, `math_exact` (`10:24` и `154.8` внутри `reasoning`).
  - `C6-3 v6` (`dp4a(zero32, q_i32, ki)`): `code_unit 6/6 stop`, `json_strict ok stop` (`0.958`), **`needle_en 8921/8921 (1.000)`**, `needle_ru` **`0.952`**, `summary_en 4/4` (`0.811`), `math_exact` (`10:24` и `154.8` внутри `reasoning`). *(Пойман и исправлен баг порядка операндов `esimd::dp4a(acc, src1, src2)` — подтверждено на железе `test_dp4a.cpp`!)*
- **`C8-2` PP=2 сплит и `micro_chunk` (`all-52 INT8`, `--gen-tokens 1`, `--reuse-sessions 0`):**
  - `30,22 mc=auto`: `7K 2.734s (2,603 t/s)`, `14K 5.703s (2,467 t/s)`, `30K 14.734s (2,056 t/s)` (vs `BF16g` `2.812 / 6.000 / 16.969s`).
  - `28,24 mc=auto`: `2.610 / 5.469 / 14.172s`; **`mc=768`**: `2.578 / 5.406 / 13.953s` (лучше `512/1024/1536`).
  - `27,25 mc=768`: `2.516 / 5.250 / 13.328s`; **`26,26 mc=768`**: **`2.485s (2,864 t/s) / 5.141s (2,737 t/s) / 13.266s (2,284 t/s)`** *(оптимум; `DFlash-2` работает на `26,26`, `ru_free 35.33 t/s`)*.
- **`C8-1` (`a719ef5`, `26,26 mc=768`):**
  - Fused `split_gate_up + silu + quant_s8` (`AILA_MUSE_FUSED_SWIGLU_QUANT=1`, `ptok` и `pgrp64`): `7K 2.468→2.297s (3,099 t/s, +7.5%)`, `14K 5.141→4.891s`, `30K 13.266→12.672s`.
  - `GlobalInt8PrefillXmxI8Dpas1BarKernel<8>` (`AILA_MUSE_I8_DPAS_1BAR=2`, full `D=128`, `Q=4`, `dpas<8,4>`, **1 барьер/32 ключа**, `16.5 KB` SLM): `7K 2.234s (3,186 t/s)`, `14K 4.609s (3,053 t/s)`, `30K 11.781s (2,572 t/s)`.
  - `PROF=1` (`Stage 0 [0,30)`, `rows=1024`): `attn_sdpa 110.53→` **`90.50 ms (−18.1%)`**, `mlp_gu+down 183.44→` **`160.25 ms (−12.6%)`**, `sum 365.28→` **`319.93 ms (−12.4%)`**.
- **`C6-3 v6` (`GlobalInt8Stage1EsimdDp4a{1R,2R}CtrlKernel`, `AILA_MUSE_GI8_DECODE_DP4A=1`, `26,26 mc=768`, `+64t`):**
  - `BF16` global KV: `7K 23.27 t/s (3,057 t/s TTFT)`, `14K 22.02 t/s (2,805 t/s)`, `30K 19.32 t/s (2,087 t/s)`.
  - Старый `INT8`: `7K 20.58 t/s`, `14K 17.65 t/s`, `30K 13.43 t/s`.
  - **Новый `C6-3 v6` `dp4a`:** **`7K 24.23 t/s (3,184 t/s TTFT)`**, **`14K 23.81 t/s (3,073 t/s)`**, **`30K ~22.3–24.1 t/s (2,548–2,595 t/s TTFT)`** *(масштабирование `7K→30K` почти плоское: `~+2 ms/tok` vs `+8.8` BF16 / `+25.9` old INT8!)*.

---

## Где мы (архив C6-3 v2, обновлено 2026-12-25)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `C6-3 v2` (поверх `bb2b9ca`) | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `f8f07aa` | origin `savvadesogle/Aurex` — запушено |

Пара **`Aila@C6-3v2 ↔ Aurex@f8f07aa`** — всегда указывать оба sha. Сборка на `2× Intel Xeon E5-2699 v3` (36C/72T, 128 GB): использовать **`-j 32`**.

### КРИТИЧЕСКАЯ ПОПРАВКА по маппингу GPU (25.12, `sycl-ls` + `Win32_VideoController` + скриншот Task Manager)

| `level_zero` (SYCL) | UUID suffix | PCI bus | Монитор |
|---|---|---|---|
| **`level_zero:0`** | `0500` | **`5`** | **HEADLESS** |
| **`level_zero:1`** | `0900` | **`9`** | **HEADLESS** |
| `level_zero:2` | `8500` | `133` | headless |
| `level_zero:3` | `8900` | **`137`** | **3440×1440 МОНИТОР (`1.3/16.0 GB`)** |

Раннее предположение «`(2,3)` headless» было **ошибочным** (нумерация Windows Task Manager не совпадает с Level Zero). Все тесты и бенчмарки далее гонять строго на **`--pp-devices 0,1`**.

### Итоги Фазы C6-1..C6-2b (25.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2 (0,1)`, `30,22`, `0 Event 4101`)

| этап | коммит | что сделано | `p=1700` (~1798 свежих) | `p=3400` (~1985 свежих) | `p=5100` (~1980 свежих) |
|---|---|---|---:|---:|---:|
| Baseline (`fpa=0, dnn=0`) | `aedcc46` | скалярный prefill + gather/copy/`5.2 MB` mask | `3.02 s` | `4.63 s` | `4.94 s` |
| **C6-1** | `f0ec10a` | opt-in `oneDNN bf16 × s4 g64` prefill + фикс async UAF в `ensure_scratch()` (убрал WDDM TDR `Event 4101`) | `3.70 s` (32t, cold JIT) | `4.83 vs 5.34 s` (`−12.7%` prefill) | — |
| **C6-1b** | `696ddfe` | `dnnl::scratchpad_mode::user` + `AILA_MUSE_PREFILL_CHUNK` (`mc=512/768` держит перекрытие PP=2; `mc=2048` теряет!) | `2.78 s` (`mc=768`) | `4.16 s` (`mc=512`, `−10.3%`) | `4.40 s` (`mc=512`, `−10.8%`) |
| **C6-2a** | `b9c0053` | прямой ring/global GQA-16 prefill (`16 KB SLM`, heavy-first, `exp2`, fused gate; `AILA_MUSE_FAST_PREFILL_ATTN=1`) | `2.43 s` (`dnn=0`) / `2.45 s` (`dnn=1`) | `2.80 s` (`dnn=0`) / **`2.37 s`** (`dnn=1`, `−48.8%`) | `2.95 s` (`dnn=0`) / **`2.47 s`** (`dnn=1`, `−50.0%`) |
| **C6-1c** | `e427314` | `sycl::uint4` векторизованный `Repack` + кэш предтранспонированных BF16 `scales_ab` (`~148 MiB` на 30L) + `[VerifyProf]` до `rows<=2048` | **`2.35 s`** | `2.33 s` | `2.44 s` |
| **C6-2b** | `b682c80` | `MusePrefillAttnXmx.cpp`: ESIMD `xmx::dpas<8,8,float>` (`grf_size<256>`) + `hi+lo` BF16 `P`-сплит (`AILA_MUSE_XMX_PREFILL_ATTN=1`) | `2.37 s` | `2.21 s` (`2.10×`) | `2.30 s` (`2.15×`) |
| **C6-2c** | `9b264fe` | `MuseAttnPrefillGqa16Xmx4RowKernel`: `4` строки × `2` `d_half` (`kWg=8`, `12 KB SLM`, K/V fetch параллельно; `AILA_MUSE_XMX_PREFILL_4ROW=1`) | `2.42 s` | `2.20 s` (`2.10×`) | `2.25 s` (`2.20×`) |
| **C6-2d** | `27b2c0c` | `MuseAttnPrefillGqa16Xmx32KeyKernel`: `32` ключа/шаг, pre-packed VNNI `B_v` в `24 KB SLM` (`192` vs `384` барьеров на 2K; `AILA_MUSE_XMX_PREFILL_32KEY=1`) | **`2.32 s`** | **`2.11 s` (`2.19×`)** | **`2.16 s` (`2.29×`)** |
| **C6-1d** | `c61d` | фикс `auto micro_chunk` (`<=3072→512`, `<=12288→1024`, `>12288→1536`): старый `3072/4096` нарушал `window+rows<=4096` и выкидывал sliding-слои из XMX! | — | `7K: 5.70→5.11 s` (`1877 tok/s`) | `14K: 6.60→6.03 s` (`1567 tok/s`) |
| **C6-3** | `a317ed6` | opt-in INT8 global KV для 13 NoPE-слоёв (`AILA_MUSE_GLOBAL_KV_INT8=0` default): KV `572.0→370.5 MiB` (`−35.2%`), `EAL=3.881` | — | `7K+64t`: `20.44` vs `23.15` (`int8→bf16` ALU) | `14K+64t`: `17.62` vs `21.88` |
| **C6-4a** | `c682539` | fused prefill norms (`AILA_MUSE_FUSED_PREFILL_NORM=1`, 6→2 ядра/слой) | — | `norm 29.74→17.11 ms` | `7K+16t`: `4.866→4.788 s` |
| **C6-4b** | `8dffd44` | fused prefill `attn_prep` (`AILA_MUSE_FUSED_PREFILL_PREP=1`, 6→1 ядро/слой) | — | `attn_prep 12.52→5.80 ms` | `7K+16t`: `4.788→4.727 s` |
| **C6-5** | `f081282` + `Aurex f8f07aa` | one-shot in-place `oneDNN s4 format_tag::ba` repack при загрузке (`AILA_MUSE_ONEDNN_S4_INPLACE=1`, −133 MiB/GPU, `29 GB/chunk` repack убран) | **`2.08 s`** (`1.45×`) | **`1.88 s`** (`2.46×`) / `7K: 4.378 s` | **`1.92 s`** (`2.57×`) / `14K: 5.61 s` |
| **C6-2e** | `51f3771` | `SingleP=true` в `32-key` XMX prefill attn (`AILA_MUSE_XMX_SINGLE_P=1`, 32→16 `P·V dpas` + `exp2`) | — | `attn_sdpa 142.67→135.52 ms` | `7K+16t`: `4.336 s`, **`EAL=4.103`** |
| **C7-1** | `7fb8504` | opt-in **`oneDNN 3.11.4 s8×s4 g64`** prefill (`AILA_MUSE_ONEDNN_W4A8`, `default=0`): `f32` weight scales + fused `binary_mul {M,1}` post-op (`mode=1 ptok`, `2 pgrp64`, `3 hybrid`) | — | `mode=1`: **`3.923 s`** (`428.86 ms/chunk`, `2,139 t/s`), `EAL=3.873` | `mode=3 hybrid`: **`3.97 s`** (`436.10 ms/chunk`), **`EAL=4.019`** |
| **C7-2** | `bb2b9ca` | GRF-кэш 1-проходной `QuantBf16ToS8PerRowGrfKernel<2/4/5>` (0 спиллов, `uint16_t` max) + `reuse_quantized_src` (`qkv→attn_gate`) + кэш `dnnl::memory`/`args` (`set_data_handle`, 0 heap-alloc) | `PROF=1`: `3.63 s` (`ptok`) / `3.68 s` (`hyb`) | **`PROF=0`: `2.575 s` (`2,634 t/s`!)**, `3.349 s` w/ 16t | **`hyb`: `2.640 s` (`2,569 t/s`!)**, `3.437 s` w/ 16t |
| **C6-3 v2** | `923c49c` | нативный **`s8×s8` (`Q·K^T`, `K=32`) + `u8×s8` (`P·V` со свёрткой `v_scale` в `P_u8`, `262 TOPS`)** в `GlobalInt8PrefillXmxI8DpasKernel` (`16.6 KB` SLM, `AILA_MUSE_GLOBAL_KV_INT8_DPAS=1`) | `dpas=0→1`: `3.94→` **`3.75 s`** (`PROF=1`) | **`attn_sdpa`: `159.20→130.75 ms`** (`−17.9%`, **`−3.4%` быстрее `BF16` KV!**) | **`PROF=0`: `2.554 s` (`2,656 t/s`!)**, `3.441 s` w/ 16t |
| **C6-3 v3** | `b893d17` | opt-in **`AILA_MUSE_RING_PREFILL_INT8`** (`default=0`): пре-квантизация sliding-окна 1 раз/слой (`PackRingBf16ToInt8SliceKernel`, `~2 MiB` scratch, `0.00 ms` в `attn_prep`!) + **`s8×s8/u8×s8 dpas K=32`** на всех 39 sliding-слоях (0 правок в `SessionMemory`/decode/verify) | `BF16g+RingI8`: **`3.59 s`**, `3.337 s` (`PROF=0`) | `all-52 INT8`: **`attn_sdpa 128.47 ms`** (`pos=4418`), **`138.83 ms`** (`pos=5442`), `sum 383.15 ms` | **`2.544 s` (`2,666 t/s`!)** `all-52`, **`2.548 s` (`2,662 t/s`)** `BF16g+RingI8` |
| **C6-3 v4** | `0875f79` | `GlobalInt8PrefillXmxI8Dpas8RowKernel` (`kRowsPerWg=8, kWg=16, 24.8 KB SLM`, `AILA_MUSE_I8_DPAS_8ROW=1`, `2×` шире reuse K/V и параллельный Phase 0, 0 спиллов) | `all-52`: `3.64 s` (`PROF=1`), **`attn_sdpa 123.08 ms`** (`pos=4418`), **`132.54 ms`** (`pos=5442`) | **`sum 378.39 ms`** (`−22.4%` к `C6-2e`) | **`all-52`: `2.498 s` (`2,715 t/s`!!)**, `BF16g+RingI8`: **`2.524 s` (`2,687 t/s`)**, `3.319 s` w/ 16t |
| **C6-3 v5** | *(current)* | **`GlobalInt8PrefillXmxI8DpasG16Kernel`** (`GQA 16:1` в 1 WG: `4×2×2=16t` + double-buffered K/V/scales SLM `32.5 KB`, `3→2` барьера/тайл, `AILA_MUSE_I8_DPAS_G16=1`, 0 спиллов) | `all-52`: **`3.55 s`** (`PROF=1`), **`attn_sdpa 110.53 ms`** (`pos=4418`), **`119.42 ms`** (`pos=5442`) | **`sum 365.28 ms`** (`−25.1%` к `C6-2e`) | **`all-52`: `2.427 s` (`2,795 t/s`!!)**, `BF16g+RingI8`: **`2.492 s` (`2,722 t/s`)**, **`3.290 s`** w/ 16t |

- **Профиль качества `eval_quality_suite.py` (`bf16_ref` / `w4a8_ptok` / `w4a8_hyb` / `gi8_kv`, `max_tokens=512`, `0 UTF-8`, `0 Event 4101`):**
  - `json_strict` (`stop`) и `summary_en` (`4/4` факта, `Jaccard=0.995–1.000`): **4/4 PASS** во всех конфигах.
  - `math_exact`: `bf16_ref` и `w4a8_ptok` PASS (`10:24, 154.8`); `w4a8_hyb` и `gi8_kv` оба дошли до верного `264 / 160` и упёрлись в `max_tokens=512` (из-за эха промпта в `<think>`).
  - `needle_en` (`1585t`) / `needle_ru` (`1480t`): все 3 новых конфига **`100%` побайтово совпали с `bf16_ref`** (`3038/3038`, `2292/2292`, `Jaccard=1.000`); для завершения ответов после `<think>` нужен прогон с `max_tokens=1536`.
  - Следующий самый крупный рычаг (**`C6-2f`**): портировать этот же `s8×s8 / u8×s8 dpas K=32` на **39 `BF16` sliding-слоёв** (`MusePrefillAttnXmx.cpp`) с on-the-fly квантизацией плиток — сейчас `attn_sdpa` занимает `33–35%` чанка!

- **Профиль `C7-2` (`Stage 0 [0,30)`, `rows=1024, pos=4418`, `0 Event 4101`):**
  - `mode=1 (ptok)`: `qkv_gate 48.07→` **`29.29 ms`** (`1.69×` к `C6-2e`), `o_proj 23.53→` **`17.90 ms`**, `mlp_gu 126.81→` **`117.82 ms`** (`1.46×`), `mlp_down 71.53→` **`65.60 ms`**, `attn_sdpa 135.38 ms` (**теперь `34.8%` чанка!**), **`sum 487.92→389.48 ms` (`−20.2%`)**;
  - `mode=3 (hybrid)`: `qkv_gate` **`29.00 ms`**, `o_proj 19.66 ms`, `mlp_gu` **`117.68 ms`**, `mlp_down 73.34 ms`, **`sum 398.42 ms`**.
  - Длинный жадный паритет (`w4a8_long_parity.json`, `~1850–1892t` — примеч.: промпт содержал повторяющийся филер, поэтому `math`/`code` заэховали блок `1263/1263`; на `long_qa_ru` `mode=3` ближе к `mode=0`: `1152/1212` vs `1085/1212`, `Jaccard 0.927` vs `0.867`). `AILA_MUSE_ONEDNN_W4A8` оставлен **`default=0`** до неповторяющегося `NLL/KL` теста.

- **Прорыв `C7-1` (`oneDNN 3.11.4`, `probe2/3/4` на `level_zero:0`, `M=1024, N=39936, K=6656`):**
  - `bf16×s4 g64` (`bf16` scales): `4.630 ms` (`117.6 TOP/s`);
  - `s8×s4 g64 pgrp64` (`bf16` vs `f32` scales): `4.121 → 3.751 ms` (`145.1 TOP/s`);
  - **`s8×s4 g64` `no src_scales + binary_mul {M,1}` (`f32` scales)**: **`2.958 ms` (`184.0 TOP/s`, `1.57×`!)** (`mlp_down 1.868 ms / 145.7 TOP/s`, `qkv 0.403 ms`, `gate 0.356 ms`, `o_proj 0.366 ms`); `per-channel` — `2.585 ms` (`210.6 TOP/s`).
  - На реальной 30B `mlp_gu` упал **`171.83 → 126.81 ms` (`−45.0 ms`, `1.36×`)**, `mlp_down` **`84.32 → 71.53 ms` (`−12.8 ms`)**; `qkv_gate`/`o_proj` теряют `~12–13` / `~5–7 ms` на двойном `Quant` общего `buf_.normed` и `unordered_map` per-call (цель **`C7-2`**).
- **Анализ `urakozz` 20K prefill (`B70`):** `18,911 tok/s` — это `2× B70 TP` на **MoE** `Qwen4-35B-A3B` (~3B active); на плотной **Glimmer 30B** (`1× B70`): `~1,954 t/s` (BF16) / `~3,858 t/s` (W4A8). Наш `PP=2 A770` уже на `~2,139 tok/s` (`7K`) — следующий рычаг **`C7-2`** (убрать двойной `Quant` + `unordered_map` + native `s8×s8` `dpas` в `C6-3` для 32K–256K).

- **Профиль Stage 0 (`rows=512, pos=3131`, 30 слоёв, `C6-2d`):** `sum=339.79 ms/chunk` (`attn_sdpa 109.55→89.65→78.54→` **`67.03 ms`**, `stage=[30,52)` `67.86→59.13→` **`50.66 ms`**, `mlp_gu 114.42`, `mlp_down 64.05`, `qkv_gate 41.51`, `o_proj 22.15`, `norm 20.82`, `attn_prep 9.79`).
- **Live chat (`C6-2d` + `oneDNN=1` + `DFlash-2 Q5` + `INT4Sym lm_head`, `(0,1)`):** `math 82.44` (`len=1037`), `code 44.52`, `ru_free 34.61`, `tmpl_r1 63.14` (`len=1462`), `tmpl_r2 79.91` (`len=1462`), **`EAL=4.019`**, `PpTests EXIT=0`, **`0 Event 4101`**.
- **Аудит env-переменных (`EnvUtils.hpp`):** `SYCL_CACHE_PERSISTENT=1` Aila **принудительно сбрасывает в `0`** (`sycl9.dll` `0xC0000005` issue #4); `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64`, `UR_L0_USE_COPY_ENGINE=1`, `SYCL_UR_USE_LEVEL_ZERO_V2=0` **уже выставлены** в `.CRT$XIU`; `GGML_SYCL_WARP_SIZE` не читается; `ZES_ENABLE_SYSMAN=1` только для телеметрии; `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` полезна лишь при буферах `>4 GB` (`128K–256K`).
- **Архив кода для идей (`C:\aila\_research\urakozz_ref\`):** скачаны ключевые файлы `urakozz/intel-arc-inference-server` (`PR #35` merged + **новый `PR #36`** от `2026-12-25 03:41 MSK`: mid-prompt cancel recovery без защёлки `broken_` + `4096`-row hooked prefill stride).
- **Следующие шаги:** `C6-2c` (4 строки/WG + транспонированный `B_bf` в SLM для XMX prefill attn — цель `89.6→~15–20 ms/chunk`); `C6-3` (INT8 `dpas` global KV-кэш из `arclight/glimmer_attention.cpp` для 13 NoPE-слоёв на `16K–256K`); `C6-1d` (zero-repack `s4` лейаут или `oneAPI 2026.1/2026.2` `oneDNN v3.13–3.15` `s8×u4 g64`).

*(Ниже — архивный снимок C5.)*

---

## Где мы (архив C5, 2026-12-25, оркестратор Antigravity — C5 закрыт: **`Q5/int4sym-all` draft `8.66 ms` / `−157.5 MiB`, `math 85.28`, `p=1700 r3 133.21`, `C5-1` M-tail split `−16..−19%`, `arclight` `unpack+oneDNN` доказал `1.24–1.33×` prefill!**)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `487a1d6` (+ docs sync) | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `1727a64` | origin `savvadesogle/Aurex` — запушено |

Пара **`Aila@487a1d6 ↔ Aurex@1727a64`** — всегда указывать оба sha.

### Итоги Фазы C5 (25.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2`, `30,22`, `shared_ctx=1`)

- **Диагностика пар `(0,1)` vs `(2,3)`:** одна из карт `(0,1)` выводит рабочий стол `3440×1440 @ 99 Hz` (`Win32_VideoController`), а `(2,3)` полностью headless (этим объясняется стабильная разница 15–18%). `B=32` с `INT4Sym lm_head`: стабильно **`449.79 / 443.83 tok/s`** (`B=16 247.58`, пик пары **`p1=239.17 tok/s`**).
- **`C5-1` (`Aurex 1727a64`)** — разбиение хвостов `M % 128` в `dispatch_4bit_{gemm,swiglu_gemm}_eager`:
  - `mlp_gu_262`: `3.673 →` **`3.070 ms (−16.4%)`**; `mlp_down_262`: `2.691 →` **`2.189 ms (−18.7%)`**; `mlp_down_170`: `1.815 →` **`1.575 ms (−13.2%)`**.
  - Свежий `p=1700` на headless `(2,3)`: `7.44 s` (TTFT `~2.18 s` vs `B5` `7.78 s / 2.31 s`).
- **`C5-2` (`Aila 487a1d6`)** — режим **`Q5/int4sym-all-linear`** (`AILA_DFLASH2_QUANT=int4sym-all`) для `DFlash-2`:
  - VRAM драфтера: `1510.1 →` **`1352.6 MB (−157.5 MiB)`**.
  - `L0Prof` (`(2,3)`): **`sum=8.660 ms`** (`backbone=6.474`, `L0:oth 0.567→0.478`, **`lmhead=1.992 ms`**, `host_sel=0.054 ms`).
  - `p=80` (no-lookup, `(2,3)`): `144.65 →` **`146.96 tok/s`** (pk `147.84`); **`p=1700 r3`: `133.21 tok/s`** (новый рекорд!).
  - Живой чат `(0,1)` vs `Q4`: **`math 83.10→85.28`**, **`code 47.71→49.56`**, `ru_free 35.17→34.68`, **`tmpl_r1 74.01→74.16`**, **`tmpl_r2 75.97→80.97 tok/s`**.
- **`C5-3` (`FWHT-64 + W4A8 per_row_A`)** — математический тест (`0.5%` `8×` выбросов):
  - Raw `per-row`: `rel_rmse=0.03799`, `max_err=0.8748` (`A max/std=26.30`).
  - **`FWHT-64 per-row` (из BF16)**: **`rel_rmse=0.01022` (`3.7×` точнее, на уровне `g64`)**, `max_err=0.2050` (`A max/std=5.76`). Поверх готового INT4 переквантовывать нельзя (`0.1071`).
- **`C5-4` (`arclight` `unpack-once + oneDNN 2026.0`, headless GPU 2, `bench_c5_onednn.cpp`)** — код `arclight` передан разработчиком для адаптации под Windows:
  - **`M=1024` (все 4 проекции `17.88 → 14.42 ms`, `1.24×`):** `mlp_gu 9.55→7.89 ms (86.1 TFLOPS, 1.21×)`, `mlp_down 5.63→4.36 ms (1.29×)`, `qkv 1.44→1.09 ms (1.32×)`, `o_proj 1.26→1.08 ms (1.17×)`.
  - **`M=2048` (`33.59 → 25.22 ms`, `1.33×`):** `mlp_gu` (`2×1024` + 1 unpack) `18.65→14.21 ms (1.31×)`, `mlp_down 10.23→7.44 ms (1.38×)`, `qkv 2.49→1.76 ms (1.41×)`, `o_proj 2.22→1.82 ms (1.22×)`.
  - **Вывод для `C6`:** подключить опциональный `oneDNN 2026.0` для prefill (`M >= 1024` / unpack-once на суббатчи) и портировать `arclight` `glimmer_attention.cpp` (INT8 `dpas`, `13–14 ps/score` vs `40 ps` f16) для длинных контекстов `16K–256K`.
  - *(Справка по `C:\sycl-tile`: на A770 @2.0 ГГц пики `131.1 TFLOPS` fp16/bf16, `262.1 TOPS` int8, `524.3 TOPS` int4; `SG8` + `large GRF` + `NACC=16` даёт 93.7% насыщения.)*

*(Ниже — архивный снимок C4.)*

---

## Где мы (архив C4, 2026-12-25, оркестратор Antigravity — C4-1..C4-4 закрыты: **p=80 155.47 tok/s без lookup, p=1700 129.27 tok/s, draft sub-9 ms, 6/6 hot L0 kernels spill=0/priv=0!**)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `ec075a6` (+ docs sync) | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `12937b9` | origin `savvadesogle/Aurex` — запушено |

Пара **`Aila@ec075a6 ↔ Aurex@12937b9`** — всегда указывать оба sha.

### Итоги Фазы C4 (24–25.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2`, `30,22`, `shared_ctx=1`, `DFlash-2` `int4sym`)

| этап | Aila / Aurex | пара | `p=80` (no-lookup) | `p=1700` r2 | `L0Prof sum` (`backbone / lmhead / host_sel`) | ключевой результат |
|---|---|---|---|---|---|---|
| **C4-1** (unfused `gate_up` `16×256` + `SwigluRows`) | `c3f309b` / `e21135d` | `(0,1)` | `140.04` | — | `12.935` (`8.693 / 3.14 / 0.53`) | `L0:mlp 1.435→0.849 ms`, `draft −16.8%` |
| **C4-2** (dual `(Q,K)` `BK=256`) | `8aea8b8` / `e21135d` | `(0,1)` | `143.09` | — | `12.269` (`8.686 / 3.137 / 0.271`) | `L0:oth 0.724→0.701 ms`, `+2.2%` |
| **C4-2b** (single-pass BF16 NT GEMM для `conv.kernel_proj` + `selector_hidden_proj`) | `0f69841` / `e21135d` | `(0,1)` | `149.15` | `106.90` (lookup) | `11.866` (`8.071 / 3.206 / 0.057*`) | −675 МБ/draft; чат `(2,3)`: `math 70.60, code 56.95, ru_free 35.69, tmpl_r2 77.63` |
| **C4-2c** (`codebooks_on_host=1` по умолчанию для Muse PP + pre-touch mmap) | `a65a00c` / `e21135d` | `(2,3)` | **`155.47`** (pk `156.15`) | — | **`9.579`** (`6.752 / 2.626 / 0.064`) | `steps=5 host_sel 3.253→0.064 ms (51×)`, +197.3 MiB VRAM; `cb=0` `17×` быстрее `cb=1` (`0.057 vs 0.970 ms`) |
| **C4-3** (opt-in `AILA_MUSE_LM_HEAD_INT4SYM=1`) | `ec075a6` / `12937b9` | `(2,3)` | `144.65` (`EAL=12.75`) | **`129.27`** (`0.99s`) | **`8.974`** (`6.729 / 2.057 / 0.059`) | `lmhead −22.5%` на `(2,3)` (`2.655→2.057`) и **`−29.2%`** на `(0,1)` (`3.206→2.269`); чат `(0,1)`: `math 83.10, ru_free 35.17, tmpl_r2 75.97`; `B=16 249.20, p1 B=16 230.42` |
| **C4-4** (аудит `spillMemSize`/`privateMemSize`) | `ec075a6` / `12937b9` | `(0)` | — | — | — | `6/6` горячих L0-ядер Aurex: **`spill=0 B, priv=0 B`** (`audit_c44_props.cpp`) |

- **Честный Go/No-Go по `W4A8` prefill (`M=512`, `bench_c4_bf16_b5.cpp` vs `bench_c4_w4a8_v7.cpp`):**
  - Продакшен `Aurex BF16 128×256`: `mlp_gu_sw 4.931 ms`, `mlp_down 2.964 ms`, `qkv 0.922 ms (34.1 TFLOPS, 2.25w tail!)`, `attn_gate 0.533 ms (52.4 TFLOPS, 2.00w!)`, `o_proj 0.716 ms`.
  - **`W4A8 g64`** (`128×128` hoisted / `128×256`): **`mlp_gu 5.069 / 5.414 ms`**, **`mlp_down 3.243 / 3.522 ms`** → **NO-GO** (медленнее BF16 ещё до `quant` и `bias`).
  - **`W4A8 per_row_A`** (`128×128`): `3.849 / 2.212 / 0.586 / 0.494 ms` (~1.32× быстрее), но `rel_rmse=3.77%` на выбросах → только как R&D с FWHT/SmoothQuant.
  - **NF4 `16×256` (`lm_head` `714.4 МБ`):** `aurex_nf4_16x128` **`2.908 ms (245.7 GB/s)`** vs `aurex_int4sym_16x256` **`2.201 ms (324.6 GB/s)`** vs `nf4_16x256` `3.25–3.85 ms` (**NO-GO** для `NF4 16×256` из-за цены 16-входного `merge` LUT).
- **Следующие рычаги (если продолжать):** (1) **wave-tail оптимизация BF16 `128×256`** для `qkv` (`72 WGs = 2.25w → 0.922 ms` против `0.534 ms` у `n4096`) и `M=262` хвостов; (2) **`Q5/int4sym-all`** для `conv.kernel_proj` в DFlash-2 (`221.5 МБ → 55 МБ`, +165 MiB VRAM); (3) **FWHT/SmoothQuant + `W4A8 per_row_A`** для prefill.

*(Ниже — архивный снимок от 24.12 по итогам C2-d5.)*

---

## Где мы (архив C2-d5, 2026-12-24, оркестратор Antigravity — C2-d5 закрыт: **B=32 = 450.15 tok/s / 5/5 чисто / ctest 6/6!**)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `5d221dd` | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `e21135d` | origin `savvadesogle/Aurex` — запушено |

Пара **`Aila@5d221dd ↔ Aurex@e21135d`** — всегда указывать оба sha.

### Итоги C2 (батчинг `PP=2 (0,1)`, `30,22`, NF4 `lm_head`, `shared_ctx=1`, без DFlash-2)

| `B` | `C2-b` (`L0`) | `C2-c` (`Max=8`) | `C2-d1` (`LRU=16`) | `C2-d2` (batched QKV/SDPA) | **`C2-d3` (`Max=16`)** | wall / `ms/step` | `4× A770` (`2×PP=2`) | Scale |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `1` | `25.96` | `26.06` | `26.03` | `25.94` | **`25.95`** (`25.95`/req) | `4.93s` / `38.5 ms` | `51.9` | `1.00×` |
| `2` | `35.20` | `35.31` | `35.23` | `35.74` | **`35.85`** (`17.92`/req) | `7.14s` / `55.8 ms` | `71.7` | `1.38×` |
| `4` | `65.84` | `66.27` | `66.65` | `69.20` | **`69.27`** (`17.32`/req) | `7.39s` / `57.7 ms` | `138.5` | `2.67×` |
| `8` | — | `109.20` | `114.13` | `125.91` | **`128.44`** (`16.05`/req) | `7.97s` / `62.3 ms` | `256.9` | **`4.95×`** |
| **`16`** | — | — | — | — | **`233.79`** (`14.61`/req, r1 `209.79`) | **`8.76s` / `68.4 ms`** | **`467.6`** | **`9.01×`** |

*(Лог: `logs\bench\c2d3_batch16_01.json`, `logs\bench\c2d3_4gpu_b32.json`. **Живой замер сразу на 4× A770** (`(0,1)` + `(2,3)`, два независимых `PP=2`, `bench_4gpu_b32.py`, `16+16 = 32` параллельных запроса): **C2-d4** закрыл баг `502 Model output contains invalid UTF-8` (DG2 L0 v1 `32.0.101.9263` читал stale/NaN L1-строки `rows 0..7` → `0xFFC0` → `sycl::tanh` `-20.0f`/`0xC1A0` → `token_id=0`/`0xC0`; без фикса `9/10` падений). **C2-d5 (`Aurex` `props_a = L1<uncached>, L2<cached>` в 4 ядрах `16x*` + возврат одиночного `l0_barrier(cl)`):** убрал корень проблемы на уровне кэш-хинта (вход `A` всё равно переиспользуется из SLM) и вернул скорость: **`B=16` `238.5 → 245.89 tok/s` (`+3.1%`)**, **`B=32` `435.52 → 450.15 tok/s` (`+3.4%`, `p0=225.25, p1=225.71`, `+30.6%` быстрее `1× Arc Pro B70` `344.65 tok/s`!)**. **`5/5` чистых прогонов `bench_4gpu_b32.py` (`447.33 / 433.71 / 443.40 / 440.18 / 450.15 tok/s`, `53 120` токенов, `0` ошибок)**. `PpTests`, `Dflash2E2ETests`, **`ctest build-server` `6/6` (100%)** — PASS.)*

### Итоги Фазы C1 (24.12, `Muse-Glimmer-1.5-30B-INT4Sym`, `PP=2 (0,1)`, `shared_ctx=1`, `DFlash-2` NF4)

| этап | Aila / Aurex | `30,22` NF4 `p=80` (241t) | `30,22` NF4 `p=1700` (2120t) r1 / r2 / med | `26,26` Q8 `p=80` (241t) | ключевой выигрыш |
|---|---|---|---|---|---|
| Phase B база (`B4`) | `857eefc` / `5ffbe2d` | `26.02 tok/s` | — | `24.96 tok/s` | без DFlash-2 |
| **C1** (PP=2 DFlash-2 + `C1b`) | `0ad73a6` / `5ffbe2d` | `59.30` (pk `61.13`) | `19.80` / — | `54.14` (pk `55.39`) | разблокирован DFlash-2 на PP=2 |
| **C1c** (single-pass `lm_head` 5..16) | `22e2da0` / `e77cc19` | `61.48` (pk `63.33`) | `20.06` / — | `55.28` (pk `56.64`) | NF4/Q8 `lm_head` за 1 проход |
| **C1e-attn** (GQA-16 verify SDPA) | `7290278` / `e77cc19` | `65.64` (pk `67.44`) | `27.16` / — | — | `p=2120` `attn_sdpa` `182→14.9 ms` (`12.2×`) |
| **C1e-gemm v2** (`16×128` magic-bias) | `7290278` / `fc94254` | `75.72` (pk `77.68`) | `28.98` / `24.26` / `26.62` | `65.15` (pk `66.93`) | `M=16` `2.60×` micro (`251.7→96.9 ms`) |
| **C1e-gemm v3 + dflash-attn** | `7ed6df3` / `d3d4692` | `85.14` (pk `86.71`) | `30.11` / `24.20` / `27.15` | `74.94` (pk `77.04`) | scale-factored `INT4Sym` `1.31×` (`verify 132→112.7 ms`) |
| **C1f** (`TryRunDraftAndSelectL0` in `StepMuse`) | `498bde4` / `d3d4692` | `81.96` (pk `83.89`) | `30.83` / `24.19` / `27.51` | **`78.29`** (pk **`79.72`**) | `L0:attn = 0.140 ms` (`QTile=4`), но NF4 4×4-row |
| **C1g** (L0 `16×128` NF4 GEMM) | `8531895` / `5076860` | `87.01` (pk **`89.73`**) | `31.80` / `24.30` / `28.05` | `78.01` (pk `79.59`) | `lmhead 10.56→3.14 ms` (`3.36×`), `sum 33.7→22.0 ms` |
| **C1h** (`kv_cap=4096` + `C1-review` fixes) | `b4230a1` / `5076860` | `87.41` (pk `89.18`) | `31.72` / `75.48` / `53.60` | — | `p=1700` repeat `24.3→75.5 tok/s` (`3.11×`!) |
| **C1i-1/2/2b** (`INT4Sym`+MSE-clip драфтер) | `445b2c0` / `c6fa705` | `92.08` (pk `95.24`) | `32.25` / `78.27` / `55.26` | — | `backbone 18.06→11.46 ms`, `mlp 2.53→1.39 ms (1.82×)` |
| **C1i-3** (`SplitK=4` + `Dev` `per_kernel` JIT + Should-fix #3) | `a49de5e` / `1907551` | `111.04` (pk `113.43`) | `25.59` / `94.61` / `60.10` | — | `verify 116.4→94.1 ms`, `draft 23.67 (nf4) → 16.83 ms (i4s, −28.9%)`, `L0:mlp 0.998 ms`, `L0:attn 0.092 ms` |
| **C1k** (`L0Verify` command lists `M=2..16` + 7-arg `SplitK=4` L0) | `fbc6f10` / `b4f17b6` | `126.37` (pk `129.03`) | `25.98` / `101.11` / `63.36` | — | `verify(16) 94.1→76.5–84.4 ms`, `math 48.6`, `code 64.3`, `ru_free 23.6 tok/s`! |
| **C1m** (`BK=256` 128B-burst + unfused `mlp_gu` + SwiGLU) | `2397c6f` / `913e871` | `148.48` (pk `149.26`) | `27.06` / `116.92` / `71.99` | — | `52L micro 71.7→53.1 ms (1.35×)`, `mlp_gu 340.6 GB/s`, `verify(16) 76.9→60.1–68.5 ms`, `draft 16.0 ms`! |
| **C1m-2** (`dual qkv+attn_gate` + `M=2..4` eager fix) | `b745611` / `80c46bf` | `146.83` (pk `149.52`) | `27.15` / **`117.15`** / `72.15` | — | `M=2..4 eager 117.8→52.1 ms (2.26×)`, `-52` launches/verify, `draft 15.88 ms` |
| **C1l** (`Prompt Lookup + DFlash-2`, окно 4096) | **`C1l`** / **`80c46bf`** | **`151.60`** (pk **`155.62`**) | `27.09` / `111.62` / `69.35` | — | `draft=0 ms` на 15/15 повторах (`226.6 tok/s` instant!); `math=67.06`, `code=46.10`, `ru_free=32.80`, `tmpl_r1=72.00 tok/s`! |

- **Живой чат после `C1k` (`L0Verify`, `30,22` NF4, `int4sym`+MSE-clip, `reasoning_effort=low`, `T=0`, все `finish=stop`, `logs\c1k_off_err.log`):**
  - `math` (`102t`): `30.66` (`C1i-2b`) → `35.30` (`C1i-3`) → **`48.61 tok/s` (`2.10s`, `+58.5%`!)**
  - `code` (`215t`): `42.26` → `49.76` → **`64.32 tok/s` (`3.34s`, `+52.2%`!)**
  - `ru_free` (`247t`): `17.54` → `19.84` → **`23.55 tok/s` (`10.49s`, `+34.3%`!)**
  - `tmpl_r2` (`128t`): `80.32` → **`92.29 tok/s` (`1.39s`)**; `bench_real p=80`: **`126.37`** (pk **`129.03`**); `p=1700` r2: **`101.11 tok/s`**.
  - `verify(16)` (steady-state steps 183→186): **`76.5 ms/step`** (`draft=16.3 ms/step`, `total=92.8 ms/step`).
- **Следующий главный рычаг (`C1m`):** `EsimdInt4SymGemm16x128FactoredKernel` сейчас читает веса лишь на **`~195 GB/s`** (`attn_gate 133`, `qkv 116`, `o_proj 142`, `mlp_down 158`, `mlp_gu 236 GB/s`), тогда как `M=1` GEMV даёт **`348 GB/s` (`38.4 ms`)**! Подъём `16×128` до `~300+ GB/s` должен опустить `verify(16)` с `76.5 ms → ~48 ms` (**`~190 tok/s` шаблон, `~95 tok/s` код, `~35+ tok/s` русский чат**).

- **Честный контроль `C1i-3` на одном бинарнике (`Dev` `per_kernel` JIT + `Aurex@1907551`, `30,22` NF4, `EAL=13.800`):** `nf4` драфтер **`106.31 tok/s`** (`p=1700` r2 `90.59`, `draft=23.67 ms`, `verify=93.79 ms`) vs **`int4sym`+MSE-clip `111.04 tok/s`** (пик **`113.43`**, `p=1700` r2 **`94.61`**, `draft=16.83 ms`, `verify=94.14 ms`) — чистый вклад `int4sym` **`+4.4%` (`−6.84 ms/step`, `1.41×` быстрее draft)**. Примечание: общий скачок `verify 116.4→94.1 ms` включает и `SplitK=4`, и пересборку `build-aot` в `-Profile Dev` (`AOT=OFF, per_kernel` JIT, вместо прежнего `build-aot`) — перепроверим `Dev-AOT` `per_kernel` на релизном профиле. (Отдельный 7-arg `EsimdInt4SymGemm16x128FactoredKernel` и 8-arg `...SplitKKernel` исключили разный dead-arg-elimination в `icx-cl`.)

- **Честная дуэль живого чата (`445b2c0`, `30,22` NF4, `reasoning_effort=low`, `T=0`, `max_tokens=256`, все 3 ответа `finish=stop`, идентичные `108/243/251` tok, `logs\live_{i4s,nf4}_*.log`):**
  - Арифметика (`108t`): **`30.66`** (`int4sym`) vs `29.19 tok/s` (`nf4`) — `+5.0%`.
  - Python-код (`243t`): **`42.26`** (`int4sym`) vs `39.65 tok/s` (`nf4`) — `+6.6%`.
  - PP vs TP, свободный русский (`251t`): **`17.54`** (`int4sym`) vs `16.80 tok/s` (`nf4`) — `+4.4%` *(ниже `26 tok/s` без DF2!)*.
  - Суммарно (3 промпта): `draft` **`3190 vs 4087 ms (−21.9%)`**, `EAL` **`3.648 vs 3.562 (+2.4%)`**, `pos_acc = [70.3%, 47.9%, 31.5%, 23.0%, 20.0%, 15.8%, ..., 1.8%]`.
  - **Ключевой вывод для реального чата:** `verify B=16` стоит `117.7 ms` (`3.0×` дороже `B=1` `38.4 ms`), а на свободном русском принимается лишь `~2.4` токена → следующий главный рычаг после `C1i-3` (`SplitK=4`) — **adaptive `verify` / `confidence cut` (`rows=4..8` при низкой уверенности драфтера)** + `C2` batching!
- **Проверка по Gemini Notebook (`Intel DG2 / Arc A770 Optimization Docs`, Xe-HPG PRM):** на DG2/A770 **нет pure-BF16 vector ALU** (*"Instructions with pure bfloat16 operands are not supported"*) — только mixed-mode через FP32 с `RNDZ`, `ExecSize<=8` и без broadcast; BF16 нативен только в `dpas`/`dpasw`. Это объясняет провал `pure_bf16` в микро-бенче `v6` и успех scale-factored `INT4Sym` (`d3d4692`).
- **Тесты (`b4230a1`):** `SessionTests`, `Dflash2E2ETests`, `PpTests` (virtual + `--real-pp`) — **PASS**.
- **Ревью и ресерч:** `C:\aila\_research\reports\C1-review.md` (Should-fix #1, #2, #4 закрыты в `b4230a1`), `C:\aila\_research\reports\urakozz-intel-arc-notes.md`.

### Дальнейший план (приоритет — скорость реального чата, не только шаблона)

1. **C1i — Перевести `Muse-Glimmer-1.5-30B-assistant` в `INT4Sym` (и дожать `verify` `M=16`):**
   - Сейчас `L0Prof`: `backbone = 18.06 ms` (`mlp = 2.53 ms/слой`) на NF4 LUT; порт драфтера на scale-factored `INT4Sym` (`d3d4692`) даст ожидаемо `~8–10 ms` (`−8..−10 ms/шаг` на **любом** тексте).
   - Для `verify`: `fact_b128_sk4` (`v7`: `attn_gate 0.152→0.108`, `qkv 0.154→0.141`, `mlp_down 0.461→0.438 ms`) + быстрый fused reduce; убрать оставшийся Should-fix #3 из `C1-review.md` (кап `BeginAuxCapture(Muse)` на `sliding_window + block_size`).
2. **C2 — Батчинг `B=2..4..8` на `PP=2` + `SupportsPipelinePingPong`:**
   - Не зависит от `EAL` драфтера; кратно растит суммарный throughput (на A770 `M=4` почти бесплатен по весам).
3. **C3 — ЗАКРЫТ (24.12, `bench_c3_allreduce.cpp`): NO-GO для naive WDDM `Execute+Sync` TP.**
   - PCIe топология: Socket 0 = GPU `0 (05:00)` + `1 (09:00)`, Socket 1 = GPU `2 (85:00)` + `3 (89:00)`; `zeDeviceCanAccessPeer = 0` на всех 6 парах.
   - `13.3 KB` host-pinned AllReduce (`p90`): pair `167–211 us` (`COPY_ENG`) / `186–223 us` (`COMPUTE`); `all4` `237 us` (`COPY_ENG`) / `254 us` (`COMPUTE`) — ×3–4.6 выше порога `55 us` (`18–26 ms/tok` только на sync).
   - Вывод: фокус на **`2×PP=2` + `C2` batching + `C1i`**. TP — только как R&D через persistent host-mapped spin-wait без `Execute+Sync`.
4. **Опциональные R&D (по `urakozz-intel-arc-notes.md`):** Hadamard `l0-int8` prefill (FWHT на GPU при загрузке), гибрид `DFlash-2 + Prompt Lookup`, а также остаток `Phase A` (`A2b`, `A3c`, `A6b`).

*(Ниже — архивный снимок от 24.12 по итогам Фазы B.)*

---

## Где мы (архив Фазы B, 2026-12-24, оркестратор Antigravity)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` (приёмник `fix/mg15-p0`) | после мержа `1dbf93f`+STATE | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `5ffbe2d` | origin `savvadesogle/Aurex` — запушено |

Пара `Aila` (`fix/mg15-p0` → `feat/muse-glimmer-15`) ↔ `Aurex@5ffbe2d` — **всегда указывать оба sha**: Aila собирается из исходников Aurex.

### Итоги Фазы B (24.12, `INT4Sym`, `PP=2 (0,1)`, `shared_ctx=1`, `-Runs 3`)

| этап | `26,26` Q8 `p=80` | `26,26` Q8 `p=1700` | `30,22` NF4 `p=80` | `30,22` NF4 `p=1700` | prefill / TTFT |
|---|---|---|---|---|---|
| Базлайн Coddy (`38c50f8`+A1+A2) | `24.07` | `22.08` | `25.18` | `23.08` | warmup `14.69s`, TTFT `p=1700` `17.15s` |
| **B3** (`22085f7`, `micro_chunk=512`) | — | — | — | — | TTFT `15.10s` (`26,26`) / `15.37s` (`30,22`) |
| **B1** (`d0464dc`, GQA-16 split-K) | `23.92` | `22.41` | `24.95` | `23.23` (`16K: 19.20→19.93`) | — |
| **B5** (`Aurex 024654e` / `Aila 5ceeb3c`) | — | — | `24.97` | `23.40` | warmup **`0.96s` (15.3×)**, TTFT **`2.10s` (7.2×)** / `2.31s` (6.7×) |
| **B2** (`372ff2f` + `ec7ddec`, L0 relay+argmax) | `24.72` | `23.12` | `25.79` | `24.11` | `send=0 recv=0 d2d=0` (`−0.94..−1.08 ms/tok`) |
| **B4-5** (`Aurex 5ffbe2d`, block_store Y) | `24.87` | `23.20` | `25.91` | `24.25` | `−0.15..−0.24 ms/tok` |
| **B4-1..4+S1** (`a96ca68`, L0 micro-opts) | **`24.96`** | **`23.34`** | **`26.02`** (пик `26.11`) | **`24.35`** | warmup **`0.91s` (16.1×)** |

- **Качество `INT4Sym (0,1)` vs `BNB-NF4 (2,3)` (`--backend auto`, `compare_quality.py`, 192 tok):** `en_math` `23.95 vs 21.46 tok/s` (prefix `0.541`), `ru_tech` `23.75 vs 22.89`, `json_code` `24.26 vs 23.11`, `fact_en` `23.77 vs 22.59` — все 4 промпта когерентны, `INT4Sym` быстрее на `+3.8..+11.6%` end-to-end. Лог: `logs\bench\int4sym_vs_nf4_quality.json`.
- **Ревью:** `B1-review.md` (OK), `B2-review.md` (CHANGES REQUESTED → закрыто в `ec7ddec`), `B3-review.md` (OK), `B4-review.md` (PASS, M2 закрыт в `1dbf93f`), `B5-review.md` (PASS).
- **Дополнительно закрыты (1dbf93f):** `A3d` (`!is_standard_nf4_qmap_`), `A6c` (`--lora` guard для `aila_int4sym` + `docs/MuseGlimmer_A770.md`), строгий `read_int_raw`, `B4 M2`.
- **Gemini Notebook (`Intel DG2 / Arc A770 Optimization Docs`, 138 источников):** добавлен `sycl_ext_oneapi_matrix.asciidoc` rev 13 + свежие доки oneAPI 2025–2026 (`C:\aila\_research\reports\dg2-oneapi-docs-update.md`).
- **Остаётся в бэклоге:** Phase A (`A2b`, `A3c`, `A6b`) и Phase C (`C1–C1f` DFlash-2 на PP=2, `C2` батчинг `B=2..4` / ping-pong, `C3` AllReduce микробенч).

*(Ниже — архивный снимок от 23.12.)*

---

## Где мы (обновлено 2026-12-23, оркестратор Coddy)

| репо | ветка | HEAD | push |
|---|---|---|---|
| `C:\aila\Aila` | `feat/muse-glimmer-15` | `32c47d4` | origin `savvadesogle/Aila` — запушено |
| `C:\aila\Aurex` | `feat/int4sym-kernels` | `35afafb` | origin `savvadesogle/Aurex` — запушено |

Пара `Aila@32c47d4 ↔ Aurex@35afafb` — **всегда указывать оба sha**: Aila собирается из исходников Aurex
(`build.ps1 -AurexDir C:\aila\Aurex`), «Aila зелёная» без sha Aurex ничего не значит.

Рабочие ветки прохода Coddy (создаются от `32c47d4`): `fix/mg15-p0` (корректность A1–A6),
`perf/mg15-b` (оптимизации B1–B5). `feat/muse-glimmer-15` — ветка-приёмник и ветка PR пользователя.

Модели: `T:\models\meta-models\Muse-Glimmer-1.5-30B` (BNB NF4, базовая),
`T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym` (21.04 GiB, сконвертирована 23.12, `mean_rmse=0.000649`).

## Сборки и тесты

- Бенч-харнесс: `C:\aila\_research\mg15_pp\bench_real.ps1` (по умолчанию `build-server\AilaServer.exe` +
  `build-aot\AilaWorker.exe`, `--backend muse_glimmer_nf4`, `--pp-devices 0,1 --pp-split 26,26`, порт 8080).
  Логи: `C:\aila\_research\mg15_pp\logs\bench\<name>_<ts>.json|log`.
- Сборка сервера/воркера: `pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT`
  и `pwsh -NoProfile -File tools\server\build.ps1` (см. `AGENTS.md`).
- **B0 сделан (23.12, 20:15 UTC)**: `build-aot` и `build-server` пересобраны от `38c50f8` / `Aurex@35afafb`
  на стеке `oneapi-2026.1-local`; `build_info.json` → `buildId = aila-0.4.2-abi1-38c50f8…`,
  `AilaServer.exe` ждёт ровно этот worker identity. `build-w5-g5fix` (20:22 local) — старее, не опираться.
  Логи: `_research\mg15_pp\logs\build_aot_baseline.log`, `build_server_baseline.log`.
- **Baseline-тесты зелёные** (`_research\mg15_pp\logs\baseline_tests.log`, 23.12 20:15 UTC):
  `AilaMuseGlimmerSessionTests.exe` → «Muse Glimmer 1.5 parity tests passed», exit 0;
  `AilaMuseGlimmerPpTests.exe` и `--real-pp` → «ALL MuseGlimmerPpTests CHECKS PASSED», exit 0.
  Запуск: `. _research\mg15_pp\env.ps1`, env `AILA_MUSEGLIMMER_TEST_MODEL=C:\aila\_research\mg15_fixture\bnb_nf4`,
  `AILA_MUSEGLIMMER_GOLDEN=C:\aila\_research\mg15_fixture\golden.json`, затем exe из `build-aot`; exit 77 = skip (pass).
  У PP по умолчанию виртуальный сплит `AILA_PP_DEVICES=0,0 AILA_ALLOW_VIRTUAL_PP=1 AILA_PP_SPLIT=4,4`; `--real-pp` — на 2 GPU.

## Замеры (последние известные, 23.12)

| модель / сплит | prompt | tok/s | источник |
|---|---|---|---|
| NF4, `26,26`, Q8 lm_head (Phase 2.1) | 80 | 23.29 | отчёт Neon (`_research\reviews\2026-12-23\neon-rev.md`) |
| NF4, `30,22`, NF4 lm_head, `shared_ctx=1` | 80 | 24.23 | там же |
| INT4Sym, `26,26`, Q8 lm_head | 80 / 1700 | 23.95 / 22.07 | `_research\mg15_pp\logs\bench\bench_p22_i4s_01_26_26_q8_20261223_215815.*` |
| INT4Sym, `30,22`, NF4 lm_head, `shared_ctx=1` | 80 | 25.03 | `..._30_22_nf4_sc_20261223_215943.*` |
| **базлайн Coddy** INT4Sym, `26,26`, Q8 голова (бинари `38c50f8`+A1+A2) | 80 / 1700 | **24.07 / 22.08** | `logs\bench\bench_coddy_base_i4s_26_26_q8_20261224_001441.json` |
| **базлайн Coddy** INT4Sym, `30,22`, NF4 голова + `shared_ctx` | 80 / 1700 | **25.18 / 23.08** | `logs\bench\bench_coddy_base_i4s_30_22_nf4_sc_20261224_001611.json` |

Вывод: **INT4Sym как есть даёт ≈+3 %**, а не +10–45 % — рычаг не здесь; основные ms лежат в GQA-16 SDPA,
PP-реле и prefill-сериализации (см. BACKLOG фаза B).

Все A/B фазы B сравнивать с **базлайном Coddy** (24.12 00:14, worker identity `bbb0f8b0`); прошлые числа
сессии совпали с ним в пределах шума. Порядок бенча: `-PromptWords 80,1700 -GenTokens 128 -Context 8192
-Runs 3`, сплиты последовательно (`26,26` → `30,22`), не бенчить во время сборки и не забывать
пересобирать `build-server` после пересборки `build-aot` (иначе handshake mismatch, `/health` 503).

## Что проверено по коду (23.12, сверка отчётов Antigravity)

- **Подтверждено**: `EngineLoad.cpp:139-141` (ранний `return true`, обходит проверку размерностей Muse
  `:205-219`), `:388/395` (Muse грузится eager), `:439` (`!is_bitsandbytes_4bit()` → dense-путь);
  `ServerConfig.cpp:314` (только `is_bitsandbytes_4bit()`, но только в `--backend auto`, `:2424`);
  `MuseGlimmerBnb4Backend.cpp:639` (зонд `layers.0.self_attn.q_proj.scales`), `:943-949` (нулл-дереф
  `*embed_weight_` в tied-fallback), `:1861` (`micro_chunk=0` при `count<=3072`), `:1926` (D2D логитов),
  `:2087-2093` (`SupportsDecodeBatch` без PP и без INT4Sym), `.hpp:227` (ping-pong = false);
  `MuseGlimmerL0Decode.cpp:122` (сырой `aurex::Context*`), `:153` (таймаут 5 с), `:204`
  (`gemv_weight().valid()`), `:525-528` (4-байтный D2H), `:543` (`ctx.synchronize()`);
  `MuseGlimmerL0Ops.cpp:49-77` (глобальный `static s_cache` + гонка за `ze_kernel_handle_t`),
  `:427/466/547/574` (`sycl::pow`), `:652` (`% ring_rows`), `:2194/2213` (`sycl::exp`);
  `Context.hpp:743` (`synchronize()` = только SYCL `q_`, `ze_compute_queue()` не дренирует);
  `Linear.cpp:99/104-106` (`gemv_weight_` пуст при `preprocessed=false`);
  Aurex `quant_int4_nf4.cpp:822-850` (`overaligned<64>/<16>` без проверки указателей),
  `:2765` (`fast_ok` без alignment), `:2903-2904` (хардкод `<1>` в F32-absmax fallback).
- **Устарело/не подтвердилось**: «4 гарда загрузки `aila_int4sym`» — два закрыты патчем координатора
  (`MuseGlimmerBnb4Backend.cpp:359`, `Model.cpp:2445-2447`), один только для `--backend auto`, один не блокер;
  «`load()` не сбрасывает `runtime_hidden_capacity_`» — сбрасывает (`:479-481`);
  «scratch-буферы раздуваются до `micro_chunk`» — вызовы передают scratch явно (`:1719`, `:1964`).
- **Подтверждено разведкой (23.12, `_research\reports\precheck-tests-and-int4sym.md`)**: `CanUseL0DecodeStage`
  (`MuseGlimmerL0Decode.cpp:217-224`) требует **все 5 проекций INT4Sym на каждый слой** — одна негодная
  проекция выключает L0-план на всю стадию; пер-проекционного fallback на гейте нет (хотя `BuildL0DecodePlan`
  написан пер-проекционно). Загрузчик требует все 9 INT4Sym-тензоров на слой (`MuseGlimmerBnb4Backend.cpp:785-802`).
  Вывод: асимметричный `INT4Sym MLP + NF4 Attn` без правки гейта и загрузчика невозможен.
- **Не сверено построчно**: `DFlash2L0Ops.cpp:33-38` (`KernelCacheKey` без `zdev`).

## Antigravity

Swarm-доска сессии 23.12 (координатор `51cd6380…`, `neon-rev`, `carbon-rev`) — все трое числились
`RUNNING`, координатор `gemini-helium-high` упёрся в квоту (сброс 21:56Z 23.12). **Перед проходом Coddy
swarm надо остановить** — иначе он может проснуться и писать в `C:\aila\Aila`. Его отчёты вынуты в
`C:\aila\_research\reviews\2026-12-23\` (Neon, Carbon, 3 research, swarm board) + скрипт
`C:\aila\_research\tools\extract_agy_reviews.py`. Старый `C:\aila\_research\HANDOFF_STATE.md` помечен
SUPERSEDED (описывает HEAD `d2ec189`).

## Планы и отчёты (23–24.12)

- Планы патчей (готовы, read-only, реализуемы без повторного дизайна):
  `_research\plans\B1.md` (GQA-16 сплит), `B2.md` (PP-реле, 670 строк), `B3.md` (prefill: **B3.0**
  `prefillChunkSize=8192` → B3.1 `micro_chunk=512` → B3.2 Copy Engine), `B4.md` (микро-оптимизации, 6 коммитов),
  `B5.md` (INT4Sym prefill через `QuantKind`-шаблон), `A6b.md` (пер-проекционный INT4Sym).
- Аудиты: `_research\reports\audit-dflash2.md` (4 TRUE / 3 PARTIAL / 1 FALSE по блокерам DFlash-2),
  `audit-bench-harness.md` (identity-гейт, команды бенча, ловушки), `precheck-tests-and-int4sym.md`.
- Отчёты задач: `_research\reports\A1.md` (+`A1-review.md`), `A2.md` (+`A2-review.md`), `A3-A4.md`, `A5.md`, `A6a.md`.
- Важные выводы аудитов: (1) сервер режет промпт на `prefillChunkSize=512`, поэтому `micro_chunk` без поднятия
  этого лимита инертен; (2) на 30B гейт INT4Sym-GEMM сводится к `M%64==0`, т.е. хвосты `M=72/164` и `M=16`
  идут по 1.74-TFLOPS пути; (3) `AilaServer` жёстко сверяет worker identity (по коммиту) — после пересборки
  `build-aot` обязательно пересобирать `build-server`, иначе handshake mismatch и `/health` 503.

## Следующие три шага

1. **A2** (BF16-голова выключает L0Decode) → **A3/A4** (alignment-gate, `rows`-dispatch) → **A5**
   (L0-гигиена) → **A6** (`aila_int4sym` + `--backend auto`; заодно решить, ослаблять ли гейт
   «5 проекций» до пер-проекционного) — по одному субагенту, с ревью и коммитом на задачу.
   (A1 закрыт: `7744025`, ревью OK.)
2. Перф-базлайн `bench_real.ps1` на двух сплитах (INT4Sym и NF4) — от него считаются все A/B фазы B.
3. **B1** (GQA-16 SDPA группировка) — самый крупный выигрыш фазы B.
