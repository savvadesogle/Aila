# Muse Glimmer 1.5 — STATE

Канон «где мы». Обновляет **оркестратор** после каждого коммита/мержа. Задачи — в [BACKLOG.md](BACKLOG.md).
Правила: работать только внутри `C:\aila`; код и коммиты — по-английски, ответы — по-русски.

## Где мы (обновлено 2026-12-24, оркестратор Antigravity)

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
