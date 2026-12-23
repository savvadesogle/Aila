# Muse Glimmer 1.5 — STATE

Канон «где мы». Обновляет **оркестратор** после каждого коммита/мержа. Задачи — в [BACKLOG.md](BACKLOG.md).
Правила: работать только внутри `C:\aila`; код и коммиты — по-английски, ответы — по-русски.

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
- `build-server` (8 exe, mtime 23.12 21:33 local) и `build-aot` (95 exe, 23.12 21:58 local) — пересобраны
  в сессии Antigravity; `build-w5-g5fix` старее (20:22) — на него не опираться.
  **Актуальность обоих каталогов относительно `32c47d4` не подтверждена** — задача B0.

## Замеры (последние известные, 23.12)

| модель / сплит | prompt | tok/s | источник |
|---|---|---|---|
| NF4, `26,26`, Q8 lm_head (Phase 2.1) | 80 | 23.29 | отчёт Neon (`_research\reviews\2026-12-23\neon-rev.md`) |
| NF4, `30,22`, NF4 lm_head, `shared_ctx=1` | 80 | 24.23 | там же |
| INT4Sym, `26,26`, Q8 lm_head | 80 / 1700 | 23.95 / 22.07 | `_research\mg15_pp\logs\bench\bench_p22_i4s_01_26_26_q8_20261223_215815.*` |
| INT4Sym, `30,22`, NF4 lm_head, `shared_ctx=1` | 80 | 25.03 | `..._30_22_nf4_sc_20261223_215943.*` |

Вывод: **INT4Sym как есть даёт ≈+3 %**, а не +10–45 % — рычаг не здесь; основные ms лежат в GQA-16 SDPA,
PP-реле и prefill-сериализации (см. BACKLOG фаза B).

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
- **Не сверено построчно**: `MuseGlimmerL0Decode.cpp:217-224` (требование «все 5 проекций INT4Sym» —
  блокирует асимметричный `INT4Sym MLP + NF4 Attn`), `DFlash2L0Ops.cpp:33-38` (`KernelCacheKey` без `zdev`).

## Antigravity

Swarm-доска сессии 23.12 (координатор `51cd6380…`, `neon-rev`, `carbon-rev`) — все трое числились
`RUNNING`, координатор `gemini-helium-high` упёрся в квоту (сброс 21:56Z 23.12). **Перед проходом Coddy
swarm надо остановить** — иначе он может проснуться и писать в `C:\aila\Aila`. Его отчёты вынуты в
`C:\aila\_research\reviews\2026-12-23\` (Neon, Carbon, 3 research, swarm board) + скрипт
`C:\aila\_research\tools\extract_agy_reviews.py`. Старый `C:\aila\_research\HANDOFF_STATE.md` помечен
SUPERSEDED (описывает HEAD `d2ec189`).

## Следующие три шага

1. **B0**: пересобрать `build-aot` + `build-server` от `32c47d4`/`35afafb`, прогнать
   `AilaMuseGlimmerSessionTests` / `AilaMuseGlimmerPpTests` — зафиксировать зелёный baseline здесь.
2. **A1** (нулл-дереф tied lm_head) → **A2** (BF16-голова выключает L0Decode) → **A3/A4** (alignment-gate,
   `rows`-dispatch) — по одному субагенту, с ревью и коммитом на задачу.
3. **B1** (GQA-16 SDPA группировка) после перф-базлайна `bench_real.ps1` на двух сплитах.
