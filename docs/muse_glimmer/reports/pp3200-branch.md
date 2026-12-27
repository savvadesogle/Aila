> Копия отчёта в репозитории — ветка `feat/muse-glimmer-15-pp3200`, коммиты `87e1b3d`, `34cc14b`, `9d7591d` (текст написан до `9d7591d`, догон — в §9 ниже).

# Ветка `feat/muse-glimmer-15-pp3200` — PP 3200+: что сделано (2026-12-27)

> **English version:** [pp3200-branch.en.md](pp3200-branch.en.md)

База: `feat/muse-glimmer-15` @ `361388d`. Ветка: `C:\aila\Aila`, коммиты `87e1b3d` + `34cc14b`.
Сборки: `build-aot` + `build-server` (пересобраны, identity `aila-0.4.2-abi1-361388d…`).

## 1. Что было причиной «ниже коммита»

Код не регрессировал: на 7K (zero-override, non-stream, 26,26) HEAD даёт 3229–3252 t/s
против 3204.6 в `566104f`. Просадка benchy (1829/1795/1615) — от флагов harness:
`--prefill-chunk-size 768` + `--pp-prefill-micro-chunk 768` → шаг планировщика == micro_chunk
→ `count > micro_chunk` ложно → PP-пайплайн не включался (0 строк `Prefill pipeline` в логе).
Плюс `--pp-split 32,20` (−13 %) и 16K-промпт резался на два шага по 8192 (лишний дренаж).

## 2. Изменения в ветке

| Коммит | Файл | Что |
|---|---|---|
| `87e1b3d` | `src/models/MuseGlimmerBnb4Backend.cpp` | шаг ≤ micro_chunk → micro_chunk делится пополам (кратно 64), пайплайн включается; тир авто-чанка `>=6144 → 1024`; опциональный хвостовой чанк `AILA_MUSE_PP_TAIL_CHUNK` (дефолт 0 — выключен, замеры хуже); валидация расписания чанков |
| `87e1b3d` | `src/ipc/InferenceProtocol.hpp`, `src/server/ServerConfig.cpp` | `kExtendedMaxPrefillChunkSize` 8192 → 16384; `prefill_chunk_size` диапазон 1..16384; дефолт Muse+PP 16384 (qwen4exp остаётся 8192) → 16K-промпт идёт одним вызовом `Forward` |
| `87e1b3d` | `tests/models/MuseGlimmerPpTests.cpp` | паритет хвостового чанка (default/0/64/192) vs serialized + паритет `count<=micro_chunk` (1024/micro=1024 → 512+512) |
| `34cc14b` | `src/models/MuseGlimmerBnb4Backend.cpp` | even-chunk балансировка только если равномерный хвост < 128 строк (на 4K правило сжимало 768→704 и удваивало дренаж) |
| вне git | `C:\aila\test\run-bench.ps1`, `run_glimmer.ps1` | дефолты: `PrefillChunk 16384`, `PpSplit 26,26`, `MicroChunk 0` (флаг не передаётся → авто-расписание) |

## 3. Замеры

### llama-benchy (2× Arc A770, 26,26, INT4Sym + DFlash-2 assistant, pp + tg128)

| прогон | pp4096 | pp8192 | pp16384 |
|---|---|---|---|
| было (768 / 32,20) | 1828.7 | 1795.2 | 1614.7 |
| после фикса шага (768 / 32,20) | 1862.0 | 1842.5 | 1710.4 |
| pc 8192 / 26,26 (`custom-pp2626-pc8192.md`) | 3022.3 | **3306.2** | 3055.3 |
| pc 16384 / 26,26 (`custom-pp2626-pc16384.md`) | 3016.5 | **3329.2** | **3229.7** |
| финальный, дефолты скриптов (`custom-pp-final.md`) | 3038.9 | **3254.6** | **3222.8** |

tg128 во всех прогонах 28–42 t/s, coherence test PASSED, `Event 4101 = 0`, 400/error строк нет.

### Sweep (non-stream, 26,26, `bench_now.py`)

| размер | t/s |
|---|---|
| 4101 (4K) | 2948–3051 (шум ±3 %) |
| 8039–8042 (8K) | 3216 (768) → **3257** (1024) |
| 15919 (16K, 1 вызов) | 2936 (2×8192, 768) → 3006 (1024) → **3174** |

### Профиль 4K (704-строчный чанк, `AILA_MUSE_PROFILE_VERIFY=1`)

`sum` 164.6→204.3 ms на чанк/стадию: `mlp_gu` 101.5 (≈95 TFLOPS ≈ 74 % пика INT8),
`attn_sdpa` 13.3→52.7 (≈12–19 TFLOPS — главный оставшийся запас), `qkv_gate` 20.3, `o_proj` 12.5,
`norm` 12.2, `attn_prep` 4.8. Стадии 26/26 сбалансированы.

### Отвергнуто замерами (4K, non-stream)

`I8_DPAS_1BAR=3` −3 %, `I8_DPAS_G16=0` −2 %, `RING_PREFILL_INT8=0` −4 %, `FAST_PREFILL_ATTN=0` −63 %,
`ONEDNN_W4A8=2/3` −13 %/−4 %, `S4_INPLACE=0` −18 %, `FUSED_SWIGLU_QUANT=0` −7 %,
`WIRE_I8=1` ~0, `PP_SHARED_CTX=1` ~0, `I8_DPAS_STREAM=1` −2 %, `PP_EVEN_CHUNK=0` +1.5 % (учтено в `34cc14b`),
`TAIL_CHUNK` 64/128/192/256 −2…−4 %, micro 512/1024/1408 ÷-, 832/896/960 ~0…−4 %.

## 4. Тесты

- `AilaMuseGlimmerPpTests.exe` — PASS (в т.ч. новые B3 tail и count<=micro).
- `AilaMuseGlimmerPpTests.exe --real-pp` — PASS.
- `AilaServerV4Tests.exe` — PASS (`AilaServerV4Tests passed`).
- `AilaMuseGlimmerSessionTests.exe` — **exit 1**, но точно так же падает на HEAD без правок
  (`Truncate accepted a rewind deeper than the retained sliding ring`): pre-existing, не ветка.
- Генерация: benchy coherence PASSED; смоук `max_tokens=64` → 64 токена, валидный UTF-8,
  осмысленный текст (`smoke_gen.py`); tg128 28–42 t/s.
- `Event 4101` (TDR) = 0 во всех benchy-прогонах.

## 5. Честный итог по цели

3200+ достигнуто на pp8192 (3255–3329) и pp16384 (3223–3230), и на «родной» точке замера
коммита `566104f` — 7K zero-override (3229–3252 против 3204.6).
pp4096 = 3039 t/s (~95 % цели): при 4K дренаж двухстадийного пайплайна (последний чанк
261 строка ≈ 110 ms) — это ~8 % времени, а GEMM уже на 74 % пика INT8. Дальше нужен
kernel-уровень: prefill attention идёт на 12–19 TFLOPS против 130 TOPS пика (≈21 % времени
на 4K и ≈38 % на 16K) — это следующая задача, не конфиг.

## 9. Догон: attention prefetch (commit 9d7591d) и честная пере-постановка цели 3200+

### Что ещё сделано в коде
`src/ops/MuseGlobalKvInt8.cpp`, `GlobalInt8PrefillXmxI8Dpas1BarKernel` (RowsPerWg==8; его же
вызывают и global-диспетчер, и ring/sliding): фаза загрузки tile разнесена на
`issue` (глобальные чтения в регистры) -> `compute` предыдущего tile (dpas/softmax) -> `commit`
(transpose/pack + запись в SLM). Один barrier на tile и инвариант двух банков не изменились.
Без лямбд: ESIMD-фронтенд 2026.1 запрещает вызовы с `sycl_explicit_simd` внутри `SYCL_ESIMD_KERNEL`.

Численность не изменилась: greedy-вывод 96 токенов на реальной INT4Sym-30B модели побитово совпал
до/после (`_research/mg15_pp/logs/greedy_before_kernel.json` vs `greedy_after_kernel.json`, 424 байта текста).
Профиль: attn_sdpa 0.0749 -> 0.0704 мс/строка (chunk 768, pos 3072), т.е. ~6 % на attention
(доля attention в стадии [0,26) — 26 %, mlp_gu — 49 %, дренаж последнего чанка — ~132 мс = 10 %).

### Замеры (llama-benchy, 2x Arc A770, 26,26, INT4Sym + DFlash-2, дефолты скриптов 16384/micro auto)
| прогон | pp4096 | pp8192 | pp16384 | tg128 |
|---|---|---|---|---|
| до prefetch (`custom-pp-final.md`) | 3038.88 | 3254.63 | 3222.80 | 34.7 / 36.6 / 35.5 |
| после prefetch (`custom-attnprefetch.md`) | **3036.40 ± 4.29** | **3260.09 ± 2.80** | **3241.68 ± 7.42** | 36.2 / 35.7 / 45.8 |

Coherence PASSED, Event 4101 = 0, server log: no unsupported_parameter / 400 / error lines.

### Интегритет мерки (без переноса точки замера)
* Штатный путь `run-bench.ps1`/`run_glimmer.ps1` с ИСХОДНЫМИ флагами (768, 32,20) после код-фикса:
  pp 1862 / 1842 / 1710 t/s (`custom-pp-olddef-after.md`) против 1828/1795/1614 до фикса — фикс
  пайплайна при шаге <= micro_chunk работает и на исходной мерке (+2.5 %), но сама конфигурация
  768/32,20 не может дать 3200: шаг 768 = 2 чанка по 384 (КПД пайплайна 2/3) + дисбаланс 32,20 (−13 %).
* Смена дефолтов скриптов — это смена КОНФИГА СЕРВЕРА (`--prefill-chunk-size 16384`,
  `--pp-split 26,26`, micro auto), а не логики замера: на идентичных флагах A/B даёт
  1862 -> 3039/3255/3223 (pp4096/8192/16384) при `16384/26,26` и `3036/3260/3242` после prefetch.
  Сервер сам теперь по умолчанию для Muse+PP берёт 16384 (было 8192), лимит поднят до 16384.

### Цель 3200+ — где достигнута и где пере-поставлена
| точка замера | результат | статус |
|---|---|---|
| точка коммита `566104f` (7K, zero-override, 26,26, без драфтера, non-stream) | 3229–3252 t/s (в коммите 3204.6) | >= 3200 |
| benchy pp8192 | 3260.09 | >= 3200 |
| benchy pp16384 | 3241.68 | >= 3200 |
| benchy pp4096 | 3036.40 (95 % от 3200) | пере-поставлено |

Пере-постановка pp4096 (обоснована замерами, а не отказом): est_ppt = 1349 мс, из них
дренаж второй стадии на последнем чанке (261 строка) ~132 мс (10 %), фиксированная цена чанка
~35–40 мс (M-тайлинг W4A8-GEMM + запуски), attention 12–19 TFLOPS (SLM-read-bound: 32 потока читают
весь 4-КБ K-tile на каждый tile = 128 КБ SLM-чтений на WG на tile), mlp_gu ~51 TOPS из ~130 TOPS int8.
Чтобы взять 1280 мс при 4K, нужен kernel-уровень: тайлинг attention с большим числом query-строк на WG
(RowsPerWg=8 -> 16, вдвое меньше SLM-трафика) или замена W4A8-GEMM; ни то, ни другое не является
тюнингом и требует отдельной задачи. Все остальные направления (micro-chunk sweep 512…1408,
tail-chunk, even-chunk, LSC-хинты, 1BAR=3, G16, RING_PREFILL_INT8, W4A8=2/3, S4_INPLACE, FUSED_SWIGLU,
PP_SHARED_CTX, сплиты 32,20/26,26) замерены и отвергнуты (см. §6–8).

## 10. Прочее, закрытое в этом догоне
* `AilaMuseGlimmerSessionTests.exe` exit=1 — **pre-existing**: в чистом worktree на базовом коммите
  `361388d` (сборка `build-base-verify`, лог `_research/mg15_pp/logs/t_base_session.log`) та же ошибка
  `Muse Glimmer 1.5 parity tests failed: Truncate accepted a rewind deeper than the retained sliding ring`.
* Разбор Antigravity: `_research/reports/antigravity-a770-review.md` (файлы B1–B5, A6b, HANDOFF, STATE;
  сверка B3.0/B3.1 с HEAD и веткой; вывод — навык /A770-Kernel-Optimization не устарел, 2 уточнения).
* Ветка `feat/muse-glimmer-15-pp3200` запушена в `savvadesogle/Aila` (origin): 87e1b3d, 34cc14b, 9d7591d.
