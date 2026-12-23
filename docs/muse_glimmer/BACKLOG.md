# Muse Glimmer 1.5 — BACKLOG

Очередь задач для агентов (Coddy и Antigravity). Канон состояния — [STATE.md](STATE.md).

## Правила ведения

- **`owner`** = кто сейчас пишет. `coddy` — проход Coddy, `agy` — Antigravity, `—` — свободна.
  Перед любой правкой строку переводят в `doing` и ставят свой `owner`; закрывая — `done` + `evidence`.
- Одна задача = один коммит с заданным сообщением (`fix(muse-glimmer): A1 …` / `perf(muse-glimmer): B1 …`).
- Приёмка: сборка цели + профильный тест-бинарь; для перф-задач — A/B через
  `C:\aila\_research\mg15_pp\bench_real.ps1`, лог в `_research\mg15_pp\logs\bench\`, путь в `evidence`.
- Перф: **один пункт — один замер — один коммит**.
- Источники находок: `C:\aila\_research\reviews\2026-12-23\` (Neon, Carbon, SIMD, 2 research, swarm board).
  Строки кода сверены 23.12 (см. STATE.md, «Что проверено по коду»).

## Фаза 0 — подготовка (владелец: coddy)

| id | тема | файлы | критерий приёмки | owner | статус | evidence |
|---|---|---|---|---|---|---|
| B0 | Пересобрать и прогнать тесты от `38c50f8`/`35afafb` | `build.ps1`, `tools\server\build.ps1` | `AilaMuseGlimmerSessionTests` и `AilaMuseGlimmerPpTests` зелёные; в STATE записаны sha и время сборки | coddy | done | 23.12 20:15 UTC: `build-aot`+`build-server` от `38c50f8` (стек `oneapi-2026.1-local`, `buildId=aila-0.4.2-abi1-38c50f8…`); `logs\baseline_tests.log`: SessionTests «parity tests passed» exit 0, PpTests и `--real-pp` «ALL CHECKS PASSED» exit 0 |

## Фаза A — корректность (быстрые, без бенчей; по одному субагенту)

### Перф-базлайн (24.12 00:14–00:16 local, бинари `38c50f8`+A1+A2, worker `bbb0f8b0`)

| конфиг (INT4Sym, PP=2, GPU 0,1) | prompt 80 (241 ток.) | prompt 1700 (2120 ток.) | лог |
|---|---|---|---|
| `26,26`, Q8 голова, `AILA_MUSE_DECODE_GRAPH=1` | 24.07 tok/s | 22.08 tok/s | `logs\bench\bench_coddy_base_i4s_26_26_q8_20261224_001441.json` |
| `30,22`, NF4 голова, `+AILA_PP_SHARED_CTX=1;AILA_MUSE_LM_HEAD_NF4=1` | 25.18 tok/s | 23.08 tok/s | `logs\bench\bench_coddy_base_i4s_30_22_nf4_sc_20261224_001611.json` |

Прошлая сессия (Antigravity, `c1ba884`): 23.95/22.07 и 25.03/22.96 — в пределах шума, т.е. A1/A2 перф-нейтральны.
Медиана из 3 прогонов; run1 всегда холодный (≈5–8 s лишних), поэтому `-Runs 3` минимум. Параметры: `-PromptWords 80,1700 -GenTokens 128 -Context 8192`.

| id | тема | файлы | критерий приёмки | owner | статус | evidence |
|---|---|---|---|---|---|---|
| A1 | нулл-дереф `*embed_weight_` в tied-fallback: брать `Tensor*` из `require_bf16(...)`, а не член-указатель (на follower `embed_weight_ == nullptr`); + тест follower-стадии с tied-головой | `MuseGlimmerBnb4Backend.cpp:943-949`, `:719`, `:492` | тест падает до фикса (сегфолт/исключение) и проходит после; `AilaMuseGlimmerPpTests` зелёный | coddy | done | `7744025` (+9/−3 `MuseGlimmerBnb4Backend.cpp`, +69 `tests/models/MuseGlimmerPpTests.cpp`, tied-fixture строится в `tmp/`); build OK, SessionTests/PpTests/`--real-pp` exit 0; ревью OK (nit-ы: 2 нит-а по тесту, `== nullptr` vs `!ptr`); отчёты `_research\reports\A1.md`, `A1-review.md` |
| A2 | BF16 zero-copy голова молча выключает L0Decode (`gemv_weight().valid()` пуст при `preprocessed=false`): резолвить вес из `weight()` под `enable_bf16_gemv() && H%8==0`; + тест, что L0-план реально строится | `MuseGlimmerL0Decode.cpp:204`, `Linear.cpp:99/104-106`, `MuseGlimmerBnb4Backend.cpp:938-939/948-949` | `AilaMuseGlimmerSessionTests` зелёный; тест утверждает, что при BF16-голове L0Decode включён | coddy | done | `699b9c6` (`dense_lm_head_gemv_weight()`, гейт + план + запуск; тест `tests/inference/MuseGlimmerSessionTests.cpp` пинит `head=bf16`, L0-vs-eager `max_abs_diff=0.0078`); build OK, 3 теста exit 0; ревью OK, 1 should-fix (сила теста) → A2b, 4 nit-а; `_research\reports\A2.md`, `A2-review.md` |
| A2b | should-fix из ревью A2: batch/mixed/continuation-сравнения ослаблены до golden-допуска 0.05 — вернуть строгую границу (сравнение с forced-eager single-row или более узкий inter-path bound); попутно nit-ы (`ScopedEnv`, `lm_head.out_features()`, устойчивость к внешним env-флагам) | `tests/inference/MuseGlimmerSessionTests.cpp:1553, 1578-1599, 1084-1126, 849-891`, `MuseGlimmerL0Decode.cpp:56-71` | парность остаётся, но с явным узким допуском; тест не ломается при внешних `AILA_MUSE_DECODE_GRAPH=0` | coddy | todo | ревью: `_research\reports\A2-review.md` |
| A3 | alignment-gate для `Gemm4BitFastEsimdKernel` (`overaligned<64>/<16>` без проверки указателей) — как в `quant_nf4_gemm.cpp:1272` | `quant_int4_nf4.cpp:822-850`, диспетчеры `:951`, `:2734`, `:2765` | при невыровненных указателях выбирается медленный путь; добавить тест на невыровненный срез | coddy | todo | — |
| A4 | `rows`-dispatch: `<1>`-хардкод в F32-absmax fallback (`GemvNf4GateUpSwiGLUKernel<1>` при `rows>1` — молчаливая порча), отсутствие `<3>` | `quant_int4_nf4.cpp:2903-2904`, `:2656-2672`, `:2950-2953` | диспетчеризация `rows 1..4`, `rows==3` поддержан; тест на `rows=2..3` для F32-absmax | coddy | todo | — |
| A5 | L0-гигиена: инвалидация сессионных `l0_plan_` в `SetExecutionPolicy`; сброс `pp_transport_`/`stage_cfg_` при reload; зафиксировать в коде правило «`ctx.synchronize()` дренирует только SYCL-очередь» (`needs_sycl_sync`) | `MuseGlimmerBnb4Backend.cpp:1084-1097` и reset-блок `load()` `:466-493`, `MuseGlimmerL0Decode.cpp`, `Context.hpp:743` | смена политики/перезагрузка не оставляют старый план; комментарий и флаг `needs_sycl_sync` на месте | coddy | todo | — |
| A6a | `aila_int4sym` в `InferServerBackendFromModelDir` (ломается только `--backend auto`) и ранний `return true`, обходящий проверку размерностей Muse | `ServerConfig.cpp:313-328`, `EngineLoad.cpp:139-158,220-222`, `tests/server/ServerV4Tests.cpp` | `--backend auto` стартует INT4Sym-модель; валидация размерностей Muse выполняется | coddy | done | `107ea19`: `MuseGlimmer`-кейс принимает `quant_method=="aila_int4sym"` (имя бэкенда остаётся `muse_glimmer_nf4`), проверка размерностей вынесена в `muse_dimensions_ok` и бежит на обоих путях; тесты `muse_nf4`/`muse_int4sym`/`muse_gptq`; сборки build-aot+build-server OK (identity `3ce6275`), `AilaServerV4Tests` + 3 Muse-теста exit 0; ревью OK (1 should-fix вне диффа → A6c, 3 nit-а); `_research\reports\A6a.md`, `A6a-review.md` |
| A6c | should-fix из ревью A6a (пре-существующее): LoRA-гейт `EngineLoad.cpp:444` смотрит только на `is_bitsandbytes_4bit()` → `aila_int4sym` + `--lora` идёт в dense-merge (у Muse нет `apply_lora`); + доки всё ещё описывают Muse как BNB NF4 only (`docs/inference-server.md:27`, `README.md:63`, `docs/MuseGlimmer_A770.md:3,7,36`) | `src/engine/EngineLoad.cpp:444`, `docs/inference-server.md`, `README.md`, `docs/MuseGlimmer_A770.md` | `--lora` с `aila_int4sym` отвергается явно (или поддерживается); доки упоминают INT4Sym | coddy | todo | ревью: `_research\reports\A6a-review.md` |
| A6b | Пер-проекционный INT4Sym: убрать зонд `layers.0…q_proj.scales` и all-or-nothing ветку (`MuseGlimmerBnb4Backend.cpp:637-640`, `:785-836`), грузить attention и MLP независимо (INT4Sym **или** NF4), гейт L0 пер-проекционный (`MuseGlimmerL0Decode.cpp:236-249`), счётчики `int4sym_slots_/total_slots_`; нужна новая фикстура `mixed_int4sym_nf4` + тест-цель `AilaMuseGlimmerMixedInt4SymTests` | `MuseGlimmerBnb4Backend.hpp:395`, `.cpp:493,637-640,785-836,843-852,1085-1086`, `MuseGlimmerL0Decode.cpp:45-49,236-249` | смешанный чекпоинт грузится и идёт через L0; чистый INT4Sym и чистый NF4 не регрессируют | coddy | todo | план: `_research\plans\A6b.md`; риск: смешанный чекпоинт пока никто не производит — `convert_to_int4sym.py --mlp-only` даёт BF16 attention, нужен режим `--attn nf4` |

## Фаза B — перф (каждая задача = A/B-замер)

| id | тема | файлы | критерий приёмки | owner | статус | evidence |
|---|---|---|---|---|---|---|
| B1 | GQA-16: группировка 16 Q-голов на KV-голову (2 kv × 16 splits) + `& (ring_rows-1)` вместо `%` | `MuseGlimmerL0Ops.cpp:594-719` (`:652`), `AttentionOps.cpp:4660-4780`, `MuseGlimmerL0Decode.cpp:405-407` | A/B: −2.5…3.2 ms/tok на 2K, −10…15 на 16–32K; `send.dc0==0`, `spillMemSize==0` | coddy | todo | план: `_research\plans\B1.md` (32 WG = 2 kv × 16 split, slice→`q_local = slice&15`/`half = slice>>4`, partials 266 240 Б + reduce-ядро, `template<bool Pow2Ring>`, env `AILA_MUSE_ATTN_GQA_SPLIT`) |
| B2 | PP=2 реле: L0-вставка H2D/D2H 13.3 КБ, tail-`argmax` в `cl1` вместо 404 КБ D2D, убрать 4-байтный D2H — **только после A5** | `MuseGlimmerBnb4Backend.cpp:1027, 1893-1924`, `MuseGlimmerL0Decode.cpp:525-550`, `MuseGlimmerBnb4Backend.hpp:168-187` | A/B: −0.6…1.1 ms/tok; гонки SYCL↔L0 нет (тест + `needs_sycl_sync`) | coddy | todo | план: `_research\plans\B2.md` (670 строк; pinned-слот 13 312 Б, D2H в `cl0`/H2D в `cl1`, tail-argmax в `cl1`, `host_token_ids` вместо 4-байтного D2H, `Session::SyclDirty_` + `mark_sycl_dirty()`; caveat: на Windows `shared_ctx` по умолчанию 0 → B2a инертен без `AILA_PP_SHARED_CTX=1`) |
| B3 | `micro_chunk=512` при `count>=1024`; меж-GPU-копии на Copy Engine `ordinal 1` | `MuseGlimmerBnb4Backend.cpp:1861`, `ServerConfig.cpp:2470-2472`, `InterGpuTransport.cpp:67-209` | A/B TTFT на prompt≈1700: ×1.5–1.67 | coddy | todo | план: `_research\plans\B3.md`. **Порядок: B3.0 → B3.1 → B3.2**: сервер режет промпт на `prefillChunkSize=512` (`Request.cpp:317-329`), поэтому B3.1 без B3.0 инертен; B3.0 = `prefillChunkSize=8192` для Muse при PP (`ServerConfig.cpp:2470-2472`); B3.1 = `:1861` `count<1024→0`, `≤3072→512` (2120 ток. → 5 чанков, TTFT 18.8 s → 9.7–11.1 s, ×1.69 при 30/22, ×1.93 при 26/26); VRAM: scratch не растёт (уже `min(…,512)` = 114.5 MiB/стадия), `hidden` 27.62→6.5 MiB. B3.2 (CE `ordinal 1` через `ctx.aurex().copy_async`, обязательный `queue().wait_and_throw()` перед CE-копией, mutex на `aurex::Context`, kill-switch `AILA_PP_TRANSPORT_CE`) — честный выигрыш ≤13 ms, т.е. нейтрален. Бенч B3 — только со свежим сервером на каждую ногу: prefix-cache (`cached_tokens=2119`) прячет prefill в повторах |
| B4 | дешёвый пакет: `sycl::pow`→`native::exp2`, GRF-кэш fused-norm, параллельные K/V в `prepare_qkv`, `exp2`-эпилог SDPA в SLM, коалесценция 2-байтных store | `MuseGlimmerL0Ops.cpp:427/466/547/574`, `:265-373`, `:376-437`, `:693-710`; `quant_int4_nf4.cpp:1216, 2043/2214` | суммарно −0.5…1.2 ms/tok, каждый подпункт — отдельный замер | coddy | todo | план: `_research\plans\B4.md` (6 независимых коммитов; только RoPE `pow→exp2` не bit-identical, `kLog2ThetaOver64 = log2(500000)/64 = 0.29580577f`; горячая ветка Aurex — `KSplit>1` `:2043/:2214`, НЕ `:2027`; применять после B1 — тот же файл) |
| B5 | INT4Sym prefill: порт `128x256` из `quant_nf4_gemm`, fused `gemm_int4_gate_up_swiglu_bf16`, путь для `M%64!=0` | `quant_int4_nf4.cpp:2751-2799`, `MuseGlimmerBnb4Backend.cpp:1218-1223, 1393-1432` | ×2.5–4 prefill; ×5–8 на `M=16` (DFlash-2 verify) | coddy | todo | план: `_research\plans\B5.md` (шаблон `QuantKind` в `quant_nf4_gemm.cpp`; `M 5..64` → 64×128, хвост → 128×128, чанк → 128×256; на 30B гейт `M%64==0` → хвосты `M=72/164` и `M=16` сейчас на 1.74 TFLOPS; 4-я публичная операция в `ops.hpp:226`) |

## Фаза C — после B

| id | тема | файлы | критерий приёмки | owner | статус | evidence |
|---|---|---|---|---|---|---|
| C1 | DFlash-2 на PP=2 — **разблокировать**: снять запрет `InitMuse` (`DFlash2Runtime.cpp:591-598`), Muse tap-relay (tap 26 бесплатно из `buf_.hidden` стадии 0, 38/50 — реле), multi-row verify на многостадийности (`ForwardLegacyLogits:1632-1635` бросает) | `DFlash2Runtime.cpp`, `MuseGlimmerBnb4Backend.cpp`, `DFlash2DraftModel.cpp` | PP=2 + DFlash-2 работает, A/B spec-decode | — | todo | аудит: `_research\reports\audit-dflash2.md` (TRUE 4 / PARTIAL 3 / FALSE 1); НЕ блокеры: `SupportsPipelinePingPong` на `.hpp:227`, молчаливый пропуск tap уже исправлен в `c643e6b` — теперь бросает (`:1712-1719`) |
| C1b | `KernelCacheKey` без `zdev` (`DFlash2L0Ops.cpp:33-38,51`) — копировать подход `MuseGlimmerL0Ops.cpp:30-37,52` | `DFlash2L0Ops.cpp:33-38,51` | при `AILA_PP_SHARED_CTX=1` и двух устройствах ядро выбирается по устройству | — | todo | аудит: TRUE |
| C1c | lm_head для `rows 5..16` крутит 4-строчный GEMV 4 раза → 4× чтения vocab (~5.7 ГБ NF4 / ~11.1 ГБ Q8 на шаг) | `MuseGlimmerBnb4Backend.cpp:1516-1534, 1556-1566` | один проход по vocab на `rows≤16` (XMX-путь или batching строк) | — | todo | аудит: TRUE |
| C1d | fused SwiGLU отключён при `rows<32` (`Bnb4BitLinear.cpp:843`, decode `:790`) → `B=16` идёт unfused (+2 запуска/слой) | `src/ops/Bnb4BitLinear.cpp:843,790` | `rows=16` идёт через fused-путь (или порог снижен с тестом) | — | todo | аудит: TRUE |
| C1e | нет multi-row L0-плана для verify (`rows==1` только, `:1700,:1736`) → ~1000–1300 eager-запусков на шаг verify | `MuseGlimmerBnb4Backend.cpp:1700,1736` | L0-план для `rows` 2..16 (или хоть для 16) | — | todo | аудит: TRUE |
| C1f | драфт NF4: нет быстрого `rows==15` (`DFlash2DraftModel.cpp:2071` хардкод `rows==8`); W8A16 `rows 15` уже покрыт (`DFlash2L0Ops.cpp:1555-1575`) | `DFlash2DraftModel.cpp:2071` | `rows==15` для NF4-драфта | — | todo | аудит: PARTIAL (перф, не блокер) |
| C2 | Батчинг `B=2..4` на PP=2 + `SupportsPipelinePingPong` | `MuseGlimmerBnb4Backend.cpp:2087-2093`, `.hpp:227` | A/B против 24 tok/s; цель ~75–85 tok/s на пару | — | todo | — |
| C3 | Микробенч `13.3 KB AllReduce` (intra-socket vs cross-socket, `BIAS_UNCACHED`) перед решением по TP | — | Go/No-Go порог: `< 55 us` p90 cross-socket | — | todo | — |

## Ссылки

- Отчёты-источники: `C:\aila\_research\reviews\2026-12-23\` (`neon-rev.md`, `carbon-rev.md`,
  `research-1-aurex-bxdmuse.md`, `research-2-backend-audit.md`, `research-3-simd-esimd-xmx.md`,
  `coordinator-board.jsonl`, `README.md`).
- Полные отчёты субагентов: `C:\aila\_research\reports\<task-id>.md`.
- Логи бенчей: `C:\aila\_research\mg15_pp\logs\bench\`.
- Планы/аудиты: `C:\aila\_audit_muse_glimmer_15\`, `C:\aila\_research\glimmer15-aila-plan.md`,
  `C:\aila\_research\pp_blueprint.md`, `C:\aila\Aila\docs\MuseGlimmer_A770.md`.
