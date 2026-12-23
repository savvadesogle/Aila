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
| A2 | BF16 zero-copy голова молча выключает L0Decode (`gemv_weight().valid()` пуст при `preprocessed=false`): резолвить вес из `weight()` под `enable_bf16_gemv() && H%8==0`; + тест, что L0-план реально строится | `MuseGlimmerL0Decode.cpp:204`, `Linear.cpp:99/104-106`, `MuseGlimmerBnb4Backend.cpp:938-939/948-949` | `AilaMuseGlimmerSessionTests` зелёный; тест утверждает, что при BF16-голове L0Decode включён | coddy | todo | — |
| A3 | alignment-gate для `Gemm4BitFastEsimdKernel` (`overaligned<64>/<16>` без проверки указателей) — как в `quant_nf4_gemm.cpp:1272` | `quant_int4_nf4.cpp:822-850`, диспетчеры `:951`, `:2734`, `:2765` | при невыровненных указателях выбирается медленный путь; добавить тест на невыровненный срез | coddy | todo | — |
| A4 | `rows`-dispatch: `<1>`-хардкод в F32-absmax fallback (`GemvNf4GateUpSwiGLUKernel<1>` при `rows>1` — молчаливая порча), отсутствие `<3>` | `quant_int4_nf4.cpp:2903-2904`, `:2656-2672`, `:2950-2953` | диспетчеризация `rows 1..4`, `rows==3` поддержан; тест на `rows=2..3` для F32-absmax | coddy | todo | — |
| A5 | L0-гигиена: инвалидация сессионных `l0_plan_` в `SetExecutionPolicy`; сброс `pp_transport_`/`stage_cfg_` при reload; зафиксировать в коде правило «`ctx.synchronize()` дренирует только SYCL-очередь» (`needs_sycl_sync`) | `MuseGlimmerBnb4Backend.cpp:1084-1097` и reset-блок `load()` `:466-493`, `MuseGlimmerL0Decode.cpp`, `Context.hpp:743` | смена политики/перезагрузка не оставляют старый план; комментарий и флаг `needs_sycl_sync` на месте | coddy | todo | — |
| A6 | `aila_int4sym` в `InferServerBackendFromModelDir` (ломается только `--backend auto`) и ранний `return true`, обходящий проверку размерностей Muse; «все 5 проекций INT4Sym» — **подтверждено** разведкой (`_research\reports\precheck-tests-and-int4sym.md`): гейт `MuseGlimmerL0Decode.cpp:217-224` пер-слойный all-or-nothing, `BuildL0DecodePlan` уже пер-проекционный — решить, ослаблять ли гейт (нужно для `INT4Sym MLP + NF4 Attn`) | `ServerConfig.cpp:314`, `EngineLoad.cpp:139-141`, `MuseGlimmerL0Decode.cpp:217-224` | `--backend auto` стартует INT4Sym-модель; валидация размерностей Muse выполняется; решение по гейту применено или записано в отчёт | coddy | todo | precheck: `_research\reports\precheck-tests-and-int4sym.md` |

## Фаза B — перф (каждая задача = A/B-замер)

| id | тема | файлы | критерий приёмки | owner | статус | evidence |
|---|---|---|---|---|---|---|
| B1 | GQA-16: группировка 16 Q-голов на KV-голову (2 kv × 16 splits) + `& (ring_rows-1)` вместо `%` | `MuseGlimmerL0Ops.cpp:594-719` (`:652`), `AttentionOps.cpp:4660-4780` | A/B: −2.5…3.2 ms/tok на 2K, −10…15 на 16–32K; `send.dc0==0`, `spillMemSize==0` | coddy | todo | — |
| B2 | PP=2 реле: L0-вставка H2D/D2H 13.3 КБ, tail-`argmax` в `cl1` вместо 404 КБ D2D, убрать 4-байтный D2H — **только после A5** | `MuseGlimmerBnb4Backend.cpp:1027, 1893-1924`, `MuseGlimmerL0Decode.cpp:525-550` | A/B: −0.6…1.1 ms/tok; гонки SYCL↔L0 нет (тест + `needs_sycl_sync`) | coddy | todo | — |
| B3 | `micro_chunk=512` при `count>=1024`; меж-GPU-копии на Copy Engine `ordinal 1` | `MuseGlimmerBnb4Backend.cpp:1861`, `InterGpuTransport.cpp` | A/B TTFT на prompt≈1700: ×1.5–1.67 | coddy | todo | — |
| B4 | дешёвый пакет: `sycl::pow`→`native::exp2`, GRF-кэш fused-norm, параллельные K/V в `prepare_qkv`, `exp2`-эпилог SDPA в SLM, коалесценция 2-байтных store | `MuseGlimmerL0Ops.cpp:427/466/547/574`, `:265-373`, `:427-470`, `:693-710`; `quant_int4_nf4.cpp:1216/2027/2195` | суммарно −0.5…1.2 ms/tok, каждый подпункт — отдельный замер | coddy | todo | — |
| B5 | INT4Sym prefill: порт `128x256` из `quant_nf4_gemm`, fused `gemm_int4_gate_up_swiglu_bf16`, путь для `M%64!=0` | `quant_int4_nf4.cpp:2751-2799`, `MuseGlimmerBnb4Backend.cpp:1218-1223, 1393-1420` | ×2.5–4 prefill; ×5–8 на `M=16` (DFlash-2 verify) | coddy | todo | — |

## Фаза C — после B

| id | тема | файлы | критерий приёмки | owner | статус | evidence |
|---|---|---|---|---|---|---|
| C1 | DFlash-2 на PP=2: 4 блокера (XMX `lm_head` для `B=15/16`, L0-verify `{2,4,8,16}`, `DFlash2L0Ops.cpp:33-38` без `zdev`, эмбеддинги драфта на Stage 1) | `MuseGlimmerBnb4Backend.cpp:1507-1557`, `DFlash2L0Ops.cpp:33-38`, `DFlash2Runtime.cpp` | драфт co-locate на Stage 1; A/B spec-decode | — | todo | — |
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
