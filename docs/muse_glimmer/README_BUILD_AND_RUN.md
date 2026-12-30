# Aila — Сборка и запуск (Muse Glimmer 1.5-30B, Intel Arc A770, Windows)

> **English version:** [README_BUILD_AND_RUN.en.md](README_BUILD_AND_RUN.en.md)

Актуально для связки **`Aila@be70f701` / `d73a4b36` (`feat/mg15-pp3200-opt`) ↔ `Aurex@478d51e` (`feat/int4sym-kernels`)**.
Все предыдущие ветки (`feat/muse-glimmer-15`, `feat/muse-glimmer-15-pp3200`, `fix/mg15-p0`, `feat/mg15-stage1..s7`, `fix/a770-runtime-safety`) объединены в **`feat/mg15-pp3200-opt`**.

> **Быстрый старт (готовый лаунчер в репозитории):**
> [`tools/server/start_muse_glimmer_2xa770.ps1`](../../tools/server/start_muse_glimmer_2xa770.ps1) — автоматически подхватывает `build-server/AilaServer.exe` и `build-aot/AilaWorker.exe` и выставляет все проверенные флаги (`DFlash-2 int4sym-all`, `draft_trees`, `VerifyBatch`, `BG=1`, `fused df_qkv_6144 m1`, `AILA_PP_SHARED_CTX=1`).
> ```powershell
> # Обычный запуск (c=1..4)
> powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\server\start_muse_glimmer_2xa770.ps1 `
>   -ModelDir .\models\Muse-Glimmer-1.5-30B-INT4Sym `
>   -DraftDir .\models\Muse-Glimmer-1.5-30B-assistant `
>   -PpDevices '0,1' -PpSplit '26,26' -Context 32768 -Sessions 4 -DecodeBatch 4 -Port 8080
>
> # Максимальный длинный prefill PP (1 сессия, 93K–262K, KVQSA + tree-mask fix)
> powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\server\start_muse_glimmer_2xa770.ps1 `
>   -ModelDir .\models\Muse-Glimmer-1.5-30B-INT4Sym `
>   -DraftDir .\models\Muse-Glimmer-1.5-30B-assistant `
>   -Context 262144 -Sessions 1 -KvQsa -KvQsaTopK 256
> ```
> *Поддерживается как BF16-драфтер `Muse-Glimmer-1.5-30B-assistant` (рекомендуется), так и предквантованный `fractional_q4` `Muse-Glimmer-1.5-30B-INT4-assistant` (коммит `617c4898`: авто-деквант в BF16 при загрузке → `int4sym-all + s4_ba`).*
>
> **Актуальные замеры (`2× A770`, `PP=2 26,26`, `Event ID 4101 = 0` дельта, `be70f701`):**
> - `256 tok/slot` (`AILA_PP_SHARED_CTX=1`): `c=1: 57.99` · `c=2: 73.53` · `c=3: 78.34` · **`c=4: 100.33 t/s`** (`[26.34 / 26.05 / 25.72 / 25.09]`)
> - `512 tok/slot` (`PL=0`, `9287d2de`): `c=1: 87.67` · `c=2: 78.71` · `c=3: 90.38` · **`c=4: 104.00 t/s`** (`[29.73 / 29.84 / 29.62 / 26.01]`)
> - Живой `prefill` (`4K–16K`): `4K: 2,673–2,832` · `8K: 3,152` *(warm 3,342)* · `12K: 3,237` · `16K: 3,203 t/s`
> - Длинный `prefill` (`92,906t`, `-Sessions 1`, `NIAH=True`): dense `57.96 s (1,603 t/s)` → `-KvQsa` (`top_k=512`) `50.44 s (1,842 t/s)` → **`-KvQsa -KvQsaTopK 256` `42.85 s (2,168 t/s, −26.1% TTFT, 2,021 t/s @ 64–80K)`**!
>
> **Короткое правило выбора `-KvQsa` (13 глобальных слоёв, блоки по 4 токена):**
> - повседневная работа и быстрый длинный `PP` → **`-KvQsa -KvQsaTopK 256`** (`~1K` токенов + sink/recent);
> - сложный анализ всего огромного документа / многофайловый рефакторинг → **`-KvQsa`** (дефолтный `512`, `~2K` токенов + sink/recent);
> - короткие диалоги (`< 16K`) → **без `-KvQsa`** (быстрее и 100% точное внимание).

---

## 1. Окружение и карта GPU

| Компонент | Проверенная версия / путь |
|---|---|
| ОС | Windows 10/11 x64 |
| Компилятор / runtime | Intel oneAPI **2026.3** (совместимо с 2026.1.1+, `C:\Program Files (x86)\Intel\oneAPI\setvars.bat`) |
| oneDNN | **3.13.2** / `dnnl 2026.1` (`C:/Program Files (x86)/Intel/oneAPI/dnnl/2026.1/lib/dnnl.lib`) |
| Level Zero SDK | **1.34.0** (`C:/Program Files/LevelZeroSDK/1.34.0`) |
| Драйвер GPU | `32.0.101.9263` |
| CPU для сборки | `2× Intel Xeon E5-2699 v3` (36C / 72T, 128 GB RAM) → **`-j 32`** |
| Модели | `T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym` (target), `Muse-Glimmer-1.5-30B-assistant` (DFlash-2 Q5), `Muse-Glimmer-1.5-30B-KVQSA-13Global` (sparse 13-global адаптер, `105.7 MiB` VRAM) |

### ⚠️ Критично: соответствие Level Zero и монитора
Нумерация **Windows Task Manager не совпадает** с Level Zero (`sycl-ls`).

| `level_zero` | UUID suffix | PCI bus | Назначение |
|---|---|---:|---|
| **`0`** | `0500` | `5` | **HEADLESS** (рабочая пара) |
| **`1`** | `0900` | `9` | **HEADLESS** (рабочая пара) |
| **`2`** | `8500` | `133` | Headless (вторая пара для `2× PP=2`) |
| **`3`** | `8900` | `137` | **МОНИТОР `3440×1440`!** Не использовать для долгих/тяжёлых прогонов |

> Всегда проверяйте `Event ID 4101` (`igfxnd` TDR) в журнале Windows `System` после тяжёлых прогонов:
> ```powershell
> Get-WinEvent -FilterHashtable @{LogName='System'; Id=4101; StartTime=(Get-Date).AddMinutes(-10)} -ErrorAction SilentlyContinue | Measure-Object | Select-Object -ExpandProperty Count
> ```

---

## 2. Сборка (`AilaWorker` + тесты + `AilaServer`)

У Aila два отдельных дерева сборки:
1. **`build-aot`** — `AilaWorker.exe` и тесты (SYCL/ESIMD AOT под DG2, **oneAPI `icx-cl`**).
2. **`build-server`** — `AilaServer.exe` (HTTP/TUI/WebUI фронт, **MSVC `cl.exe`**).

> ⚠️ **`AILA_WORKER_BUILD_ID` должен совпадать** у `AilaWorker.exe` и `AilaServer.exe`, иначе при старте будет ошибка `Worker handshake identity/path isolation mismatch` (`/health 503`). Всегда пересобирайте `build-server` с актуальным `git rev-parse HEAD` после пересборки `build-aot` на новом коммите.

### 2.1 Первичная конфигурация и сборка `build-aot` (DG2 AOT + oneDNN)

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

### 2.2 Инкрементальная пересборка `build-aot`

```powershell
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
cmake --build C:\aila\Aila\build-aot --target AilaWorker AilaMuseGlimmerPpTests -j 32"
```

> **Совет по скорости сборки:**
> - На `2× E5-2699 v3` используйте `-j 32` (а не `-j 8`).
> - Избегайте правок `Aurex/include/aurex/types.hpp` без необходимости — это пересобирает все 92 объектных файла.
> - Для быстрой отладки одного ядра можно держать отдельную директорию с `-DAILA_SYCL_AOT_DG2=OFF`.

### 2.3 Конфигурация и сборка `build-server` (обязательно синхронизировать HEAD!)

```powershell
$sha = (git -C C:\aila\Aila rev-parse HEAD).Trim()
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
cmake -S C:\aila\Aila\tools\server -B C:\aila\Aila\build-server ^
  -DAILA_WORKER_BUILD_ID=""aila-0.4.2-abi1-$sha"" && ^
cmake --build C:\aila\Aila\build-server --target AilaServer -j 32"
```

### 2.4 Проверка после сборки (headless `0,1`)

```powershell
cmd /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul 2>&1 && ^
C:\aila\Aila\build-aot\AilaMuseGlimmerPpTests.exe --real-pp"
```

*(Также есть обёртка `C:\aila\Aila\build.ps1` и `C:\aila\Aila\tools\server\build.ps1`.)*

---

## 3. Основные параметры CLI `AilaServer.exe`

Вывод `AilaServer.exe --help` (поддерживаются `--opt val` и `--opt=val`):

### Модель, воркер и бэкенд
| Флаг | По умолчанию | Описание |
|---|---|---|
| `--model PATH` | — | Директория модели (`Muse-Glimmer-1.5-30B-INT4Sym` или `BNB-NF4`) |
| `--worker PATH` | рядом | Путь к `AilaWorker.exe` (например `C:\aila\Aila\build-aot\AilaWorker.exe`) |
| `--backend NAME` | `auto` | `auto` (поддерживает `aila_int4sym` и `bnb_nf4`), `muse_glimmer_nf4` и др. |
| `--model-id NAME` | имя папки | Имя модели в HTTP API (`/v1/chat/completions`) |
| `--config PATH` | `aila-server.json` | JSON-файл конфигурации |
| `--no-warmup` | off | Пропустить прогрев воркера при старте |
| `--env KEY=VALUE` | — | Передать env-переменную воркеру (можно повторять) |

### Мульти-GPU и параллелизм
| Флаг | По умолчанию | Описание |
|---|---|---|
| `--pp-devices IDS` | — | Список GPU для pipeline parallelism, например `0,1` *(НЕ задавайте `ONEAPI_DEVICE_SELECTOR` вместе с ним!)* |
| `--pp-split LAYERS` | авто | Распределение 52 слоёв по стадиям, например `30,22` (под `DFlash-2` и `lm_head` на Stage 1) или `26,26` |
| `--pp-prefill-micro-chunk N` | `auto` | Размер micro-chunk для PP prefill (`0`=выкл). Авто-тиры после `87e1b3d`: `<1024→0`, `<=3072→512`, `<6144→768`, иначе `1024`. Шаг планировщика `<= micro_chunk` (при `count >= 512`) тоже пайплинится: чанк делится пополам с округлением вверх до 64 (`((count+1)/2 + 63) & ~63`), напр. `count=1024` при `micro=1024` → `512+512` |
| `--dp-devices SPEC` | — | Data-parallel (по одному воркеру на запись) |
| `--pd-prefill-devices` / `--pd-decode-devices` | — | PD disaggregation |
| `--llm-device-selector VAL` | inherit | `ONEAPI_DEVICE_SELECTOR` только для LLM-воркера (single-GPU) |

### Контекст, батчинг и DFlash-2
| Флаг | По умолчанию | Описание |
|---|---|---|
| `--context N` | `4096` | Макс. контекст сессии (`32..1048576`) |
| `--prefill-chunk-size N` | `512` (`16384` для Muse+PP) | Токенов prefill за шаг планировщика, **`1..16384`** (`kExtendedMaxPrefillChunkSize = 16384` после `87e1b3d`). Дефолт для Muse+PP — **`16384`**, чтобы 16K-промпт шёл одним пайплинированным prefill (два шага по 8192 добавляли полный дренаж); `qwen4exp_nf4` остаётся `8192`, non-PP Muse — `512` |
| `--sessions N` | `4` | Конкурентные слоты (`1..32` на multi-GPU PP=2 после `C9-3`) |
| `--decode-batch-size N` | `4` | Размер decode-батча (`1..16` на PP=2; с `PipelinePingPong` `2×16=32` в полёте) |
| `--reuse-sessions 0|1` | `1` | Переиспользование префиксов (prefix cache; `C9-3b` перехватывает `Truncate >2048` → `Truncate(0)`) |
| `--dflash2-model PATH` | — | Директория драфтера `DFlash-2` (`Muse-Glimmer-1.5-30B-assistant`) |
| `--dflash2-quant MODE` | `nf4` | Точность драфтера (`nf4`/`q2`, `bf16`, `q1`, `q3`; для `int4sym` / `int4sym-all` задавайте через env `AILA_DFLASH2_QUANT`) |
| `--dflash2-gpu-codebooks` / `--no-dflash2-gpu-codebooks` | off | Хранить codebook'и DFlash-2 в VRAM вместо host RAM |

### HTTP, лимиты и мониторинг
| Флаг | По умолчанию | Описание |
|---|---|---|
| `--host ADDR` / `--port N` | `127.0.0.1:8080` | Адрес и порт прослушивания |
| `--api-key VALUE` | — | Bearer API-ключ (или `AILA_SERVER_API_KEY`) |
| `--cors-origin VALUE` | `*` | CORS (`*`, URL или `none`/`off`) |
| `--default-temperature N` | `0.6` | Температура по умолчанию (`0..2`) |
| `--max-new-tokens N` | `auto` | Лимит генерации (`context - 1`) |
| `--log-level LEVEL` | `info` | `verbose`, `debug`, `info`, `warning`, `error` |
| `--log-file PATH` | — | Запись лога сервера в UTF-8 файл |
| `--no-webui` / `--open` | — | Отключить WebUI / открыть в браузере |
| `--tui` (`--tui-compact`, `--tui-plain`, `--attach URL`) | — | Терминальный монитор (`AilaServer top`) |
| `--process-priority LEVEL` | `normal` | `normal`, `above_normal`, `high` |
| `--report PATH` / `--shutdown-file PATH` | — | JSON-отчёт при выходе / файл мягкой остановки |

---

## 4. Переменные окружения (Muse Glimmer 1.5)

### Prefill (`oneDNN` + `W4A8` + `INT8 KV dpas`)
| Переменная | Default | Эффект |
|---|---:|---|
| `AILA_MUSE_ONEDNN_PREFILL` | `1` | Включить `oneDNN` prefill (`s8/bf16 × s4 g64`) для `rows >= 64` |
| `AILA_MUSE_ONEDNN_S4_INPLACE` | `1` (при `ONEDNN=1`) | One-shot in-place repack весов в `oneDNN s4 format_tag::ba` (экономит `−133 MiB/GPU`, убирает `29 GB/chunk` repack) |
| `AILA_MUSE_ONEDNN_W4A8` | `1` | `0`=`bf16×s4`; **`1`**=`s8×s4 ptok + binary_mul {M,1}` (**`~3,073–3,205 t/s`**); `2`=`pgrp64`; **`3`**=`hybrid` (`ptok` на `K==6656`, `pgrp64` на `o_proj/mlp_down`, ближе к `BF16`) |
| `AILA_MUSE_FAST_PREFILL_ATTN` | `1` | Прямой ring/global GQA-16 prefill (без gather/5.2 MB mask) |
| `AILA_MUSE_XMX_PREFILL_ATTN` | `1` | ESIMD `xmx::dpas` prefill attention (`grf_size<256>`) |
| `AILA_MUSE_XMX_PREFILL_4ROW` | `1` | 4 строки/WG для XMX BF16 attention |
| `AILA_MUSE_XMX_PREFILL_32KEY` | `1` | 32-key тайл с предпакованным VNNI `B_v` в SLM |
| `AILA_MUSE_XMX_SINGLE_P` | `1` | Однопроходный BF16 `P` (16 вместо 32 `P·V dpas` + `exp2`) |
| `AILA_MUSE_FUSED_PREFILL_NORM` | `1` | Слитые prefill norms (6 → 2 ядра/слой) |
| `AILA_MUSE_FUSED_PREFILL_PREP` | `1` | Слитый `split_qkv + QK-norm + RoPE + KV store` (6 → 1 ядро/слой) |
| `AILA_MUSE_GLOBAL_KV_INT8` | `1` | Симметричный `INT8` KV для 13 NoPE-слоёв (`572.0 → 370.5 MiB` на 32K, `−35.2%`) |
| `AILA_MUSE_GLOBAL_KV_INT8_DPAS` | `1` | Нативный `s8×s8 / u8×s8 dpas K=32` в `MuseGlobalKvInt8.cpp` |
| `AILA_MUSE_RING_PREFILL_INT8` | `1` | Пре-квантизация sliding-окна 1 раз/слой (`~2 MiB` scratch, `~0 ms`) → `s8×s8/u8×s8 dpas K=32` на всех 39 sliding-слоях |
| `AILA_MUSE_I8_DPAS_8ROW` | `1` | 8-row / 16-thread вариант `INT8 dpas` (`24.8 KB` SLM) |
| `AILA_MUSE_I8_DPAS_G16` | `1` | **Полная GQA 16:1 в 1 WG** (`4×2×2=16t`) + double-buffered SLM (`32.5 KB`, `3→2` барьера/тайл) |
| `AILA_MUSE_I8_DPAS_1BAR` | `2` | **C8-1/C9-5:** `1`=4-row (`16t`), **`2`=8-row (`32t`)** full-`D=128`, `Q=4`, `dpas<8,4>`, **1 барьер/32 ключа**, `16.5 KB` SLM (`attn_sdpa 110.5→90.5 ms`); `3`=64-key (`33 KB`, −0.9% на 30K, оставлен opt-in) |
| `AILA_MUSE_FUSED_SWIGLU_QUANT` | `1` | **C8-1:** слитый `split_gate_up + silu(g)*u + quant_s8` (`ptok`/`pgrp64`) прямо в `oneDNN down_proj` (`−7.36 GB/chunk`, `mlp 183.4→160.3 ms`) |
| `AILA_MUSE_GI8_DECODE_DP4A` | `1` | **C6-3 v6:** ESIMD `dp4a` 1-thread-per-Q-head decode/verify для INT8 global KV (`30K` decode `13.4→~22.3–24.1 t/s`, быстрее BF16!) |
| `AILA_MUSE_PREFILL_CHUNK` | auto | Принудительный размер prefill micro-chunk (`64..4096`) |

### `lm_head`, PP, Decode и DFlash-2
| Переменная | Default | Эффект |
|---|---:|---|
| `AILA_MUSE_LM_HEAD_INT4SYM` | `0` | `INT4Sym` g64 `lm_head` (`681.3 MiB`, быстрее NF4/Q8) |
| `AILA_MUSE_LM_HEAD_NF4` | `0` | `NF4` `lm_head` (`~714 MiB`) |
| `AILA_PP_SHARED_CTX` | `0` | Общий SYCL-контекст между PP-стадиями (включает L0 relay/argmax) |
| `AILA_MUSE_PP_TAIL_CHUNK` | `0` | **`87e1b3d`:** опциональный короткий хвостовой чанк PP prefill (`>= 64` и только при `count >= 1024`). На 4K теряет `2–4 %` (`M=451/128` GEMM + неизменное чтение KV), поэтому **выключен**; `AILA_MUSE_PP_EVEN_CHUNK` (`1`, `34cc14b`) балансирует чанки только при равномерном хвосте `< 128` строк |
| `AILA_MUSE_VERIFY_SLIDING_XMX` | `1` | **C13-1:** `xmx::dpas<8,8,float>` BF16 4-row `SplitK=16` для 39 sliding-слоёв `verify(16)` (`64K attn 0.158→0.120 ms`, `o 0.140→0.100 ms`, чат **`+14.4..+19.2%`**, `6/6 PASS`) |
| `AILA_MUSE_LOOKUP_SPEC_S0` | `1` | **C10-2:** `SpecStage0` предрасчёт на уверенных `Prompt Lookup` стриках (`32,20`: `verbatim +24.0%`, `ru_free +1.3%`, exact) |
| `AILA_MUSE_RING_MULT` | `2` | **C11-4:** множитель sliding ring (`2/4/8`); `4` даёт rewind до `6,000+` ток. (`+80/+76 MiB/sess`, `0.48s` вместо re-prefill) |
| `AILA_MUSE_WIRE_I8` | `0` | **C12-4:** INT8 сжатие меж-GPU activation relay (вдвое меньше трафика PP=2, `+0.6..+1.0%` prefill, но `5/6` на `math_exact` → держать `0`) |
| `AILA_MUSE_KVQSA_MODEL` | — | **C12-2/2b/2d/2e/C13-2:** путь к `Muse-Glimmer-1.5-30B-KVQSA-13Global` (`105.7 MiB` VRAM; `64K verify 73.39 ms`, `120K 75.06 ms`, `240K 79.95 ms / 40.19 t/s`) |
| `AILA_MUSE_KVQSA_PREFILL` | `0` | **C12-2c v3/v4:** sparse `KVQSA` prefill (`O(T)` вместо `O(T²)`; `120K 85.3→66.3s`, **`240K 282.2→145.9s` (`1.93×`)**, `NIAH=True`) |
| `AILA_MUSE_KVQSA_PREFILL_MIN_POS` | `16384` | Порог `start_pos` включения sparse `KVQSA` prefill (ниже идёт плотный `1BAR`) |
| `AILA_MUSE_GLOBAL_KV_HOST` | `0` | **C12-2c:** выгрузка 13 global INT8 KV в pinned Host RAM (`0.00 MiB` global KV VRAM; с `KVQSA_PREFILL=1` использует `~2 MiB` gather-буфер, **`1M ctx`, `240K 153.9s / 47.30 t/s`**) |
| `AILA_MUSE_PREFIX_CACHE` | `0` | **C11-2 / C11-2b:** Host-RAM цепочечный `64t`-блочный Radix Prefix Cache + хвост `DFlash-2 ctx_kv` (`0.00 MiB` VRAM; `30K` **`0.76–0.79s (14.9–15.4×) / 56.7–66.6 t/s`**, `64K` **`0.78s (41.9×) / 52.9 t/s`** repeat, **`3.10s / 54.0 t/s`** diff-q) |
| `AILA_MUSE_PREFIX_CACHE_MB` | `4096` | Бюджет Host RAM (MiB) для `AILA_MUSE_PREFIX_CACHE` (LRU-вытеснение листьев) |
| `AILA_MUSE_VERIFY_GRAPH` | `1` *(реком.)* | L0 Command Lists для verify `M=2..16` (`C11-5`: `kMaxSlots=16`) |
| `AILA_MUSE_ADAPTIVE_VERIFY` | `0` | Адаптивное обрезание verify-строк (оставлять `0` — после `C1m` `M=8` vs `M=16` разница всего `1.3 ms`) |
| `AILA_DFLASH2_MODEL` | — | Путь к драфтеру `DFlash-2` |
| `AILA_DFLASH2_QUANT` | `nf4` | `int4sym` или **`int4sym-all`** (`Q5`, `1352.6 MB`, самый быстрый и лёгкий) |
| `AILA_MUSE_PROMPT_LOOKUP` | `1` | Гибрид Prompt Lookup + DFlash-2 (0 ms draft на повторах, greedy) |
| `AILA_DFLASH2_LOG_STATS` | `0` | Печатать `EAL`, `pos_acc`, тайминги `draft`/`verify` |
| `AILA_DFLASH2_PROFILE_L0` | `0` | Профиль L0-стадий драфтера |
| `AILA_MUSE_PP_PINGPONG` | `1` | **C9-3:** `PP=2 PipelinePingPong` на `B >= 2` (`B=2 +34.8%`, `B=16 +4.9%`, **`B=32 411.75 tok/s`** на `2× A770`) |
| `AILA_I4_16X256_SK` | `1` | **C9-4/C9-4b (Aurex):** `2`/`4` включает `BK=256 SplitK` (`mlp_down 0.325→0.297..0.312 ms`, `L0Batch B=16 +1.7%`, `B=32 +0.8%`) |
| `AILA_I4_16X256_SK_MIN_K` | `16384` | **C9-4b (Aurex):** порог `K` для `SplitK` (`16384` ограничивает `mlp_down`, исключая L2-конкуренцию с `mlp_gu`) |
| `AILA_MUSE_VERIFY_BATCH` | `1` *(в лаунчере)* | Stage 2B–2K: батчированный `oneDNN verify + DFlash-2 draft (M=32..64)` |
| `AILA_MUSE_VERIFY_BATCH_MIN_C` | `3` | Гибрид: `c<=2` `SpecPP+Tree`, `c>=3` `VerifyBatch+Tree` |
| `AILA_MUSE_SPECPP_DRAFT_TREES` | `1` | Stage 2K-B: 16-узловые деревья DFlash-2 на `c=1`/`c=2` (`L0VerifyPlan`, XMX+dp4a) |
| `AILA_MUSE_DRAFT_TREES` | `1` | Stage 2K: 16-узловые ветвящиеся деревья DFlash-2 в `VerifyBatch` (`EAL 3.01 → 3.74`) |
| `AILA_MUSE_DRAFT_TREE_CHILDREN` | `6` | Оптимальный баланс ветвления на `c=1..4` |
| `AILA_MUSE_VB_BATCH_GREEDY` | `1` | Stage 2M (`ee7e7d39`): батчированный ESIMD `greedy_stats_bf16` (`verify −5.4 ms`) |
| `AILA_DFLASH2_FUSED_QKV` | `1` | Stage 2N (`9287d2de`): fused `df_qkv_6144 m1` в `ForwardBlockBatch` (`qkv 3.07 → 1.75 ms`, `c=3: +3.15%`, `c=4: 104.00 t/s`) |
| `AILA_MUSE_VERIFY_L0_PROF` | `0` | **C9-4:** zero-barrier `zeCommandListAppendWriteGlobalTimestamp` профиль `verify(16)` по операциям |
| `AILA_MUSE_PROFILE_VERIFY` | `0` | Вывод `[VerifyProf]` по секциям *(ставит `ctx.synchronize()` → **выключать** для итоговых замеров!)* |

### Запрещённые / уже выставленные переменные
- **`SYCL_CACHE_PERSISTENT=1`** — **не включать**: Aila принудительно сбрасывает в `0` (крэш `sycl9.dll` `0xC0000005`).
- **`SYCL_UR_USE_LEVEL_ZERO_V2=1`** — **не включать**.
- `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64`, `UR_L0_USE_COPY_ENGINE=1` уже выставляются автоматически в `EnvUtils.hpp` до инициализации UR.
- `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` — нужна только при единичных буферах `>4 GB` (контексты `128K–256K`).

---

## 5. Готовые пресеты запуска

### 5.1 Zero-Override Prefill + Decode (`C9-1`: `7K 3,205–3,209 t/s`, `14K 3,064–3,072 t/s`, `30K 2,582 t/s`, `−35.2%` KV VRAM, headless `0,1`)

Все проверенные оптимизации `C8-1/C6-3 v6` включены **по умолчанию** в `C9-1` (`566104f`) — достаточно `--backend auto` (для `INT4Sym lm_head` добавьте `AILA_MUSE_LM_HEAD_INT4SYM=1`):

```powershell
$env:AILA_MUSE_ONEDNN_PREFILL='1'
$env:AILA_MUSE_ONEDNN_S4_INPLACE='1'
$env:AILA_MUSE_ONEDNN_W4A8='1'          # или '3' (hybrid)
$env:AILA_MUSE_FUSED_SWIGLU_QUANT='1'   # C8-1: слитый split_gate_up + silu + quant_s8
$env:AILA_MUSE_LM_HEAD_INT4SYM='1'
$env:AILA_MUSE_FAST_PREFILL_ATTN='1'
$env:AILA_MUSE_XMX_PREFILL_ATTN='1'
$env:AILA_MUSE_XMX_PREFILL_4ROW='1'
$env:AILA_MUSE_XMX_PREFILL_32KEY='1'
$env:AILA_MUSE_XMX_SINGLE_P='1'
$env:AILA_MUSE_FUSED_PREFILL_NORM='1'
$env:AILA_MUSE_FUSED_PREFILL_PREP='1'
$env:AILA_MUSE_GLOBAL_KV_INT8='1'       # с DP4A=1 быстрее BF16 KV и на prefill, и на decode!
$env:AILA_MUSE_GLOBAL_KV_INT8_DPAS='1'
$env:AILA_MUSE_RING_PREFILL_INT8='1'
$env:AILA_MUSE_I8_DPAS_G16='1'
$env:AILA_MUSE_I8_DPAS_1BAR='2'         # C8-1: 8-row full-D128, 1 барьер/32 ключа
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

*(`C9-1` выше — профиль `decode`; для **prefill 3200+** добавьте `--prefill-chunk-size 16384 --pp-split 26,26` и **не** передавайте `--pp-prefill-micro-chunk` — авто-расписание `87e1b3d` само выберет чанк, см. §7.)*

### 5.2 Максимальный Single-Stream Decode (`DFlash-2 Q5` + `C13-1 XMX` + `SpecStage0`, чат **`+14..19%`**, до `156 tok/s` на шаблонах)

```powershell
$env:AILA_DFLASH2_MODEL='T:\models\meta-models\Muse-Glimmer-1.5-30B-assistant'
$env:AILA_DFLASH2_QUANT='int4sym-all'
$env:AILA_MUSE_VERIFY_GRAPH='1'
$env:AILA_MUSE_VERIFY_SLIDING_XMX='1'  # C13-1 (уже default=1)
$env:AILA_MUSE_LOOKUP_SPEC_S0='1'      # C10-2 (уже default=1)
$env:AILA_PP_SHARED_CTX='1'
$env:AILA_MUSE_LM_HEAD_INT4SYM='1'
$env:AILA_MUSE_ONEDNN_W4A8='1'         # или '3' (hybrid, ближе к BF16×s4)

C:\aila\Aila\build-server\AilaServer.exe `
  --model T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym `
  --worker C:\aila\Aila\build-aot\AilaWorker.exe `
  --backend auto `
  --model-id muse-glimmer `
  --host 127.0.0.1 --port 8080 `
  --context 8192 --sessions 1 --decode-batch-size 1 `
  --pp-devices 0,1 --pp-split 32,20 --prefill-chunk-size 16384
```

*(**Почему `32,20` vs `26,26`:** для одиночного `DFlash-2` и **`C=2` `PipelineSpecPingPong`** (`--sessions 2`, **`1.78–1.90×`** суммарно) идеален **`32,20`** — Stage 1 несёт `lm_head + DFlash-2 draft`; для **чистого prefill, `B=32` PingPong и длинного контекста** лучше **`26,26`**.)*

### 5.2b Длинный контекст **`64K–240K` (VRAM)** — `KVQSA-13Global` + `KVQSA_PREFILL=1` (`240K`: TTFT `145.9s`, `verify 79.95 ms`, `dec 44.04 t/s`)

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

### 5.2c Сверхдлинный контекст **`256K–1M` / много `256K` сессий (`HOST_KV=1`)** — `0.00 MiB` global KV VRAM (`240K`: TTFT `153.9s`, `dec 47.30 t/s`)

Тот же пресет, что в 5.2b, плюс одна переменная:

```powershell
$env:AILA_MUSE_GLOBAL_KV_HOST='1'      # global INT8 KV → pinned Host RAM (6.7 GiB на 1M), +33 MiB stage / +2 MiB gather
# --context 1048576                    # 1M токенов на 2× A770 (ring в VRAM всего 80+76 MiB!)
```

*(Полезно для агентских правок с откатом >2048 токенов: `$env:AILA_MUSE_RING_MULT='4'` даёт rewind на `6,000+` ток. за `~0.48s` вместо полного re-prefill.)*

### 5.3 Максимальная многопоточная пропускная способность (`PP=2 PingPong B=32` → `411.75 tok/s` на `2× A770`, `2× PP=2` → `450 tok/s`)

На **одной** паре `PP=2 (0,1)` после `C9-3` достаточно `--sessions 32 --decode-batch-size 16` (`PipelinePingPong` включён по умолчанию, `short B=32`: **`411.75 tok/s`**, `2K B=32`: **`175.94 tok/s`**; с `AILA_I4_16X256_SK=4` — до `236.47` на `B=16` и `409.14` на `B=32`). Бенчмарк: `C:\aila\_research\mg15_pp\bench_batch_c9.py`.

Для максимального масштаба на `4× A770` запускайте **2 независимых процесса** `AilaServer.exe` на разных портах и парах (`0,1` и `2,3`). *(Помните: `GPU 3` выводит монитор `3440×1440`!)*

```powershell
# Пара 1 (headless): --pp-devices 0,1 --pp-split 30,22 --port 8084
# Пара 2 (2 и 3):    --pp-devices 2,3 --pp-split 30,22 --port 8085
```

Бенчмарк: `C:\aila\_research\mg15_pp\bench_4gpu_b32.py`.

---

## 6. Скрипты бенчмарков и проверки качества

- **Prefill / Decode A/B:** `C:\aila\_research\mg15_pp\bench_real.ps1`
  ```powershell
  pwsh -NoProfile -File C:\aila\_research\mg15_pp\bench_real.ps1 `
    -Tag my_test -Split '30,22' -PpDevices '0,1' `
    -Model 'T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym' `
    -Context 32768 -PromptWords 6000 -GenTokens 16 -Runs 3 `
    -ExtraEnv 'AILA_MUSE_ONEDNN_PREFILL=1;AILA_MUSE_ONEDNN_W4A8=1;AILA_MUSE_RING_PREFILL_INT8=1;AILA_MUSE_I8_DPAS_G16=1'
  ```
- **Живой чат + `EAL`:** `python C:\aila\_research\mg15_pp\run_live_chat.py --tag my_live --pp-devices 0,1 --split 30,22`
- **Автопроверка качества (6 неповторяющихся задач, с `env.ps1`!):**
  ```powershell
  . C:\aila\_research\mg15_pp\env.ps1
  python C:\aila\_research\mg15_pp\eval_quality_suite.py `
    --configs bf16_ref,w4a8_ptok,w4a8_hyb,gi8_kv,all_i8_g16 --max-tokens 1536
  ```
- **Свип prefill/decode по длинам (`7K/14K/30K`), сплиту PP=2 и `micro_chunk` (`--reuse-sessions 0`):**
  ```powershell
  . C:\aila\_research\mg15_pp\env.ps1
  python C:\aila\_research\mg15_pp\sweep_c82.py --mode all --gen-tokens 1 --context 36864
  ```
- **Пуш в GitHub (если протух `GH_TOKEN`):**
  ```powershell
  $env:GH_TOKEN = $null
  git -C C:\aila\Aila -c credential.helper= -c "credential.helper=!gh auth git-credential" push origin feat/muse-glimmer-15-pp3200
  ```

### Нюансы (важно)

- **`--reuse-sessions 0`**: при чистых бенчмарках prefill (`sweep_c82.py`, `llama-benchy`) задавайте `0` для честного измерения cold prefill. В обычном сервере `start_muse_glimmer_2xa770.ps1` работает стабильно со штатным `reuse_sessions=1`.
- **`reasoning_effort`**: у ATEM-шаблона Muse нет `enable_thinking`, а дефолт шаблона — `xhigh` (512), поэтому сервер
  сам подставляет уровень: `low` (8) по умолчанию, `off`/`none` → `low` (выключить размышления шаблон не умеет),
  `minimal`/`max` → `low`/`xhigh`. Переопределить дефолт: `AILA_DEFAULT_REASONING_EFFORT=medium|high|xhigh`
  (коммит `ba97229`, тест `Muse Glimmer reasoning_effort default and tier routing`).

---

## 7. PP3200: prefill-пайплайн (`feat/muse-glimmer-15-pp3200`)

Ветка `feat/muse-glimmer-15-pp3200` = код `87e1b3d`, `34cc14b`, `9d7591d`, `7f9ff30`, `ba97229` + доки `46c02f8`, `0963ee0`, `29bcc4d` поверх `361388d` (`feat/muse-glimmer-15`).
Полные отчёты: [`reports/pp3200-branch.md`](reports/pp3200-branch.md), [`reports/antigravity-a770-review.md`](reports/antigravity-a770-review.md).

### 7.1 Prefill pipeline proof in the log

Когда PP prefill реально идёт через пайплайн, `ForwardPrefillPipelinedHead` (`src/models/MuseGlimmerBnb4Backend.cpp`) пишет на **INFO** строку:

```text
[MuseGlimmer PP] Prefill pipeline: count=%d micro_chunk=%d chunks=%d tail=%d wire_i8=%d
```

Пример: `[MuseGlimmer PP] Prefill pipeline: count=16384 micro_chunk=1024 chunks=16 tail=0 wire_i8=0`.

- `count` — строк в шаге планировщика (`--prefill-chunk-size`), `micro_chunk` — фактический размер чанка **после** авто-тиров,
  балансировки (`AILA_MUSE_PP_EVEN_CHUNK`) и halving (`count <= micro_chunk`), `chunks` — число чанков,
  `tail` — действующий `AILA_MUSE_PP_TAIL_CHUNK` (`0` = выкл), `wire_i8` — `AILA_MUSE_WIRE_I8` (`1` = активен).
- **Строки нет → пайплайн не включился:** head-only (`--pp-devices` не задан), `AILA_PP_PREFILL_MICRO_CHUNK=0` /
  `--pp-prefill-micro-chunk 0`, отладочный hidden-callback, либо шаг слишком мал (авто-расписание: `count < 1024` → `micro_chunk = 0`;
  при явном `micro_chunk` halving работает только с `count >= 512`) — тогда обе стадии идут последовательно.
  Именно так ловилась просадка на флагах `--prefill-chunk-size 768 --pp-prefill-micro-chunk 768`
  (`count > micro_chunk` было ложным → `1829 t/s` вместо `~3030`).

### 7.2 Замеры: `pp4096 / pp8192 / pp16384` + `tg128`

`2× Intel Arc A770`, `Muse-Glimmer-1.5-30B-INT4Sym` + `DFlash-2 assistant`, llama-benchy (`C:\aila\test\run-bench.ps1`, 2 warmup / 1 run):

| конфигурация | `pp4096` | `pp8192` | `pp16384` | `tg128` |
|---|---:|---:|---:|---|
| было: флаги harness `768` / `32,20` | 1828.68 | 1795.16 | 1614.71 | — |
| после код-фикса (`87e1b3d` + `34cc14b`), те же старые флаги | 1862.04 | 1842.50 | 1710.40 | — |
| канон: `--prefill-chunk-size 16384 --pp-split 26,26`, micro auto | 3038.88 | 3254.63 | 3222.80 | 34.67 / 36.57 / 35.51 |
| + attention prefetch (`9d7591d`) | **3036.40 ± 4.29** | **3260.09 ± 2.80** | **3241.68 ± 7.42** | 36.16 / 35.72 / 45.82 |

- benchy: `coherence PASSED`, `Event 4101` (TDR) = `0`, строк `400`/`error` в логе нет.
- **`pp4096` = `3036–3039 t/s` — это ~95 % от 3200 и НЕ заявляется как достигнутая цель.** `>= 3200` взято на `pp8192`
  и `pp16384` (и на «родной» точке коммита `566104f`, 7K zero-override `3229–3252`). Дренаж второй стадии на 4K
  (последний чанк `261` строка) — ~8–10 % времени, остальное упирается в prefill attention (`12–19 TFLOPS`).
- `DFlash-2` драфтер на TTFT — не фактор (A/B 4K, те же флаги, stream): с драфтером `1.625 / 1.593 s`, без — `1.750 / 1.656 s`.
- Коммиты: `87e1b3d` (пайплайн для шага `<= micro_chunk`, авто-тир `>=6144→1024`, лимит/дефолт Muse+PP `16384`, `AILA_MUSE_PP_TAIL_CHUNK`),
  `34cc14b` (балансировка чанков только при равномерном хвосте `< 128`), `9d7591d` (software pipeline INT8 prefill attention).

### 7.3 INT8 prefill attention software pipeline (`9d7591d`)

`GlobalInt8PrefillXmxI8Dpas1BarKernel` (`RowsPerWg == 8`) в `src/ops/MuseGlobalKvInt8.cpp` — его же вызывают и
global-, и ring/sliding-диспетчеры — переструктурирован в software pipeline: **issue** (глобальные чтения следующего
32-key тайла в регистры) → **compute** (`dpas`/softmax предыдущего тайла) → **commit** (transpose/pack + запись в SLM)
вместо `load → barrier → compute`. Один барьер на тайл и инвариант двух банков SLM не изменились; код написан inline,
т.к. ESIMD-фронтенд `oneAPI 2026.1` запрещает вызовы `sycl_explicit_simd`-функций (лямбд) внутри `SYCL_ESIMD_KERNEL`.

- **Численность бит-в-бит:** greedy-вывод `96` токенов на реальной `INT4Sym` 30B модели побитово совпал до/после.
- Профиль: `attn_sdpa 0.0749 → 0.0704 ms/row` (chunk `768`, pos `3072`); benchy `pp8192 3254 → 3260`, `pp16384 3223 → 3242 t/s`.

### 7.4 `reasoning_effort` по умолчанию — `low` (`ba97229`)

ATEM-шаблон Muse Glimmer не знает `enable_thinking` (0 вхождений в `chat_template.jinja`): он всегда пишет в системный
промпт `Reasoning strength: N.` из `reasoning_effort` (карта `{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`) и по
умолчанию берёт `xhigh` (512). Запрос без `reasoning_effort` и с небольшим `max_tokens` тратил весь бюджет на
размышления (`finish_reason=length`, пустой `content`); `reasoning_effort=off` давал то же самое, потому что уровень
просто отбрасывался.

- `src/server/ChatCodec.cpp`: для `ModelFamily::MuseGlimmer` сервер сам передаёт уровень в шаблон — из запроса; для
  `off`/`none` минимальный тир `low` (выключить размышления шаблон не умеет); иначе `AILA_DEFAULT_REASONING_EFFORT`
  (дефолт `low`). `minimal`/`max` по-прежнему сводятся к ближайшему тиру шаблона (`low`/`xhigh`).
- `src/chat/ChatFormatter.cpp`: уровень больше не сбрасывается при `enable_thinking=false`, если у шаблона нет гейта
  `enable_thinking` (у Qwen4/Qwen3.8 гейт есть — поведение прежнее).
- Тесты: `AilaServerChatTests` — новый `Muse Glimmer reasoning_effort default and tier routing` (дефолт→8, `low`/
  `medium`/`high`/`xhigh`→8/32/256/512, `minimal`→8, `max`→512, `off`/`none`→8, `enable_thinking=false`+`high`→256);
  `AilaChatTests` — кейс на реальном Muse-шаблоне.
- Смоук (`2× A770`, `INT4Sym`, вопрос «17 * 23», `max_tokens 64`): без `reasoning_effort` — `35` токенов / `stop` /
  `1.58 s` (до фикса `64` / `length` / пустой `content`); `low` — `35` / `2.0 s`; `xhigh` — `97` / `3.9 s`
  (`max_tokens 128`).
