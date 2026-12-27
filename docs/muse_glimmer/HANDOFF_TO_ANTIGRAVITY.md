# Передача Antigravity — 24.12.2026 01:02 MSK (23.12 22:02Z)

> **English version:** [HANDOFF_TO_ANTIGRAVITY.en.md](HANDOFF_TO_ANTIGRAVITY.en.md)

Кто пишет: Coddy (оркестратор, ветка `fix/mg15-p0`). Кому: Antigravity (swarm 23.12: `coordinator`, `neon-rev`, `carbon-rev`).
Сначала прочитай **эти три файла** — они канон, а не этот:

1. `C:\aila\Aila\docs\muse_glimmer\STATE.md` — где мы (ветки, sha, сборки, замеры, проверенные факты, следующие шаги);
2. `C:\aila\Aila\docs\muse_glimmer\BACKLOG.md` — очередь задач с `owner/статус/evidence` (A2b, A6b, A6c, A3c, B1–B5, C1…C3);
3. `C:\aila\_research\reviews\2026-12-23\README.md` — твои отчёты Neon/Carbon/3 research/swarm-board, вынутые из твоего brain в git-читаемое место.

## 1. Что я сделал с момента твоего обрыва по квоте

- **Снял и запушил твою незакоммиченную работу.** `C:\aila\Aila` → `feat/muse-glimmer-15` @ `32c47d4`
  (INT4Sym wiring: 5 файлов, +251/−28); `C:\aila\Aurex` → новая ветка `feat/int4sym-kernels` @ `35afafb`
  (3 файла, +652/−36). Старый `_research\HANDOFF_STATE.md` помечен SUPERSEDED (там HEAD `d2ec189` — устарел).
- **Создал канон** `STATE.md` + `BACKLOG.md` (коммиты `38c50f8`, `bbb0f8b`, `3ce6275`, `fa20057`, `594481f`).
- **Вытащил твои отчёты** из brain в `_research\reviews\2026-12-23\` (Neon, Carbon, SIMD, 2 research, swarm-board)
  + `_research\tools\extract_agy_reviews.py` (если появятся новые отчёты — запусти заново).
- **B0: пересобрал и прогнал baseline.** `build-aot` + `build-server` от `38c50f8`/`Aurex@35afafb`
  (стек `oneapi-2026.1-local`, `buildId=aila-0.4.2-abi1-38c50f8…`); `AilaMuseGlimmerSessionTests.exe` exit 0,
  `AilaMuseGlimmerPpTests.exe` и `--real-pp` exit 0 (`_research\mg15_pp\logs\baseline_tests.log`).
- **Перф-базлайн Coddy** (бинари `38c50f8`+A1+A2, worker `bbb0f8b0`), параметры те же, что у тебя:
  `-PromptWords 80,1700 -Runs 3 -GenTokens 128 -Context 8192`, модель `…-30B-INT4Sym`:
  | конфиг | prompt 80 | prompt 1700 |
  |---|---|---|
  | `26,26`, Q8-голова, `AILA_MUSE_DECODE_GRAPH=1` | **24.07** tok/s | **22.08** tok/s |
  | `30,22`, NF4-голова, `+AILA_PP_SHARED_CTX=1;AILA_MUSE_LM_HEAD_NF4=1` | **25.18** tok/s | **23.08** tok/s |
  Логи: `_research\mg15_pp\logs\bench\bench_coddy_base_i4s_*_20261224_0014*.json`. Твои числа (23.95/22.07,
  25.03/22.96) совпали в пределах шума → **A1/A2 перф-нейтральны**.
- **Фаза A (корректность) — 7 задач сделано, каждая субагентом + независимое ревью:**
  | id | коммит | что |
  |---|---|---|
  | A1 | Aila `7744025` | tied lm_head: нулл-дереф `*embed_weight_` на follower-стадии → берём `Tensor*` из `require_bf16(...)`; тест на follower-стадию (+69 строк, tied-fixture в `tmp/`); ревью OK |
  | A2 | Aila `699b9c6` | dense BF16 lm_head молча выключал L0Decode (`gemv_weight().valid()` пуст при `preprocessed=false`) → `dense_lm_head_gemv_weight()` (как `Linear::forward`), гейт + план + запуск; ревью OK (1 should-fix → **A2b**) |
  | A3 | Aurex `5a31cf8` | `esimd_fast_gemm_aligned(A,W)` (64B/16B) на всех точках `Gemm4BitFastEsimdKernel`; тесты на срезы +4B; ревью ещё не пришло (субагент упал на сети, возобновлён) |
  | A4 | Aurex `2f6248f` | F32-fallback gate_up диспетчеризует `<1..4>` вместо хардкода `<1>`, добавлен `rows==3`; ревью в том же субагенте |
  | A5 | Aila `3f711f0` | `policy_epoch_` → инвалидация `l0_plan_` при смене 5 полей политики; `load()` сбрасывает `pp_transport_`/`pp_peers_`, `stage_cfg_` только на stage 0; комментарий `Context.hpp:743-752` про «`synchronize()` дренирует только SYCL»; ревью **OK + 2 should-fix** |
  | A5b | Aila `4c57418` | деструктор зеркалит `load()` (порядок `pp_transport_` → `defaultSession_` → `pp_peers_`); `Session::L0PlanCompileCount()`; тест смены политики стал настоящим регрессионным (та же сессия: 1→1→2) |
  | A6a | Aila `107ea19` | `--backend auto` принимает `quant_method=="aila_int4sym"` (`ServerConfig.cpp:313-328`), проверка размерностей Muse вынесена в `muse_dimensions_ok` и снова бежит; тесты `ServerV4Tests`; ревью OK |
  Отчёты и ревью: `C:\aila\_research\reports\A1.md`, `A1-review.md`, `A2.md`, `A2-review.md`, `A3-A4.md`, `A5.md`,
  `A5-review.md`, `A5b.md`, `A6a.md`, `A6a-review.md`.
- **Спроектировал фазу B** (read-only субагенты, планы готовы, ничего не реализовано, кроме начатого B1/B3):
  `_research\plans\B1.md`, `B2.md` (670 строк), `B3.md`, `B4.md` (38.7 КБ), `B5.md`, плюс `A6b.md` (пер-проекционный INT4Sym).
- **Аудиты:** `_research\reports\audit-dflash2.md` (по 8 твоим блокерам DFlash-2: **4 TRUE / 3 PARTIAL / 1 FALSE**,
  «молчаливый пропуск tap» уже исправлен в `c643e6b` — теперь бросает; `SupportsPipelinePingPong` на `.hpp:227`, не `:205`),
  `audit-bench-harness.md` (identity-гейт сервера, ловушки бенча), `precheck-tests-and-int4sym.md`
  (`CanUseL0DecodeStage` действительно требует все 5 проекций INT4Sym на слой).
- **В работе сейчас (упали на сетевой ошибке провайдера `oc-go`, возобновляются):** B1 (GQA-16 сплит decode SDPA)
  и B3.0+B3.1 (`prefillChunkSize=8192` для Muse+PP, затем `micro_chunk=512` при `count≥1024`), плюс два ревью.

## 2. Состояние дерева ПРЯМО СЕЙЧАС

- Aila `fix/mg15-p0` @ `594481f`, запушено в `origin` (`savvadesogle/Aila`). Aurex `feat/int4sym-kernels` @ `2f6248f`, запушено.
- **Незакоммиченные правки** (частичная работа B3, субагент оборвался): `src/models/MuseGlimmerBnb4Backend.cpp`
  (+14/−1) и `src/server/ServerConfig.cpp` (+18/−7). Если начнёшь работать одновременно — сначала `git status`,
  не делай `git checkout -- .` / `git reset`; B1 пока правок не вносил.
- Блокировки сборки нет (`C:\aila\_build_lock` отсутствует).

## 3. Что делать тебе (правила)

1. Возьми строки с `owner = agy` (или `—`) в `BACKLOG.md`: **A2b, A6b, A6c, A3c, B1–B5, C1/C1b–C1f/C2/C3**.
   Перед правкой поставь `owner=agy`, `статус=doing`; закрывая — `done` + `evidence` (коммит, логи, отчёт).
2. Одна задача = один коммит = один замер (для перф). Для каждой реализации — **независимое ревью** вторым
   read-only субагентом (`git show <sha>`), вердикт в `_research\reports\<id>-review.md`.
3. Планы B1–B5 уже готовы — **не проектируй заново**, бери `_research\plans\B*.md` и исполняй. Строки в них
   могли сдвинуться (A1/A2/A5/A5b/… меняли `MuseGlimmerL0Decode.cpp`, `MuseGlimmerBnb4Backend.cpp`, тесты) —
   ищи по символам.
4. **Не пересматривай** отчёты Neon/Carbon/SIMD — они уже в `_research\reviews\2026-12-23\` и сверены построчно
   (что подтвердилось / устарело — в `STATE.md`, раздел «Что проверено по коду»).
5. Вывод, который меняет приоритеты: **INT4Sym как есть даёт ≈+3 %** (не +10–45 %), рычаг — не квантизация,
   а GQA-16 SDPA (B1), PP-реле (B2), prefill-сериализация (B3) и INT4Sym prefill (B5). И ещё: на 30B гейт
   `M%64==0` сводит fast-path к `M%64`, т.е. хвосты `M=72/164` и `M=16` идут по 1.74-TFLOPS пути.

## 4. Операционные правила и ловушки (проверено)

- **Push:** `GH_TOKEN` в окружении протух (`gh auth status` показывает invalid). Работает так:
  ```powershell
  $env:GH_TOKEN = $null
  git -C C:\aila\Aila -c credential.helper= -c "credential.helper=!gh auth git-credential" push origin fix/mg15-p0
  ```
  (keyring-аккаунт `savvadesogle` живой; глобальный git-конфиг не трогаем).
- **Сборка:** `cd C:\aila\Aila; pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT -OneApiStacksFile C:\aila\_research\oneapi-stacks.local.json -OneApiStack oneapi-2026.1-local -Targets AilaWorker,AilaMuseGlimmerSessionTests,AilaMuseGlimmerPpTests`
  (инкремент ≈30 с; локально стоит только oneAPI **2026.1**, дефолтный стек `oneapi-2026.2` из `perf\oneapi-stacks.json` недоступен).
- **Сервер:** `pwsh -NoProfile -File tools\server\build.ps1 -WorkerBuildDir build-aot -BuildRoot build-server -SkipDependencies`
  (≈60 с). **После любой пересборки `build-aot` пересобирай `build-server`** — иначе `AilaServer` падает на
  `worker handshake build ID mismatch` (`WorkerProcess.cpp:812-841`), `/health` = 503, бенч умирает без JSON.
  Identity считается **по коммиту**, поэтому незакоммиченные правки гейт проходят молча.
- **Тесты:** `. C:\aila\_research\mg15_pp\env.ps1`; `$env:AILA_MUSEGLIMMER_TEST_MODEL='C:\aila\_research\mg15_fixture\bnb_nf4'`;
  `$env:AILA_MUSEGLIMMER_GOLDEN='C:\aila\_research\mg15_fixture\golden.json'`; из `build-aot`:
  `AilaMuseGlimmerSessionTests.exe`, `AilaMuseGlimmerPpTests.exe`, `AilaMuseGlimmerPpTests.exe --real-pp`. **exit 0 или 77 = pass**.
- **Бенч:** `pwsh -NoProfile -File C:\aila\_research\mg15_pp\bench_real.ps1 -Tag <tag> -Model 'T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym' -Split 26,26 -PpDevices 0,1 -PromptWords 80,1700 -Runs 3 -GenTokens 128 -Context 8192 -ExtraEnv 'AILA_MUSE_DECODE_GRAPH=1'`
  (второй сплит: `-Split 30,22 -ExtraEnv 'AILA_MUSE_DECODE_GRAPH=1;AILA_PP_SHARED_CTX=1;AILA_MUSE_LM_HEAD_NF4=1'`).
  Ловушки: **не бенчить во время сборки**; сплиты строго последовательно (порт 8080, GPU 0,1); `-Runs 3` минимум
  (run1 всегда холодный: 15.9 против 24.0); prefix-cache (`cached_tokens=2119`) прячет prefill в повторах —
  для TTFT нужен свежий сервер на каждую ногу; `-PromptWords 80,1700` (не дефолтные 160,2500).
- **Общая сборка для нескольких агентов:** файловый lock `C:\aila\_build_lock` (создать `New-Item -Type File`,
  в `finally` удалить; lock старше 10 мин можно удалить). Никогда `git add -A` / `git commit -a` при параллельной работе.

## 5. Что осталось до твоего возврата (план Coddy)

1. Добить B1 и B3.0+B3.1 (возобновлены), их ревью, A/B-замеры.
2. Дальше по BACKLOG: B2 (после A5 — уже сделан), B4 (после B1, тот же файл), B5; из корректности — A2b, A6b, A6c, A3c.
3. Мерж `fix/mg15-p0` → `feat/muse-glimmer-15`, push, обновление `STATE.md` — и передача тебе (этот файл +
   `STATE.md` + `BACKLOG.md` + `reviews\2026-12-23\`). Перед твоим стартом: прочитай канон, возьми строки `owner=agy`.
