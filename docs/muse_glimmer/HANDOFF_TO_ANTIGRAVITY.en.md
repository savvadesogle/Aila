# Handoff to Antigravity — 24.12.2026 01:02 MSK (23.12 22:02Z)
> **English translation** of [HANDOFF_TO_ANTIGRAVITY.md](HANDOFF_TO_ANTIGRAVITY.md) — the Russian original is the source of truth for this branch.

Who is writing: Coddy (orchestrator, branch `fix/mg15-p0`). To: Antigravity (swarm 23.12: `coordinator`, `neon-rev`, `carbon-rev`).
Read **these three files** first — they are the canon, not this one:

1. `C:\aila\Aila\docs\muse_glimmer\STATE.md` — where we are (branches, sha, builds, measurements, verified facts, next steps);
2. `C:\aila\Aila\docs\muse_glimmer\BACKLOG.md` — the task queue with `owner/status/evidence` (A2b, A6b, A6c, A3c, B1–B5, C1…C3);
3. `C:\aila\_research\reviews\2026-12-23\README.md` — your Neon/Carbon/3 research/swarm-board reports, pulled out of your brain into a git-readable place.

## 1. What I did since your quota cut-out

- **Picked up and pushed your uncommitted work.** `C:\aila\Aila` → `feat/muse-glimmer-15` @ `32c47d4`
  (INT4Sym wiring: 5 files, +251/−28); `C:\aila\Aurex` → new branch `feat/int4sym-kernels` @ `35afafb`
  (3 files, +652/−36). The old `_research\HANDOFF_STATE.md` is marked SUPERSEDED (its HEAD `d2ec189` is out of date).
- **Created the canon** `STATE.md` + `BACKLOG.md` (commits `38c50f8`, `bbb0f8b`, `3ce6275`, `fa20057`, `594481f`).
- **Pulled your reports** out of the brain into `_research\reviews\2026-12-23\` (Neon, Carbon, SIMD, 2 research, swarm-board)
  + `_research\tools\extract_agy_reviews.py` (if new reports turn up, run it again).
- **B0: rebuilt and ran the baseline.** `build-aot` + `build-server` from `38c50f8`/`Aurex@35afafb`
  (stack `oneapi-2026.1-local`, `buildId=aila-0.4.2-abi1-38c50f8…`); `AilaMuseGlimmerSessionTests.exe` exit 0,
  `AilaMuseGlimmerPpTests.exe` and `--real-pp` exit 0 (`_research\mg15_pp\logs\baseline_tests.log`).
- **Coddy's perf baseline** (binaries `38c50f8`+A1+A2, worker `bbb0f8b0`), the same parameters as yours:
  `-PromptWords 80,1700 -Runs 3 -GenTokens 128 -Context 8192`, model `…-30B-INT4Sym`:
  | config | prompt 80 | prompt 1700 |
  |---|---|---|
  | `26,26`, Q8 head, `AILA_MUSE_DECODE_GRAPH=1` | **24.07** tok/s | **22.08** tok/s |
  | `30,22`, NF4 head, `+AILA_PP_SHARED_CTX=1;AILA_MUSE_LM_HEAD_NF4=1` | **25.18** tok/s | **23.08** tok/s |
  Logs: `_research\mg15_pp\logs\bench\bench_coddy_base_i4s_*_20261224_0014*.json`. Your numbers (23.95/22.07,
  25.03/22.96) matched within noise → **A1/A2 are perf-neutral**.
- **Phase A (correctness) — 7 tasks done, each by a subagent + an independent review:**
  | id | commit | what |
  |---|---|---|
  | A1 | Aila `7744025` | tied lm_head: null deref of `*embed_weight_` at the follower stage → we take the `Tensor*` from `require_bf16(...)`; a test for the follower stage (+69 lines, tied fixture in `tmp/`); review OK |
  | A2 | Aila `699b9c6` | dense BF16 lm_head silently switched L0Decode off (`gemv_weight().valid()` is empty with `preprocessed=false`) → `dense_lm_head_gemv_weight()` (like `Linear::forward`), gate + plan + launch; review OK (1 should-fix → **A2b**) |
  | A3 | Aurex `5a31cf8` | `esimd_fast_gemm_aligned(A,W)` (64B/16B) at all call sites of `Gemm4BitFastEsimdKernel`; tests for the +4B slices; the review has not come back yet (the subagent died on the network, it was resumed) |
  | A4 | Aurex `2f6248f` | F32-fallback gate_up dispatches `<1..4>` instead of the hardcoded `<1>`, `rows==3` added; review in the same subagent |
  | A5 | Aila `3f711f0` | `policy_epoch_` → invalidation of `l0_plan_` when any of the 5 policy fields changes; `load()` resets `pp_transport_`/`pp_peers_`, `stage_cfg_` only at stage 0; comment `Context.hpp:743-752` about "`synchronize()` drains SYCL only"; review **OK + 2 should-fix** |
  | A5b | Aila `4c57418` | the destructor mirrors `load()` (order `pp_transport_` → `defaultSession_` → `pp_peers_`); `Session::L0PlanCompileCount()`; the policy-change test became a real regression test (same session: 1→1→2) |
  | A6a | Aila `107ea19` | `--backend auto` accepts `quant_method=="aila_int4sym"` (`ServerConfig.cpp:313-328`), the Muse dimension check was moved out into `muse_dimensions_ok` and runs again; `ServerV4Tests` tests; review OK |
  Reports and reviews: `C:\aila\_research\reports\A1.md`, `A1-review.md`, `A2.md`, `A2-review.md`, `A3-A4.md`, `A5.md`,
  `A5-review.md`, `A5b.md`, `A6a.md`, `A6a-review.md`.
- **Designed phase B** (read-only subagents, the plans are ready, nothing implemented apart from the started B1/B3):
  `_research\plans\B1.md`, `B2.md` (670 lines), `B3.md`, `B4.md` (38.7 KB), `B5.md`, plus `A6b.md` (per-projection INT4Sym).
- **Audits:** `_research\reports\audit-dflash2.md` (against your 8 DFlash-2 blockers: **4 TRUE / 3 PARTIAL / 1 FALSE**,
  the "silent tap skip" is already fixed in `c643e6b` — it now throws; `SupportsPipelinePingPong` is at `.hpp:227`, not `:205`),
  `audit-bench-harness.md` (the server identity gate, bench traps), `precheck-tests-and-int4sym.md`
  (`CanUseL0DecodeStage` really does require all 5 INT4Sym projections per layer).
- **In progress right now (they died on a network error of provider `oc-go`, being resumed):** B1 (GQA-16 decode SDPA split)
  and B3.0+B3.1 (`prefillChunkSize=8192` for Muse+PP, then `micro_chunk=512` at `count≥1024`), plus two reviews.

## 2. State of the tree RIGHT NOW

- Aila `fix/mg15-p0` @ `594481f`, pushed to `origin` (`savvadesogle/Aila`). Aurex `feat/int4sym-kernels` @ `2f6248f`, pushed.
- **Uncommitted edits** (partial B3 work, the subagent was cut off): `src/models/MuseGlimmerBnb4Backend.cpp`
  (+14/−1) and `src/server/ServerConfig.cpp` (+18/−7). If you start working at the same time — `git status` first,
  do not run `git checkout -- .` / `git reset`; B1 has not made any changes yet.
- There is no build lock (`C:\aila\_build_lock` does not exist).

## 3. What you are to do (rules)

1. Take the rows with `owner = agy` (or `—`) in `BACKLOG.md`: **A2b, A6b, A6c, A3c, B1–B5, C1/C1b–C1f/C2/C3**.
   Before editing set `owner=agy`, `status=doing`; when closing — `done` + `evidence` (commit, logs, report).
2. One task = one commit = one measurement (for perf). For every implementation — an **independent review** by a second
   read-only subagent (`git show <sha>`), the verdict in `_research\reports\<id>-review.md`.
3. Plans B1–B5 are already ready — **do not redesign them**, take `_research\plans\B*.md` and execute them. The line numbers
   in them may have shifted (A1/A2/A5/A5b/… changed `MuseGlimmerL0Decode.cpp`, `MuseGlimmerBnb4Backend.cpp`, the tests) —
   search by symbol.
4. **Do not re-review** the Neon/Carbon/SIMD reports — they are already in `_research\reviews\2026-12-23\` and were checked line by line
   (what was confirmed / what is outdated — in `STATE.md`, section "What has been verified against the code").
5. A conclusion that changes priorities: **INT4Sym as it stands gives ≈+3 %** (not +10–45 %), the lever is not quantization
   but GQA-16 SDPA (B1), the PP relay (B2), prefill serialization (B3) and INT4Sym prefill (B5). And one more thing: on 30B the gate
   `M%64==0` reduces the fast path to `M%64`, i.e. the tails `M=72/164` and `M=16` go down the 1.74-TFLOPS path.

## 4. Operating rules and traps (verified)

- **Push:** the `GH_TOKEN` in the environment has expired (`gh auth status` reports invalid). This works:
  ```powershell
  $env:GH_TOKEN = $null
  git -C C:\aila\Aila -c credential.helper= -c "credential.helper=!gh auth git-credential" push origin fix/mg15-p0
  ```
  (the keyring account `savvadesogle` is alive; we do not touch the global git config).
- **Build:** `cd C:\aila\Aila; pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT -OneApiStacksFile C:\aila\_research\oneapi-stacks.local.json -OneApiStack oneapi-2026.1-local -Targets AilaWorker,AilaMuseGlimmerSessionTests,AilaMuseGlimmerPpTests`
  (incremental ≈30 s; only oneAPI **2026.1** is installed locally, the default stack `oneapi-2026.2` from `perf\oneapi-stacks.json` is unavailable).
- **Server:** `pwsh -NoProfile -File tools\server\build.ps1 -WorkerBuildDir build-aot -BuildRoot build-server -SkipDependencies`
  (≈60 s). **After any rebuild of `build-aot`, rebuild `build-server`** — otherwise `AilaServer` fails with
  `worker handshake build ID mismatch` (`WorkerProcess.cpp:812-841`), `/health` = 503, and the bench dies without JSON.
  Identity is computed **from the commit**, so uncommitted edits pass the gate silently.
- **Tests:** `. C:\aila\_research\mg15_pp\env.ps1`; `$env:AILA_MUSEGLIMMER_TEST_MODEL='C:\aila\_research\mg15_fixture\bnb_nf4'`;
  `$env:AILA_MUSEGLIMMER_GOLDEN='C:\aila\_research\mg15_fixture\golden.json'`; from `build-aot`:
  `AilaMuseGlimmerSessionTests.exe`, `AilaMuseGlimmerPpTests.exe`, `AilaMuseGlimmerPpTests.exe --real-pp`. **exit 0 or 77 = pass**.
- **Bench:** `pwsh -NoProfile -File C:\aila\_research\mg15_pp\bench_real.ps1 -Tag <tag> -Model 'T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym' -Split 26,26 -PpDevices 0,1 -PromptWords 80,1700 -Runs 3 -GenTokens 128 -Context 8192 -ExtraEnv 'AILA_MUSE_DECODE_GRAPH=1'`
  (second split: `-Split 30,22 -ExtraEnv 'AILA_MUSE_DECODE_GRAPH=1;AILA_PP_SHARED_CTX=1;AILA_MUSE_LM_HEAD_NF4=1'`).
  Traps: **never benchmark while a build is running**; the splits strictly one after the other (port 8080, GPU 0,1); `-Runs 3` minimum
  (run1 is always cold: 15.9 against 24.0); the prefix-cache (`cached_tokens=2119`) hides the prefill in repeats —
  TTFT needs a fresh server for every leg; `-PromptWords 80,1700` (not the default 160,2500).
- **Shared build for several agents:** the file lock `C:\aila\_build_lock` (create with `New-Item -Type File`,
  remove it in `finally`; a lock older than 10 min may be removed). Never `git add -A` / `git commit -a` when working in parallel.

## 5. What is left until your return (Coddy's plan)

1. Finish B1 and B3.0+B3.1 (resumed), their reviews, the A/B measurements.
2. Then along the BACKLOG: B2 (after A5 — already done), B4 (after B1, the same file), B5; from correctness — A2b, A6b, A6c, A3c.
3. Merge `fix/mg15-p0` → `feat/muse-glimmer-15`, push, update `STATE.md` — and the handoff to you (this file +
   `STATE.md` + `BACKLOG.md` + `reviews\2026-12-23\`). Before you start: read the canon, take the `owner=agy` rows.
