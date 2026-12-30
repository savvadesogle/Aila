[CmdletBinding()]
param(
    [string]$ModelDir = '',
    [string]$DraftDir = '',
    [string]$ServerExe = '',
    [string]$WorkerExe = '',
    [string]$PpDevices = '0,1',
    [string]$PpSplit = '26,26',
    [int]$MicroChunk = 768,
    [int]$Context = 32768,
    [int]$Sessions = 4,
    [int]$DecodeBatch = 4,
    [int]$Port = 8080,
    [string]$HostAddr = '127.0.0.1',
    [switch]$KvQsa,
    [int]$KvQsaTopK = 512,
    [string]$KvQsaDir = '',
    [switch]$Vision,
    [switch]$NoDFlash2
)

$ErrorActionPreference = 'Stop'

if ($Sessions -lt 1 -or $Sessions -gt 8) { throw "Sessions must be 1..8 (got $Sessions)" }
$EffBatch = [Math]::Min($DecodeBatch, $Sessions)
if ($EffBatch -lt 1 -or $EffBatch -gt 4) { throw "DecodeBatch must be 1..4 (got $EffBatch)" }

$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))

function Resolve-FirstExisting([string[]]$Candidates) {
    foreach ($c in $Candidates) {
        if (-not [string]::IsNullOrWhiteSpace($c) -and (Test-Path -LiteralPath $c)) {
            return $c
        }
    }
    return ''
}

if ([string]::IsNullOrWhiteSpace($ServerExe)) {
    $ServerExe = Resolve-FirstExisting @(
        (Join-Path $repoRoot 'build-server/AilaServer.exe'),
        (Join-Path $repoRoot 'build-refactor-server/AilaServer.exe'),
        (Join-Path $repoRoot 'AilaServer.exe')
    )
}
if ([string]::IsNullOrWhiteSpace($WorkerExe)) {
    $WorkerExe = Resolve-FirstExisting @(
        (Join-Path $repoRoot 'build-aot/AilaWorker.exe'),
        (Join-Path $repoRoot 'build-refactor/AilaWorker.exe'),
        (Join-Path $repoRoot 'aila_runtime/AilaWorker.exe')
    )
}
if ([string]::IsNullOrWhiteSpace($ServerExe) -or -not (Test-Path -LiteralPath $ServerExe)) {
    throw "AilaServer.exe not found. Build build-server first (see docs/muse_glimmer/README_BUILD_AND_RUN.md) or pass -ServerExe <path>."
}
if ([string]::IsNullOrWhiteSpace($WorkerExe) -or -not (Test-Path -LiteralPath $WorkerExe)) {
    throw "AilaWorker.exe not found. Build build-aot first (see docs/muse_glimmer/README_BUILD_AND_RUN.md) or pass -WorkerExe <path>."
}

if ([string]::IsNullOrWhiteSpace($ModelDir)) {
    $ModelDir = Resolve-FirstExisting @(
        $env:AILA_MODEL_DIR,
        (Join-Path $repoRoot 'models/Muse-Glimmer-1.5-30B-INT4Sym'),
        'T:\models\meta-models\Muse-Glimmer-1.5-30B-INT4Sym'
    )
}
if ([string]::IsNullOrWhiteSpace($ModelDir) -or -not (Test-Path -LiteralPath $ModelDir)) {
    throw "Model directory not found. Download savvadesogle/Muse-Glimmer-1.5-30B-INT4Sym and pass -ModelDir <path> (or set AILA_MODEL_DIR)."
}

if (-not $NoDFlash2) {
    if ([string]::IsNullOrWhiteSpace($DraftDir)) {
        $DraftDir = Resolve-FirstExisting @(
            $env:AILA_DFLASH2_MODEL,
            (Join-Path $repoRoot 'models/Muse-Glimmer-1.5-30B-assistant'),
            'T:\models\meta-models\Muse-Glimmer-1.5-30B-assistant'
        )
    }
    if ([string]::IsNullOrWhiteSpace($DraftDir) -or -not (Test-Path -LiteralPath $DraftDir)) {
        throw "DFlash-2 drafter directory not found. Pass -DraftDir <path> (BF16 Muse-Glimmer-1.5-30B-assistant or fractional_q4 Muse-Glimmer-1.5-30B-INT4-assistant), or use -NoDFlash2."
    }
}

# Verified optimal runtime env for 2x Intel Arc A770 (PP=2, INT4Sym + oneDNN 3.13.2 + Aurex feat/int4sym-kernels)
$env:UR_LOADER_USE_LEVEL_ZERO_V2  = '0'   # G1: avoid UR L0 v2 uncaptured slowdown on Windows WDDM
$env:AILA_MUSE_PARALLEL_LOAD      = '1'   # Parallel Stage 0 || Stage 1 loading (~1.6-2.8x faster)
$env:AILA_MUSE_ONEDNN_TAIL_MIN_M  = '384' # G7: route small odd tails away from cold oneDNN JIT spikes
$env:AILA_I4_16X256_SK            = '4'   # Aurex SplitK=4 dpasw (o_proj -12.4%, mlp_down -23.2%)
$env:AILA_MUSE_LM_HEAD_INT4SYM    = '1'   # Saves ~1.88 GiB VRAM & ~16 ms/step vs q8 head
$env:AILA_MUSE_SPLITK_EPILOGUE    = '1'   # Fused SplitK reduce + post_norm_res + rms_norm
$env:AILA_MUSE_PROMPT_LOOKUP      = '1'   # Zero-VRAM prompt lookup inside DFlash-2
$env:AILA_MUSE_VERIFY_BATCH       = '1'   # oneDNN batched verify + batched DFlash-2 draft (M=32..64)
$env:AILA_MUSE_VERIFY_BATCH_MIN_C = '3'   # Hybrid: c<=2 SpecPP+Tree, c>=3 VB+Tree
$env:AILA_MUSE_SPECPP_DRAFT_TREES = '1'   # 16-node DFlash-2 trees on c=1/c=2 L0VerifyPlan (XMX+dp4a)
$env:AILA_MUSE_DRAFT_TREES        = '1'   # 16-node DFlash-2 branching trees on VerifyBatch (EAL 3.01->3.74)
$env:AILA_MUSE_DRAFT_TREE_CHILDREN = '6'  # Best c=1..4 balance
$env:AILA_PP_SHARED_CTX          = '1'   # Shared SYCL/L0 relay (+0.6..+2.4% across c=1..4, 100.3 t/s @ 256t)
$env:AILA_MUSE_VISION             = if ($Vision) { '1' } else { '0' } # Opt-in 50L BF16 ViT on Stage 0 (~3.58 GiB VRAM)
$env:AILA_MUSE_VB_BATCH_GREEDY    = '1'   # Stage 2M: batched ESIMD greedy (verify -5.4 ms)
$env:AILA_DFLASH2_FUSED_QKV       = '1'   # Stage 2N: fused df_qkv_6144 m1 in ForwardBlockBatch (qkv 3.07->1.75 ms)
if ($KvQsa) {
    if ([string]::IsNullOrWhiteSpace($KvQsaDir)) {
        $KvQsaDir = Resolve-FirstExisting @(
            $env:AILA_MUSE_KVQSA_MODEL,
            (Join-Path $repoRoot 'models/Muse-Glimmer-1.5-30B-KVQSA-13Global'),
            'T:\models\meta-models\Muse-Glimmer-1.5-30B-KVQSA-13Global'
        )
    }
    if ([string]::IsNullOrWhiteSpace($KvQsaDir) -or -not (Test-Path -LiteralPath $KvQsaDir)) {
        throw "KVQSA adapter directory not found. Download savvadesogle/Muse-Glimmer-1.5-30B-KVQSA-13Global and pass -KvQsaDir <path>."
    }
    $env:AILA_MUSE_KVQSA_MODEL    = $KvQsaDir
    $env:AILA_MUSE_KVQSA_PREFILL  = '1'   # O(T) sparse 13-global prefill (>=16K) & verify (>=4K)
    $env:AILA_MUSE_KVQSA_TOPK     = "$KvQsaTopK" # 512: 93K 50.4s / 1,842 t/s; 256: 42.9s / 2,168 t/s (+67.6% @ 64-80K)
} else {
    $env:AILA_MUSE_KVQSA_MODEL    = ''
    $env:AILA_MUSE_KVQSA_PREFILL  = '0'
    $env:AILA_MUSE_KVQSA_TOPK     = ''
}
$env:AILA_DEFAULT_REASONING_EFFORT = 'low'

$argsList = @(
    '--model', $ModelDir,
    '--worker', $WorkerExe,
    '--pp-devices', $PpDevices,
    '--pp-split', $PpSplit,
    '--pp-prefill-micro-chunk', "$MicroChunk",
    '--context', "$Context",
    '--sessions', "$Sessions",
    '--decode-batch-size', "$EffBatch",
    '--host', $HostAddr,
    '--port', "$Port"
)

if (-not $NoDFlash2) {
    $env:AILA_DFLASH2_MODEL = $DraftDir
    $env:AILA_DFLASH2_QUANT = 'int4sym-all' # Q5: 2.70x faster draft vs q8+nf4, -157.5 MB VRAM
    $argsList += @(
        '--dflash2-model', $DraftDir,
        '--dflash2-quant', 'int4sym-all'
    )
} else {
    $env:AILA_DFLASH2_MODEL = ''
    $env:AILA_DFLASH2_QUANT = ''
}

Write-Host "Starting AilaServer on http://${HostAddr}:$Port (PP=$PpDevices split=$PpSplit ctx=$Context sessions=$Sessions batch=$EffBatch DFlash2=$(-not $NoDFlash2))"
Write-Host "  Server : $ServerExe"
Write-Host "  Worker : $WorkerExe"
Write-Host "  Model  : $ModelDir"
if (-not $NoDFlash2) {
    Write-Host "  Draft  : $DraftDir (int4sym-all)"
}
& $ServerExe @argsList
exit $LASTEXITCODE
