# Static verification of the multi-omic branch (Benchmarked_tools/Multiomics/).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\Benchmarked_tools\Multiomics\_integration_notes\03_verify.ps1
#
# Covers: the RNA / Multiomics / Spatial grouping, Python parses, no Chinese
# characters, no host paths, README sections, the shared result contract, the
# per-method entry points, the common.py copies and the dataset table.
# Does NOT build images, fit models or read any H5AD file.

$ErrorActionPreference = 'Continue'
$multiomics = Split-Path -Parent $PSScriptRoot          # Benchmarked_tools/Multiomics
$bt = Split-Path -Parent $multiomics                    # Benchmarked_tools
$fail = 0

function Section($name) { Write-Host "" ; Write-Host "=== $name ===" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "  PASS  $msg" -ForegroundColor Green }
function Bad($msg)  { Write-Host "  FAIL  $msg" -ForegroundColor Red; $script:fail++ }
function Info($msg) { Write-Host "  ..    $msg" -ForegroundColor DarkGray }

Write-Host "multi-omic branch: $multiomics"

$methodNames = @('MoFlow', 'ArchVelo', 'DynaVelo', 'CRAK-Velo', 'MultiVeloVAE',
                 'InterVelo', 'MultiVelo', 'scKINETICS', 'GraphVelo')
$prep = Join-Path $multiomics 'ATAC_preprocessing'
# Scoped to the multi-omic branch; RNA/ and Spatial/ are not part of it.
$scope = @($multiomics)

# --------------------------------------------------------------------------
Section 'Grouping and target folders'
foreach ($d in @('RNA', 'Multiomics', 'Spatial')) {
    if (Test-Path (Join-Path $bt $d)) { Ok "Benchmarked_tools/$d" } else { Bad "missing group: $d" }
}
$stray = Get-ChildItem $bt -Directory |
    Where-Object { $_.Name -notin @('RNA', 'Multiomics', 'Spatial') }
if ($stray) { $stray | ForEach-Object { Bad "ungrouped item at the Benchmarked_tools top level: $($_.Name)" } }
else { Ok 'only the three groups live at the Benchmarked_tools top level' }
foreach ($d in @('ATAC_preprocessing', 'patches', '_integration_notes')) {
    if (Test-Path (Join-Path $multiomics $d)) { Ok "Multiomics/$d" } else { Bad "missing folder: Multiomics/$d" }
}
foreach ($m in $methodNames) {
    if (Test-Path (Join-Path $multiomics $m)) { } else { Bad "missing method folder: Multiomics/$m" }
}
Info "Multiomics holds $((Get-ChildItem $multiomics -Directory | Measure-Object).Count) folders"
foreach ($g in @('RNA', 'Spatial')) {
    $n = (Get-ChildItem (Join-Path $bt $g) -Directory | Measure-Object).Count
    Info "$g holds $n tool folders"
    if (Test-Path (Join-Path $bt "$g\README.md")) { Ok "$g/README.md" }
    else { Bad "missing $g/README.md" }
}
if (Test-Path (Join-Path $multiomics 'README.md')) { Ok 'Multiomics/README.md' }
else { Bad 'missing Multiomics/README.md' }

# Every group must be free of Python bytecode caches.
$caches = Get-ChildItem $bt -Recurse -Directory -Filter __pycache__
if ($caches) { $caches | ForEach-Object { Bad "bytecode cache left behind: $($_.FullName)" } }
else { Ok 'no __pycache__ anywhere in Benchmarked_tools' }

# --------------------------------------------------------------------------
Section 'Python files parse'
$pyFiles = Get-ChildItem $scope -Recurse -File -Filter *.py |
    Where-Object { $_.FullName -notmatch '__pycache__' }
$parseFailed = @()
foreach ($f in $pyFiles) {
    $out = & python -c "import ast,sys; ast.parse(open(sys.argv[1],encoding='utf-8').read())" $f.FullName 2>&1
    if ($LASTEXITCODE -ne 0) { $parseFailed += $f.FullName }
}
if ($parseFailed.Count -eq 0) { Ok "$($pyFiles.Count) python files parsed" }
else { $parseFailed | ForEach-Object { Bad "parse error: $_" } }

# --------------------------------------------------------------------------
Section 'No Chinese characters'
$textFiles = Get-ChildItem $scope -Recurse -File |
    Where-Object {
        $_.FullName -notmatch '__pycache__' -and
        ($_.Extension -in '.py', '.md', '.sh', '.txt', '.json', '.tsv', '.R', '.patch' -or
         $_.Name -eq 'Dockerfile')
    }
$cjk = @()
foreach ($f in $textFiles) {
    $content = Get-Content $f.FullName -Raw -Encoding UTF8
    if ($content -match '[\u4e00-\u9fff]') { $cjk += $f.FullName }
}
if ($cjk.Count -eq 0) { Ok "no CJK characters in $($textFiles.Count) text files" }
else { $cjk | ForEach-Object { Bad "CJK characters: $_" } }

# --------------------------------------------------------------------------
Section 'No host-specific paths'
$hostPattern = '/apps/|/data_d/|/home/[A-Za-z0-9_]+/|Multiomics_Docker|jhinno|[A-Za-z]:\\\\'
$hostHits = @()
foreach ($f in ($textFiles | Where-Object { $_.Extension -ne '.md' })) {
    $hits = Select-String -Path $f.FullName -Pattern $hostPattern -ErrorAction SilentlyContinue
    if ($hits) { $hostHits += ($hits | ForEach-Object { "$($_.Path):$($_.LineNumber)" }) }
}
if ($hostHits.Count -eq 0) { Ok 'no host-specific paths' }
else { $hostHits | ForEach-Object { Bad "host path: $_" } }

# --------------------------------------------------------------------------
Section 'Mount point is the container path'
$mountHits = Select-String -Path (Join-Path $multiomics 'common.py') -Pattern '/data/simdata' -ErrorAction SilentlyContinue
if ($mountHits) { Ok 'common.py defaults to /data/simdata' }
else { Bad 'common.py does not default to the /data/simdata mount' }

# --------------------------------------------------------------------------
Section 'Per-method folders and entry points'
foreach ($m in $methodNames) {
    $script = Join-Path $multiomics "$m\$m.py"
    if (-not (Test-Path $script)) { Bad "missing wrapper: Multiomics/$m/$m.py"; continue }

    $src = Get-Content $script -Raw
    $entry = 'run_' + ($m.ToLower() -replace '-', '') + '_analysis'
    if ($src -match [regex]::Escape($entry)) { Ok "$m exposes $entry()" }
    else { Bad "$m does not expose $entry()" }

    if ($src -match 'import common|from common import') { }
    else { Bad "$m does not use the shared common.py loader" }

    if ($src -match 'save_result\(') { Ok "$m writes through save_result()" }
    elseif ($m -ne 'scKINETICS') { Bad "$m does not call save_result()" }
}
Info 'scKINETICS writes its own file (gzip, extra layers) and is exempt from save_result'

# --------------------------------------------------------------------------
Section 'common.py copies are identical'
# Every method folder ships its own copy so it can be dropped into a container on
# its own; the copy in Multiomics/ is the canonical source.
$canonical = Join-Path $multiomics 'common.py'
if (-not (Test-Path $canonical)) { Bad 'missing canonical Multiomics/common.py' }
else {
    $hash = (Get-FileHash $canonical -Algorithm SHA256).Hash
    $drifted = @()
    $missingCopy = @()
    foreach ($m in $methodNames) {
        $copy = Join-Path $multiomics "$m\common.py"
        if (-not (Test-Path $copy)) { $missingCopy += $m; continue }
        if ((Get-FileHash $copy -Algorithm SHA256).Hash -ne $hash) { $drifted += $m }
    }
    if ($missingCopy) { $missingCopy | ForEach-Object { Bad "$_ has no local common.py copy" } }
    if ($drifted) { $drifted | ForEach-Object { Bad "$_/common.py differs from the canonical copy" } }
    if (-not $missingCopy -and -not $drifted) {
        Ok "all $($methodNames.Count) method folders ship an identical common.py"
    }
    foreach ($m in $methodNames) {
        $src = Get-Content (Join-Path $multiomics "$m\$m.py") -Raw
        if ($src -match 'sys\.path\.insert\(0, str\(SCRIPT_DIR\)\)') { }
        else { Bad "$m does not put its own folder first on sys.path" }
    }
}

# --------------------------------------------------------------------------
Section 'Shared result contract'
$common = Get-Content (Join-Path $multiomics 'common.py') -Raw
foreach ($needle in @('benchmark_velocity_key', 'X_umap', 'velocity.h5ad',
                      'def read_rna', 'def select_hvg', 'def paired_hvg',
                      'def prepare_moments', 'def build_argv')) {
    if ($common -match [regex]::Escape($needle)) { }
    else { Bad "common.py is missing $needle" }
}
if ($common -match 'if vkey not in result.layers') { Ok 'save_result validates the native velocity layer' }
else { Bad 'save_result does not validate the native velocity layer' }

# --------------------------------------------------------------------------
Section 'Documented velocity layers match the code'
$expected = @{
    'MoFlow' = 'velo_s'
    'ArchVelo' = 'velo_s'
    'DynaVelo' = 'vx_pred_mean'
    'CRAK-Velo' = 'velocity'
    'MultiVeloVAE' = 'vae_velocity'
    'InterVelo' = 'velocity'
    'MultiVelo' = 'velo_s'
    'scKINETICS' = 'velocity'
    'GraphVelo' = 'velocity_gv'
}
foreach ($m in $methodNames) {
    $key = $expected[$m]
    $src = Get-Content (Join-Path $multiomics "$m\$m.py") -Raw
    if ($src -match "['`"]$([regex]::Escape($key))['`"]") { Ok "$m uses the native key $key" }
    else { Bad "$m does not reference the native key $key" }
}

# --------------------------------------------------------------------------
Section 'Preprocessing dataset table'
$tsvPath = Join-Path $prep 'datasets.tsv'
if (-not (Test-Path $tsvPath)) { Bad 'missing ATAC_preprocessing/datasets.tsv' }
else {
    $rows = Get-Content $tsvPath | Where-Object { $_.Trim() -ne '' }
    $body = $rows | Select-Object -Skip 1
    if ($body.Count -eq 17) { Ok 'datasets.tsv lists 17 datasets' }
    else { Bad "datasets.tsv lists $($body.Count) datasets (expected 17)" }
    $bad = @()
    foreach ($row in $body) { if (($row -split "`t").Count -lt 4) { $bad += $row } }
    if ($bad.Count -eq 0) { Ok 'every dataset row has four columns' }
    else { $bad | ForEach-Object { Bad "short dataset row: $_" } }
    $cortex = $body | Where-Object { $_ -match '^81_Hs_Cortex' }
    if ($cortex -match '\t89\t') { Ok '81_Hs_Cortex records the 89 RNA-only cells' }
    elseif ($cortex) { Bad '81_Hs_Cortex does not record 89 missing ATAC cells' }
}

# --------------------------------------------------------------------------
Section 'Batch_run drivers'
# The drivers stayed in newmethod/result_atac/ (they also own the Dockerfiles).
$batchDir = Join-Path $bt '..\newmethod\result_atac\Batch_run'
if (-not (Test-Path $batchDir)) { Info 'no Batch_run folder next to this delivery, skipping' }
else {
    $driverMap = @{
        'moflow_robust.py' = 'MoFlow'
        'dynavelo_robust.py' = 'DynaVelo'
        'intervelo_robust.py' = 'InterVelo'
        'multivelovae_robust.py' = 'MultiVeloVAE'
        'crakvelo_robust.py' = 'CRAK-Velo'
    }
    foreach ($driver in $driverMap.Keys) {
        $path = Join-Path $batchDir $driver
        if (-not (Test-Path $path)) { Bad "missing driver: $driver"; continue }
        $src = Get-Content $path -Raw
        if ($src -match 'n_runs = 5') { Ok "$driver keeps the five runs" }
        else { Bad "$driver does not run five repetitions" }
        if ($src -match 'pp\.h5ad' -and $src -match 'rc\.h5ad') { Ok "$driver writes pp.h5ad and rc.h5ad" }
        else { Bad "$driver does not write the pp/rc pair" }
    }
}

# --------------------------------------------------------------------------
Section 'Dockerfile uniformity'
$dockerRoot = Join-Path $bt '..\newmethod\result_atac\Dockerfile'
if (-not (Test-Path $dockerRoot)) { Info 'no Dockerfile folder next to this delivery, skipping' }
else {
    $dirs = Get-ChildItem $dockerRoot -Directory
    $bad = @()
    foreach ($d in $dirs) {
        $df = Join-Path $d.FullName 'Dockerfile'
        $sh = Join-Path $d.FullName 'start.sh'
        if (-not (Test-Path $df)) { $bad += "$($d.Name): no Dockerfile"; continue }
        $lines = Get-Content $df
        if (-not ($lines | Where-Object { $_ -match '^EXPOSE\s+22\s*$' })) { $bad += "$($d.Name): EXPOSE is not 22" }
        if (-not ($lines | Where-Object { $_ -match '^CMD \["/bin/bash", "/start\.sh"\]\s*$' })) { $bad += "$($d.Name): CMD is not the start.sh form" }
        if ($lines | Where-Object { $_ -match '^WORKDIR' }) { $bad += "$($d.Name): WORKDIR present" }
        if ($lines | Where-Object { $_ -match '^ENTRYPOINT' }) { $bad += "$($d.Name): ENTRYPOINT present" }
        if (-not (Test-Path $sh)) { $bad += "$($d.Name): no start.sh" }
        elseif ((Get-Content $sh -TotalCount 1) -ne '#!/bin/bash') { $bad += "$($d.Name): start.sh has no bash shebang" }
    }
    if ($bad.Count -eq 0) { Ok "$($dirs.Count) images follow the mount/startup convention" }
    else { $bad | ForEach-Object { Bad $_ } }
    $noImage = $methodNames | Where-Object { -not (Test-Path (Join-Path $dockerRoot $_)) }
    if ($noImage) { Info "no image shipped for: $($noImage -join ', ')" }
}

# --------------------------------------------------------------------------
Section 'README sections'
foreach ($m in $methodNames) {
    $readme = Join-Path $multiomics "$m\README.md"
    if (-not (Test-Path $readme)) { Bad "missing README: $m"; continue }
    $body = Get-Content $readme -Raw
    $missing = @()
    foreach ($heading in @('## Installation', '## Input Requirements', '## Output',
                           '## Parameters', '## Usage')) {
        if ($body -notmatch [regex]::Escape($heading)) { $missing += $heading }
    }
    if ($missing.Count -eq 0) { Ok "$m README is complete" }
    else { Bad "$m README is missing: $($missing -join ', ')" }
}

# --------------------------------------------------------------------------
Section 'Summary'
if ($fail -eq 0) {
    Write-Host "  All static checks passed." -ForegroundColor Green
    exit 0
}
Write-Host "  $fail check(s) failed." -ForegroundColor Red
Write-Host "  Note: this is static validation only; no image build or model fit was run."
exit 1
