# Full clean reproduction of every generated artifact (≈3 min on CPU).
# Prereq (once): see README "Setup". Run from the repo root:  .\reproduce.ps1
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TRANSFORMERS_VERBOSITY = "error"
Set-Location $PSScriptRoot

$tar = "partA\corpus\raw\flores200_dataset.tar.gz"
if (-not (Test-Path $tar)) {
    New-Item -ItemType Directory -Force partA\corpus\raw | Out-Null
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz" -OutFile $tar -UseBasicParsing
}

foreach ($d in "partA\corpus\flores200", "partA\results", "partB\results") {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
}
New-Item -ItemType Directory -Force partA\results | Out-Null

# A1 corpus (stdlib only, isolated mode: the archive is untrusted input; sha256 is checked)
& $PY -I partA\scripts\build_corpus.py $tar partA\corpus | Out-Null
# v0 baseline, captured byte-exactly (UTF-8, LF)
& $PY -c "import subprocess,sys,pathlib; o=subprocess.run([sys.executable,'starter_kit_original/fertility.py','--corpus','eng=starter_kit_original/corpus_sample/eng_sample.txt','--corpus','hin=starter_kit_original/corpus_sample/hin_sample.txt','--tokenizer','gpt2'],capture_output=True,text=True,encoding='utf-8',check=True).stdout; pathlib.Path('partA/results/baseline_original_gpt2.txt').write_text(o,encoding='utf-8',newline='\n')"
# A2, A1 stats, A3, B
& $PY partA\experiments\a2_ablations.py 2>$null | Out-Null
& $PY partA\experiments\a2_sample_parallelism.py 2>$null | Out-Null
& $PY partA\scripts\corpus_stats.py | Out-Null
& $PY partA\scripts\analyze.py 2>$null | Out-Null
& $PY partB\analysis.py | Out-Null
# Tests
& $PY -m pytest partA/tests partB partC -q -p no:cacheprovider
