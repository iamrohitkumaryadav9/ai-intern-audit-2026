# Dot-source this:  . .\env.ps1
# Sets $PY to a Python 3.12 interpreter and puts the pinned deps (installed with
#   uv pip install --python $PY --target .pydeps -r requirements.txt
# ) on PYTHONPATH. A target dir is used instead of a venv because the original machine's
# Application Control policy blocks the venv's copied python.exe.
# Interpreter resolution: $env:PY312 if set, else `uv python find 3.12`.
if ($env:PY312) {
    $global:PY = $env:PY312
} else {
    $global:PY = (uv python find 3.12 2>$null)
    if (-not $global:PY) { throw "Python 3.12 not found: run 'uv python install 3.12' or set `$env:PY312" }
}
$env:PYTHONPATH = "$PSScriptRoot\.pydeps;$PSScriptRoot"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HOME = "$PSScriptRoot\.hf_cache"
