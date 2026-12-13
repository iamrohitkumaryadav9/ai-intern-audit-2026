# Dot-source this:  . .\env.ps1
# Sets $PY to a Python 3.12 interpreter and puts the pinned deps (installed with
#   uv pip install --python $PY --target .pydeps -r requirements.txt
# ) on PYTHONPATH. A target dir is used instead of a venv because this machine's
# Application Control policy blocks the venv's copied python.exe.
$global:PY = "C:\Users\rohit\AppData\Roaming\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe"
if ($env:PY312) { $global:PY = $env:PY312 }
$env:PYTHONPATH = "$PSScriptRoot\.pydeps;$PSScriptRoot"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HOME = "$PSScriptRoot\.hf_cache"
