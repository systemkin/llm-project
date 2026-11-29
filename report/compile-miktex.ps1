# compile-miktex.ps1 -- build REPORT.pdf with MiKTeX (pdflatex) on Windows.
# ASCII only on purpose: Windows PowerShell 5.1 reads .ps1 with the system
# code page, so non-ASCII bytes in strings/commas break parsing.
# Run in PowerShell. Idempotent -- safe to re-run.
#
# Why -disable-installer matters: MiKTeX's on-the-fly package install prints an
# INTERACTIVE console prompt (not stdin), which hangs redirected/non-interactive
# sessions. We install packages explicitly and disable the installer instead.
#
# MiKTeX package ids that differ from TeX-Live intuition:
#   Cyrillic T2A encoding (t2aenc.def) -> cyrillic
#   Latin Modern                        -> lm
#   amssymb / amsmath                   -> amsfonts / amsmath
# First run is slow (first-time Cyrillic font metrics + microtype caches).

# Keep 'Continue': native tools (miktex, pdflatex in nonstopmode) exit
# non-zero on ordinary events; with 'Stop' PowerShell turns that into a
# terminating error and the script dies mid-run.
$ErrorActionPreference = 'Continue'
$bin  = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64"
if (-not (Test-Path "$bin\pdflatex.exe")) {
  throw "pdflatex.exe not found under $bin (is MiKTeX installed?)"
}
$env:Path = "$bin;$env:Path"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Definition)

Write-Host "=== Refresh package DB ==="
miktex packages update-package-database

Write-Host "=== Install required packages (idempotent) ==="
# NOTE: fontenc/array/tools/amssymb are NOT MiKTeX package ids.
#   t2aenc.def comes from 'cyrillic'; amssymb ships inside 'amsfonts';
#   array is in the LaTeX kernel. Do not add them to this list.
$pkgs = @(
  'cyrillic','cyrillic-modern','cm-super','lm',
  'babel','babel-russian',
  'amsmath','amsfonts','xcolor','graphics','hyperref',
  'booktabs','enumitem','caption','microtype','geometry'
)
foreach ($p in $pkgs) {
  miktex packages install $p *> $null
  if ($LASTEXITCODE -eq 0) { "  ok             $p" } else { "  already/na     $p" }
}

Write-Host "=== Rebuild file-name DB + font maps ==="
miktex fndb refresh
miktex fontmaps configure --force

Write-Host "=== pdflatex, 2 passes, installer disabled ==="
pdflatex -interaction=nonstopmode -disable-installer -no-shell-escape REPORT.tex
pdflatex -interaction=nonstopmode -disable-installer -no-shell-escape REPORT.tex

if (Test-Path 'REPORT.pdf') {
  $size = [math]::Round((Get-Item 'REPORT.pdf').Length / 1KB, 1)
  $rootPdf = Join-Path (Split-Path -Parent (Get-Location)) 'REPORT.pdf'
  Copy-Item 'REPORT.pdf' $rootPdf -Force
  Write-Host "OK: REPORT.pdf ($size KB), copied to repo root: $rootPdf"
} else {
  Write-Host "FAIL: no REPORT.pdf -- search REPORT.log for 'not found'." -ForegroundColor Yellow
}
