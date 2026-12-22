$ErrorActionPreference = 'Stop'

$reportDir = $PSScriptRoot
$projectRoot = Split-Path -Parent $reportDir
$templateDir = Join-Path $projectRoot 'DM_2026_Dataset/course-report-template'
$texBin = if ($env:TEXLIVE_BIN) { $env:TEXLIVE_BIN } else { 'D:\ProgramFiles\texlive\2026\bin\windows' }
$pdflatex = Join-Path $texBin 'pdflatex.exe'
$bibtex = Join-Path $texBin 'bibtex.exe'

if (-not (Test-Path -LiteralPath $templateDir)) {
    throw "找不到课程模板目录：$templateDir"
}
if (-not (Test-Path -LiteralPath $pdflatex) -or -not (Test-Path -LiteralPath $bibtex)) {
    throw "找不到 TeX Live 编译程序：$texBin。请安装 TeX Live 或设置 TEXLIVE_BIN。"
}

foreach ($directory in @('styles', 'fonts')) {
    Copy-Item -LiteralPath (Join-Path $templateDir $directory) -Destination $reportDir -Recurse -Force
}
New-Item -ItemType Directory -Path (Join-Path $reportDir 'bib') -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $templateDir 'bib/ACM-Reference-Format.bst') -Destination (Join-Path $reportDir 'bib') -Force

$env:PATH = "$texBin;$env:PATH"
$env:TEXINPUTS = "styles;fonts;$env:TEXINPUTS"
$env:BIBINPUTS = "bib;$env:BIBINPUTS"
$env:BSTINPUTS = "bib;$env:BSTINPUTS"
$env:TFMFONTS = "fonts;$env:TFMFONTS"
$env:VFFONTS = "fonts;$env:VFFONTS"

Push-Location $reportDir
try {
    $buildDir = Join-Path $reportDir 'build-course-report'
    New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
    $texArgs = @('-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', "-output-directory=$buildDir")
    & $pdflatex @texArgs 'course-report.tex'
    if ($LASTEXITCODE -ne 0) { throw "主报告首次编译失败（pdflatex exit $LASTEXITCODE）。" }
    Push-Location $buildDir
    try {
        $env:BIBINPUTS = "..\bib;$env:BIBINPUTS"
        $env:BSTINPUTS = "..\bib;$env:BSTINPUTS"
        & $bibtex 'course-report'
        if ($LASTEXITCODE -ne 0) { throw "主报告参考文献编译失败（bibtex exit $LASTEXITCODE）。" }
    } finally {
        Pop-Location
    }
    & $pdflatex @texArgs 'course-report.tex'
    if ($LASTEXITCODE -ne 0) { throw "主报告第二次编译失败（pdflatex exit $LASTEXITCODE）。" }
    & $pdflatex @texArgs 'course-report.tex'
    if ($LASTEXITCODE -ne 0) { throw "主报告最终编译失败（pdflatex exit $LASTEXITCODE）。" }
    & $pdflatex @texArgs '-jobname=team-division' 'team-division.tex'
    if ($LASTEXITCODE -ne 0) { throw "分工说明首次编译失败（pdflatex exit $LASTEXITCODE）。" }
    & $pdflatex @texArgs '-jobname=team-division' 'team-division.tex'
    if ($LASTEXITCODE -ne 0) { throw "分工说明最终编译失败（pdflatex exit $LASTEXITCODE）。" }
    foreach ($name in @('course-report', 'team-division')) {
        $log = Join-Path $buildDir "$name.log"
        if (Select-String -LiteralPath $log -Pattern 'Overfull \\[hv]box' -Quiet) {
            throw "报告存在版面溢出，请检查编译日志：$log"
        }
    }
    Copy-Item -LiteralPath (Join-Path $buildDir 'course-report.pdf') -Destination (Join-Path $reportDir 'course-report.pdf') -Force
    Copy-Item -LiteralPath (Join-Path $buildDir 'team-division.pdf') -Destination (Join-Path $reportDir 'team-division.pdf') -Force
} finally {
    Pop-Location
}

Write-Output "已生成：$(Join-Path $reportDir 'course-report.pdf')"
Write-Output "已生成：$(Join-Path $reportDir 'team-division.pdf')"
