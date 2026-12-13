$ErrorActionPreference = 'Stop'

$project = $PSScriptRoot
$mimalloc = Join-Path $project 'mimalloc'
$app = Join-Path $project 'dist\AnnotationCleaner'
$exe = Join-Path $app 'AnnotationCleaner.exe'

foreach ($name in @('mimalloc.dll', 'mimalloc-redirect.dll', 'minject.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $mimalloc $name))) {
        throw "Missing mimalloc\$name"
    }
}

Push-Location $project
try {
    python -m PyInstaller --clean --noconfirm AnnotationCleaner.spec
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed' }

    Copy-Item -LiteralPath (Join-Path $mimalloc 'mimalloc.dll') -Destination $app -Force
    Copy-Item -LiteralPath (Join-Path $mimalloc 'mimalloc-redirect.dll') -Destination $app -Force

    & (Join-Path $mimalloc 'minject.exe') --force --inplace $exe
    if ($LASTEXITCODE -ne 0) { throw 'mimalloc injection failed' }

    $imports = & (Join-Path $mimalloc 'minject.exe') --list $exe
    if ($LASTEXITCODE -ne 0 -or
        -not ($imports -match 'mimalloc.dll') -or
        -not ($imports -match 'mimalloc-redirect.dll')) {
        throw 'mimalloc imports could not be verified'
    }

    Remove-Item -LiteralPath (Join-Path $app 'AnnotationCleaner-mi.exe') -ErrorAction SilentlyContinue

    Write-Output "Built $exe with mimalloc imports. Distribute the entire $app directory."
}
finally {
    Pop-Location
}
