#requires -Version 7.2
param([Parameter(Mandatory)][string] $Msi)

$ErrorActionPreference = 'Stop'
$msiPath = (Resolve-Path -LiteralPath $Msi).Path
$installed = Join-Path $env:LOCALAPPDATA 'Programs\KokoroGUI'
if (Test-Path -LiteralPath $installed) {
    throw 'Use a fresh Windows account for MSI testing. KokoroGUI is already installed here.'
}
$testDir = Join-Path ([IO.Path]::GetTempPath()) ("kokorogui-msi-test-" + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $testDir

function Run-Msi([string] $Mode, [string] $Log) {
    $process = Start-Process -FilePath 'msiexec.exe' -ArgumentList @(
        $Mode, ('"' + $msiPath + '"'), '/qn', '/norestart', '/l*v', ('"' + $Log + '"')
    ) -WindowStyle Hidden -PassThru -Wait
    if ($process.ExitCode -notin @(0, 3010)) {
        throw "Windows Installer returned $($process.ExitCode). See $Log."
    }
}

Run-Msi '/i' (Join-Path $testDir 'install.log')
try {
    $python = Join-Path $installed 'runtime\python.exe'
    $entry = Join-Path $installed 'app\main.py'
    & $python -E -s -B $entry --self-test
    if ($LASTEXITCODE -ne 0) { throw 'The installed desktop failed its offline self-test.' }
    if (Test-Path -LiteralPath (Join-Path $installed 'app\hf-renderer.json')) {
        throw 'The MSI included a renderer profile.'
    }
} finally {
    Run-Msi '/x' (Join-Path $testDir 'uninstall.log')
}
if (Test-Path -LiteralPath (Join-Path $installed 'runtime\python.exe')) {
    throw 'Uninstall left the packaged runtime in place.'
}
Write-Host "Silent install, offline app launch, and uninstall passed. Logs: $testDir"
