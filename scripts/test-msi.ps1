#requires -Version 7.2
param(
    [Parameter(Mandatory)][string] $Msi,
    [string] $ExpectedVersion
)

$ErrorActionPreference = 'Stop'
$msiPath = (Resolve-Path -LiteralPath $Msi).Path
if ($ExpectedVersion) {
    $database = (New-Object -ComObject WindowsInstaller.Installer).OpenDatabase($msiPath, 0)
    $view = $database.OpenView('SELECT `Value` FROM `Property` WHERE `Property` = ''ProductVersion''')
    try {
        $view.Execute()
        if ($view.Fetch().StringData(1) -ne $ExpectedVersion) { throw 'The MSI ProductVersion does not match the requested version.' }
    } finally {
        $view.Close()
    }
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run the Program Files install and uninstall test from an elevated PowerShell session.'
}
$installed = Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'Narraneer'
$shortcuts = @(
    (Join-Path ([Environment]::GetFolderPath('CommonDesktopDirectory')) 'Narraneer.lnk')
    (Join-Path ([Environment]::GetFolderPath('CommonPrograms')) 'Narraneer.lnk')
)
foreach ($path in @($installed) + $shortcuts) {
    if (Test-Path -LiteralPath $path) {
        throw "Use a clean Windows machine for MSI testing. This path already exists: $path"
    }
}
$testDir = Join-Path ([IO.Path]::GetTempPath()) ("narraneer-msi-test-" + [guid]::NewGuid().ToString('N'))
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
    foreach ($shortcut in $shortcuts) {
        if (-not (Test-Path -LiteralPath $shortcut -PathType Leaf)) {
            throw "The MSI did not create the shortcut: $shortcut"
        }
    }
    $python = Join-Path $installed 'runtime\python.exe'
    $appRoot = Join-Path $installed 'app'
    $entry = Join-Path $appRoot 'main.py'
    if ($ExpectedVersion) {
        $appVersion = & $python -E -s -B -c 'import sys; sys.path.insert(0, sys.argv[1]); from kokoro_hf import APP_VERSION; print(APP_VERSION)' $appRoot
        if ($LASTEXITCODE -ne 0 -or $appVersion -ne $ExpectedVersion) {
            throw "The installed app reports '$appVersion' instead of '$ExpectedVersion'."
        }
    }
    $launcher = Join-Path $installed 'runtime\pythonw.exe'
    $desktop = Start-Process -FilePath $launcher -ArgumentList @(
        '-E', '-s', '-B', ('"' + $entry + '"'), '--self-test'
    ) -WindowStyle Hidden -PassThru -Wait
    if ($desktop.ExitCode -ne 0) {
        throw "The installed desktop launcher failed its offline self-test (exit $($desktop.ExitCode))."
    }
    if (Test-Path -LiteralPath (Join-Path $installed 'app\hf-renderer.json')) {
        throw 'The MSI included a renderer profile.'
    }
} finally {
    Run-Msi '/x' (Join-Path $testDir 'uninstall.log')
}
foreach ($path in @($installed) + $shortcuts) {
    if (Test-Path -LiteralPath $path) {
        throw "Uninstall left this path in place: $path"
    }
}
Write-Host "Program Files install, desktop and Start menu shortcuts, offline launch, and uninstall passed. Logs: $testDir"
