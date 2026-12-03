#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^\d{1,3}\.\d{1,3}\.\d{1,5}$')]
    [string] $Version,
    [string] $OutputDirectory = (Join-Path $PSScriptRoot 'dist\installer'),
    [string] $VcRuntimeDirectory,
    [string] $SigningThumbprint,
    [uri] $TimestampServer = 'http://timestamp.digicert.com'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $IsWindows -or [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'Build the installer on Windows x64.'
}
$productVersion = [version] $Version
if ($productVersion.Major -gt 255 -or $productVersion.Minor -gt 255 -or $productVersion.Build -gt 65535) {
    throw 'MSI versions must fit major.minor.build (255.255.65535).'
}
$Version = $productVersion.ToString(3)
$pack = Join-Path $PSScriptRoot 'packaging\windows'
$requirements = Join-Path $pack 'requirements.lock'
$runtime = Get-Content -LiteralPath (Join-Path $pack 'python-runtime.json') -Raw | ConvertFrom-Json
$out = [System.IO.Path]::GetFullPath($OutputDirectory)
$cache = Join-Path $out 'build-cache'
$null = New-Item -ItemType Directory -Force -Path $cache
$build = Join-Path $out ("build-" + [IO.Path]::GetRandomFileName())
$stage = Join-Path $build 'payload'
$app = Join-Path $stage 'app'
$pythonRoot = Join-Path $stage 'runtime'
$null = New-Item -ItemType Directory -Force -Path $app, $pythonRoot

function Invoke-Checked {
    param([string] $Executable, [string[]] $Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$([IO.Path]::GetFileName($Executable)) exited with code $LASTEXITCODE."
    }
}

function Get-VerifiedDownload {
    param([string] $Url, [string] $File, [string] $Sha256)
    if (-not (Test-Path -LiteralPath $File)) {
        $partial = "$File.download-$([guid]::NewGuid().ToString('N'))"
        try {
            Invoke-Checked 'curl.exe' @('--fail', '--silent', '--show-error', '--location',
                '--retry', '4', '--output', $partial, $Url)
            if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $Sha256) {
                throw 'The Python runtime download failed SHA-256 verification.'
            }
            Move-Item -LiteralPath $partial -Destination $File
        } finally {
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
        }
    }
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Sha256) {
        throw "The cached Python runtime has the wrong SHA-256 hash: $File"
    }
}

function Get-VcRuntimeDirectory {
    $vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $installations = & $vswhere -products '*' -property installationPath
        foreach ($installation in $installations) {
            $redist = Join-Path $installation 'VC\Redist\MSVC'
            if (-not (Test-Path -LiteralPath $redist)) { continue }
            foreach ($versionDirectory in (Get-ChildItem -LiteralPath $redist -Directory | Sort-Object Name -Descending)) {
                $arch = Join-Path $versionDirectory.FullName 'x64'
                if (-not (Test-Path -LiteralPath $arch)) { continue }
                $crt = Get-ChildItem -LiteralPath $arch -Directory -Filter 'Microsoft.VC*.CRT' | Select-Object -First 1
                if ($crt -and (Test-Path -LiteralPath (Join-Path $crt.FullName 'msvcp140.dll'))) {
                    return $crt.FullName
                }
            }
        }
    }
    throw 'Install Visual Studio C++ Build Tools or pass -VcRuntimeDirectory for the official x64 redistributable DLL directory.'
}

function Copy-ApprovedFile {
    param([string] $RelativePath)
    $source = Join-Path $PSScriptRoot $RelativePath
    $target = Join-Path $app $RelativePath
    $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target)
    Copy-Item -LiteralPath $source -Destination $target
}

function Get-PathId {
    param([string] $Prefix, [string] $Path)
    $bytes = [Text.Encoding]::UTF8.GetBytes($Path.ToLowerInvariant())
    $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes))
    return "$($Prefix)_$($hash.Substring(0, 32))"
}

function Add-PayloadDirectory {
    param($Writer, [string] $RelativeDirectory)
    $directory = if ($RelativeDirectory) { Join-Path $stage $RelativeDirectory } else { $stage }
    foreach ($file in (Get-ChildItem -LiteralPath $directory -File -Force | Sort-Object Name)) {
        $relative = [IO.Path]::GetRelativePath($stage, $file.FullName)
        # Torch includes a >2 GiB oneDNN static library for compiling C++
        # extensions. The installed editor uses the prebuilt runtime DLLs.
        if ($relative.StartsWith('runtime\') -and $file.Extension -in @('.lib', '.pdb')) { continue }
        # Only runtime modules used by the Widgets/Multimedia editor ship.
        if ($relative.StartsWith('runtime\Lib\site-packages\PySide6\') -and
            $file.Name -match '^(?:Qt6|Qt)(?:Charts|Coap|DataVisualization|Graphs|Grpc|HttpServer|Lottie|Mqtt|NetworkAuth|Quick3D|QuickTimeline|VirtualKeyboard|Wayland)' ) { continue }
        if ($file.FullName.Length -gt 255) {
            throw "WiX cannot compress this path. Set -OutputDirectory to a shorter path. File: $relative"
        }
        $component = Get-PathId 'Component' $relative
        $script:payloadComponents.Add($component)
        $Writer.WriteStartElement('Component')
        $Writer.WriteAttributeString('Id', $component)
        $Writer.WriteAttributeString('Guid', '*')
        $Writer.WriteStartElement('File')
        $id = if ($relative -eq 'runtime\pythonw.exe') { 'RuntimePythonw' } else { Get-PathId 'File' $relative }
        $Writer.WriteAttributeString('Id', $id)
        $Writer.WriteAttributeString('Source', $file.FullName)
        $Writer.WriteAttributeString('KeyPath', 'yes')
        if ($id -eq 'RuntimePythonw') {
            # Windows Installer owns and removes both all-users shortcuts.
            foreach ($destination in @('DesktopFolder', 'ProgramMenuFolder')) {
                $Writer.WriteStartElement('Shortcut')
                $Writer.WriteAttributeString('Id', "Narraneer_$destination")
                $Writer.WriteAttributeString('Directory', $destination)
                $Writer.WriteAttributeString('Name', 'Narraneer')
                $Writer.WriteAttributeString('Description', 'Text-based audiobook editor')
                $Writer.WriteAttributeString('Advertise', 'yes')
                $Writer.WriteAttributeString('Arguments', '-E -s -B "[INSTALLFOLDER]app\main.py" --installed')
                $Writer.WriteAttributeString('WorkingDirectory', 'INSTALLFOLDER')
                $Writer.WriteAttributeString('Icon', 'Narraneer.exe')
                $Writer.WriteEndElement()
            }
        }
        $Writer.WriteEndElement()
        $Writer.WriteEndElement()
    }
    foreach ($child in (Get-ChildItem -LiteralPath $directory -Directory -Force | Sort-Object Name)) {
        $relative = [IO.Path]::GetRelativePath($stage, $child.FullName)
        # These contain build-location bytecode or pip-generated launchers.
        if ($child.Name -eq '__pycache__' -or $relative -eq 'runtime\Scripts') { continue }
        # The prebuilt inference runtime does not compile PyTorch extensions.
        if ($relative -eq 'runtime\Lib\site-packages\torch\include') { continue }
        # The desktop app does not load QML. Avoid shipping unrelated Qt add-ons and their licenses.
        if ($relative -eq 'runtime\Lib\site-packages\PySide6\qml') { continue }
        $Writer.WriteStartElement('Directory')
        $Writer.WriteAttributeString('Id', (Get-PathId 'Directory' $relative))
        $Writer.WriteAttributeString('Name', $child.Name)
        Add-PayloadDirectory $Writer $relative
        $Writer.WriteEndElement()
    }
}

Write-Host "Staging the pinned Python $($runtime.version) distribution."
$archive = Join-Path $cache ("cpython-" + $runtime.sha256.Substring(0, 16) + '.tar.gz')
Get-VerifiedDownload $runtime.url $archive $runtime.sha256
Invoke-Checked 'tar.exe' @('-xf', $archive, '--strip-components', '1', '-C', $pythonRoot)
$python = Join-Path $pythonRoot 'python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'The runtime archive did not contain python.exe.' }

if (-not $VcRuntimeDirectory) { $VcRuntimeDirectory = Get-VcRuntimeDirectory }
$allowedVcRuntime = @('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'msvcp140_atomic_wait.dll',
    'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll', 'concrt140.dll')
foreach ($dll in (Get-ChildItem -LiteralPath $VcRuntimeDirectory -File | Where-Object Name -In $allowedVcRuntime)) {
    if ((Get-AuthenticodeSignature -LiteralPath $dll.FullName).Status -ne 'Valid') {
        throw "The app-local runtime DLL failed signature verification: $($dll.Name)"
    }
    Copy-Item -LiteralPath $dll.FullName -Destination $pythonRoot
}
foreach ($dll in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $pythonRoot $dll))) { throw "Missing app-local runtime DLL: $dll" }
}

Write-Host 'Installing hash-locked Windows wheels into the app-private runtime.'
Invoke-Checked $python @('-I', '-B', '-m', 'pip', 'install', '--disable-pip-version-check', '--no-warn-script-location',
    '--no-compile', '--no-deps', '--require-hashes', '--only-binary=:all:', '-r', $requirements)
Invoke-Checked $python @('-I', '-B', '-m', 'pip', 'check')
foreach ($path in @('main.py', 'playback.py', 'kokoro_engine.py', 'kokoro_gui\__init__.py', 'scripts\install_cuda.py',
    'LICENSE', 'presets\Default.json', 'deploy\space\app.py',
    'deploy\space\audio8_worker.py', 'deploy\space\README.md',
    'deploy\space\requirements.txt', 'deploy\space\packages.txt',
    'deploy\zerogpu\app.py', 'deploy\zerogpu\audio8_worker.py', 'deploy\zerogpu\README.md',
    'deploy\zerogpu\requirements.txt', 'deploy\zerogpu\packages.txt')) {
    Copy-ApprovedFile $path
}
$packageDirectory = Join-Path $PSScriptRoot 'kokoro_hf'
foreach ($source in (Get-ChildItem -LiteralPath $packageDirectory -Recurse -File | Where-Object Extension -In '.py', '.svg')) {
    Copy-ApprovedFile ([IO.Path]::GetRelativePath($PSScriptRoot, $source.FullName))
}
[IO.File]::WriteAllText((Join-Path $app 'kokoro_hf\_build_version.py'), "APP_VERSION = '$Version'" + [Environment]::NewLine)
Copy-Item -LiteralPath (Join-Path $pack 'THIRD-PARTY.md'), $requirements -Destination $app
Copy-Item -LiteralPath (Join-Path $pack 'third-party-licenses') -Destination $app -Recurse
Invoke-Checked $python @('-E', '-s', '-B', (Join-Path $app 'main.py'), '--self-test')

$toolDirectory = Join-Path $cache 'wix-5.0.2'
$wix = Join-Path $toolDirectory 'wix.exe'
if (-not (Test-Path -LiteralPath $wix)) {
    Invoke-Checked 'dotnet' @('tool', 'install', 'wix', '--version', '5.0.2', '--tool-path', $toolDirectory)
}
Push-Location $build
try {
    $previousRollForward = $env:DOTNET_ROLL_FORWARD
    $env:DOTNET_ROLL_FORWARD = 'Major'
    Invoke-Checked $wix @('extension', 'add', 'WixToolset.UI.wixext/5.0.2')
    $fragment = Join-Path $build 'Payload.wxs'
    $script:payloadComponents = [System.Collections.Generic.List[string]]::new()
    $settings = [Xml.XmlWriterSettings]::new()
    $settings.Indent = $true
    $writer = [Xml.XmlWriter]::Create($fragment, $settings)
    try {
        $writer.WriteStartElement('Wix', 'http://wixtoolset.org/schemas/v4/wxs')
        $writer.WriteStartElement('Fragment')
        $writer.WriteStartElement('DirectoryRef')
        $writer.WriteAttributeString('Id', 'INSTALLFOLDER')
        Add-PayloadDirectory $writer ''
        if ($script:payloadComponents.Count -gt 32767) {
            throw 'The payload contains more than 32,767 files, the standard MSI File table limit.'
        }
        $writer.WriteEndElement()
        $writer.WriteStartElement('ComponentGroup')
        $writer.WriteAttributeString('Id', 'Payload')
        foreach ($component in $script:payloadComponents) {
            $writer.WriteStartElement('ComponentRef')
            $writer.WriteAttributeString('Id', $component)
            $writer.WriteEndElement()
        }
        $writer.WriteEndElement()
        $writer.WriteEndElement()
        $writer.WriteEndElement()
    } finally {
        $writer.Dispose()
    }
    $name = "Narraneer-$Version-win-x64.msi"
    $msi = Join-Path $build $name
    Invoke-Checked $wix @('build', '-arch', 'x64', '-ext', 'WixToolset.UI.wixext',
        '-d', "Version=$Version", '-d', "Stage=$stage", '-d', "LicenseRtf=$(Join-Path $pack 'License.rtf')",
        '-o', $msi, (Join-Path $pack 'Narraneer.wxs'), $fragment)
} finally {
    $env:DOTNET_ROLL_FORWARD = $previousRollForward
    Pop-Location
}

if ((Get-Item -LiteralPath $msi).Length -ge 2GB) { throw 'The MSI exceeds the GitHub release asset limit.' }
if ($SigningThumbprint) {
    Invoke-Checked 'signtool.exe' @('sign', '/sha1', $SigningThumbprint, '/fd', 'SHA256',
        '/tr', $TimestampServer.AbsoluteUri, '/td', 'SHA256', $msi)
    Invoke-Checked 'signtool.exe' @('verify', '/pa', $msi)
}
Move-Item -LiteralPath $msi -Destination (Join-Path $out $name) -Force
$final = Join-Path $out $name
$hash = (Get-FileHash -LiteralPath $final -Algorithm SHA256).Hash.ToLowerInvariant()
[IO.File]::WriteAllText("$final.sha256", "$hash  $name" + [Environment]::NewLine)
Write-Host "Installer: $final"
Write-Host "Checksum:  $final.sha256"
