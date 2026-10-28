param(
    [ValidateSet("push", "pull")]
    [string]$Direction = "push",
    [switch]$DryRun,
    [switch]$NoDelete,
    [string]$RemotePort = "10007",
    [string]$RemoteRoot = "/root/cache-edit-invasive"
)

$ErrorActionPreference = "Stop"

# ============ Config ============
# 默认 10007 / 910B3；310P 机：-RemotePort 20003 -RemoteRoot /root/cache-edit-310p
$RemoteHost = "121.37.53.41"
$RemoteUser = "root"
$SshKey     = "C:\Users\Administrator\.ssh\id_ed25519"
$RsyncBin   = "C:\ProgramData\chocolatey\lib\rsync\tools\bin"
# Local dirs derived from script location (ASCII-only source; CJK only at runtime)
$Here       = $PSScriptRoot                       # ...\invasive-cache-edit
$RootDir    = Split-Path -Parent $Here            # workspace root (contains api-optimize)
$Pairs = @(
    @{ Local = $Here;                                   Remote = "$RemoteRoot/invasive-cache-edit/" },
    @{ Local = (Join-Path $RootDir "api-optimize");     Remote = "$RemoteRoot/api-optimize/" }
)
# ================================================================

function ConvertTo-CygPath {
    param([Parameter(Mandatory = $true)][string]$WindowsPath)
    $full  = [System.IO.Path]::GetFullPath($WindowsPath)
    $drive = $full.Substring(0, 1).ToLower()
    $rest  = $full.Substring(2).Replace('\', '/')
    return "/cygdrive/$drive$rest"
}

$env:PATH = "$RsyncBin;" + $env:PATH

$cygKey = ConvertTo-CygPath $SshKey

$excludes = @('node_modules', '.git', '__pycache__', '*.pyc', '.DS_Store',
              'dataset', 'results_*', 'error_dataset', 'abstract')

foreach ($p in $Pairs) {
    $baseArgs = @(
        "-avz"
        "-e", "ssh -p $RemotePort -i $cygKey -o BatchMode=yes -o StrictHostKeyChecking=no"
    )
    foreach ($e in $excludes) { $baseArgs += "--exclude", $e }
    if ($DryRun) { $baseArgs += "--dry-run" }

    if ($Direction -eq "push") {
        $src = (ConvertTo-CygPath $p.Local) + "/"   # trailing slash = copy CONTENTS
        $dst = "${RemoteUser}@${RemoteHost}:$($p.Remote)"
        if (-not $NoDelete) { $baseArgs += "--delete" }
    }
    else {
        $src = "${RemoteUser}@${RemoteHost}:$($p.Remote)"
        $dst = ConvertTo-CygPath $p.Local
        if (-not $NoDelete) { $baseArgs += "--delete" }
    }

    Write-Host "== rsync $Direction : $($p.Local) <-> $($p.Remote) ==" -ForegroundColor Cyan
    & "rsync" @baseArgs $src $dst
    if ($LASTEXITCODE -ne 0) { Write-Error "rsync failed for $($p.Local)"; exit 1 }
}

Write-Host "`n== sync $Direction done ==" -ForegroundColor Green
