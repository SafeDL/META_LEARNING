<#
.SYNOPSIS
    META_LEARNING 项目与 Google Drive（gdrive:meta-learning-av-testing）的隔离同步脚本。
.DESCRIPTION
    默认只使用非破坏性的 rclone copy（严禁 sync/delete/move），避免误删本地 results/ 原生证据或云端产物。
    支持 status、init、push、pull 四种操作；实验子目录名强制校验 rmt-win- 前缀。
#>
[CmdletBinding()]
param(
    [ValidateSet("status", "init", "push", "pull")]
    [string]$Action = "status",
    [ValidateSet("checkpoints", "datasets", "logs", "metrics")]
    [string]$Subdir = "logs",
    [string]$ExpName = "",
    [string]$LocalPath = "",
    [string]$RemoteName = "gdrive",
    [string]$DriveRoot = "meta-learning-av-testing",
    [switch]$DryRun,
    [switch]$NoProgress
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\colab_drive.ps1"

$ExpName = $ExpName.Trim()
if ($ExpName -and ($ExpName -cnotmatch '^rmt-win-[A-Za-z0-9][A-Za-z0-9_.-]*$' -or $ExpName.Contains('..'))) {
    throw "实验名须以 rmt-win- 开头，不能含路径分隔符或连续的点。"
}
$drive = Get-ColabDrive -RemoteName $RemoteName -DriveRoot $DriveRoot
$rclone = $drive.Exe
$target = "$($drive.Base)/$Subdir"
if ($ExpName) {
    $target += "/$ExpName"
}
$setup = "尚未配置远端 '$RemoteName'，请先运行 .\scripts\colab_auth_init.ps1。"

if ($Action -eq "status") {
    Write-Host "rclone 路径 $rclone"
    Write-Host "配置文件路径 $($drive.ConfigPath)"
    Write-Host "目标目录 $target"
    if (-not $drive.Configured) {
        Write-Host $setup
        return
    }
    & $rclone lsd $drive.Base
    if ($LASTEXITCODE -ne 0) {
        throw "查询项目目录失败 $($drive.Base)。"
    }
    if ($ExpName) {
        & $rclone ls $target
        if ($LASTEXITCODE -ne 0) {
            throw "查询实验目录失败 $target。"
        }
    }
    return
}

if (-not $DryRun -and -not $drive.Configured) {
    throw $setup
}
if ($Action -eq "init") {
    if ($DryRun) {
        Write-Host "演练初始化 $($drive.Base)，跳过目录创建。"
    } else {
        Initialize-ColabDrive -Drive $drive
    }
    return
}

if ([string]::IsNullOrWhiteSpace($LocalPath)) {
    throw "$Action 操作必须提供 -LocalPath。"
}
if ($Action -eq "push") {
    $local = (Resolve-Path -LiteralPath $LocalPath).ProviderPath
    $copyArgs = @("copy", $local, $target)
} else {
    $local = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($LocalPath)
    $copyArgs = @("copy", $target, $local)
}
if (-not $NoProgress) {
    $copyArgs += "--progress"
}
if ($DryRun) {
    $copyArgs += "--dry-run"
}
Write-Host "执行 $rclone $($copyArgs -join ' ')"
if ($DryRun -and -not $drive.Configured) {
    Write-Host "尚未配置远端，演练仅校验参数与路径。"
    return
}
& $rclone @copyArgs
if ($LASTEXITCODE -ne 0) {
    throw "rclone $Action 失败，退出码 $LASTEXITCODE。"
}
