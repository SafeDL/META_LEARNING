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

$ExpPrefix = "rmt-win-"
$BlockedRoots = @("av-causal-risk")
$RequiredSubdirs = @("checkpoints", "datasets", "logs", "metrics")

function Resolve-RclonePath {
    $cmd = Get-Command rclone -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $wingetLink = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\rclone.exe"
    if (Test-Path $wingetLink) {
        return $wingetLink
    }
    $pkgRoot = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path $pkgRoot) {
        $candidate = Get-ChildItem -Path $pkgRoot -Filter "rclone.exe" -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($candidate) {
            return $candidate.FullName
        }
    }
    throw "未找到 rclone 可执行文件。请先执行 winget install --id Rclone.Rclone --exact，或重启终端刷新 PATH。"
}

function Assert-SafeDriveRoot {
    param([string]$Root)
    $normalized = $Root.Trim().Trim("/")
    if ([string]::IsNullOrWhiteSpace($normalized)) {
        throw "DriveRoot 不能为空。"
    }
    if ($normalized -match '\.\.|\\') {
        throw "DriveRoot 不允许包含 '..' 或反斜杠：$Root"
    }
    foreach ($blocked in $BlockedRoots) {
        if ($normalized -ieq $blocked -or $normalized -ilike "$blocked/*") {
            throw "安全拦截：禁止访问隔离外项目目录 '$blocked'。本项目仅允许 'meta-learning-av-testing'。"
        }
    }
    return $normalized
}

function Assert-SafeExpName {
    param([string]$Name)
    if ([string]::IsNullOrWhiteSpace($Name)) {
        return ""
    }
    $trimmed = $Name.Trim()
    if ($trimmed -match '[/\\]|\.\.') {
        throw "ExpName 不允许包含路径分隔符或 '..'：$Name"
    }
    if (-not $trimmed.StartsWith($ExpPrefix, [System.StringComparison]::Ordinal)) {
        throw "ExpName 必须以 '$ExpPrefix' 开头以区分项目与工作站，例如 'rmt-win-exp1'。当前值：$trimmed"
    }
    return $trimmed
}

function Get-RcloneRemotes {
    param(
        [string]$RcloneExe,
        [string]$ConfPath
    )
    if ([string]::IsNullOrWhiteSpace($ConfPath) -or -not (Test-Path $ConfPath)) {
        return @()
    }
    $remotes = @(& $RcloneExe listremotes)
    if ($LASTEXITCODE -ne 0) {
        throw "查询现有 rclone 远端列表失败，退出码：$LASTEXITCODE"
    }
    return $remotes
}

$safeRoot = Assert-SafeDriveRoot -Root $DriveRoot
$safeExp = Assert-SafeExpName -Name $ExpName
$remoteBase = "${RemoteName}:${safeRoot}"
$remoteTarget = if ($safeExp) { "${remoteBase}/${Subdir}/${safeExp}" } else { "${remoteBase}/${Subdir}" }

$rclone = Resolve-RclonePath
$confInfo = @(& $rclone config file)
$confPath = if ($confInfo.Count -gt 0) { $confInfo[-1].Trim() } else { "未知" }
$remotes = @(Get-RcloneRemotes -RcloneExe $rclone -ConfPath $confPath)
$hasRemote = $remotes -contains "${RemoteName}:"

switch ($Action) {
    "status" {
        Write-Host "rclone 路径   : $rclone"
        Write-Host "配置文件路径  : $confPath"
        Write-Host "目标远端根目录: $remoteBase"
        Write-Host "目标子路径    : $remoteTarget"
        if (-not $hasRemote) {
            Write-Host "远端状态      : 尚未配置 '${RemoteName}:'，请先运行 .\scripts\colab_auth_init.ps1"
            exit 0
        }
        Write-Host "远端状态      : 已配置 '${RemoteName}:'，正在查询目录..."
        & $rclone lsd $remoteBase
        if ($LASTEXITCODE -ne 0) {
            throw "查询远端目录失败：$remoteBase（若刚授权，请检查网络连接或重新运行 colab_auth_init.ps1）"
        }
        if ($safeExp) {
            Write-Host ""
            Write-Host "实验目录内容（$remoteTarget）："
            & $rclone ls $remoteTarget
        }
    }
    "init" {
        if (-not $hasRemote) {
            throw "尚未配置 '${RemoteName}:'，请先运行 .\scripts\colab_auth_init.ps1"
        }
        & $rclone mkdir $remoteBase
        if ($LASTEXITCODE -ne 0) {
            throw "创建根目录失败：$remoteBase"
        }
        foreach ($sub in $RequiredSubdirs) {
            & $rclone mkdir "${remoteBase}/${sub}"
            if ($LASTEXITCODE -ne 0) {
                throw "创建子目录失败：${remoteBase}/${sub}"
            }
        }
        & $rclone lsd $remoteBase
    }
    "push" {
        if ([string]::IsNullOrWhiteSpace($LocalPath)) {
            throw "push 操作必须提供 -LocalPath。"
        }
        if (-not (Test-Path $LocalPath)) {
            throw "本地路径不存在：$LocalPath"
        }
        if (-not $DryRun -and -not $hasRemote) {
            throw "尚未配置 '${RemoteName}:'，请先运行 .\scripts\colab_auth_init.ps1（演练请加 -DryRun）"
        }
        $resolvedLocal = (Resolve-Path $LocalPath).Path
        $argsList = @("copy", $resolvedLocal, $remoteTarget)
        if (-not $NoProgress) {
            $argsList += "--progress"
        }
        if ($DryRun) {
            $argsList += "--dry-run"
        }
        Write-Host "执行非破坏性上传：$rclone $($argsList -join ' ')"
        if ($DryRun -and -not $hasRemote) {
            Write-Host "（提示：当前尚未配置 '${RemoteName}:'，仅打印命令校验参数与路径）"
            exit 0
        }
        & $rclone @argsList
        if ($LASTEXITCODE -ne 0) {
            throw "rclone push 失败，退出码：$LASTEXITCODE"
        }
    }
    "pull" {
        if ([string]::IsNullOrWhiteSpace($LocalPath)) {
            throw "pull 操作必须提供 -LocalPath。"
        }
        if (-not $DryRun -and -not $hasRemote) {
            throw "尚未配置 '${RemoteName}:'，请先运行 .\scripts\colab_auth_init.ps1（演练请加 -DryRun）"
        }
        if (-not $DryRun -and -not (Test-Path $LocalPath)) {
            New-Item -ItemType Directory -Path $LocalPath -Force | Out-Null
        }
        $targetLocal = if (Test-Path $LocalPath) { (Resolve-Path $LocalPath).Path } else { $LocalPath }
        $argsList = @("copy", $remoteTarget, $targetLocal)
        if (-not $NoProgress) {
            $argsList += "--progress"
        }
        if ($DryRun) {
            $argsList += "--dry-run"
        }
        Write-Host "执行非破坏性拉取：$rclone $($argsList -join ' ')"
        if ($DryRun -and -not $hasRemote) {
            Write-Host "（提示：当前尚未配置 '${RemoteName}:'，仅打印命令校验参数与路径）"
            exit 0
        }
        & $rclone @argsList
        if ($LASTEXITCODE -ne 0) {
            throw "rclone pull 失败，退出码：$LASTEXITCODE"
        }
    }
}
