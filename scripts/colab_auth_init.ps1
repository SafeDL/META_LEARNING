<#
.SYNOPSIS
    初始化本项目的 Google Drive rclone 远端（gdrive）并创建隔离根目录。
.DESCRIPTION
    交互式读取既有 OAuth 客户端 rclone-linux-crave 的 Client Secret（不回显、不落盘到仓库），
    创建 rclone remote，并在 gdrive:meta-learning-av-testing 下建立四个标准子目录。
    注意：严禁在仓库文件、日志或聊天中保存明文 Client Secret 或 rclone.conf。
#>
[CmdletBinding()]
param(
    [string]$RemoteName = "gdrive",
    [string]$DriveRoot = "meta-learning-av-testing",
    [string]$ClientId = "482905200846-revfo9q6tcs2qr79hk8s9s6bve6scrng.apps.googleusercontent.com",
    [switch]$NonInteractiveBrowser
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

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
            throw "安全拦截：禁止指向隔离外项目目录 '$blocked'。本项目应使用 'meta-learning-av-testing'。"
        }
    }
    return $normalized
}

function Get-RcloneRemotes {
    param([string]$RcloneExe)
    $confInfo = @(& $RcloneExe config file)
    $confPath = if ($confInfo.Count -gt 0) { $confInfo[-1].Trim() } else { "" }
    if ([string]::IsNullOrWhiteSpace($confPath) -or -not (Test-Path $confPath)) {
        return @()
    }
    $remotes = @(& $RcloneExe listremotes)
    if ($LASTEXITCODE -ne 0) {
        throw "查询现有 rclone 远端列表失败，退出码：$LASTEXITCODE"
    }
    return $remotes
}

$safeRoot = Assert-SafeDriveRoot -Root $DriveRoot
$rclone = Resolve-RclonePath
Write-Host "使用 rclone: $rclone"
Write-Host "目标远端目录: ${RemoteName}:${safeRoot}"

$existingRemotes = @(Get-RcloneRemotes -RcloneExe $rclone)
$targetEntry = "${RemoteName}:"
$needCreate = $true

if ($existingRemotes -contains $targetEntry) {
    $reply = Read-Host "检测到已存在 rclone 远端 '$targetEntry'。是否重新配置 OAuth？[y/N]"
    if ($reply -notin @("y", "Y", "yes", "YES")) {
        Write-Host "保留现有 '$targetEntry' 配置，跳过 OAuth 重新授权。"
        $needCreate = $false
    }
}

if ($needCreate) {
    Write-Host ""
    Write-Host "请打开 GCP 凭证页复制 rclone-linux-crave 的 Client Secret："
    Write-Host "https://console.cloud.google.com/auth/clients?project=drivingvideo-460813"
    Write-Host "（输入内容不会回显，也不会写入本仓库）"
    $secureSecret = Read-Host -Prompt "粘贴 Client Secret" -AsSecureString
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureSecret)
    $plainSecret = $null
    try {
        $plainSecret = [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        if ([string]::IsNullOrWhiteSpace($plainSecret)) {
            throw "Client Secret 不能为空。"
        }
        $configArgs = @(
            "config", "create", $RemoteName, "drive",
            "scope=drive",
            "client_id=$ClientId",
            "client_secret=$plainSecret"
        )
        if ($NonInteractiveBrowser) {
            $configArgs += "config_is_local=false"
        }
        Write-Host "即将拉起 rclone Google OAuth 授权，请在浏览器中使用 jiangzm22@gmail.com 登录并允许。"
        & $rclone @configArgs
        if ($LASTEXITCODE -ne 0) {
            throw "rclone config create 执行失败，退出码：$LASTEXITCODE"
        }
    }
    finally {
        if ($bstr -ne [IntPtr]::Zero) {
            [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        $plainSecret = $null
        $secureSecret = $null
    }
}

Write-Host ""
Write-Host "创建并核验项目隔离目录..."
& $rclone mkdir "${RemoteName}:${safeRoot}"
if ($LASTEXITCODE -ne 0) {
    throw "创建根目录失败：${RemoteName}:${safeRoot}"
}
foreach ($sub in $RequiredSubdirs) {
    & $rclone mkdir "${RemoteName}:${safeRoot}/${sub}"
    if ($LASTEXITCODE -ne 0) {
        throw "创建子目录失败：${RemoteName}:${safeRoot}/${sub}"
    }
}

Write-Host ""
Write-Host "远端目录列表（${RemoteName}:${safeRoot}）："
& $rclone lsd "${RemoteName}:${safeRoot}"
if ($LASTEXITCODE -ne 0) {
    throw "列举远端目录失败：${RemoteName}:${safeRoot}"
}

$confPath = (& $rclone config file | Select-Object -Last 1).Trim()
Write-Host ""
Write-Host "配置完成。rclone 凭证文件位于：$confPath"
Write-Host "请妥善保管该文件，严禁复制到仓库目录或提交到 Git。"
