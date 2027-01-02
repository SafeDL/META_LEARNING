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
. "$PSScriptRoot\colab_drive.ps1"

$drive = Get-ColabDrive -RemoteName $RemoteName -DriveRoot $DriveRoot
$rclone = $drive.Exe
Write-Host "使用 rclone $rclone，目标目录 $($drive.Base)。"

$needCreate = $true
if ($drive.Configured) {
    $reply = Read-Host "远端 '$RemoteName' 已存在。是否重新配置 OAuth？[y/N]"
    $needCreate = $reply -in @("y", "yes")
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
        Write-Host "请在浏览器中使用已获本项目 Drive 目录访问权限的 Colab 账号完成 Google OAuth 授权。"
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

Initialize-ColabDrive -Drive $drive
Write-Host "配置完成。请妥善保管本地凭证文件 $($drive.ConfigPath)，严禁复制到仓库或提交到 Git。"
