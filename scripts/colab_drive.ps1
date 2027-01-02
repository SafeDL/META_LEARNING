# Windows 授权和同步共用同一个项目根目录与 rclone 安装。
function Resolve-ColabRclone {
    $cmd = Get-Command rclone -CommandType Application -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $winget = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet"
    $link = Join-Path $winget "Links\rclone.exe"
    if (Test-Path -LiteralPath $link -PathType Leaf) {
        return $link
    }
    $candidate = Get-ChildItem -LiteralPath (Join-Path $winget "Packages") -Filter rclone.exe -File -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($candidate) {
        return $candidate.FullName
    }
    throw "未找到 rclone。请执行 winget install --id Rclone.Rclone --exact 或重启终端刷新 PATH。"
}

function Get-ColabDrive {
    param([string]$RemoteName, [string]$DriveRoot)
    $root = $DriveRoot.Trim().Trim("/")
    if ($root -cne "meta-learning-av-testing" -or $RemoteName -cnotmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') {
        throw "请指定本项目的 rclone 远端和隔离根目录 meta-learning-av-testing。"
    }
    $exe = Resolve-ColabRclone
    $conf = & $exe config file | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0 -or -not $conf) {
        throw "无法查询 rclone 配置文件位置。"
    }
    $remotes = @()
    if (Test-Path -LiteralPath $conf.Trim() -PathType Leaf) {
        $remotes = @(& $exe listremotes)
        if ($LASTEXITCODE -ne 0) {
            throw "无法列出 rclone 远端，退出码 $LASTEXITCODE。"
        }
    }
    [pscustomobject]@{
        Exe = $exe
        Base = "${RemoteName}:$root"
        ConfigPath = $conf.Trim()
        Configured = $remotes -ccontains "${RemoteName}:"
    }
}

function Initialize-ColabDrive {
    param($Drive)
    $exe = $Drive.Exe
    $base = $Drive.Base
    foreach ($path in @($base, "$base/checkpoints", "$base/datasets", "$base/logs", "$base/metrics")) {
        & $exe mkdir $path
        if ($LASTEXITCODE -ne 0) {
            throw "创建目录失败 $path，退出码 $LASTEXITCODE。"
        }
    }
    & $exe lsd $base
    if ($LASTEXITCODE -ne 0) {
        throw "列举目录失败 $base，退出码 $LASTEXITCODE。"
    }
}
