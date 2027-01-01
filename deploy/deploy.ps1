param(
    [switch]$ForceRestart,
    [string]$HostAlias = "zzh",
    [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"

Write-Host "[local] Checking git status..." -ForegroundColor Cyan
$dirty = git status --porcelain
if ($dirty) {
    Write-Warning "Local workspace has uncommitted changes. Make sure you have pushed what you want to deploy."
}

$envPrefix = "GGMATE_BRANCH=$Branch"
if ($ForceRestart) {
    $envPrefix = "$envPrefix FORCE_RESTART=1"
}

Write-Host "[remote] Running /opt/ggmate/deploy/update_zzh.sh on $HostAlias..." -ForegroundColor Cyan
ssh $HostAlias "$envPrefix bash /opt/ggmate/deploy/update_zzh.sh"
if ($LASTEXITCODE -ne 0) {
    throw "Remote deployment failed with exit code $LASTEXITCODE"
}

Write-Host "[done] Deployment to $HostAlias succeeded." -ForegroundColor Green
