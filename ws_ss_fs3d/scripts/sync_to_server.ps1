param(
    [ValidateSet("jh170", "jh", "jh190", "jh120")]
    [string]$Remote = "jh170",
    [string]$Branch = ""
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not $Branch) {
    $Branch = (git -C $Repo rev-parse --abbrev-ref HEAD).Trim()
}
$dirty = git -C $Repo status --short
if ($dirty) {
    Write-Host "[ABORT] Local repo has uncommitted changes. Commit first so server matches an exact Git SHA:" -ForegroundColor Yellow
    Write-Host $dirty
    exit 1
}
$sha = (git -C $Repo rev-parse --short $Branch).Trim()
Write-Host "[SYNC] Pushing $Branch ($sha) -> remote '$Remote' (auto-checkout + py_compile)..."
git -C $Repo push $Remote "$Branch`:$Branch"
Write-Host "[OK] Server '$Remote' branch '$Branch' is now strictly at commit $sha." -ForegroundColor Green
