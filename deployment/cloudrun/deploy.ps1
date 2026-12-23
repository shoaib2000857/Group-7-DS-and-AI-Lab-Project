<#
.SYNOPSIS
    Deploys TerraWatch to Google Cloud Run (Scale-to-Zero, Anti-Bill-Shock Configuration).

.DESCRIPTION
    Stages a lean ~6.7 MiB build context (excluding POC/, node_modules/, and raw data),
    builds deployment/cloudrun/Dockerfile.cloudrun via Cloud Build into Artifact Registry,
    and deploys to Cloud Run with --min-instances=0 --max-instances=1 --cpu-throttling.

    Two supported runtime modes:
      - Full Live Neural (default): 4 vCPU / 8 GiB, mounts SHA-256 verified D03 + C06
        weights read-only via same-region GCS FUSE (/mnt/checkpoints) for full live_neural
        inference (Stage A D03 + Stage B C06 + Stage C OpenCV + Stage D Hybrid).
      - Lean Replay-Only (-ReplayOnly): 2 vCPU / 2 GiB, no PyTorch wheel or GCS bucket
        required; <3 s cold start with 8 bundled Test traces + live Stage C/D + perturbations.

    Pass -SkipBuild to re-enable an existing prebuilt Artifact Registry image in ~20 seconds
    after pausing the service between presentations.

.EXAMPLE
    # Full build + live neural deploy (D03 + C06 via GCS FUSE)
    .\deployment\cloudrun\deploy.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1"

.EXAMPLE
    # Fast ~20s resume after pausing (reuses existing Artifact Registry image, zero rebuild)
    .\deployment\cloudrun\deploy.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -SkipBuild

.EXAMPLE
    # Lean Sample-Replay deploy (2 vCPU / 2 GiB, no GCS bucket required)
    .\deployment\cloudrun\deploy.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -ReplayOnly
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,

    [string]$Region = "asia-south1",

    [string]$ServiceName = "terrawatch",

    [string]$ArtifactRepo = "terrawatch",

    [string]$ImageTag = "latest",

    [string]$WeightsBucket = "",

    [int]$MaxInstances = 1,

    [switch]$ReplayOnly,

    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ImageUri = "$Region-docker.pkg.dev/$ProjectId/$ArtifactRepo/${ServiceName}:$ImageTag"
$LiveNeural = -not $ReplayOnly
if (-not $WeightsBucket) { $WeightsBucket = "$ProjectId-weights" }

# Scope project strictly to this process — never modifies global gcloud config!
$env:CLOUDSDK_CORE_PROJECT = $ProjectId

Write-Host "==> Ensuring required GCP APIs are enabled for isolated project ($ProjectId)..." -ForegroundColor Cyan
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project=$ProjectId --quiet

if (-not $SkipBuild) {
    Write-Host "==> Ensuring Artifact Registry repository ($ArtifactRepo in $Region)..." -ForegroundColor Cyan
    $prevEA = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    gcloud artifacts repositories describe $ArtifactRepo --location=$Region --project=$ProjectId *> $null
    $repoExists = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prevEA

    if (-not $repoExists) {
        gcloud artifacts repositories create $ArtifactRepo `
            --repository-format=docker `
            --location=$Region `
            --project=$ProjectId `
            --description="TerraWatch Cloud Run container images"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create Artifact Registry repository." }
    }

    $StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("terrawatch-gcp-build-" + [System.Guid]::NewGuid().ToString("N"))
    $CloudBuildCfg = Join-Path $StageDir "cloudbuild.yaml"
    $BuildArg = if ($LiveNeural) { "true" } else { "false" }

    try {
        Write-Host "==> Staging lean Cloud Build context in $StageDir..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

        python -c @"
import shutil, pathlib
repo = pathlib.Path(r'$RepoRoot')
stage = pathlib.Path(r'$StageDir')
def _ign(d, names):
    return [n for n in names if n in {'__pycache__', '.pytest_cache', '.DS_Store', '.git'} or n.endswith(('.pyc', '.pyo', '.sqlite3'))]
for rel in ['src', 'api', 'app', 'configs']:
    shutil.copytree(repo / rel, stage / rel, ignore=_ign)
(stage / 'scripts').mkdir(parents=True, exist_ok=True)
shutil.copy2(repo / 'scripts' / 'download_checkpoints.py', stage / 'scripts' / 'download_checkpoints.py')
shutil.copy2(repo / 'scripts' / 'train_captioner_full.py', stage / 'scripts' / 'train_captioner_full.py')
shutil.copytree(repo / 'data' / 'samples', stage / 'data' / 'samples', ignore=_ign)
shutil.copy2(repo / 'deployment' / 'cloudrun' / 'Dockerfile.cloudrun', stage / 'Dockerfile')
files = [p for p in stage.rglob('*') if p.is_file()]
print(f'Staged {len(files)} files ({sum(p.stat().st_size for p in files)/1048576:.2f} MiB)')
"@
        if ($LASTEXITCODE -ne 0) { throw "Failed to stage build context." }

        $CloudBuildYaml = @"
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "--build-arg"
      - "INSTALL_LIVE_NEURAL=$BuildArg"
      - "-t"
      - "$ImageUri"
      - "."
images:
  - "$ImageUri"
"@
        Set-Content -Path $CloudBuildCfg -Value $CloudBuildYaml -Encoding UTF8

        Write-Host "==> Submitting Cloud Build for $ImageUri (INSTALL_LIVE_NEURAL=$BuildArg)..." -ForegroundColor Cyan
        gcloud builds submit $StageDir --project=$ProjectId --region=$Region --config=$CloudBuildCfg --timeout=1200s
        if ($LASTEXITCODE -ne 0) { throw "Cloud Build failed." }
    }
    finally {
        if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir -ErrorAction SilentlyContinue }
    }
}

if ($LiveNeural) {
    Write-Host "==> Deploying $ServiceName in FULL LIVE NEURAL mode (4 vCPU / 8 GiB, min=0, max=$MaxInstances, GCS FUSE: $WeightsBucket)..." -ForegroundColor Cyan
    gcloud run deploy $ServiceName `
        --image=$ImageUri `
        --project=$ProjectId `
        --region=$Region `
        --platform=managed `
        --allow-unauthenticated `
        --port=8080 `
        --cpu=4 `
        --memory=8Gi `
        --concurrency=10 `
        --timeout=120 `
        --min-instances=0 `
        --max-instances=$MaxInstances `
        --cpu-throttling `
        --cpu-boost `
        --execution-environment=gen2 `
        --add-volume="name=weights,type=cloud-storage,bucket=$WeightsBucket,readonly=true" `
        --add-volume-mount="volume=weights,mount-path=/mnt/checkpoints" `
        --set-env-vars="TERRAWATCH_DEVICE=cpu,TERRAWATCH_MODE=auto,TERRAWATCH_CHECKPOINTS_DIR=/mnt/checkpoints,TERRAWATCH_BIT_SRC=/app/vendor/BIT_CD,TERRAWATCH_RSCAMA_SRC=/app/vendor/RSCaMa,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_AUTO_DOWNLOAD=false,TERRAWATCH_ENABLE_VLM=false,OMP_NUM_THREADS=4"
}
else {
    Write-Host "==> Deploying $ServiceName in LEAN SAMPLE-REPLAY mode (2 vCPU / 2 GiB, min=0, max=$MaxInstances)..." -ForegroundColor Cyan
    gcloud run deploy $ServiceName `
        --image=$ImageUri `
        --project=$ProjectId `
        --region=$Region `
        --platform=managed `
        --allow-unauthenticated `
        --port=8080 `
        --cpu=2 `
        --memory=2Gi `
        --concurrency=20 `
        --timeout=60 `
        --min-instances=0 `
        --max-instances=$MaxInstances `
        --cpu-throttling `
        --cpu-boost `
        --execution-environment=gen2 `
        --set-env-vars="TERRAWATCH_DEVICE=auto,TERRAWATCH_MODE=auto,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_AUTO_DOWNLOAD=false,TERRAWATCH_ENABLE_VLM=false"
}
if ($LASTEXITCODE -ne 0) { throw "Cloud Run deployment failed." }

$ServiceUrl = (gcloud run services describe $ServiceName --project=$ProjectId --region=$Region --format="value(status.url)").Trim()
Write-Host ""
Write-Host "==> TerraWatch deployed successfully!" -ForegroundColor Green
Write-Host "    Workbench UI : $ServiceUrl/"
Write-Host "    Benchmarks   : $ServiceUrl/analytics/"
Write-Host "    Provenance   : $ServiceUrl/provenance/"
Write-Host "    Status JSON  : $ServiceUrl/status"
Write-Host "    OpenAPI Docs : $ServiceUrl/docs"
Write-Host ""
Write-Host "Pause/delete service when not in use:" -ForegroundColor Yellow
Write-Host "    gcloud run services delete $ServiceName --region=$Region --project=$ProjectId"
