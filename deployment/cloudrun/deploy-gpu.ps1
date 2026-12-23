<#
.SYNOPSIS
    Deploys TerraWatch on Google Cloud Run GPU (NVIDIA L4 24 GiB, smallest & cheapest Cloud Run GPU)
    WITHOUT switching global gcloud project configuration, plus optional auto-kill at 22:30 IST.

.DESCRIPTION
    - Project-isolated: NEVER calls `gcloud config set project`. Every command passes `--project=$ProjectId`
      explicitly (and scopes `$env:CLOUDSDK_CORE_PROJECT` strictly inside this script process) so other
      terminals/agents working in different GCP projects remain completely unaffected.
    - Hardware: 1x NVIDIA L4 (24 GiB VRAM), `--no-gpu-zonal-redundancy` (lowest GPU rate, ~$0.672/hr),
      4 vCPU, 16 GiB RAM (Cloud Run L4 minimum), `--min-instances=0 --max-instances=1`.
    - Live 4-Stage Pipeline: D03 (CUDA) + C06 (CUDA + Triton fused scan) + Stage C OpenCV +
      Stage D Hybrid with live `Qwen/Qwen3-VL-4B-Instruct` escalation (bf16 on L4).
    - Auto-Kill: Pass `-ScheduleAutoKill` (default ON) to automatically schedule cloud-side + local
      teardown at `-KillTimeIST` (default "22:30" IST today) so the GPU service cannot stay up overnight.

.EXAMPLE
    # Build GPU image ONLY (zero Cloud Run GPU charges yet)
    .\deployment\cloudrun\deploy-gpu.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -BuildOnly

.EXAMPLE
    # Deploy GPU service right before presentation + auto-kill at 22:30 IST tonight
    .\deployment\cloudrun\deploy-gpu.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -SkipBuild -KillTimeIST "22:30"

.EXAMPLE
    # Full build + deploy + auto-kill at 22:30 IST
    .\deployment\cloudrun\deploy-gpu.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -KillTimeIST "22:30"
#>
[CmdletBinding()]
param(
    [string]$ProjectId = "terrawatch-iitm-g7",

    [string]$Region = "asia-south1",

    [string]$ServiceName = "terrawatch-gpu",

    [string]$ArtifactRepo = "terrawatch",

    [string]$ImageTag = "gpu-l4",

    [string]$WeightsBucket = "",

    [int]$MaxInstances = 1,

    [switch]$BuildOnly,

    [switch]$SkipBuild,

    [switch]$PreloadVlm,

    [switch]$NoZonalRedundancy,

    [string]$KillTimeIST = "22:30",

    [switch]$NoAutoKill
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Scope project strictly to this process — NEVER mutates global ~/.config/gcloud active project!
$env:CLOUDSDK_CORE_PROJECT = $ProjectId

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ImageUri = "$Region-docker.pkg.dev/$ProjectId/$ArtifactRepo/${ServiceName}:$ImageTag"
if (-not $WeightsBucket) { $WeightsBucket = "$ProjectId-weights" }

Write-Host "==> [Isolated Project: $ProjectId | Region: $Region] Checking required APIs..." -ForegroundColor Cyan
Write-Host "    (Global gcloud default project is NOT modified.)" -ForegroundColor DarkGray
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com cloudscheduler.googleapis.com --project=$ProjectId --quiet
if ($LASTEXITCODE -ne 0) { throw "Failed to enable GCP APIs for $ProjectId." }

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

    $StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("terrawatch-gcp-gpu-" + [System.Guid]::NewGuid().ToString("N"))
    $CloudBuildCfg = Join-Path $StageDir "cloudbuild.yaml"

    try {
        Write-Host "==> Staging lean GPU Cloud Build context in $StageDir..." -ForegroundColor Cyan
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
shutil.copy2(repo / 'deployment' / 'cloudrun' / 'Dockerfile.cloudrun.gpu', stage / 'Dockerfile')
files = [p for p in stage.rglob('*') if p.is_file()]
print(f'Staged {len(files)} files ({sum(p.stat().st_size for p in files)/1048576:.2f} MiB)')
"@
        if ($LASTEXITCODE -ne 0) { throw "Failed to stage GPU build context." }

        # Use E2_HIGHCPU_8 on Cloud Build for faster CUDA PyTorch wheel extraction & build-time smoke test
        $CloudBuildYaml = @"
options:
  machineType: "E2_HIGHCPU_8"
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "-t"
      - "$ImageUri"
      - "."
images:
  - "$ImageUri"
"@
        Set-Content -Path $CloudBuildCfg -Value $CloudBuildYaml -Encoding UTF8

        Write-Host "==> Submitting Cloud Build for GPU image $ImageUri..." -ForegroundColor Cyan
        gcloud builds submit $StageDir --project=$ProjectId --region=$Region --config=$CloudBuildCfg --timeout=1800s
        if ($LASTEXITCODE -ne 0) { throw "GPU Cloud Build failed." }
    }
    finally {
        if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir -ErrorAction SilentlyContinue }
    }
}

if ($BuildOnly) {
    Write-Host ""
    Write-Host "==> GPU image built and pushed to Artifact Registry ($ImageUri)." -ForegroundColor Green
    Write-Host "    Cloud Run GPU service was NOT started (zero GPU charges)." -ForegroundColor Yellow
    Write-Host "    When ready for demo, launch in ~25 seconds with:" -ForegroundColor Cyan
    Write-Host "    .\deployment\cloudrun\deploy-gpu.ps1 -ProjectId `"$ProjectId`" -Region `"$Region`" -SkipBuild -KillTimeIST `"$KillTimeIST`""
    exit 0
}

$PreloadFlag = if ($PreloadVlm) { "true" } else { "false" }

$DeployArgs = @(
    "run", "deploy", $ServiceName,
    "--image=$ImageUri",
    "--project=$ProjectId",
    "--region=$Region",
    "--platform=managed",
    "--allow-unauthenticated",
    "--port=8080",
    "--gpu=1",
    "--gpu-type=nvidia-l4",
    "--cpu=4",
    "--memory=16Gi",
    "--concurrency=4",
    "--timeout=300",
    "--min-instances=0",
    "--max-instances=$MaxInstances",
    "--execution-environment=gen2",
    "--add-volume=name=weights,type=cloud-storage,bucket=$WeightsBucket,readonly=true",
    "--add-volume-mount=volume=weights,mount-path=/mnt/checkpoints",
    "--set-env-vars=TERRAWATCH_DEVICE=cuda,TERRAWATCH_MODE=auto,TERRAWATCH_CHECKPOINTS_DIR=/mnt/checkpoints,TERRAWATCH_BIT_SRC=/app/vendor/BIT_CD,TERRAWATCH_RSCAMA_SRC=/app/vendor/RSCaMa,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_AUTO_DOWNLOAD=false,TERRAWATCH_ENABLE_VLM=true,TERRAWATCH_PRELOAD_VLM=$PreloadFlag,HF_HOME=/tmp/hf_cache,HF_HUB_ENABLE_HF_TRANSFER=1,USE_HUB_KERNELS=0,OMP_NUM_THREADS=4"
)
if ($NoZonalRedundancy) {
    $DeployArgs += "--no-gpu-zonal-redundancy"
}

Write-Host "==> Deploying $ServiceName on NVIDIA L4 GPU (1x L4 24 GiB, 4 vCPU, 16 GiB, min=0, max=$MaxInstances)..." -ForegroundColor Cyan
& gcloud @DeployArgs
if ($LASTEXITCODE -ne 0) { throw "Cloud Run GPU deployment failed." }

$ServiceUrl = (gcloud run services describe $ServiceName --project=$ProjectId --region=$Region --format="value(status.url)").Trim()

if (-not $NoAutoKill) {
    Write-Host ""
    Write-Host "==> Configuring automatic kill switch at $KillTimeIST IST tonight..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "schedule-autokill.ps1") `
        -ProjectId $ProjectId `
        -Region $Region `
        -ServiceName $ServiceName `
        -KillTimeIST $KillTimeIST
}

Write-Host ""
Write-Host "==> TerraWatch GPU (NVIDIA L4) deployed successfully!" -ForegroundColor Green
Write-Host "    Workbench UI : $ServiceUrl/"
Write-Host "    Status JSON  : $ServiceUrl/status"
Write-Host "    OpenAPI Docs : $ServiceUrl/docs"
Write-Host "    Auto-Kill    : $(if ($NoAutoKill) { 'DISABLED' } else { "$KillTimeIST IST tonight (Cloud Scheduler + local failsafe)" })"
Write-Host ""
Write-Host "Manual immediate kill after presentation:" -ForegroundColor Yellow
Write-Host "    gcloud run services delete $ServiceName --region=$Region --project=$ProjectId --quiet"
