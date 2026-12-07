<#
.SYNOPSIS
    Deploys TerraWatch to Google Cloud Run (Free-Tier / Scale-to-Zero configuration).

.DESCRIPTION
    Builds deployment/cloudrun/Dockerfile.cloudrun via Cloud Build into Artifact Registry
    and deploys to Cloud Run with --min-instances=0 --max-instances=2 --cpu-throttling.

    Free-Tier / Ultra-Low-Cost Notes:
      - Cloud Run Always Free includes 2M requests/month, 180k vCPU-sec, and 360k GiB-sec
        (in eligible Tier 1 regions such as us-central1).
      - min-instances=0 + cpu-throttling guarantees $0 idle charges.
      - max-instances=2 caps worst-case burst cost.

.EXAMPLE
    .\deployment\cloudrun\deploy.ps1 -ProjectId "my-gcp-project" -Region "us-central1" -ServiceName "terrawatch"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,

    [string]$Region = "us-central1",

    [string]$ServiceName = "terrawatch",

    [string]$ArtifactRepo = "terrawatch",

    [string]$ImageTag = "latest",

    [switch]$InstallTorchCpu
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ImageUri = "$Region-docker.pkg.dev/$ProjectId/$ArtifactRepo/${ServiceName}:$ImageTag"
$TorchArg = if ($InstallTorchCpu) { "true" } else { "false" }

Write-Host "==> Configuring GCP project ($ProjectId) and enabling required APIs..." -ForegroundColor Cyan
gcloud config set project $ProjectId | Out-Null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --quiet

Write-Host "==> Ensuring Artifact Registry repository ($ArtifactRepo in $Region)..." -ForegroundColor Cyan
$prevErrorAction = $ErrorActionPreference
$ErrorActionPreference = "Continue"
gcloud artifacts repositories describe $ArtifactRepo --location=$Region *> $null
$repoExists = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevErrorAction

if (-not $repoExists) {
    gcloud artifacts repositories create $ArtifactRepo `
        --repository-format=docker `
        --location=$Region `
        --description="TerraWatch container images"
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Artifact Registry repository." }
}

$CloudBuildCfg = Join-Path ([System.IO.Path]::GetTempPath()) ("terrawatch-cloudbuild-" + [System.Guid]::NewGuid().ToString("N") + ".yaml")
$CloudBuildYaml = @"
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "-f"
      - "deployment/cloudrun/Dockerfile.cloudrun"
      - "--build-arg"
      - "INSTALL_TORCH_CPU=$TorchArg"
      - "-t"
      - "$ImageUri"
      - "."
images:
  - "$ImageUri"
"@

try {
    Set-Content -Path $CloudBuildCfg -Value $CloudBuildYaml -Encoding UTF8

    Write-Host "==> Submitting Cloud Build for $ImageUri..." -ForegroundColor Cyan
    gcloud builds submit $RepoRoot `
        --region=$Region `
        --config=$CloudBuildCfg
    if ($LASTEXITCODE -ne 0) { throw "Cloud Build failed." }

    Write-Host "==> Deploying $ServiceName to Cloud Run (min=0, max=2, cpu-throttling)..." -ForegroundColor Cyan
    gcloud run deploy $ServiceName `
        --image=$ImageUri `
        --region=$Region `
        --platform=managed `
        --allow-unauthenticated `
        --port=8080 `
        --cpu=2 `
        --memory=2Gi `
        --concurrency=20 `
        --timeout=60 `
        --min-instances=0 `
        --max-instances=2 `
        --cpu-throttling `
        --cpu-boost `
        --set-env-vars="TERRAWATCH_DEVICE=auto,TERRAWATCH_MODE=auto,TERRAWATCH_CHECKPOINTS_DIR=/mnt/checkpoints,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_ENABLE_VLM=false"
    if ($LASTEXITCODE -ne 0) { throw "Cloud Run deployment failed." }

    $ServiceUrl = gcloud run services describe $ServiceName --region=$Region --format="value(status.url)"
    Write-Host ""
    Write-Host "==> TerraWatch deployed successfully!" -ForegroundColor Green
    Write-Host "    Workbench UI : $ServiceUrl/"
    Write-Host "    Health Check : $ServiceUrl/health"
    Write-Host "    OpenAPI Docs : $ServiceUrl/docs"
}
finally {
    if (Test-Path $CloudBuildCfg) {
        Remove-Item $CloudBuildCfg -Force -ErrorAction SilentlyContinue
    }
}
