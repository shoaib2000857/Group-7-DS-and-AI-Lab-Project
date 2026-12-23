<#
.SYNOPSIS
    Schedules an automatic Cloud Run GPU teardown at a specified IST time tonight (default 22:30 IST).

.DESCRIPTION
    Creates TWO independent kill switches so the GPU service cannot stay up overnight even if your
    laptop sleeps or loses internet:
      1. Google Cloud Scheduler HTTP DELETE job (in Asia/Kolkata timezone) calling the Cloud Run
         Admin v2 REST API with a dedicated least-privilege service account.
      2. Local Windows Scheduled Task backup running `gcloud run services delete --project=$ProjectId --quiet`.

    NEVER modifies global `gcloud config` active project (`--project=$ProjectId` passed everywhere).

.EXAMPLE
    .\deployment\cloudrun\schedule-autokill.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -ServiceName "terrawatch-gpu" -KillTimeIST "22:30"
#>
[CmdletBinding()]
param(
    [string]$ProjectId = "terrawatch-iitm-g7",

    [string]$Region = "asia-south1",

    [string]$ServiceName = "terrawatch-gpu",

    [string]$KillTimeIST = "22:30",

    [string]$KillDateISO = "",

    [switch]$LocalOnly,

    [switch]$RemoveSchedules
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Process-scoped only — never touches global gcloud config!
$env:CLOUDSDK_CORE_PROJECT = $ProjectId

$JobName = "$ServiceName-autokill"
$TaskName = "TerraWatch_CloudRun_AutoKill_$ServiceName"
$SaName = "terrawatch-autokill"
$SaEmail = "$SaName@$ProjectId.iam.gserviceaccount.com"

if ($RemoveSchedules) {
    Write-Host "==> Removing auto-kill Cloud Scheduler job & local Windows Scheduled Task..." -ForegroundColor Cyan
    $prevEA = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    gcloud scheduler jobs delete $JobName --location=$Region --project=$ProjectId --quiet 2>$null
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    $ErrorActionPreference = $prevEA
    Write-Host "==> Auto-kill schedules removed." -ForegroundColor Green
    exit 0
}

# Parse HH:MM IST and target date (default: today in IST)
if ($KillTimeIST -notmatch '^([01]?\d|2[0-3]):([0-5]\d)$') {
    throw "KillTimeIST must be in 24-hour HH:MM format (e.g. '22:30' or '23:00'). Got: $KillTimeIST"
}
$Hour = [int]$Matches[1]
$Minute = [int]$Matches[2]

$IstZone = [System.TimeZoneInfo]::FindSystemTimeZoneById("India Standard Time")
$NowIst = [System.TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $IstZone)
if ($KillDateISO) {
    $TargetDate = [DateTime]::ParseExact($KillDateISO, "yyyy-MM-dd", $null)
} else {
    $TargetDate = $NowIst.Date
}
$CronExpr = "$Minute $Hour $($TargetDate.Day) $($TargetDate.Month) *"

Write-Host "==> Target Auto-Kill: $($TargetDate.ToString('yyyy-MM-dd')) $($Hour.ToString('00')):$($Minute.ToString('00')) IST (cron: '$CronExpr')" -ForegroundColor Yellow

if (-not $LocalOnly) {
    Write-Host "==> [1/2] Configuring Google Cloud Scheduler cloud-side kill switch ($JobName)..." -ForegroundColor Cyan
    gcloud services enable cloudscheduler.googleapis.com run.googleapis.com iam.googleapis.com --project=$ProjectId --quiet

    $prevEA = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    gcloud iam service-accounts describe $SaEmail --project=$ProjectId *> $null
    $saExists = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prevEA

    if (-not $saExists) {
        gcloud iam service-accounts create $SaName `
            --project=$ProjectId `
            --display-name="TerraWatch Cloud Run Auto-Kill"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create auto-kill service account." }
    }

    # Grant Cloud Run Admin strictly inside this isolated project so Scheduler can DELETE the service
    gcloud projects add-iam-policy-binding $ProjectId `
        --member="serviceAccount:$SaEmail" `
        --role="roles/run.admin" `
        --quiet | Out-Null

    $DeleteUri = "https://run.googleapis.com/v2/projects/$ProjectId/locations/$Region/services/$ServiceName"

    $prevEA = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    gcloud scheduler jobs describe $JobName --location=$Region --project=$ProjectId *> $null
    $jobExists = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prevEA

    if ($jobExists) {
        gcloud scheduler jobs update http $JobName `
            --location=$Region `
            --project=$ProjectId `
            --schedule="$CronExpr" `
            --time-zone="Asia/Kolkata" `
            --uri="$DeleteUri" `
            --http-method=DELETE `
            --oauth-service-account-email="$SaEmail" `
            --oauth-token-scope="https://www.googleapis.com/auth/cloud-platform" `
            --quiet
    } else {
        gcloud scheduler jobs create http $JobName `
            --location=$Region `
            --project=$ProjectId `
            --schedule="$CronExpr" `
            --time-zone="Asia/Kolkata" `
            --uri="$DeleteUri" `
            --http-method=DELETE `
            --oauth-service-account-email="$SaEmail" `
            --oauth-token-scope="https://www.googleapis.com/auth/cloud-platform" `
            --quiet
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Cloud Scheduler auto-kill job." }
    Write-Host "    Cloud Scheduler armed: DELETE $DeleteUri at $($Hour.ToString('00')):$($Minute.ToString('00')) IST" -ForegroundColor Green
}

Write-Host "==> [2/2] Configuring local Windows Scheduled Task failsafe ($TaskName)..." -ForegroundColor Cyan
$TriggerTime = Get-Date -Year $TargetDate.Year -Month $TargetDate.Month -Day $TargetDate.Day -Hour $Hour -Minute $Minute -Second 0
$PsCmd = "gcloud run services delete $ServiceName --region=$Region --project=$ProjectId --quiet"
$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$PsCmd`""
$Trigger = New-ScheduledTaskTrigger -Once -At $TriggerTime
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

try {
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null
    Write-Host "    Windows Scheduled Task armed: $TaskName at $($TriggerTime.ToString('yyyy-MM-dd HH:mm')) local time" -ForegroundColor Green
} catch {
    Write-Warning "Could not register local Windows Scheduled Task ($($_.Exception.Message)). Cloud Scheduler kill switch is still active."
}
