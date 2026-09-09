[CmdletBinding()]
param(
    [string]$DreamBaseUrl = "http://192.168.5.185:8001",
    [string]$DreamReviewUrl = "http://192.168.5.185:9882",
    [string]$VlaBaseUrl = "http://192.168.5.194:8091",
    [string]$AgentMasterUrl = "http://127.0.0.1:5000",
    [string]$AgentWebUrl = "http://127.0.0.1:8888",
    [switch]$NoBrowser,
    [switch]$NoMonitor
)

$NetworkConfigPath = Join-Path $PSScriptRoot "g1_reception_network.json"
if (Test-Path -LiteralPath $NetworkConfigPath) {
    $network = Get-Content -LiteralPath $NetworkConfigPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if (-not $PSBoundParameters.ContainsKey("DreamBaseUrl")) {
        $DreamBaseUrl = [string]$network.dream_base_url
    }
    if (-not $PSBoundParameters.ContainsKey("DreamReviewUrl")) {
        $DreamReviewUrl = [string]$network.dream_review_url
    }
    if (-not $PSBoundParameters.ContainsKey("VlaBaseUrl")) {
        $VlaBaseUrl = [string]$network.vla_base_url
    }
}

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$TaskText = -join ([char[]]@(0x5F00, 0x59CB, 0x63A5, 0x5F85))
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LogRoot = Join-Path $ProjectRoot ".logs\reception_launcher"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogRoot ("launcher_{0}.log" -f $RunStamp)

function Write-Stage([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message
    Write-Host $line -ForegroundColor Cyan
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

function Invoke-JsonGet([string]$Uri, [int]$TimeoutSec = 8) {
    return Invoke-RestMethod -Uri $Uri -Method Get -TimeoutSec $TimeoutSec
}

function Invoke-JsonPost([string]$Uri, [object]$Body, [int]$TimeoutSec = 20) {
    $json = $Body | ConvertTo-Json -Depth 20 -Compress
    return Invoke-RestMethod -Uri $Uri -Method Post -ContentType "application/json" -Body $json -TimeoutSec $TimeoutSec
}

function Wait-Http([string]$Uri, [int]$TimeoutSec = 30) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    do {
        try {
            Invoke-JsonGet -Uri $Uri -TimeoutSec 3 | Out-Null
            return
        } catch {
            Start-Sleep -Milliseconds 500
        }
    } while ((Get-Date) -lt $deadline)
    throw "HTTP endpoint did not become ready: $Uri"
}

function Ensure-AgentServices {
    Write-Stage "Starting Redis and managed Agent services"
    $redis = Get-Service -Name "FQPlannerRedis" -ErrorAction Stop
    if ($redis.Status -ne "Running") {
        Start-Service -Name "FQPlannerRedis"
        $redis.WaitForStatus("Running", (New-TimeSpan -Seconds 15))
    }

    foreach ($name in @("G1BrainMasterManaged", "G1BrainSlaverManaged", "G1BrainDeployManaged")) {
        $task = Get-ScheduledTask -TaskName $name -ErrorAction Stop
        if ($task.State -ne "Running") {
            Start-ScheduledTask -TaskName $name
        }
        Start-Sleep -Seconds 2
    }
    Wait-Http -Uri "$AgentMasterUrl/api/task_status" -TimeoutSec 30
    Wait-Http -Uri "$AgentWebUrl/api/task_status" -TimeoutSec 30
}

function Assert-Preconditions {
    Write-Stage "Checking DREAM, VLA and Agent state"
    $agent = Invoke-JsonGet "$AgentWebUrl/api/task_status"
    if ($agent.active -eq $true -and $agent.all_done -ne $true) {
        throw "Agent already has a non-terminal task; refusing a duplicate reception task."
    }

    $dream = Invoke-JsonGet "$DreamBaseUrl/v1/status"
    if ($dream.interface_online -ne $true -or $dream.world_state_available -ne $true) {
        throw "DREAM interface/world state is unavailable."
    }
    if ($dream.localization_approved -ne $true) {
        throw "DREAM localization is not approved. Review and Approve on $DreamReviewUrl."
    }
    if ($dream.navigation_transport_ready -ne $true) {
        throw "DREAM navigation transport is not ready."
    }
    if ([string]$dream.active_command_id) {
        throw "DREAM already has active command $($dream.active_command_id)."
    }

    $vlaHealth = Invoke-JsonGet "$VlaBaseUrl/health"
    if ([string]$vlaHealth.status -notin @("ok", "healthy", "ready")) {
        throw "VLA health is not ready."
    }
    $vla = Invoke-JsonGet "$VlaBaseUrl/v1/vla/control/status" -TimeoutSec 15
    if ($null -ne $vla.active_command_id -or $vla.policy_running -eq $true) {
        throw "VLA has an active command or policy."
    }
    if ($null -ne $vla.holding) {
        throw "VLA holding state is not empty: $($vla.holding)"
    }
    if ($vla.recovery_required -eq $true) {
        throw "VLA is in recovery_required."
    }
    $portReady = $vla.navigation_port_ready
    if ($null -eq $portReady -and $null -ne $vla.action_port) {
        $portReady = $vla.action_port.navigation_port_ready
    }
    if ($portReady -ne $true -or [string]$vla.action_port.owner -ne "navigation") {
        throw "VLA action port is not owned by navigation."
    }

    $preflight = Invoke-JsonPost "$AgentMasterUrl/api/task_preflight" @{ task = $TaskText } -TimeoutSec 30
    if ($preflight.ready -ne $true) {
        $blockers = @($preflight.blockers) -join "; "
        throw "Agent reception preflight failed: $blockers"
    }
    Write-Stage "PRECHECK PASS: localization, transport, VLA and Agent are ready"
}

function Submit-Reception {
    $taskId = [Guid]::NewGuid().ToString("N")
    Write-Stage "Prepared unique task_id=$taskId"
    $body = @{ task = $TaskText; task_id = $taskId }
    $response = $null
    try {
        $response = Invoke-JsonPost "$AgentWebUrl/publish_task" $body -TimeoutSec 60
    } catch {
        Write-Warning "POST result is uncertain; checking the same task_id without retrying."
        Start-Sleep -Seconds 2
        $state = Invoke-JsonGet "$AgentWebUrl/api/task_status"
        if ([string]$state.task_id -ne $taskId) {
            throw "Submission result is uncertain and task_id was not observed. Do not resubmit automatically. $($_.Exception.Message)"
        }
        Write-Stage "The original task_id was observed after an uncertain POST"
        return $taskId
    }
    if ($response.status -ne "success" -or $response.accepted -ne $true -or [string]$response.task_id -ne $taskId) {
        throw "Agent did not accept the unique reception task: $($response | ConvertTo-Json -Depth 10 -Compress)"
    }
    Write-Stage "RECEPTION ACCEPTED task_id=$taskId"
    return $taskId
}

function Monitor-Reception([string]$TaskId) {
    Write-Stage "Monitoring task $TaskId; Ctrl+C stops only this monitor"
    $last = ""
    while ($true) {
        $state = Invoke-JsonGet "$AgentWebUrl/api/task_status" -TimeoutSec 8
        if ([string]$state.task_id -ne $TaskId) {
            throw "Agent current task_id changed unexpectedly."
        }
        $phase = [string]$state.reception_state.runtime_phase
        $summary = "phase={0} completed={1}/{2} failed={3} done={4}" -f $phase, $state.completed, $state.total, $state.failed, $state.all_done
        if ($summary -ne $last) {
            Write-Stage $summary
            $last = $summary
        }
        if ($state.all_done -eq $true) {
            if ($state.failed -eq $true) {
                throw "Reception reached a failed terminal state: $($state.reception_state.failure_reason)"
            }
            Write-Stage "RECEPTION COMPLETED task_id=$TaskId"
            return
        }
        Start-Sleep -Seconds 2
    }
}

try {
    Ensure-AgentServices
    if (-not $NoBrowser) {
        Start-Process "$AgentWebUrl/"
        Start-Process "$DreamReviewUrl/"
    }
    Assert-Preconditions
    $taskId = Submit-Reception
    if (-not $NoMonitor) {
        Monitor-Reception -TaskId $taskId
    }
} catch {
    $message = "FAILED: " + $_.Exception.Message
    Write-Host $message -ForegroundColor Red
    Add-Content -LiteralPath $LogFile -Value $message -Encoding UTF8
    Write-Host "No automatic retry was issued. Keep the physical E-stop operator present." -ForegroundColor Yellow
    Read-Host "Press Enter to close"
    exit 1
}

Read-Host "Press Enter to close"
