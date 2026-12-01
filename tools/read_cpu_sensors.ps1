param([int]$DurationSeconds = 0, [int]$IntervalSeconds = 5)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$libraryPath = Join-Path $projectRoot '.tools/LibreHardwareMonitor/LibreHardwareMonitorLib.dll'
Add-Type -Path $libraryPath
if (-not [LibreHardwareMonitor.PawnIo.PawnIo]::IsInstalled) {
    @{ available = $false; reason = 'PawnIO driver not installed'; workload_started = $false } | ConvertTo-Json -Compress
    exit 3
}
$computer = New-Object LibreHardwareMonitor.Hardware.Computer
$computer.IsCpuEnabled = $true
$deadline = [DateTime]::UtcNow.AddSeconds($DurationSeconds)
try {
    $computer.Open()
    do {
        $records = @()
        foreach ($hardware in $computer.Hardware) {
            $hardware.Update()
            foreach ($sensor in $hardware.Sensors) {
                if ($sensor.SensorType.ToString() -in @('Temperature','Load','Power','Clock') -and $null -ne $sensor.Value) {
                    $records += @{ name = $sensor.Name; type = $sensor.SensorType.ToString(); value = [double]$sensor.Value; identifier = $sensor.Identifier.ToString() }
                }
            }
        }
        @{ utc = [DateTime]::UtcNow.ToString('o'); sensors = $records; available = @($records | Where-Object { $_.type -eq 'Temperature' }).Count -gt 0 } | ConvertTo-Json -Depth 5 -Compress
        if ($DurationSeconds -eq 0 -or [DateTime]::UtcNow -ge $deadline) { break }
        Start-Sleep -Seconds $IntervalSeconds
    } while ([DateTime]::UtcNow -lt $deadline)
} finally {
    $computer.Close()
}
