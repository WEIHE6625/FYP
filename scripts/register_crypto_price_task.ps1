[CmdletBinding(SupportsShouldProcess)]
param(
    [string] $PythonPath
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskName = 'Investment Lab Crypto Prices'
if (!$PythonPath) {
    $PythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
}
$interpreter = (Resolve-Path -LiteralPath $PythonPath).Path
$interpreter = Join-Path (Split-Path -Parent $interpreter) 'pythonw.exe'
if (!(Test-Path -LiteralPath $interpreter -PathType Leaf)) {
    throw 'Choose the Python environment used to run Investment Lab.'
}
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "The scheduled task '$taskName' already exists."
}

# Leave a short buffer for Binance to publish the just-closed candle.
$utcNow = [DateTime]::UtcNow
$nextTick = $utcNow.Date.AddHours($utcNow.Hour).AddMinutes(2)
if ($nextTick -le $utcNow) { $nextTick = $nextTick.AddHours(1) }
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute $interpreter -Argument '-m scripts.update_crypto_prices' -WorkingDirectory $projectRoot
$hourly = New-ScheduledTaskTrigger -Once -At $nextTick.ToLocalTime() -RepetitionInterval (New-TimeSpan -Hours 1)
$logon = New-ScheduledTaskTrigger -AtLogOn -User $account
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 5) -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

if ($PSCmdlet.ShouldProcess($taskName, 'Register hourly Binance spot price refresh')) {
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger @($hourly, $logon) -Principal $principal -Settings $settings -Description 'Cache completed BTCUSDT, ETHUSDT and ADAUSDT spot candles for Investment Lab.'
}
