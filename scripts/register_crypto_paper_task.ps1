[CmdletBinding(SupportsShouldProcess)]
param(
    [string] $PythonPath
)

# Hourly crypto paper trading: runs scripts.update_crypto, which catches the PPO and buy-and-hold portfolios up to the
# latest closed candle. M6 runs Kronos, so use the environment that has PyTorch (the project .venv by default).
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskName = 'Investment Lab Crypto Paper'
if (!$PythonPath) {
    $PythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
}
$interpreter = (Resolve-Path -LiteralPath $PythonPath).Path
& $interpreter -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw 'This Python environment has no PyTorch, which M6 (Kronos) needs. Pass -PythonPath of an environment with requirements-crypto.txt installed.'
}
$interpreter = Join-Path (Split-Path -Parent $interpreter) 'pythonw.exe'
if (!(Test-Path -LiteralPath $interpreter -PathType Leaf)) {
    throw 'Choose the Python environment used to run Investment Lab.'
}
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "The scheduled task '$taskName' already exists."
}

# Five minutes past the hour, after the price task (two minutes past) and Binance have published the closed candle.
$utcNow = [DateTime]::UtcNow
$nextTick = $utcNow.Date.AddHours($utcNow.Hour).AddMinutes(5)
if ($nextTick -le $utcNow) { $nextTick = $nextTick.AddHours(1) }
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute $interpreter -Argument '-m scripts.update_crypto' -WorkingDirectory $projectRoot
$hourly = New-ScheduledTaskTrigger -Once -At $nextTick.ToLocalTime() -RepetitionInterval (New-TimeSpan -Hours 1)
$logon = New-ScheduledTaskTrigger -AtLogOn -User $account
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 5) -ExecutionTimeLimit (New-TimeSpan -Minutes 50)

if ($PSCmdlet.ShouldProcess($taskName, 'Register hourly crypto paper trading update')) {
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger @($hourly, $logon) -Principal $principal -Settings $settings -Description 'Catch the Investment Lab crypto paper portfolios up to the latest closed hourly candle.'
}
