[CmdletBinding(SupportsShouldProcess)]
param()

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskName = 'Investment Lab Daily Jobs'
$batchFile = Join-Path $projectRoot 'run_daily_jobs.bat'
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'

if (!(Test-Path -LiteralPath $batchFile -PathType Leaf) -or !(Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw 'Complete the project installation before registering the stock task.'
}

if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "The scheduled task '$taskName' already exists. Inspect it before making changes."
}

# Run the existing batch file at 7 AM local time and at Windows sign-in.
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$cmdPath = Join-Path $env:SystemRoot 'System32\cmd.exe'
$arguments = '/d /c ""' + $batchFile + '""'
$action = New-ScheduledTaskAction -Execute $cmdPath -Argument $arguments -WorkingDirectory $projectRoot
$daily = New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours(7))
$logon = New-ScheduledTaskTrigger -AtLogOn -User $account
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew

if ($PSCmdlet.ShouldProcess($taskName, 'Register daily stock updates')) {
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger @($daily, $logon) -Principal $principal -Settings $settings -Description 'Run stock data updates, portfolio rebalancing and due candidate model retraining for Investment Lab.'
}
