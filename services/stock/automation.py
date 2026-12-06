from datetime import datetime, timezone
import json
import os
import subprocess
import sys

import config


# Start a local worker without blocking the Flask request.
def launch_job(module: str, arguments: list[str] | None = None) -> None:

    allowed = {"scripts.daily_jobs", "scripts.retrain_models"}
    if module not in allowed:
        raise ValueError("Unsupported background job.")

    directory = config.ROOT / "logs"
    directory.mkdir(exist_ok=True)
    with (directory / "worker.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-m", module, *(arguments or [])], cwd=config.ROOT,
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


# Read the actual named Windows task; never infer scheduling from manual job history.
def scheduler_status() -> dict:

    if os.name != "nt":
        return {"status": "Windows Task Scheduler unavailable", "next_run": None, "last_run": None}

    command = """
    $task = Get-ScheduledTask -TaskName 'Investment Lab Daily Jobs' -ErrorAction SilentlyContinue
    if ($null -eq $task) { '{"status":"Not registered"}'; exit }
    $info = $task | Get-ScheduledTaskInfo
    $action = $task.Actions | Select-Object -First 1
    [pscustomobject]@{status=$task.State.ToString(); next_run=$info.NextRunTime.ToString('yyyy-MM-dd HH:mm:ss'); last_run=$info.LastRunTime.ToString('yyyy-MM-dd HH:mm:ss'); result=$info.LastTaskResult; program=$action.Execute; arguments=$action.Arguments} | ConvertTo-Json -Compress
    """
    try:
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                capture_output=True, text=True, timeout=6, check=True)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"status": "Unable to query scheduler", "next_run": None, "last_run": None}
