"""Discard only unfinished Mac recordings, or recycle audio after delivery."""
import os
from pathlib import Path
import subprocess

from recording_status import read_json_object, read_text_or_empty


def recycle_recording_files(directory):
    # Fixed names only. Preserve the chat's linked transcript, destination and receipt.
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName Microsoft.VisualBasic
foreach ($name in 'chunks','audio.wav','partial.txt','live.json','progress.json') {
    $path = Join-Path $env:T3_AUDIO_FOLDER $name
    if (!(Test-Path -LiteralPath $path)) { continue }
    $item = Get-Item -LiteralPath $path -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected link' }
    if ($name -eq 'chunks' -and $item.PSIsContainer) {
        [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory($path,'OnlyErrorDialogs','SendToRecycleBin','ThrowException')
    } elseif (!$item.PSIsContainer) {
        [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($path,'OnlyErrorDialogs','SendToRecycleBin','ThrowException')
    } else { throw 'Unexpected folder' }
}
"""
    subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                   env=dict(os.environ, T3_AUDIO_FOLDER=str(directory)), check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, timeout=35)


def request_removal(directory, mode, write_marker):
    if mode not in ("discard", "remove"):
        return 400, {"error": "invalid_mode"}
    if directory.is_symlink() or directory.is_junction() or directory.resolve().parent != directory.parent.resolve():
        return 409, {"error": "unexpected_path"}
    marker = directory / "removal"
    prior = read_text_or_empty(marker)
    if prior == "removed":
        return 200, {"state": "removed"}
    ready = directory / "ready.json"
    if prior and prior != mode:
        return 409, {"error": "different_operation_pending"}
    if mode == "remove":
        metadata = read_json_object(ready)
        if ("count" not in metadata or "sharedFile" in metadata or
                not ((directory / "sent").exists() or (directory / "no-speech").exists())):
            return 409, {"error": "not_completed_mac_recording"}
    elif ready.exists() or (directory / "sending").exists() or (directory / "sent").exists():
        return 409, {"error": "already_finished"}
    try:
        if not prior:
            write_marker(marker, mode.encode())
        if mode == "discard" and read_text_or_empty(directory / "status") == "transcribing":
            return 202, {"state": "removing"}
        if any((directory / name).exists() for name in ("chunks","audio.wav","partial.txt","live.json","progress.json")):
            recycle_recording_files(directory)
        write_marker(marker, b"removed")
    except (OSError, subprocess.SubprocessError):
        return 503, {"error": "recycle_pending"}
    return 200, {"state": "removed"}
