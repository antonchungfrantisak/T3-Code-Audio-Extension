"""What one queued recording is doing, read from its marker files. Standard library only."""
from contextlib import closing
import json
import os
import sqlite3
import wave

# The worker sends this notice to the chat after its last failed transcription attempt.
NOT_TRANSCRIBED_HEADING = "Recording, not transcribed"
ATTEMPTS_FAILED_TEXT = "Transcription failed several times."
UPLOADED_BYTES_PER_SECOND = 16000 * 4


def read_text_or_empty(path):
    try:
        return path.read_text(encoding="utf8")
    except (OSError, UnicodeDecodeError):
        return ""


def read_json_object(path):
    try:
        parsed = json.loads(read_text_or_empty(path))
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def retry_number(directory):
    try:
        return int(read_text_or_empty(directory / "retry"))
    except ValueError:
        return 0


def recording_marker(directory):
    """The text that identifies this delivery attempt in a chat message."""
    number = retry_number(directory)
    return f"Recording ID {directory.name}" + (f" retry {number}" if number else "")


def recorded_seconds(directory):
    """Length of the finished sound, or of the parts uploaded so far."""
    try:
        if (directory / "ready.json").exists():
            with wave.open(str(directory / "audio.wav"), "rb") as audio:
                return audio.getnframes() / audio.getframerate()
        uploaded_bytes = sum(part.stat().st_size for part in (directory / "chunks").glob("*.f32"))
        return uploaded_bytes / UPLOADED_BYTES_PER_SECOND if uploaded_bytes else None
    except (OSError, EOFError, wave.Error):
        return None


def destination_titles(database_path, directory, requested_destination):
    """The chat and project the transcript goes to, or went to: names, and the chat's id for opening it."""
    destination = read_json_object(directory / "ready.json") or requested_destination
    thread, project = destination.get("threadId"), destination.get("projectId")
    delivered_thread = read_text_or_empty(directory / "sent").strip()
    titles = {}
    try:
        with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True, timeout=2)) as database:
            if delivered_thread:
                found = database.execute(
                    "SELECT t.title, p.title FROM orchestration_v2_projection_threads t "
                    "JOIN projection_projects p ON p.project_id=t.project_id WHERE t.thread_id=?",
                    (delivered_thread,)).fetchone()
                if found:
                    titles = {"threadTitle": found[0], "projectTitle": found[1], "threadId": delivered_thread}
            elif isinstance(project, str) and project:
                found = database.execute(
                    "SELECT title FROM projection_projects WHERE project_id=? "
                    "AND deleted_at IS NULL AND archived_at IS NULL", (project,)).fetchone()
                if found:
                    titles["projectTitle"] = found[0]
                    # An archived or deleted chat is not named: the transcript opens a new one.
                    if isinstance(thread, str) and thread:
                        chat = database.execute(
                            "SELECT title FROM orchestration_v2_projection_threads WHERE thread_id=? "
                            "AND project_id=? AND archived_at IS NULL AND deleted_at IS NULL",
                            (thread, project)).fetchone()
                        if chat:
                            titles["threadTitle"] = chat[0]
                            titles["threadId"] = thread
    except sqlite3.Error:
        pass  # Names are informational. The recording state is still reported.
    return {key: title for key, title in titles.items() if title}


def recording_state(directory):
    """Return the state and, for a failure, whether another attempt is safe."""
    if (directory / "no-speech").exists():
        return "silent", False
    transcript = read_text_or_empty(directory / "transcript.txt")
    if (directory / "sent").exists():
        if not transcript:
            if (directory / "retry-notice").exists() and not (directory / "transcript.txt").exists():
                return "failed", (directory / "audio.wav").exists()
            return "checking", None
        if transcript.startswith(NOT_TRANSCRIBED_HEADING + "\n"):
            # The worker is done with a sent folder, so a retry cannot race it.
            return "failed", ATTEMPTS_FAILED_TEXT in transcript and (directory / "audio.wav").exists()
        return "delivered", None
    if not (directory / "ready.json").exists():
        return ("uploading" if any((directory / "chunks").glob("*.f32")) else "unknown"), None
    if (directory / "sending").exists():
        return "checking", None  # The send may have arrived. Never offer to repeat it.
    status = read_text_or_empty(directory / "status")
    if status == "transcribing" and not transcript:
        return "transcribing", None
    if status.startswith("failed-"):
        return "retrying", None
    if status.startswith("paused-"):
        return "paused", None
    if status in ("waiting-for-server", "waiting-for-cli"):
        return "connecting", None
    if status == "waiting":
        return "waiting", None
    return "queued", None


def describe_recording(directory, database_path, requested_destination):
    state, retryable = recording_state(directory)
    description = {"state": state}
    total = recorded_seconds(directory)
    if total is not None:
        description["totalSeconds"] = round(total, 2)
        processed = None
        if (directory / "transcript.txt").exists() or (directory / "live.json").exists():
            if state not in ("failed", "silent") and not read_text_or_empty(directory / "transcript.txt").startswith(NOT_TRANSCRIBED_HEADING + "\n"):
                processed = total
        elif state in ("uploading", "transcribing"):
            processed = read_json_object(directory / "progress.json").get("seconds")
        if isinstance(processed, (int, float)):
            description["processedSeconds"] = round(min(processed, total), 2)
    if retryable is not None:
        description["retryable"] = retryable
    description.update(destination_titles(database_path, directory, requested_destination))
    return description


def queue_failed_recording_again(directory):
    """Queue a definitely failed recording again. Anything else stays untouched."""
    if recording_state(directory) != ("failed", True):
        return
    delivered_thread = read_text_or_empty(directory / "sent").strip()
    ready = read_json_object(directory / "ready.json")
    if delivered_thread and ready and not ready.get("threadId"):
        ready["threadId"] = delivered_thread
        temporary = directory / "retry-ready.part"
        temporary.write_text(json.dumps(ready), encoding="utf8")
        os.replace(temporary, directory / "ready.json")
    temporary = directory / "retry.part"
    temporary.write_text(str(retry_number(directory) + 1), encoding="utf8")
    os.replace(temporary, directory / "retry")
    # "sent" goes last: the worker ignores the folder for as long as it exists.
    for name in ("sending", "not-started", "live.json", "progress.json", "status"):
        (directory / name).unlink(missing_ok=True)
    if (directory / "transcript.txt").exists():
        os.replace(directory / "transcript.txt", directory / "retry-notice")
    os.replace(directory / "sent", directory / "previous-sent")
