"""Prepare or reverse a Mac-only change to a built T3 interface. Never reloads T3."""
import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
START = "<!-- t3-conversation-start -->"
END = "<!-- t3-conversation-end -->"
BUTTON_START = "/* t3-conversation-button */"
BUTTON_END = "/* end-t3-conversation-button */"
IDENTIFIER = r"[\w$]+"


def one(pattern, content, description):
    matches = list(re.finditer(pattern, content))
    if len(matches) != 1:
        raise ValueError("Expected one " + description + ", found " + str(len(matches)))
    return matches[0]


def linked_file(directory, parent, stem):
    names = set(re.findall(r"(?:assets/|\./)(" + stem + r"-[\w-]+\.js)[\x22\x27\x60]", parent))
    if len(names) != 1:
        raise ValueError("Cannot identify linked " + stem + " bundle")
    return directory / "assets" / names.pop()


def read(path):
    return path.read_bytes().decode("utf-8")


def bundles(directory):
    index = directory / "index.html"
    entry = read(linked_file(directory, read(index), "index"))
    main = read(linked_file(directory, entry, "main"))
    chat = linked_file(directory, main, "ChatView")
    return index, chat


def validate(config):
    address = config["baseUrl"].rstrip("/")
    endpoint = urlsplit(address)
    local = endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
    allowed_host = config.get("allowedHost")
    if allowed_host:
        if not ((endpoint.scheme == "https" and endpoint.hostname == allowed_host)
                or (local and endpoint.scheme in {"http", "https"})):
            raise ValueError("Expected HTTPS " + allowed_host + " or loopback")
    elif not ((endpoint.scheme == "https" and endpoint.hostname)
              or (local and endpoint.scheme in {"http", "https"})):
        raise ValueError("Expected an HTTPS receiver URL or loopback")
    if (endpoint.username is not None or endpoint.query or endpoint.fragment
            or not re.fullmatch(r"[/a-zA-Z0-9_-]*", endpoint.path)
            or any(character.isspace() for character in address) or endpoint.port == 0):
        raise ValueError("Invalid receiver URL")
    if not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", config["token"]):
        raise ValueError("Missing or invalid bearer token")
    environment_id = config.get("environmentId", "")
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", environment_id):
        raise ValueError("Missing or invalid environmentId UUID")
    validated = {"baseUrl": address, "token": config["token"], "environmentId": environment_id}
    if config.get("environmentName"):
        validated["environmentName"] = str(config["environmentName"])
    return validated


def add_button(chat):
    # Read the actual React prop bindings. Do not infer a thread from the address bar
    # (a draft has a provisional thread ID, and several composers may be mounted).
    bindings = one(r"composerDraftTarget:" + IDENTIFIER +
                   r",environmentId:[^{}]{1,2500}?,activeProjectId:" + IDENTIFIER +
                   r",projectName:[^{}]{1,500}?,settings:" + IDENTIFIER + ",",
                   chat, "chat composer prop list").group()
    def prop(name):
        return one(r"," + name + ":(" + IDENTIFIER + "),", bindings, name).group(1)
    thread, project, route = map(prop, ("activeThreadId", "activeProjectId", "routeKind"))
    environment, settings = map(prop, ("environmentId", "settings"))
    slot = one(r"onToggleKeepFullHistory:[^,]+,children:\[(?P<controls>[\w$]+),"
               r"(?P<jsx>\(0,[\w$]+\.jsx\))\([\w$]+,\{environmentId:(?P<speech>[\w$]+)"
               r"\.transcriptionEnvironmentId,open:[\w$]+\.setup\.open", chat, "speech controls")
    speech = slot["speech"]
    one(r"floatingStatus:!0,download:[\w$]+,state:" + re.escape(speech) +
        r"\.state,shortcutLabel:[\w$]+,rawAudio:" + re.escape(speech) + r"\.rawAudio,", chat, "mic")
    button = (BUTTON_START + slot["jsx"] + '("t3-conversation",{'
              f'"environment-id":{environment},'
              f'microphones:{settings}.voiceMicrophones,legacyMicrophone:{settings}.voiceMicrophone,'
              f'"project-id":{project},"thread-id":{route}==="draft"?"":{thread},'
              f'"mic-busy":{speech}.blocksSubmission||{speech}.busyElsewhere?"yes":"no"'
              '}),' + BUTTON_END)
    position = slot.start("controls")
    return chat[:position] + button + chat[position:]


def prepare(directory, config):
    index, chat = bundles(directory)
    html, javascript = read(index), read(chat)
    if any(marker in html + javascript for marker in (START, END, BUTTON_START, BUTTON_END)):
        raise ValueError("Recorder already present or incomplete. Remove before installing.")
    worklets = list((directory / "assets").glob("pcmWorklet-*.js"))
    if len(worklets) != 1:
        raise ValueError("Expected one PCM worklet in this clean interface build")
    processor = read(worklets[0])
    for marker in ("t3-pcm-capture", "stopped", "Float32Array", "1600"):
        if marker not in processor:
            raise ValueError("Unsupported audio processor")
    settings = {**validate(config), "worklet": "/assets/" + worklets[0].name}
    source = read(HERE / "recorder.js")
    mode = stat.S_IMODE(index.stat().st_mode) & 0o777
    layout = "<style>" + read(HERE / "recorder.css") + "</style>"
    script = START + f"<!-- mode {mode:03o} -->" + layout + "<script>(" + source + ")(" + json.dumps(settings) + ");</script>" + END
    if script.lower().count("</script") != 1:
        raise ValueError("Unsafe inline recorder")
    position = one("</head>", html, "head element").start()
    return {chat: add_button(javascript), index: html[:position] + script + html[position:]}


def reverse(directory):
    index, chat = bundles(directory)
    replacements = {}
    for path, begin, end in ((index, START, END), (chat, BUTTON_START, BUTTON_END)):
        contents = read(path)
        if begin not in contents and end not in contents:
            continue  # also allow rollback following a partial write
        first = one(re.escape(begin), contents, "start marker").start()
        last = one(re.escape(end), contents, "end marker").end()
        if last < first:
            raise ValueError("Invalid recorder markers")
        replacements[path] = contents[:first] + contents[last:]
    if not replacements:
        raise ValueError("No recorder patch found")
    return replacements


def publish(replacements):
    # A failed second write leaves at worst an inert custom element. Removal is repeatable.
    for path, contents in replacements.items():
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Refusing to patch a symbolic link")
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.name == "index.html":
            mode = 0o600 if START in contents else int(one(
                re.escape(START) + r"<!-- mode ([0-7]{3}) -->", read(path), "original index mode")[1], 8)
        staged = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with staged:
                staged.write(contents.encode("utf-8"))
                staged.flush()
                os.fsync(staged.fileno())
            os.chmod(staged.name, mode)
            os.replace(staged.name, path)
        except BaseException:
            Path(staged.name).write_bytes(b"")
            subprocess.run(["/usr/bin/trash", staged.name], check=False)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "install", "remove"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, help="Private JSON outside the interface folder")
    arguments = parser.parse_args()
    try:
        folder = arguments.directory.resolve()
        if arguments.action == "check":
            prepare(folder, {"baseUrl": "http://127.0.0.1", "token": "testing",
                             "environmentId": "00000000-0000-0000-0000-000000000000"})
            print("Compatible Mac interface. No files changed.")
        else:
            if sys.platform != "darwin":
                raise ValueError("Install and remove run on the Mac only")
            if arguments.action == "install":
                config_path = arguments.config
                if not config_path or folder in config_path.resolve().parents or config_path.stat().st_mode & 0o077:
                    raise ValueError("Use --config with a private file (mode 600) outside the interface")
                publish(prepare(folder, json.loads(read(config_path))))
            else:
                print("Removing stops future retries until reinstallation. Pending audio stays in IndexedDB.")
                publish(reverse(folder))
            print("Mac interface files updated. No reload or restart requested.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        sys.exit("Recorder patch failed: " + str(error))
