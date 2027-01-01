"""Exercise a built Mac interface entirely in memory. No network, browser, or microphone."""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch as substitute

sys.dont_write_bytecode = True
import patch


def verify(directory):
    index, chat = patch.bundles(directory)
    original = {path: patch.read(path) for path in (index, chat)}
    configuration = {
        "baseUrl": "https://recorder.example.test:8447/",
        "allowedHost": "recorder.example.test",
        "token": "test-only",
        "environmentId": "00000000-0000-0000-0000-000000000000",
        "environmentName": "your-server",
    }
    prepared = patch.prepare(directory, configuration)
    with substitute.object(patch, "read", side_effect=lambda path: prepared.get(path) or path.read_text(encoding="utf-8")):
        assert patch.reverse(directory) == original
        try:
            patch.prepare(directory, configuration)
        except ValueError:
            pass
        else:
            raise AssertionError("A second install must fail")
    try:
        patch.add_button(original[chat].replace("onToggleKeepFullHistory:", "missing:"))
    except ValueError:
        pass
    else:
        raise AssertionError("Missing insertion point was accepted")
    for address in ["https://outside.invalid", "http://recorder.example.test",
                    "https://recorder.example.test@outside.invalid/"]:
        try:
            patch.validate({**configuration, "baseUrl": address})
        except ValueError:
            continue
        raise AssertionError("Bad receiver was accepted")
    subprocess.run(["node", "--input-type=module", "--check"], input=prepared[chat].encode(), check=True)
    print("PASS composer syntax, exact reversal, double install, missing anchor, unsafe URL rejection", flush=True)
    script = prepared[index].split(patch.START)[1].split("<script>")[1].split("</script>" + patch.END)[0]
    processor = patch.read(next((directory / "assets").glob("pcmWorklet-*.js")))
    subprocess.run(["node", str(patch.HERE / "verify.cjs")],
                   input=json.dumps({"script": script, "processor": processor}).encode(), check=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
