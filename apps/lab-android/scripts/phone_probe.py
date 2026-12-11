"""ADB-only acceptance helper. Never clears app data or executes model tool calls.

Example: python phone_probe.py --adb C:/Android/platform-tools/adb.exe ui
Snapshots are local evidence, not an assertion that a scenario passed.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import uuid

APP = "dev.koffient.lab"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--output", type=Path, default=Path("phone-evidence"))
    parser.add_argument("action", choices=["ui", "tap", "type", "send", "snapshot", "start", "home"])
    parser.add_argument("value", nargs="?", default="")
    args = parser.parse_args()
    base = [args.adb] + (["-s", args.serial] if args.serial else [])

    def adb(*command, binary=False, timeout=30):
        result = subprocess.run(base + list(command), capture_output=True, timeout=timeout, check=True)
        return result.stdout if binary else result.stdout.decode("utf-8", errors="replace")

    def ui():
        # A busy Compose animation/stream can make uiautomator return exit 0 with an error,
        # leaving an older XML untouched. Never act on that old screen or report it as evidence.
        remote = f"/sdcard/koffient-probe-{uuid.uuid4().hex}.xml"
        try:
            try:
                result = adb("shell", "timeout", "-k", "1s", "12s", "uiautomator", "dump", remote, timeout=15)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                raise RuntimeError("No fresh UI hierarchy within 15 seconds; the screen may be busy. "
                                   "Refusing to use a stale UI tree. Retry when the screen is stable.") from error
            if "dumped to:" not in result:
                raise RuntimeError("UI hierarchy was not produced; the screen may be busy. "
                                   "Refusing to use a stale UI tree. uiautomator: " + result.strip())
            return ET.fromstring(adb("shell", "cat", remote))
        finally:
            # Only this invocation's generated XML; never remove user files or another probe's tree.
            try:
                adb("shell", "rm", "-f", remote, timeout=5)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                pass

    def tap(node):
        left, top, right, bottom = map(int, re.findall(r"\d+", node.attrib["bounds"]))
        adb("shell", "input", "tap", str((left + right) // 2), str((top + bottom) // 2))

    def match(root, label):
        for node in root.iter("node"):
            if node.get("package") == APP and label in (node.get("text"), node.get("content-desc")):
                return node
        raise RuntimeError(f"App control not found: {label}")

    if args.action == "start":
        print(adb("shell", "am", "start", "-W", "-n", APP + "/.MainActivity"))
    elif args.action == "home":
        adb("shell", "input", "keyevent", "KEYCODE_HOME")
    elif args.action in ("ui", "tap"):
        root = ui()
        if args.action == "tap":
            tap(match(root, args.value))
        else:
            print(json.dumps([{k: n.get(k) for k in ("text", "content-desc", "class", "bounds", "enabled")}
                              for n in root.iter("node") if n.get("package") == APP and
                              (n.get("text") or n.get("content-desc") or n.get("class") == "android.widget.EditText")],
                             ensure_ascii=False, indent=2))
    elif args.action in ("type", "send"):
        # Android input text does not support arbitrary Unicode; keep CLI input constrained and shell-safe.
        if not re.fullmatch(r"[A-Za-z0-9 .,?!:_+\-=]+", args.value):
            raise ValueError("ADB text input accepts ASCII letters, digits and simple punctuation here")
        root = ui()
        editor = next(n for n in root.iter("node") if n.get("package") == APP and
                      n.get("class") == "android.widget.EditText" and n.get("enabled") == "true")
        tap(editor)
        adb("shell", "input", "text", "'" + args.value.replace(" ", "%s") + "'")
        if args.action == "send":
            tap(match(ui(), "Отправить"))
    else:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.value):
            raise ValueError("Snapshot name must contain only letters, digits, _ or -")
        args.output.mkdir(parents=True, exist_ok=True)
        stem = args.output / args.value
        for suffix, command in {
            "memory.txt": ("shell", "dumpsys", "meminfo", APP),
            "services.txt": ("shell", "dumpsys", "activity", "services", APP),
            "engine.log": ("logcat", "-d", "-s", "koffient-lab:I", "koffient-session:I", "llama:W"),
            "battery.txt": ("shell", "dumpsys", "battery"),
        }.items():
            stem.with_suffix("." + suffix).write_text(adb(*command), encoding="utf-8")
        root = ui()
        # Screenshots/trees may contain user history: keep them only in local evidence.
        if any(n.get("package") == APP for n in root.iter("node")):
            stem.with_suffix(".xml").write_bytes(ET.tostring(root, encoding="utf-8"))
            stem.with_suffix(".png").write_bytes(adb("exec-out", "screencap", "-p", binary=True))
        print(stem)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
