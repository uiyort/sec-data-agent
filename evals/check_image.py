"""Week 14, 4.1 ①: is there a secret anywhere in a Docker image, and does it run as root?

Run: GEMINI_API_KEY=... uv run python evals/check_image.py agent-api        exit code 0 = clean
     FIND=FAKE_KEY uv run python evals/check_image.py leak-demo             must FAIL: shows that the check can find one

`ls` in a container only shows the top of the stack. A file that a later step deleted is still in its own layer, and
a key passed as ENV or ARG is in the image's settings, not in any file. So this reads every part that `docker save`
writes: all layers, unpacked, and the settings with the build history.
A hit is reported by the name of the variable and the part it is in; the value is never printed.
"""
import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import PurePosixPath

SECRET_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "AGENT_API_KEYS", "FIND")


def secrets(env) -> dict[str, bytes]:
    """The real values to look for. AGENT_API_KEYS is "key:user,key:user": each key is looked for on its own."""
    found = {name: env[name].encode() for name in SECRET_NAMES if env.get(name) and name != "AGENT_API_KEYS"}
    for i, pair in enumerate(p for p in env.get("AGENT_API_KEYS", "").split(",") if ":" in p):
        found[f"AGENT_API_KEYS[{i}]"] = pair.split(":", 1)[0].strip().encode()
    return found


def env_files(part: bytes) -> list[str]:
    """Names of .env files in a layer; [] for a part that is not a layer."""
    try:
        with tarfile.open(fileobj=io.BytesIO(part)) as layer:
            return [n for n in layer.getnames() if (PurePosixPath(n).name + ".").startswith(".env.")]
    except tarfile.ReadError:
        return []


def scan(image_tar, wanted: dict[str, bytes]) -> tuple[int, list[str]]:
    """Returns (parts read, hits)."""
    parts, hits = 0, []
    with tarfile.open(fileobj=image_tar) as saved:
        for member in saved:
            if not member.isfile():
                continue
            part = saved.extractfile(member).read()
            if part[:2] == b"\x1f\x8b":
                part = gzip.decompress(part)
            parts += 1
            where = member.name.rsplit("/", 1)[-1][:12]
            hits += [f"value of {name} in {where}" for name, value in wanted.items() if value in part]
            hits += [f"file {name} in {where}" for name in env_files(part)]
    return parts, hits


def main(image: str) -> int:
    wanted = secrets(os.environ)
    if not wanted:
        sys.exit("Nothing to look for: set at least one of " + ", ".join(SECRET_NAMES))
    with tempfile.TemporaryFile() as f:
        subprocess.run(["docker", "save", image], stdout=f, check=True)
        f.seek(0)
        parts, hits = scan(f, wanted)
    inspected = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, check=True)
    user = json.loads(inspected.stdout)[0]["Config"].get("User") or "root"
    print(f"{image}: read {parts} parts, looked for {', '.join(wanted)} and .env files")
    print("secrets: " + ("none found" if not hits else "FOUND\n  " + "\n  ".join(hits)))
    print(f"runs as: {user}")
    return 1 if hits or user in ("root", "0") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
