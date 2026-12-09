"""Download the two public PHP student models while building the Docker image."""

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://github.com/amazon-far/php_parkour/releases/download/student-assets-v1/php-student-v1.tar.gz"
ARCHIVE_SHA = "e772504b0b54035e401bcbb752f4f19b6c74f560561c8369e28b9f77c5e6ae5c"
MODELS = {
    "depth_backbone.onnx": "5b22466a218944e3b0ab0f4f82a910e3eec35375ee03e7fb94eb65fa88431b56",
    "student.onnx": "e426c4206181d511b838c76efc48e43636299b76cb5a15183977011589931628",
}


def verify(data: bytes, expected: str, name: str) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")


def fetch(destination: Path) -> None:
    with urllib.request.urlopen(URL, timeout=60) as response:
        payload = response.read(13_000_000)
    verify(payload, ARCHIVE_SHA, URL)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for name, checksum in MODELS.items():
            members = [member for member in archive.getmembers() if Path(member.name).name == name and member.isfile()]
            if len(members) != 1:
                raise ValueError(f"Expected one regular file named {name}")
            with archive.extractfile(members[0]) as source:
                model = source.read()
            verify(model, checksum, name)
            (destination / name).write_bytes(model)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
