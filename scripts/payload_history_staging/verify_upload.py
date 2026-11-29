"""Compare local SHA-256 with the remote bytes before rental."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from cloudrun import b2
from cloudrun.config import load_project
from cloudrun.creds import b2_from_file

r = Path("/mnt/data/jepamath/payload-history")
p = load_project("cloud/cloudrun.toml")
s3 = b2.client(b2_from_file(p.b2_env))


def digest(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def check(f):
    with f.open("rb") as source:
        expected = digest(source)
    remote = s3.get_object(
        Bucket=p.bucket, Key=p.key("data/payload-history-81m-v1/" + f.name)
    )
    with remote["Body"] as stream:
        actual = digest(stream)
    if actual != expected:
        raise ValueError(f"Remote checksum mismatch: {f.name}")
    return f.name, actual


with ThreadPoolExecutor(max_workers=4) as pool:
    hashes = dict(pool.map(check, sorted((r / "payload").iterdir())))
if set(hashes) != set(
    json.loads((r / "payload/manifest.json").read_text())["files"]
) | {"manifest.json"}:
    raise ValueError("Incomplete 81M fit payload")
(r / "remote-sha256.json").write_text(json.dumps(hashes, indent=1))
print(
    "Verified",
    len(hashes),
    "remote files by SHA-256 including the entire fresh movie archive.",
)
