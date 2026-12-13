"""Download official ModelScope mirror, verifying every file SHA256 and byte count."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
import requests

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c36549ab39d116c72846eeb876b6f1a1d9681fdd"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct")
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    response = requests.get(f"https://modelscope.cn/api/v1/models/{MODEL}/repo/files",
                            params={"Revision": REVISION, "Recursive": "true"}, timeout=60)
    response.raise_for_status()
    files = [f for f in response.json()["Data"]["Files"] if f["Type"] == "blob" and not f["Path"].startswith(".")]
    def fetch(f):
        path = root / f["Path"]
        if path.parent != root:
            raise ValueError("Unexpected nested model file")
        if path.exists() and path.stat().st_size == f["Size"] and sha(path) == f["Sha256"]:
            return
        partial = path.with_name(path.name + ".partial")
        if f["Size"] > 100_000_000:
            # Resume contiguous prefix from the sequential downloader. Concurrent
            # ranges go to separate files, so an interrupted run stays resumable.
            offset = partial.stat().st_size if partial.exists() else 0
            ranges = [(start, min(start + (32 << 20), f["Size"]) - 1)
                      for start in range(offset, f["Size"], 32 << 20)]
            url = f"https://modelscope.cn/models/{MODEL}/resolve/{REVISION}/{quote(f['Path'])}"
            def part(bounds):
                start, end = bounds
                dst = root / (f["Path"] + f".range-{start}-{end}")
                if dst.exists() and dst.stat().st_size == end-start+1:
                    return dst
                for trial in range(5):
                    try:
                        with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True,
                                          timeout=(30, 120)) as res:
                            res.raise_for_status()
                            if res.status_code != 206 or not res.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                                raise ValueError("Range response mismatch")
                            with dst.open("wb") as stream:
                                for chunk in res.iter_content(1 << 20):
                                    stream.write(chunk)
                        if dst.stat().st_size != end-start+1:
                            raise ValueError("Incomplete range")
                        return dst
                    except Exception:
                        if trial == 4: raise
                        time.sleep(2 ** trial)
            with ThreadPoolExecutor(max_workers=32) as workers:
                parts = list(workers.map(part, ranges))
            with partial.open("ab") as stream:
                for dst in parts:
                    with dst.open("rb") as source:
                        for chunk in iter(lambda: source.read(8 << 20), b""):
                            stream.write(chunk)
            if partial.stat().st_size != f["Size"] or sha(partial) != f["Sha256"]:
                raise ValueError("Model checksum mismatch: " + f["Path"])
            partial.replace(path)
            for dst in parts: dst.unlink()
            print("verified", f["Path"], f["Size"], flush=True)
            return
        for attempt in range(5):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                url = f"https://modelscope.cn/models/{MODEL}/resolve/{REVISION}/{quote(f['Path'])}"
                with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {}, stream=True, timeout=(30, 120)) as res:
                    res.raise_for_status()
                    append = offset > 0 and res.status_code == 206
                    with partial.open("ab" if append else "wb") as out:
                        for chunk in res.iter_content(8 << 20):
                            out.write(chunk)
                if partial.stat().st_size != f["Size"] or sha(partial) != f["Sha256"]:
                    partial.unlink()
                    raise ValueError("Model checksum mismatch: " + f["Path"])
                partial.replace(path)
                print("verified", f["Path"], f["Size"], flush=True)
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, files))
    (root / "download_manifest.json").write_text(json.dumps({"model": MODEL, "revision": REVISION, "files": files}, indent=2))
    print("MODEL_DOWNLOAD_COMPLETE", flush=True)

if __name__ == "__main__":
    main()
