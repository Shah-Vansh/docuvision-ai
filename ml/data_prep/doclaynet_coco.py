"""Fetch only the COCO annotation files from the official DocLayNet archive.

Why: DocLayNet-base (the community subset we use for images) was built from text lines, so
regions without text (most pictures, logos) have no box. The official annotations have
them. The official archive is 28 GB, mostly images; a zip file keeps its table of contents
at the end, so with HTTP range requests we read that table and then only the JSON files.

Usage (from ml/):
    uv run python -m data_prep.doclaynet_coco --list
    uv run python -m data_prep.doclaynet_coco --out D:/Dataset_project/doclaynet-coco
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

URL = "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip"
BLOCK = 1 << 20  # 1 MiB reads, cached: zipfile does many small seeks
MAX_TOTAL = 1 << 30  # refuse to download more than 1 GiB of annotations


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests."""

    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url = url
        self.timeout = timeout
        self.position = 0
        self.fetched = 0
        self._blocks: dict[int, bytes] = {}
        request = urllib.request.Request(url, method="HEAD")  # noqa: S310 - fixed https URL
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            self.size = int(response.headers["Content-Length"])
            if response.headers.get("Accept-Ranges") != "bytes":
                raise OSError("server does not support range requests")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def _block(self, index: int) -> bytes:
        if index not in self._blocks:
            start = index * BLOCK
            end = min(start + BLOCK, self.size) - 1
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})  # noqa: S310
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError(f"short read at byte {start}")
            self.fetched += len(data)
            if len(self._blocks) > 64:  # keep memory bounded while streaming big members
                self._blocks.clear()
            self._blocks[index] = data
        return self._blocks[index]

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        if self.position >= self.size:
            return 0
        wanted = min(len(buffer), self.size - self.position)
        written = 0
        while written < wanted:
            index, offset = divmod(self.position, BLOCK)
            chunk = self._block(index)[offset : offset + wanted - written]
            buffer[written : written + len(chunk)] = chunk
            written += len(chunk)
            self.position += len(chunk)
        return written


def coco_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    return [
        info
        for info in archive.infolist()
        if info.filename.lower().endswith(".json") and "coco" in info.filename.lower()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="only show the annotation files")
    parser.add_argument("--out", type=Path, default=Path("D:/Dataset_project/doclaynet-coco"))
    args = parser.parse_args()

    remote = HttpRangeFile(URL)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=BLOCK)) as archive:
        members = coco_members(archive)
        total = sum(info.compress_size for info in members)
        for info in members:
            print(f"{info.filename}  {info.compress_size / 1e6:.1f} MB compressed")
        print(f"total {total / 1e6:.1f} MB to download")
        print(f"(table of contents read: {remote.fetched / 1e6:.1f} MB)")
        if args.list:
            return
        if total > MAX_TOTAL:
            raise SystemExit("more than 1 GiB of annotations; refusing")
        args.out.mkdir(parents=True, exist_ok=True)
        for info in members:
            target = args.out / Path(info.filename).name
            if target.is_file() and target.stat().st_size == info.file_size:
                print(f"{target.name} already present")
                continue
            partial = target.with_suffix(".part")
            with archive.open(info) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink, BLOCK)  # zipfile checks the CRC at the end
            partial.replace(target)
            print(f"saved {target}")
    manifest = {
        "source": URL,
        "files": {Path(info.filename).name: info.file_size for info in members},
        "crc32": {Path(info.filename).name: f"{info.CRC:08x}" for info in members},
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
