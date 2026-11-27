"""Rebuild data/rcaeval from the public RCAEval record on Zenodo, verified against the frozen benchmark manifest.

Only the files the manifest lists are fetched: each archive's file directory is read with HTTP range requests,
then each needed member is fetched with one range request and decompressed as it streams. Every file must
match the CRC-32 in its archive and the SHA-256 in the manifest, or nothing is reported as seeded and the
command fails. Used by the seed-data workflow (GitHub Actions) and usable on any machine:

    python scripts/seed_rcaeval.py --out data/rcaeval

Dataset: RCAEval, Zenodo record 14590730 (CC-BY-4.0), https://zenodo.org/records/14590730
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
import time
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import httpx

RECORD = "14590730"
FILE_URL = "https://zenodo.org/api/records/{record}/files/{name}/content"
DEFAULT_MANIFEST = Path("data/runs/20261019T153938887769Z-1bdd49a447c2.json")
# Archive sizes in the record when the manifest was frozen: a different size means the record changed.
ARCHIVE_BYTES = {
    "RE1-OB.zip": 30_966_778, "RE1-SS.zip": 79_089_075, "RE1-TT.zip": 279_663_965,
    "RE2-OB.zip": 1_191_025_569, "RE2-SS.zip": 245_629_018, "RE2-TT.zip": 2_801_345_134,
    "RE3-OB.zip": 190_838_064, "RE3-SS.zip": 101_485_651, "RE3-TT.zip": 241_715_689,
}
_LOCAL_HEADER = struct.Struct("<4s5H3L2H")  # signature ... file name length, extra field length
_MIN_INTERVAL_S = 0.6  # stay well under Zenodo's guest rate limit (133 requests per window)
_ATTEMPTS = 6


class SeedError(RuntimeError):
    """The record or a file does not match what the frozen manifest expects."""


class Zenodo:
    """Paced range requests with retries on rate limits, server errors and dropped connections."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self.client = client or httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True,
                                             headers={"User-Agent": "nidan-seed/1.0"})
        self._last = 0.0
        self.requests = 0

    def _pace(self) -> None:
        wait = self._last + _MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        self.requests += 1

    def range(self, url: str, start: int, end: int) -> Iterator[bytes]:
        """Yield bytes start..end (inclusive); restarts from where it stopped if the connection drops."""
        position = start
        for attempt in range(_ATTEMPTS):
            self._pace()
            try:
                with self.client.stream("GET", url, headers={"Range": f"bytes={position}-{end}"}) as response:
                    if response.status_code in (429, 500, 502, 503, 504):
                        delay = float(response.headers.get("retry-after", 2 ** attempt * 5))
                        time.sleep(min(delay, 120.0))
                        continue
                    if response.status_code != 206:
                        raise SeedError(f"{url}: expected a partial response, got HTTP {response.status_code}")
                    for chunk in response.iter_bytes(1 << 20):
                        position += len(chunk)
                        yield chunk
                if position > end:
                    return
            except httpx.TransportError:
                time.sleep(2 ** attempt * 2)
        raise SeedError(f"{url}: gave up after {_ATTEMPTS} attempts at byte {position}")

    def read(self, url: str, start: int, length: int) -> bytes:
        return b"".join(self.range(url, start, start + length - 1))

    def size(self, url: str) -> int:
        self._pace()
        response = self.client.get(url, headers={"Range": "bytes=0-0"})
        if response.status_code != 206:
            raise SeedError(f"{url}: range requests not served (HTTP {response.status_code})")
        return int(response.headers["content-range"].rsplit("/", 1)[1])


class _RemoteZip(io.RawIOBase):
    """Just enough of a seekable file for zipfile to read an archive's central directory over HTTP."""

    def __init__(self, zenodo: Zenodo, url: str, size: int) -> None:
        self.zenodo, self.url, self.size, self.position = zenodo, url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = {io.SEEK_SET: offset, io.SEEK_CUR: self.position + offset, io.SEEK_END: self.size + offset}[
            whence]
        return self.position

    def tell(self) -> int:
        return self.position

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        data = self.zenodo.read(self.url, self.position, count)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract(zenodo: Zenodo, url: str, info: zipfile.ZipInfo, target: Path) -> None:
    """Fetch one member with a single range request and stream-decompress it, checking its CRC-32."""
    header = zenodo.read(url, info.header_offset, _LOCAL_HEADER.size)
    fields = _LOCAL_HEADER.unpack(header)
    if fields[0] != b"PK\x03\x04":
        raise SeedError(f"{info.filename}: bad local header")
    start = info.header_offset + _LOCAL_HEADER.size + fields[9] + fields[10]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        inflate = zlib.decompressobj(-15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise SeedError(f"{info.filename}: unsupported compression {info.compress_type}")
    crc, written = 0, 0
    partial = target.with_name(target.name + ".part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("wb") as out:
        if info.compress_size:
            for chunk in zenodo.range(url, start, start + info.compress_size - 1):
                data = inflate.decompress(chunk) if info.compress_type == zipfile.ZIP_DEFLATED else chunk
                crc, written = zlib.crc32(data, crc), written + len(data)
                out.write(data)
        if info.compress_type == zipfile.ZIP_DEFLATED:
            tail = inflate.flush()
            crc, written = zlib.crc32(tail, crc), written + len(tail)
            out.write(tail)
    if written != info.file_size or crc != info.CRC:
        partial.unlink(missing_ok=True)
        raise SeedError(f"{info.filename}: size or CRC-32 does not match the archive")
    partial.replace(target)


def seed(manifest_path: Path, out: Path, zenodo: Zenodo | None = None, record: str = RECORD) -> dict[str, int]:
    """Fetch every manifest file not already present and correct under out/; return counts."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zenodo = zenodo or Zenodo()
    wanted: dict[str, list[tuple[str, dict[str, object]]]] = defaultdict(list)
    for row in manifest["cases"]:
        archive = str(row["directory"]).split("/", 1)[0] + ".zip"
        for item in row["files"]:
            wanted[archive].append((f"{row['directory']}/{item['name']}", item))
    counts = {"cases": len(manifest["cases"]), "files": 0, "fetched": 0, "already_present": 0, "bytes": 0}
    for archive, members in sorted(wanted.items()):
        url = FILE_URL.format(record=record, name=archive)
        size = zenodo.size(url)
        if ARCHIVE_BYTES.get(archive) not in (None, size):
            raise SeedError(f"{archive}: the Zenodo record changed ({size} bytes, expected {ARCHIVE_BYTES[archive]})")
        directory = {info.filename: info for info in zipfile.ZipFile(
            io.BufferedReader(_RemoteZip(zenodo, url, size), buffer_size=1 << 20)).infolist()}
        print(f"{archive}: {len(members)} files to check", flush=True)
        for name, item in members:
            target = out / name
            counts["files"] += 1
            counts["bytes"] += int(item["bytes"])
            if target.is_file() and _sha256(target) == item["sha256"]:
                counts["already_present"] += 1
                continue
            if name not in directory:
                raise SeedError(f"{name}: not in {archive}")
            _extract(zenodo, url, directory[name], target)
            if _sha256(target) != item["sha256"]:
                target.unlink()
                raise SeedError(f"{name}: SHA-256 differs from the frozen manifest")
            counts["fetched"] += 1
    counts["requests"] = zenodo.requests
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=Path("data/rcaeval"))
    args = parser.parse_args(argv)
    try:
        counts = seed(args.manifest, args.out)
    except SeedError as exc:
        print(f"SEED FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
