"""Download the INCLUDE dataset (Zenodo record 4010759), or only the parts needed.

INCLUDE is about 57 GB, split into 44 category zips. Each zip keeps its table of contents
at the END of the file, and Zenodo serves HTTP range requests, so we can read a zip's file
list (and pull out single small files such as the split CSVs) without downloading it.

The official train/val/test lists are NOT in the Zenodo zips (the Zenodo README says they
are). They are in the authors' code repository, which we pin to one commit.

Known quirks of the release, handled here:
  * Split lists say ``.MOV`` for 605 videos that the zips contain as ``.MP4``, so videos are
    matched on their path without the extension (case-insensitive).
  * Class ``secondnumber`` ("Second (Number)", 8 videos) is in the official split but its
    videos are not in the Zenodo zips. It does not affect INCLUDE-50.

Usage (from the repo root):
  python scripts/download_include.py fetch-splits             # official split lists + label maps
  python scripts/download_include.py index                    # every zip's contents -> zip_index.csv
  python scripts/download_include.py fetch-videos include50   # only the videos of one subset
  python scripts/download_include.py extract-member ZIP PATH  # one file from inside a remote zip
  python scripts/download_include.py download ZIP [ZIP ...]   # whole zips, resumable, size-checked
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

RECORD_ID = 4010759
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
FILE_URL = f"https://zenodo.org/records/{RECORD_ID}/files/{{name}}?download=1"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "raw" / "include"
SPLITS_DIR = OUT_DIR / "splits"
VIDEOS_DIR = OUT_DIR / "videos"
USER_AGENT = "isl-recognition-downloader/0.1"

# Official splits: github.com/AI4Bharat/INCLUDE, pinned so the split can never silently change.
SPLITS_COMMIT = "df348f4a640060d4d39f02556d9f96851e8c46c7"
SPLITS_RAW_URL = f"https://raw.githubusercontent.com/AI4Bharat/INCLUDE/{SPLITS_COMMIT}/{{path}}"
SPLIT_FILES = [
    f"train_test_paths/{subset}_{part}.txt"
    for subset in ("include50", "include")
    for part in ("train", "val", "test")
] + ["label_maps/label_map_include.json", "label_maps/label_map_include50.json"]


def video_key(path: str) -> str:
    """Match key for a video: relative path without extension, lower-case."""
    return path.strip().rsplit(".", 1)[0].lower()


def read_split(subset: str, part: str) -> list[str]:
    """Read one official split list (one ``Category/Sign/file`` path per line)."""
    text = (SPLITS_DIR / f"{subset}_{part}.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _request(url: str, headers: dict[str, str] | None = None, retries: int = 4):
    """Open a URL with retries and exponential backoff on network errors."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=60)
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def list_record_files() -> dict[str, int]:
    """Return {file name: size in bytes} for every file in the Zenodo record."""
    with _request(API_URL) as resp:
        record = json.load(resp)
    return {f["key"]: int(f["size"]) for f in record["files"]}


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests.

    ``zipfile`` only needs ``seek``/``tell``/``read``. It reads the central directory at
    the end first, then only the bytes of the members we ask for.
    """

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, min(self.size, base + offset))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n is None or n < 0 else min(self.size, self.pos + n) - 1
        with _request(self.url, {"Range": f"bytes={self.pos}-{end}"}) as resp:
            if resp.status != 206:
                raise RuntimeError(f"server ignored the Range header (HTTP {resp.status})")
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_remote_zip(name: str, size: int) -> zipfile.ZipFile:
    raw = HttpRangeFile(FILE_URL.format(name=name), size)
    # The buffer turns zipfile's many small reads into fewer, larger range requests.
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20))


def cmd_index(_: argparse.Namespace) -> None:
    """Write one row per file inside every zip: zip, member path, uncompressed size."""
    files = list_record_files()
    zips = sorted(n for n in files if n.endswith(".zip"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "zip_index.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["zip", "zip_size", "member", "member_size"])
        for name in tqdm(zips, desc="reading zip indexes"):
            with open_remote_zip(name, files[name]) as zf:
                for info in zf.infolist():
                    writer.writerow([name, files[name], info.filename, info.file_size])
    print(f"wrote {out}")


_LOCAL_HEADER = struct.Struct("<4s5H3I2H")  # fixed 30-byte part of a zip local file header


def _fetch_member(url: str, info: zipfile.ZipInfo, target: Path, bar: tqdm, attempts: int = 4) -> None:
    """Fetch one member, retrying. Zenodo sometimes closes a stream early without an error.
    The integrity check catches that, and the member is fetched again from the start."""
    for attempt in range(attempts):
        try:
            _fetch_member_once(url, info, target, bar)
            return
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def _fetch_member_once(url: str, info: zipfile.ZipInfo, target: Path, bar: tqdm) -> None:
    """Download ONE member of a remote zip as a single streamed range request.

    The member's data starts after its local header, whose length depends on the file name
    and "extra" field, so we read those 30 bytes first. The CRC-32 from the central directory
    is checked at the end, so a corrupted transfer is never saved as a finished file.
    """
    with _request(url, {"Range": f"bytes={info.header_offset}-{info.header_offset + 29}"}) as resp:
        sig, *_, name_len, extra_len = _LOCAL_HEADER.unpack(resp.read())
    if sig != b"PK\x03\x04":
        raise RuntimeError("bad local header signature")
    start = info.header_offset + _LOCAL_HEADER.size + name_len + extra_len
    if info.compress_type == zipfile.ZIP_STORED:
        decompress = None
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        decompress = zlib.decompressobj(-zlib.MAX_WBITS)  # raw deflate stream, no zlib header
    else:
        raise RuntimeError(f"unsupported compression method {info.compress_type}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    crc, written = 0, 0
    try:
        with _request(url, {"Range": f"bytes={start}-{start + info.compress_size - 1}"}) as resp, \
                tmp.open("wb") as dst:
            while chunk := resp.read(1 << 20):
                data = decompress.decompress(chunk) if decompress else chunk
                dst.write(data)
                crc = zlib.crc32(data, crc)
                written += len(data)
                bar.update(len(data))
            if decompress:
                tail = decompress.flush()
                dst.write(tail)
                crc, written = zlib.crc32(tail, crc), written + len(tail)
        if written != info.file_size or crc != info.CRC:
            raise RuntimeError(f"integrity check failed (size {written}/{info.file_size}, crc mismatch={crc != info.CRC})")
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def cmd_fetch_splits(_: argparse.Namespace) -> None:
    """Download the official split lists and label maps at the pinned commit."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for path in SPLIT_FILES:
        with _request(SPLITS_RAW_URL.format(path=path)) as resp:
            (SPLITS_DIR / Path(path).name).write_bytes(resp.read())
    (SPLITS_DIR / "SOURCE.txt").write_text(
        f"commit {SPLITS_COMMIT}\nhttps://github.com/AI4Bharat/INCLUDE\n", encoding="utf-8"
    )
    print(f"saved {len(SPLIT_FILES)} files to {SPLITS_DIR}")


def cmd_fetch_videos(args: argparse.Namespace) -> None:
    """Extract only the videos listed in a subset's official splits, straight from the remote zips.

    Resumable: a video already on disk with the right size is skipped. Failures are logged to
    ``videos/failed_<subset>.txt`` and the remaining videos still download.
    """
    index_path = OUT_DIR / "zip_index.csv"
    if not index_path.exists():
        sys.exit("run `index` first")
    wanted = {
        video_key(p) for part in ("train", "val", "test") for p in read_split(args.subset, part)
    }
    with index_path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if video_key(r["member"]) in wanted]
    found = {video_key(r["member"]) for r in rows}
    print(f"{args.subset}: {len(found)} of {len(wanted)} listed videos are in the zips, "
          f"{sum(int(r['member_size']) for r in rows) / 1e9:.1f} GB")
    if args.limit:
        rows = rows[: args.limit]
        print(f"--limit: only the first {len(rows)} videos")

    todo = [
        r for r in rows
        if not ((VIDEOS_DIR / r["member"]).exists()
                and (VIDEOS_DIR / r["member"]).stat().st_size == int(r["member_size"]))
    ]
    print(f"{len(rows) - len(todo)} already on disk, {len(todo)} to fetch "
          f"with {args.workers} parallel connections")
    sizes = list_record_files()

    # Read each needed zip's central directory once to get every member's byte offset.
    jobs: list[tuple[str, zipfile.ZipInfo]] = []
    for zip_name in sorted({r["zip"] for r in todo}):
        with open_remote_zip(zip_name, sizes[zip_name]) as zf:
            jobs += [(zip_name, zf.getinfo(r["member"])) for r in todo if r["zip"] == zip_name]

    failed: list[str] = []
    with tqdm(total=sum(i.file_size for _, i in jobs), unit="B", unit_scale=True) as bar, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_fetch_member, FILE_URL.format(name=z), info, VIDEOS_DIR / info.filename, bar): info
            for z, info in jobs
        }
        for fut in as_completed(futures):
            if (exc := fut.exception()) is not None:
                failed.append(f"{futures[fut].filename}\t{exc!r}")
    if failed:
        log = VIDEOS_DIR / f"failed_{args.subset}.txt"
        log.write_text("\n".join(failed) + "\n", encoding="utf-8")
        print(f"{len(failed)} failed, see {log}; rerun to retry")
    else:
        print("all videos fetched")


def cmd_extract_member(args: argparse.Namespace) -> None:
    """Save a single file from inside a remote zip into data/raw/include/<its path>."""
    files = list_record_files()
    with open_remote_zip(args.zip, files[args.zip]) as zf:
        target = OUT_DIR / args.member
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zf.read(args.member))
    print(f"saved {target}")


def cmd_download(args: argparse.Namespace) -> None:
    """Download whole zips into data/raw/include/zips/, resuming partial files."""
    files = list_record_files()
    dest_dir = OUT_DIR / "zips"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in args.zips:
        if name not in files:
            sys.exit(f"unknown file: {name}")
        size, dest = files[name], dest_dir / name
        part = dest.with_suffix(dest.suffix + ".part")
        if dest.exists() and dest.stat().st_size == size:
            print(f"{name}: already downloaded")
            continue
        done = part.stat().st_size if part.exists() else 0
        with _request(FILE_URL.format(name=name), {"Range": f"bytes={done}-"}) as resp, \
                part.open("ab" if done else "wb") as f, \
                tqdm(total=size, initial=done, unit="B", unit_scale=True, desc=name) as bar:
            if done and resp.status != 206:
                raise RuntimeError("server did not resume; delete the .part file and retry")
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        if part.stat().st_size != size:
            raise RuntimeError(f"{name}: size mismatch ({part.stat().st_size} != {size}); rerun to resume")
        with zipfile.ZipFile(part) as zf:  # cheap integrity check: the central directory parses
            zf.namelist()
        part.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    sub.add_parser("index").set_defaults(func=cmd_index)
    sub.add_parser("fetch-splits").set_defaults(func=cmd_fetch_splits)
    p = sub.add_parser("fetch-videos")
    p.add_argument("subset", choices=["include50", "include"])
    p.add_argument("--limit", type=int, default=0, help="only the first N videos (for testing)")
    p.add_argument("--workers", type=int, default=4, help="parallel connections")
    p.set_defaults(func=cmd_fetch_videos)
    p = sub.add_parser("extract-member")
    p.add_argument("zip")
    p.add_argument("member")
    p.set_defaults(func=cmd_extract_member)
    p = sub.add_parser("download")
    p.add_argument("zips", nargs="+")
    p.set_defaults(func=cmd_download)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
