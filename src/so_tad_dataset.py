"""Load fixed SO-TAD held-out test clips and selective SO-TAD train clips via HTTP range requests."""

from __future__ import annotations

import json
import random
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

SO_TAD_URL = "https://huggingface.co/datasets/cccccxy/so-tad"
_REVISION = "6b11c79731309da5cb39f4c18a8a86697b3f7ad5"
_PART_SIZE = 536_870_912
_LAST_PART = 50
_LAST_SIZE = 505_807_723


class _Clip(NamedTuple):
    video_id: int
    label: int
    disk: int
    offset: int
    compressed_size: int
    size: int
    crc32: int


# Byte offsets and checksums from the pinned archive's ZIP directory.
# Labels come from the authors' Appendix.txt and evaluation code (IDs >= 400 are normal).
_CLIPS = tuple(_Clip(*entry) for entry in (
    (75, 1, 49, 396297004, 1787802, 2104156, 0x145d067d),
    (19, 1, 45, 478887947, 3225164, 3598670, 0xf1dd1577),
    (110, 1, 40, 477497458, 2946944, 3257525, 0x7052b2ad),
    (33, 1, 48, 534557399, 4499418, 5091620, 0x57261389),
    (3, 1, 48, 523220391, 3628219, 4027569, 0x6b8abc17),
    (28, 1, 48, 508273405, 1994507, 2188031, 0x6911418f),
    (20, 1, 46, 406200397, 7065119, 7398872, 0x375917b8),
    (18, 1, 44, 222881049, 11779471, 12226299, 0xccb25b79),
    (90, 1, 49, 469426117, 1855157, 2168781, 0xdd11bc64),
    (64, 1, 49, 360321922, 1203301, 1400088, 0xd71606db),
    (167, 1, 43, 309921726, 8837252, 9835795, 0xa5f87c3b),
    (7, 1, 49, 378009510, 1831661, 2077854, 0x3cb41ee7),
    (50, 1, 49, 289433465, 2132570, 2408645, 0x14f3238b),
    (12, 1, 42, 39617074, 3179168, 3561314, 0xc707ecd6),
    (27, 1, 48, 504603297, 3670067, 3963250, 0xe045b9c4),
    (1968, 0, 46, 132396328, 8678385, 8694622, 0xdb3060b3),
    (2107, 0, 48, 302214239, 6787108, 6804103, 0x20236950),
    (1109, 0, 41, 38609138, 10704202, 10711360, 0x72b745be),
    (1950, 0, 45, 512651690, 10987143, 11000823, 0x881bd55e),
    (928, 0, 50, 489792306, 13897972, 13902320, 0x921d1a0e),
    (2063, 0, 47, 456034534, 12399940, 12411614, 0x06b7f00a),
    (1961, 0, 46, 85963095, 5487735, 5508946, 0x473fc10e),
    (2078, 0, 48, 64191832, 7927697, 7943807, 0xde5d8e6d),
    (1991, 0, 46, 322675633, 9587484, 9601042, 0xb321e84d),
    (1099, 0, 40, 461705793, 11898141, 11904666, 0xf9214d4a),
    (1739, 0, 43, 525751140, 11593191, 11600191, 0xc6defa73),
    (2065, 0, 47, 477705500, 11233530, 11245658, 0x603e77a9),
    (2023, 0, 47, 76687072, 10020133, 10033677, 0x66531fa8),
    (1737, 0, 43, 499137747, 14043361, 14050414, 0x1c850020),
    (1959, 0, 46, 70937116, 7198721, 7215455, 0x273af575),
))

# Held-out 30-clip SO-TAD test IDs plus known cross-split duplicate (train/106 duplicates test/47).
SO_TAD_TEST_VIDEO_IDS = frozenset(clip.video_id for clip in _CLIPS)
SO_TAD_EXCLUDED_TRAIN_IDS = SO_TAD_TEST_VIDEO_IDS | frozenset({106})


def _read_span(disk: int, offset: int, length: int) -> bytes:
    """Read exact byte ranges across the ZIP volumes without downloading whole volumes."""
    chunks = []
    while length:
        last = disk == _LAST_PART
        size = _LAST_SIZE if last else _PART_SIZE
        if disk > _LAST_PART or offset > size:
            raise ValueError("SO-TAD ZIP byte range lies outside its volumes.")
        count = min(length, size - offset)
        if count:
            filename = "so_tad.zip" if last else f"so_tad.z{disk + 1:02d}"
            end = offset + count - 1
            url = f"{SO_TAD_URL}/resolve/{_REVISION}/{filename}"
            request = Request(url, headers={"Range": f"bytes={offset}-{end}"})
            with urlopen(request, timeout=45) as response:
                expected = f"bytes {offset}-{end}/{size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"SO-TAD server did not return the requested range of {filename}.")
                chunk = response.read(count)
            if len(chunk) != count:
                raise OSError(f"SO-TAD download stopped early in {filename}.")
            chunks.append(chunk)
            length -= count
        disk += 1
        offset = 0
    return b"".join(chunks)


def _download_clip(clip: _Clip, path: Path) -> None:
    # Include room for the short local ZIP header to keep common downloads to one request.
    volume_size = _LAST_SIZE if clip.disk == _LAST_PART else _PART_SIZE
    length = clip.compressed_size + 512
    if clip.offset + length > volume_size:
        length = 30
    data = _read_span(clip.disk, clip.offset, length)
    header = struct.unpack_from("<4s5H3I2H", data)
    if header[0] != b"PK\x03\x04" or header[3] not in (0, 8):
        raise ValueError("Unexpected local header in the SO-TAD ZIP.")
    start = 30 + header[-2] + header[-1]
    end = start + clip.compressed_size
    if len(data) < end:
        data = _read_span(clip.disk, clip.offset, end)
    payload = data[start:end]
    video = payload if header[3] == 0 else zlib.decompress(payload, -15)
    if len(video) != clip.size or zlib.crc32(video) != clip.crc32:
        raise ValueError("SO-TAD video failed its archive checksum.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="so-tad-", dir=path.parent) as staging:
        partial = Path(staging) / path.name
        partial.write_bytes(video)
        partial.replace(path)


def prepare_so_tad_samples(
    cache_dir: str | Path, source: str | Path | None = None, *, replay_only: bool = False,
) -> list[tuple[str, Path, int]]:
    """Return the Desktop sample, or just its two night clips for streaming replay."""
    root = Path(source) if source is not None else Path(cache_dir) / "SO-TAD_test"
    clips = [clip for clip in _CLIPS if not replay_only or clip.video_id in (167, 1109)]
    samples = [
        ("video", root / ("accident" if clip.label else "normal") / f"{clip.video_id}.mp4", clip.label)
        for clip in clips
    ]
    missing = [
        (clip, path)
        for clip, (_, path, _) in zip(clips, samples)
        if not path.is_file() or path.stat().st_size != clip.size
    ]
    if source is not None and missing:
        raise ValueError(f"SO_TAD_OVERRIDE must point to the SO-TAD_test sample; missing or invalid: {missing[0][1]}")
    if missing:
        print(f"Downloading {len(missing)} SO-TAD test MP4s from {SO_TAD_URL}", flush=True)
        try:
            missing_clips, missing_paths = zip(*missing)
            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(_download_clip, missing_clips, missing_paths))
        except (HTTPException, OSError, ValueError, zlib.error) as exc:
            raise RuntimeError(
                f"SO-TAD download failed: {exc} Retry or set SO_TAD_OVERRIDE to the extracted SO-TAD_test folder."
            ) from exc
    return samples


def _infer_so_tad_train_entry(arcname: str) -> tuple[int, int] | None:
    """Return (video_id, label) for a valid SO-TAD train MP4, excluding all held-out test clips."""
    normalized = arcname.replace("\\", "/").strip("/")
    parts = [part.lower() for part in normalized.split("/") if part]
    if not parts or not parts[-1].endswith(".mp4"):
        return None
    if "test" in parts[:-1]:
        return None
    stem = Path(normalized).stem
    if not stem.isdigit():
        return None
    video_id = int(stem)
    if video_id in SO_TAD_EXCLUDED_TRAIN_IDS:
        return None
    label = 1 if video_id < 400 else 0
    return video_id, label


def _parse_zip_central_directory_entries(cd_bytes: bytes) -> list[tuple[str, _Clip, int]]:
    """Parse standard & ZIP64 Central Directory entries from raw CD bytes."""
    entries: list[tuple[str, _Clip, int]] = []
    pos = 0
    total_len = len(cd_bytes)
    while pos + 46 <= total_len:
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _sig,
            _ver_made,
            _ver_need,
            _flags,
            method,
            _mtime,
            _mdate,
            crc32,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            disk_start,
            _int_attr,
            _ext_attr,
            local_offset,
        ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd_bytes, pos)
        name_start = pos + 46
        extra_start = name_start + fname_len
        next_pos = extra_start + extra_len + comment_len
        if next_pos > total_len:
            break
        filename = cd_bytes[name_start:extra_start].decode("utf-8", errors="replace")
        extra = cd_bytes[extra_start : extra_start + extra_len]

        # Parse ZIP64 Extended Information Extra Field (0x0001) when fields are maxed out.
        if (
            uncomp_size == 0xFFFFFFFF
            or comp_size == 0xFFFFFFFF
            or local_offset == 0xFFFFFFFF
            or disk_start == 0xFFFF
        ):
            epos = 0
            while epos + 4 <= len(extra):
                header_id, data_size = struct.unpack_from("<HH", extra, epos)
                epos += 4
                field = extra[epos : epos + data_size]
                epos += data_size
                if header_id == 0x0001:
                    fpos = 0
                    if uncomp_size == 0xFFFFFFFF and fpos + 8 <= len(field):
                        (uncomp_size,) = struct.unpack_from("<Q", field, fpos)
                        fpos += 8
                    if comp_size == 0xFFFFFFFF and fpos + 8 <= len(field):
                        (comp_size,) = struct.unpack_from("<Q", field, fpos)
                        fpos += 8
                    if local_offset == 0xFFFFFFFF and fpos + 8 <= len(field):
                        (local_offset,) = struct.unpack_from("<Q", field, fpos)
                        fpos += 8
                    if disk_start == 0xFFFF and fpos + 4 <= len(field):
                        (disk_start,) = struct.unpack_from("<I", field, fpos)
                    break

        inferred = _infer_so_tad_train_entry(filename)
        if inferred is not None and method in (0, 8):
            video_id, label = inferred
            clip = _Clip(
                video_id=video_id,
                label=label,
                disk=int(disk_start),
                offset=int(local_offset),
                compressed_size=int(comp_size),
                size=int(uncomp_size),
                crc32=int(crc32),
            )
            entries.append((filename, clip, int(method)))
        pos = next_pos
    return entries


def _fetch_remote_so_tad_index(cache_dir: Path) -> list[tuple[str, _Clip]]:
    """Read only the tail EOCD & Central Directory from the split HF ZIP and cache the index."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "so_tad_remote_index.json"
    if index_path.is_file():
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("revision") == _REVISION:
                cached = [
                    (str(item["name"]), _Clip(*item["clip"]))
                    for item in raw.get("entries", [])
                ]
                if cached:
                    return cached
        except (OSError, ValueError, KeyError, TypeError):
            pass

    tail_len = min(65_557, _LAST_SIZE)
    tail_offset = _LAST_SIZE - tail_len
    tail = _read_span(_LAST_PART, tail_offset, tail_len)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or eocd_pos + 22 > len(tail):
        raise ValueError("Could not locate ZIP End of Central Directory in SO-TAD archive.")

    _sig, _disk_num, cd_disk, _disk_entries, _total_entries, cd_size, cd_offset, _comment_len = (
        struct.unpack_from("<4sHHHHIIH", tail, eocd_pos)
    )
    if cd_disk == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc_pos < 0 or loc_pos + 20 > eocd_pos:
            raise ValueError("Missing ZIP64 EOCD Locator in SO-TAD archive.")
        _lsig, z64_disk, z64_offset, _total_disks = struct.unpack_from("<4sIQI", tail, loc_pos)
        z64 = _read_span(z64_disk, z64_offset, 56)
        if len(z64) < 56 or z64[:4] != b"PK\x06\x06":
            raise ValueError("Invalid ZIP64 EOCD record in SO-TAD archive.")
        _, _, _, _, _, cd_disk, _, _, cd_size, cd_offset = struct.unpack_from("<4sQHHIIQQQQ", z64, 0)

    cd_bytes = _read_span(int(cd_disk), int(cd_offset), int(cd_size))
    parsed = [(name, clip) for name, clip, _ in _parse_zip_central_directory_entries(cd_bytes)]
    if not parsed:
        raise ValueError("No eligible SO-TAD train MP4 entries found in Central Directory.")

    try:
        index_path.write_text(
            json.dumps(
                {
                    "revision": _REVISION,
                    "entries": [{"name": name, "clip": list(clip)} for name, clip in parsed],
                }
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return parsed


def prepare_so_tad_train_samples(
    cache_dir: str | Path,
    source: str | Path | None = None,
    *,
    max_pos: int = 180,
    max_neg: int = 240,
    max_clip_bytes: int = 18_000_000,
    seed: int = 42,
    max_workers: int = 4,
) -> list[tuple[str, Path, int]]:
    """
    Load a bounded, leak-free SO-TAD training subset (strictly excluding the 30 held-out test IDs).
    - If `source` is an existing local directory, scans MP4s locally.
    - Otherwise fetches only the ZIP Central Directory + selected clips from HuggingFace via HTTP Range requests.
    """
    cache = Path(cache_dir)
    rng = random.Random(seed)

    if source is not None and str(source).strip():
        src_root = Path(source)
        if not src_root.is_dir():
            raise FileNotFoundError(f"SO_TAD_TRAIN_OVERRIDE directory not found: {src_root}")
        pos_local: list[Path] = []
        neg_local: list[Path] = []
        for mp4 in sorted(src_root.rglob("*.mp4")):
            rel = str(mp4.relative_to(src_root))
            inferred = _infer_so_tad_train_entry(rel)
            if inferred is not None:
                _, lbl = inferred
            else:
                parts_l = [p.lower() for p in mp4.relative_to(src_root).parts[:-1]]
                if "test" in parts_l:
                    continue
                if mp4.stem.isdigit() and int(mp4.stem) in SO_TAD_EXCLUDED_TRAIN_IDS:
                    continue
                if any(k in parts_l for k in ("normal", "non_accident", "negative")):
                    lbl = 0
                elif any(k in parts_l for k in ("accident", "crash", "positive")):
                    lbl = 1
                else:
                    continue
            (pos_local if lbl == 1 else neg_local).append(mp4)
        rng.shuffle(pos_local)
        rng.shuffle(neg_local)
        chosen = [("video", p, 1) for p in pos_local[:max_pos]] + [("video", p, 0) for p in neg_local[:max_neg]]
        rng.shuffle(chosen)
        return chosen

    indexed = _fetch_remote_so_tad_index(cache)
    pos_all = [clip for _, clip in indexed if clip.label == 1]
    neg_all = [clip for _, clip in indexed if clip.label == 0]

    def _select_class(pool: list[_Clip], limit: int) -> list[_Clip]:
        bounded = [c for c in pool if c.size <= max_clip_bytes]
        chosen_pool = bounded if len(bounded) >= min(limit, len(pool)) else list(pool)
        chosen_pool.sort(key=lambda c: c.video_id)
        rng.shuffle(chosen_pool)
        return chosen_pool[:limit]

    selected_clips = _select_class(pos_all, max_pos) + _select_class(neg_all, max_neg)
    train_root = cache / "SO-TAD_train"
    clip_paths = [
        (clip, train_root / ("accident" if clip.label else "normal") / f"{clip.video_id}.mp4")
        for clip in selected_clips
    ]
    missing = [
        (clip, path)
        for clip, path in clip_paths
        if not path.is_file() or path.stat().st_size != clip.size
    ]
    if missing:
        print(
            f"[SO-TAD Train] Downloading {len(missing)}/{len(clip_paths)} clips via HF range requests...",
            flush=True,
        )

        def _safe_fetch(item: tuple[_Clip, Path]) -> None:
            c, p = item
            try:
                _download_clip(c, p)
            except (HTTPException, OSError, ValueError, zlib.error) as exc:
                print(f"[SO-TAD Train] Skipping clip {c.video_id} ({exc})", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
            list(executor.map(_safe_fetch, missing))

    ready = [
        ("video", path, clip.label)
        for clip, path in clip_paths
        if path.is_file() and path.stat().st_size == clip.size
    ]
    rng.shuffle(ready)
    return ready
