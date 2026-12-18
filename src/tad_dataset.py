"""Download and read the official UnicomAI TADBench surveillance videos."""

from __future__ import annotations

import random
import sys
import tempfile
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

TAD_DRIVE_ID = "14GNlNcWLzN-sbzvmrMuSbAg_rZZ5yd26"
TAD_DOWNLOAD_URL = f"https://drive.google.com/file/d/{TAD_DRIVE_ID}/view"
TAD_DIRECT_URL = f"https://drive.usercontent.google.com/download?id={TAD_DRIVE_ID}&export=download&confirm=t"
TAD_RELEASE_PAGE = "https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench#tad-dataset"
TAD_DIRECTORY = "TAD-benchmark"


def _dataset_root(path: Path) -> Path:
    for candidate in (path, path / TAD_DIRECTORY):
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    raise ValueError(f"TADBench needs train/ and test/ under {path} or {path / TAD_DIRECTORY}")


def _try_colab_authenticated_drive_download(file_id: str, partial: Path) -> bool:
    """On Google Colab, stream the Drive archive using authenticated Drive API v3 to bypass anonymous limits."""
    if "google.colab" not in sys.modules:
        return False
    try:
        import google.auth  # type: ignore
        import google.auth.transport.requests  # type: ignore
        import requests  # type: ignore
        from google.colab import auth as colab_auth  # type: ignore

        print("[TADBench] Anonymous Drive limit hit; authenticating via Colab Drive API v3...", flush=True)
        colab_auth.authenticate_user()
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.readonly"])
        creds.refresh(google.auth.transport.requests.Request())
        url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&acknowledgeAbuse=true"
        with requests.get(url, headers={"Authorization": f"Bearer {creds.token}"}, stream=True, timeout=60) as resp:
            if resp.status_code != 200:
                return False
            downloaded = 0
            next_progress = 256 * 1024 * 1024
            with partial.open("wb") as output:
                for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                    if not chunk:
                        continue
                    output.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_progress:
                        print(f"TADBench Drive API download: {downloaded / 1e9:.2f} GB", flush=True)
                        next_progress += 256 * 1024 * 1024
        return zipfile.is_zipfile(partial)
    except Exception:
        return False


def _download_tad_archive(archive: Path) -> None:
    print(f"Downloading official TADBench ZIP (~4.5 GB): {TAD_DOWNLOAD_URL}", flush=True)
    with tempfile.TemporaryDirectory(prefix="tad-download-", dir=archive.parent) as temporary:
        partial = Path(temporary) / archive.name
        try:
            with urlopen(TAD_DIRECT_URL, timeout=60) as response, partial.open("wb") as output:
                signature = response.read(4)
                if signature != b"PK\x03\x04":
                    raise ValueError("Google Drive returned a page instead of the ZIP (possibly a download limit).")
                output.write(signature)
                total_bytes = int(response.headers.get("Content-Length") or 0)
                downloaded = len(signature)
                next_progress = 256 * 1024 * 1024
                while chunk := response.read(4 * 1024 * 1024):
                    output.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_progress:
                        print(f"TADBench download: {downloaded / 1e9:.2f} GB", flush=True)
                        next_progress += 256 * 1024 * 1024
            if (total_bytes and downloaded != total_bytes) or not zipfile.is_zipfile(partial):
                raise ValueError("The TADBench ZIP download was incomplete.")
        except (HTTPException, OSError, ValueError):
            if not _try_colab_authenticated_drive_download(TAD_DRIVE_ID, partial):
                raise
        partial.replace(archive)


def prepare_tad_dataset(cache_dir: str | Path, source: str | Path | None = None) -> Path:
    """Use an extracted directory, a local ZIP, or the official Drive release."""
    cache = Path(cache_dir)
    if source is not None and Path(source).is_dir():
        return _dataset_root(Path(source))

    target = cache / TAD_DIRECTORY
    if target.exists():
        return _dataset_root(target)
    archive = Path(source) if source is not None else cache / f"{TAD_DIRECTORY}.zip"
    if source is not None and not archive.is_file():
        raise FileNotFoundError(
            f"TADBench ZIP not found: {archive}. Check that Google Drive is mounted if using MyDrive, "
            "and set DATASET_OVERRIDE to an existing ZIP or extracted folder."
        )

    cache.mkdir(parents=True, exist_ok=True)
    if source is None and not zipfile.is_zipfile(archive):
        try:
            _download_tad_archive(archive)
        except (HTTPException, OSError, ValueError) as exc:
            raise RuntimeError(
                f"TADBench download failed: {exc} Get the ZIP from an official mirror at {TAD_RELEASE_PAGE}; "
                "then set DATASET_OVERRIDE to the ZIP or extracted folder."
            ) from exc
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Cannot open TADBench ZIP: {archive}. Official source: {TAD_DOWNLOAD_URL}")

    # Publish only a complete extraction so an interrupted notebook can retry.
    print(f"Extracting TADBench from {archive} to {target}", flush=True)
    with tempfile.TemporaryDirectory(prefix="tad-extract-", dir=cache) as temporary:
        staging = Path(temporary) / "contents"
        with zipfile.ZipFile(archive) as files:
            files.extractall(staging)
        extracted = _dataset_root(staging)
        for split in ("train", "test"):
            _videos_by_label(extracted, split)
        extracted.rename(target)
    return target


def _videos_by_label(root: Path, split: str) -> dict[int, list[Path]]:
    groups: dict[int, list[Path]] = {0: [], 1: []}
    for path in sorted((root / split).glob("*/*")):
        if path.suffix.lower() != ".mp4" or not path.is_file():
            continue
        category = path.parent.name.casefold()
        if category == "normal":
            groups[0].append(path)
        elif category == "accident" or category.startswith("accident_"):
            groups[1].append(path)
    if not groups[0] or not groups[1]:
        raise ValueError(f"TADBench {root / split} must contain MP4s in normal/ and accident*/")
    return groups


def discover_tad_splits(dataset_root: str | Path, seed: int = 42) -> dict[str, list[tuple[str, Path, int]]]:
    """Keep the official test split; carve out stratified validation from train."""
    root = _dataset_root(Path(dataset_root))
    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for label, videos in _videos_by_label(root, "train").items():
        if len(videos) < 2:
            raise ValueError("TADBench train needs at least 2 clips per class for validation.")
        rng.shuffle(videos)
        n_val = max(1, round(len(videos) * 0.15))
        splits["val"].extend(("video", path, label) for path in videos[:n_val])
        splits["train"].extend(("video", path, label) for path in videos[n_val:])
    for label, videos in _videos_by_label(root, "test").items():
        splits["test"].extend(("video", path, label) for path in videos)
    for name in ("train", "val"):
        rng.shuffle(splits[name])
    return splits
