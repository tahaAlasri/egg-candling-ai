#!/usr/bin/env python3
"""Download Egg Candling datasets from Kaggle and Roboflow.

Authentication:
    Kaggle (new Kaggle API token system):
        1. `KAGGLE_API_TOKEN` environment variable (or loaded from local `.env`)
        2. `~/.kaggle/access_token` file
        3. Legacy fallback: `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` + `KAGGLE_KEY`
    Roboflow:
        1. `ROBOFLOW_API_KEY` environment variable (or loaded from local `.env`)

Usage:
    python scripts/download_datasets.py
    python scripts/download_datasets.py --max-datasets 5 --max-size-mb 1500
    python scripts/download_datasets.py --datasets owner/slug1 owner/slug2
    python scripts/download_datasets.py --skip-kaggle   # Download Roboflow only
    python scripts/download_datasets.py --skip-roboflow # Download Kaggle only
    python scripts/download_datasets.py --skip-roboflow --include-not-egg
    python scripts/download_datasets.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional if env var already exported
    load_dotenv = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("download_datasets")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

DEFAULT_ROBOFLOW_WORKSPACE = "egg-candling"
DEFAULT_ROBOFLOW_PROJECT = "egg-candling-fpmer"
DEFAULT_ROBOFLOW_VERSION = 1
DEFAULT_ROBOFLOW_FORMAT = "yolov11"

DEFAULT_SEARCH_QUERIES: tuple[str, ...] = (
    "egg candling",
    "fertile infertile egg",
    "chicken egg fertility",
    "fertile chicken egg",
    "egg candling dead embryo",
    "chicken egg blood ring",
    "dead embryo egg",
    "egg embryo mortality",
)

# Small/medium public general-object & scene Kaggle datasets used for `--include-not-egg`
DEFAULT_NOT_EGG_DATASETS: tuple[str, ...] = (
    "imbikramsaha/caltech-101",
    "prasunroy/natural-images",
    "puneet6060/intel-image-classification",
)
DEFAULT_NOT_EGG_COUNT = 800
NOT_EGG_SUBDIR = Path("not_egg_dataset") / "not_egg"
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
NOT_EGG_EXCLUDED_PATTERN = re.compile(
    r"(?:^|[^a-z0-9])(egg|eggs|telur|candl[a-z]*|embryo[a-z]*)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)

# Known relevant public datasets used as optional seeds (verified gracefully at runtime)
CURATED_SEED_DATASETS: tuple[str, ...] = (
    "wahyuadin/dataset-of-fertile-and-infertile-chicken-eggs",
)

POSITIVE_KEYWORDS: tuple[str, ...] = (
    "candling",
    "candled",
    "fertile",
    "infertile",
    "fertility",
    "fertilized",
    "embryo",
    "blood",
    "dead",
    "alive",
    "quitter",
    "viable",
    "telur",
    "hatching",
    "incubat",
    "egg",
)

NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "human",
    "ivf",
    "blastocyst",
    "cleavage",
    "fish",
    "mosquito",
    "insect",
    "parasite",
    "worm",
    "turtle",
    "frog",
    "eeg",
    "price",
    "sales",
    "market",
    "production",
    "nutrition",
    "recipe",
    "food",
    "easter",
    "stock",
    "forecast",
    "tabular",
    "csv",
)


@dataclass
class DatasetCandidate:
    ref: str
    title: str
    size_mb: float
    votes: int
    downloads: int
    score: float
    source_query: str


def load_local_env() -> None:
    """Load variables from project `.env` file if python-dotenv is installed."""
    env_file = PROJECT_ROOT / ".env"
    if load_dotenv is not None and env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)


def setup_kaggle_auth() -> str:
    """Resolve Kaggle credentials securely without ever printing token contents.

    Returns a short description of which authentication source was detected.
    """
    load_local_env()

    # 1. Primary: KAGGLE_API_TOKEN environment variable (new Kaggle token system)
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if token:
        if "your_kaggle_api_token" in token.lower():
            raise RuntimeError(
                "KAGGLE_API_TOKEN still contains the placeholder value from .env.example. "
                "Please replace it with your real Kaggle API token."
            )
        return "environment variable KAGGLE_API_TOKEN"

    # 2. Secondary: ~/.kaggle/access_token (new Kaggle token file)
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    access_token_file = config_dir / "access_token"
    if access_token_file.is_file():
        file_token = access_token_file.read_text(encoding="utf-8").strip()
        if file_token:
            os.environ["KAGGLE_API_TOKEN"] = file_token
            return f"token file {access_token_file}"

    # 3. Legacy fallback: kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "legacy environment variables (KAGGLE_USERNAME/KAGGLE_KEY)"

    legacy_json = config_dir / "kaggle.json"
    if legacy_json.is_file():
        return f"legacy credentials file {legacy_json}"

    raise RuntimeError(
        "Kaggle authentication not found!\n"
        "Please configure your Kaggle API token using ONE of these secure methods:\n"
        "  1. Set environment variable:  export KAGGLE_API_TOKEN='KGAT_...'\n"
        "  2. Copy .env.example to .env and set KAGGLE_API_TOKEN inside .env\n"
        "  3. Save your token in:        ~/.kaggle/access_token (chmod 600)\n"
        "  4. In Google Colab:           Add secret 'KAGGLE_API_TOKEN' in Colab Secrets"
    )


def setup_roboflow_auth() -> str:
    """Resolve Roboflow API key securely from environment without ever printing it."""
    load_local_env()

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY not found! Set it via:\n"
            "  1. Environment variable: export ROBOFLOW_API_KEY='...'\n"
            "  2. Local `.env` file (copied from .env.example)\n"
            "  3. Google Colab Secrets ('ROBOFLOW_API_KEY') or getpass prompt"
        )
    if api_key.lower() in {"api_key", "your_roboflow_api_key_here"} or "your_roboflow_api_key" in api_key.lower():
        raise RuntimeError(
            "ROBOFLOW_API_KEY still contains a placeholder value. "
            "Please replace it with your real Roboflow API key."
        )
    return api_key


def parse_size_to_mb(size_value: str) -> float:
    """Convert Kaggle CLI size strings (e.g., '124MB', '1.2GB', '512KB', bytes) to MB."""
    if not size_value:
        return 0.0
    text = str(size_value).strip().upper()
    if text.isdigit():
        return int(text) / (1024 * 1024)

    match = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?B?)$", text)
    if not match:
        return 0.0

    number = float(match.group(1))
    unit = match.group(2)
    multipliers = {
        "B": 1 / (1024 * 1024),
        "KB": 1 / 1024,
        "K": 1 / 1024,
        "MB": 1.0,
        "M": 1.0,
        "GB": 1024.0,
        "G": 1024.0,
        "TB": 1024.0 * 1024.0,
        "T": 1024.0 * 1024.0,
        "": 1 / (1024 * 1024),
    }
    return number * multipliers.get(unit, 0.0)


def safe_int(value: Optional[str]) -> int:
    try:
        return int(float(str(value or "0").strip()))
    except ValueError:
        return 0


def score_candidate(ref: str, title: str, votes: int, downloads: int) -> float:
    """Compute a relevance score for an egg-candling dataset candidate."""
    haystack = f"{ref} {title}".lower()

    for neg in NEGATIVE_KEYWORDS:
        if re.search(rf"\b{re.escape(neg)}", haystack):
            return -1.0

    # Must mention egg/telur AND at least one candling/fertility/embryo/mortality concept
    has_egg = any(word in haystack for word in ("egg", "telur", "poultry", "chicken"))
    has_explicit_egg = "egg" in haystack or "telur" in haystack
    has_blood_ring = any(
        phrase in haystack for phrase in ("blood ring", "bloodring", "blood-ring", "blood_ring")
    )
    has_domain = (
        any(
            word in haystack
            for word in (
                "candl",
                "fertil",
                "infertil",
                "embryo",
                "hatch",
                "incubat",
                "quitter",
                "viable",
                "unviable",
            )
        )
        or has_blood_ring
        or (
            has_explicit_egg
            and any(word in haystack for word in ("dead", "alive", "rotten", "blood", "mortal"))
        )
    )
    if not (has_egg and has_domain):
        return -1.0

    score = 0.0
    if "candl" in haystack:
        score += 40.0
    if "infertil" in haystack:
        score += 30.0
    if has_blood_ring:
        score += 25.0
    if "fertil" in haystack:
        score += 20.0
    if "dead" in haystack:
        score += 20.0
    if "chicken" in haystack or "poultry" in haystack:
        score += 15.0
    if "alive" in haystack:
        score += 15.0
    if "embryo" in haystack:
        score += 10.0

    # Add modest popularity boost without overpowering relevance
    score += min(votes, 100) * 0.2
    score += min(downloads, 5000) * 0.002
    return round(score, 2)


def run_kaggle_search(query: str, page_size: int = 20) -> List[dict]:
    """Query Kaggle datasets using the `kaggle` CLI and return parsed CSV rows."""
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        raise FileNotFoundError(
            "`kaggle` CLI was not found on PATH. Install it via: pip install -U kaggle"
        )

    cmd = [
        kaggle_bin,
        "datasets",
        "list",
        "-s",
        query,
        "--sort-by",
        "votes",
        "--csv",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Kaggle search failed for '{query}': {err}")

    stdout = proc.stdout.strip()
    if not stdout:
        return []

    # Strip any warning lines that might precede the CSV header
    lines = [line for line in stdout.splitlines() if line.strip()]
    header_idx = 0
    for idx, line in enumerate(lines):
        if "ref," in line.lower() and "title" in line.lower():
            header_idx = idx
            break
    csv_text = "\n".join(lines[header_idx:])

    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    return rows[:page_size]


def search_kaggle_datasets(
    queries: Sequence[str],
    max_datasets: int,
    max_size_mb: float,
) -> List[DatasetCandidate]:
    """Search Kaggle across multiple queries, filter, deduplicate, and rank results."""
    candidates_by_ref: dict[str, DatasetCandidate] = {}

    for query in queries:
        logger.info("Searching Kaggle datasets for query: '%s'", query)
        try:
            rows = run_kaggle_search(query)
        except Exception as exc:
            logger.warning("Skipping query '%s' due to error: %s", query, exc)
            continue

        for row in rows:
            ref = (row.get("ref") or "").strip()
            title = (row.get("title") or "").strip()
            if not ref or "/" not in ref:
                continue

            raw_size = row.get("size") or row.get("totalBytes") or "0"
            size_mb = parse_size_to_mb(raw_size)
            if max_size_mb > 0 and size_mb > max_size_mb:
                logger.debug("Skipping %s (%.1f MB > %.1f MB limit)", ref, size_mb, max_size_mb)
                continue

            votes = safe_int(row.get("voteCount"))
            downloads = safe_int(row.get("downloadCount"))
            score = score_candidate(ref, title, votes, downloads)
            if score < 0:
                continue

            existing = candidates_by_ref.get(ref)
            if existing is None or score > existing.score:
                candidates_by_ref[ref] = DatasetCandidate(
                    ref=ref,
                    title=title,
                    size_mb=round(size_mb, 2),
                    votes=votes,
                    downloads=downloads,
                    score=score,
                    source_query=query,
                )

    ranked = sorted(
        candidates_by_ref.values(),
        key=lambda c: (c.score, c.votes, c.downloads),
        reverse=True,
    )
    return ranked[:max_datasets]


def slug_to_dirname(ref: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", ref.replace("/", "__")).strip("_")


def copy_tree_contents(src: Path, dst: Path) -> None:
    """Copy downloaded dataset contents from kagglehub cache to target directory."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def download_via_kagglehub(ref: str, target_dir: Path) -> Path:
    """Download a dataset using `kagglehub` and copy it into `target_dir`."""
    import kagglehub  # Lazy import so --help works even before installation

    logger.info("Downloading '%s' via kagglehub...", ref)
    cached_path = Path(kagglehub.dataset_download(ref))
    copy_tree_contents(cached_path, target_dir)
    return target_dir


def download_via_cli(ref: str, target_dir: Path) -> Path:
    """Download and unzip a dataset directly via `kaggle` CLI."""
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        raise FileNotFoundError("`kaggle` CLI not found on PATH.")

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading '%s' via kaggle CLI...", ref)
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        ref,
        "-p",
        str(target_dir),
        "--unzip",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"kaggle CLI download failed for '{ref}': {err}")
    return target_dir


def count_files(directory: Path) -> int:
    return sum(1 for p in directory.rglob("*") if p.is_file())


def is_valid_not_egg_image(file_path: Path, source_root: Path) -> bool:
    """Return True if `file_path` is a non-empty image unrelated to eggs."""
    if (
        not file_path.is_file()
        or file_path.suffix.lower() not in IMAGE_EXTENSIONS
        or "__MACOSX" in file_path.parts
        or file_path.name.startswith("._")
    ):
        return False
    try:
        if file_path.stat().st_size <= 0:
            return False
        rel_str = str(file_path.relative_to(source_root))
    except (OSError, ValueError):
        return False
    if NOT_EGG_EXCLUDED_PATTERN.search(rel_str):
        return False
    return True


def is_readable_image(file_path: Path) -> bool:
    """Quickly verify image readability when Pillow is available."""
    try:
        from PIL import Image
    except ImportError:
        return True
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def sample_diverse_images(
    source_root: Path,
    target_count: int,
    seed: int = 42,
) -> tuple[List[Path], int]:
    """Stratified round-robin random sampling of images across subdirectories.

    Returns `(sampled_paths, total_categories_used)`.
    """
    by_category: dict[str, List[Path]] = defaultdict(list)
    for path in sorted(source_root.rglob("*")):
        if is_valid_not_egg_image(path, source_root):
            rel_parent = str(path.parent.relative_to(source_root))
            by_category[rel_parent].append(path)

    if not by_category:
        return [], 0

    rng = random.Random(seed)
    categories = sorted(by_category.keys())
    rng.shuffle(categories)

    queues: List[tuple[str, List[Path]]] = []
    for cat in categories:
        files = list(by_category[cat])
        rng.shuffle(files)
        queues.append((cat, files))

    selected: List[Path] = []
    used_categories: set[str] = set()
    indices = [0] * len(queues)

    while len(selected) < target_count:
        progressed = False
        for q_idx, (cat, files) in enumerate(queues):
            if len(selected) >= target_count:
                break
            while indices[q_idx] < len(files):
                candidate = files[indices[q_idx]]
                indices[q_idx] += 1
                if is_readable_image(candidate):
                    selected.append(candidate)
                    used_categories.add(cat)
                    progressed = True
                    break
        if not progressed:
            break

    return selected, len(used_categories)


def _extract_not_egg_from_source(
    source_root: Path,
    target_dir: Path,
    target_count: int,
    seed: int,
) -> tuple[int, int]:
    """Sample up to `target_count` diverse images from `source_root` into `target_dir`."""
    sampled, categories_used = sample_diverse_images(
        source_root=source_root,
        target_count=target_count,
        seed=seed,
    )
    if not sampled:
        return 0, 0

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for idx, src in enumerate(sampled, start=1):
        rel_key = str(src.relative_to(source_root)).encode("utf-8", errors="ignore")
        short_hash = hashlib.sha1(rel_key).hexdigest()[:8]
        ext = src.suffix.lower()
        dst = target_dir / f"not_egg_{idx:04d}_{short_hash}{ext}"
        shutil.copy2(src, dst)
        copied += 1

    return copied, categories_used


def download_not_egg_dataset(
    output_dir: Path,
    candidate_refs: Sequence[str],
    target_count: int = DEFAULT_NOT_EGG_COUNT,
    method: str = "auto",
    force: bool = False,
    seed: int = 42,
) -> dict:
    """Download a small general Kaggle image dataset and extract diverse `not_egg` images."""
    target_dir = output_dir / NOT_EGG_SUBDIR
    if target_dir.exists() and not force:
        existing_images = sum(
            1
            for p in target_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 0
        )
        if existing_images > 0:
            logger.info(
                "Already prepared not_egg dataset: %s (%d images). Use --force to re-download.",
                target_dir,
                existing_images,
            )
            return {
                "ref": "not_egg_dataset",
                "source": "kaggle_not_egg",
                "status": "cached",
                "path": str(target_dir),
                "files": existing_images,
            }

    methods_to_try = ["kagglehub", "cli"] if method == "auto" else [method]
    last_error: Optional[Exception] = None

    for ref in candidate_refs:
        for current_method in methods_to_try:
            try:
                if current_method == "kagglehub":
                    import kagglehub

                    logger.info("Downloading general not_egg dataset '%s' via kagglehub...", ref)
                    cached_path = Path(kagglehub.dataset_download(ref))
                    copied, categories_used = _extract_not_egg_from_source(
                        source_root=cached_path,
                        target_dir=target_dir,
                        target_count=target_count,
                        seed=seed,
                    )
                elif current_method == "cli":
                    with tempfile.TemporaryDirectory(prefix="egg_not_egg_") as tmp_dir:
                        tmp_path = Path(tmp_dir)
                        download_via_cli(ref, tmp_path)
                        copied, categories_used = _extract_not_egg_from_source(
                            source_root=tmp_path,
                            target_dir=target_dir,
                            target_count=target_count,
                            seed=seed,
                        )
                else:
                    raise ValueError(f"Unknown download method: {current_method}")

                if copied == 0:
                    raise RuntimeError(f"No valid non-egg images found inside '{ref}'.")

                logger.info(
                    "Extracted %d diverse not_egg images (across %d categories) from '%s' -> %s",
                    copied,
                    categories_used,
                    ref,
                    target_dir,
                )
                return {
                    "ref": ref,
                    "source": "kaggle_not_egg",
                    "status": "downloaded",
                    "method": current_method,
                    "path": str(target_dir),
                    "files": copied,
                    "requested_count": target_count,
                    "categories_sampled": categories_used,
                }
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "not_egg download failed for '%s' via '%s': %s",
                    ref,
                    current_method,
                    exc,
                )

    return {
        "ref": ",".join(candidate_refs),
        "source": "kaggle_not_egg",
        "status": "failed",
        "error": str(last_error),
    }


def download_dataset(ref: str, output_dir: Path, method: str = "auto", force: bool = False) -> dict:
    """Download one Kaggle dataset into `output_dir/<safe_slug>`."""
    target_dir = output_dir / slug_to_dirname(ref)
    if target_dir.exists() and not force and count_files(target_dir) > 0:
        file_count = count_files(target_dir)
        logger.info("Already downloaded: %s (%d files). Use --force to re-download.", ref, file_count)
        return {"ref": ref, "status": "cached", "path": str(target_dir), "files": file_count}

    methods_to_try: List[str]
    if method == "auto":
        methods_to_try = ["kagglehub", "cli"]
    else:
        methods_to_try = [method]

    last_error: Optional[Exception] = None
    for current_method in methods_to_try:
        try:
            if current_method == "kagglehub":
                download_via_kagglehub(ref, target_dir)
            elif current_method == "cli":
                download_via_cli(ref, target_dir)
            else:
                raise ValueError(f"Unknown download method: {current_method}")

            file_count = count_files(target_dir)
            logger.info("Downloaded %s -> %s (%d files)", ref, target_dir, file_count)
            return {
                "ref": ref,
                "status": "downloaded",
                "method": current_method,
                "path": str(target_dir),
                "files": file_count,
            }
        except Exception as exc:
            last_error = exc
            logger.warning("Method '%s' failed for '%s': %s", current_method, ref, exc)

    return {
        "ref": ref,
        "status": "failed",
        "error": str(last_error),
    }


def download_roboflow_dataset(
    api_key: str,
    workspace: str,
    project: str,
    version: int,
    model_format: str,
    output_dir: Path,
    force: bool = False,
) -> dict:
    """Download a YOLO Detection dataset from Roboflow into `output_dir`."""
    ref = f"roboflow:{workspace}/{project}/v{version}"
    target_dir = output_dir / slug_to_dirname(f"roboflow__{workspace}__{project}_v{version}")

    if target_dir.exists() and not force and count_files(target_dir) > 0:
        file_count = count_files(target_dir)
        logger.info("Already downloaded: %s (%d files). Use --force to re-download.", ref, file_count)
        return {
            "ref": ref,
            "source": "roboflow",
            "format": model_format,
            "status": "cached",
            "path": str(target_dir),
            "files": file_count,
        }

    try:
        from roboflow import Roboflow
    except ImportError as exc:
        return {
            "ref": ref,
            "source": "roboflow",
            "format": model_format,
            "status": "failed",
            "error": f"`roboflow` package is not installed ({exc}). Run: pip install roboflow",
        }

    try:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Downloading Roboflow dataset '%s/%s' (v%d, format=%s)...",
            workspace,
            project,
            version,
            model_format,
        )
        rf = Roboflow(api_key=api_key)
        rf_project = rf.workspace(workspace).project(project)
        rf_version = rf_project.version(version)
        dataset = rf_version.download(model_format, location=str(target_dir))

        downloaded_loc = Path(getattr(dataset, "location", str(target_dir))).resolve()
        if downloaded_loc != target_dir.resolve() and downloaded_loc.is_dir():
            copy_tree_contents(downloaded_loc, target_dir)

        file_count = count_files(target_dir)
        logger.info("Downloaded %s -> %s (%d files)", ref, target_dir, file_count)
        return {
            "ref": ref,
            "source": "roboflow",
            "format": model_format,
            "status": "downloaded",
            "path": str(target_dir),
            "files": file_count,
        }
    except Exception as exc:
        logger.error("Roboflow download failed for '%s': %s", ref, exc)
        return {
            "ref": ref,
            "source": "roboflow",
            "format": model_format,
            "status": "failed",
            "error": str(exc),
        }


def merge_dataset_refs(
    explicit_refs: Iterable[str],
    searched: Sequence[DatasetCandidate],
    include_seeds: bool,
    max_datasets: int,
) -> List[str]:
    """Combine explicit, seed, and search-discovered dataset slugs without duplicates."""
    ordered: List[str] = []
    seen: set[str] = set()

    def _add(slug: str) -> None:
        cleaned = slug.strip()
        if cleaned and "/" in cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            ordered.append(cleaned)

    for ref in explicit_refs:
        _add(ref)

    if not explicit_refs:
        for cand in searched:
            _add(cand.ref)
        if include_seeds:
            for seed in CURATED_SEED_DATASETS:
                _add(seed)
        ordered = ordered[:max_datasets]

    return ordered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search and download Egg Candling datasets from Kaggle and Roboflow securely."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where raw datasets are saved (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--queries",
        nargs="+",
        default=list(DEFAULT_SEARCH_QUERIES),
        help="Search queries used to discover Egg Candling datasets on Kaggle.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help="Explicit Kaggle dataset slugs (owner/dataset-name). Skips auto-search if provided.",
    )
    parser.add_argument(
        "--max-datasets",
        type=int,
        default=5,
        help="Maximum number of datasets to download from search results (default: 5).",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=1500.0,
        help="Skip datasets larger than this size in MB (default: 1500; 0 disables limit).",
    )
    parser.add_argument(
        "--method",
        choices=["auto", "kagglehub", "cli"],
        default="auto",
        help="Kaggle download backend to use (default: auto -> tries kagglehub then kaggle CLI).",
    )
    parser.add_argument(
        "--no-seeds",
        action="store_true",
        help="Do not append curated seed datasets when auto-searching.",
    )
    parser.add_argument(
        "--skip-kaggle",
        action="store_true",
        help="Skip Kaggle dataset search and download (e.g., download Roboflow only).",
    )
    parser.add_argument(
        "--skip-roboflow",
        action="store_true",
        help="Skip Roboflow dataset download (e.g., download Kaggle only).",
    )
    parser.add_argument(
        "--include-not-egg",
        action="store_true",
        help=(
            "Download a small general Kaggle image dataset and extract diverse "
            "non-egg images into `<output-dir>/not_egg_dataset/not_egg/`."
        ),
    )
    parser.add_argument(
        "--not-egg-count",
        type=int,
        default=DEFAULT_NOT_EGG_COUNT,
        help=(
            f"Number of diverse random images to extract when --include-not-egg is set "
            f"(default: {DEFAULT_NOT_EGG_COUNT})."
        ),
    )
    parser.add_argument(
        "--not-egg-dataset",
        type=str,
        default=None,
        help=(
            "Optional Kaggle dataset slug (owner/dataset-name) for --include-not-egg "
            f"(defaults to fallback list: {', '.join(DEFAULT_NOT_EGG_DATASETS)})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling --include-not-egg images (default: 42).",
    )
    parser.add_argument(
        "--roboflow-workspace",
        type=str,
        default=DEFAULT_ROBOFLOW_WORKSPACE,
        help=f"Roboflow workspace slug (default: {DEFAULT_ROBOFLOW_WORKSPACE}).",
    )
    parser.add_argument(
        "--roboflow-project",
        type=str,
        default=DEFAULT_ROBOFLOW_PROJECT,
        help=f"Roboflow project slug (default: {DEFAULT_ROBOFLOW_PROJECT}).",
    )
    parser.add_argument(
        "--roboflow-version",
        type=int,
        default=DEFAULT_ROBOFLOW_VERSION,
        help=f"Roboflow dataset version number (default: {DEFAULT_ROBOFLOW_VERSION}).",
    )
    parser.add_argument(
        "--roboflow-format",
        type=str,
        default=DEFAULT_ROBOFLOW_FORMAT,
        help=f"Roboflow export format (default: {DEFAULT_ROBOFLOW_FORMAT}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download datasets even if target folder already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Search and display selected datasets without downloading them.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.skip_kaggle and args.skip_roboflow and not args.include_not_egg:
        logger.error(
            "Both --skip-kaggle and --skip-roboflow were set without --include-not-egg; "
            "nothing to download."
        )
        return 1

    if args.include_not_egg and args.not_egg_count <= 0:
        logger.error("--not-egg-count must be a positive integer (got %d).", args.not_egg_count)
        return 1

    kaggle_ready = False
    roboflow_api_key: Optional[str] = None
    need_kaggle_auth = (not args.skip_kaggle) or args.include_not_egg

    if need_kaggle_auth:
        try:
            auth_source = setup_kaggle_auth()
            logger.info("Kaggle authentication ready via %s.", auth_source)
            kaggle_ready = True
        except RuntimeError as exc:
            logger.warning("Kaggle disabled: %s", exc)

    if not args.skip_roboflow:
        try:
            roboflow_api_key = setup_roboflow_auth()
            logger.info("Roboflow authentication ready via environment variable ROBOFLOW_API_KEY.")
        except RuntimeError as exc:
            logger.warning("Roboflow skipped: %s", exc)

    if not kaggle_ready and roboflow_api_key is None:
        logger.error(
            "No valid Kaggle or Roboflow credentials were found. "
            "Configure KAGGLE_API_TOKEN and/or ROBOFLOW_API_KEY and try again."
        )
        return 1

    searched_candidates: List[DatasetCandidate] = []
    selected_kaggle_refs: List[str] = []

    if kaggle_ready and not args.skip_kaggle:
        if not args.datasets:
            searched_candidates = search_kaggle_datasets(
                queries=args.queries,
                max_datasets=args.max_datasets,
                max_size_mb=args.max_size_mb,
            )
            if searched_candidates:
                logger.info("Top %d Kaggle candidate datasets found:", len(searched_candidates))
                for idx, cand in enumerate(searched_candidates, start=1):
                    logger.info(
                        "  %d. %s | %.1f MB | votes=%d | score=%.1f | %s",
                        idx,
                        cand.ref,
                        cand.size_mb,
                        cand.votes,
                        cand.score,
                        cand.title,
                    )
            else:
                logger.warning(
                    "No Kaggle datasets matched search filters; falling back to curated seed list."
                )

        selected_kaggle_refs = merge_dataset_refs(
            explicit_refs=args.datasets,
            searched=searched_candidates,
            include_seeds=not args.no_seeds,
            max_datasets=args.max_datasets,
        )

    not_egg_candidates: tuple[str, ...] = (
        (args.not_egg_dataset.strip(),)
        if args.not_egg_dataset and args.not_egg_dataset.strip()
        else DEFAULT_NOT_EGG_DATASETS
    )
    will_download_not_egg = args.include_not_egg and kaggle_ready

    if not selected_kaggle_refs and roboflow_api_key is None and not will_download_not_egg:
        logger.error(
            "No datasets selected to download. Try passing --datasets owner/slug, "
            "--include-not-egg, or setting ROBOFLOW_API_KEY."
        )
        return 1

    if args.dry_run:
        logger.info("[DRY RUN] Datasets that would be downloaded:")
        for ref in selected_kaggle_refs:
            logger.info("  - [Kaggle]   %s", ref)
        if will_download_not_egg:
            logger.info(
                "  - [not_egg]  %s (~%d images -> %s)",
                " | ".join(not_egg_candidates),
                args.not_egg_count,
                args.output_dir / NOT_EGG_SUBDIR,
            )
        if roboflow_api_key is not None:
            logger.info(
                "  - [Roboflow] %s/%s (v%d, format=%s)",
                args.roboflow_workspace,
                args.roboflow_project,
                args.roboflow_version,
                args.roboflow_format,
            )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for ref in selected_kaggle_refs:
        result = download_dataset(
            ref=ref,
            output_dir=args.output_dir,
            method=args.method,
            force=args.force,
        )
        result.setdefault("source", "kaggle")
        results.append(result)

    if will_download_not_egg:
        not_egg_result = download_not_egg_dataset(
            output_dir=args.output_dir,
            candidate_refs=not_egg_candidates,
            target_count=args.not_egg_count,
            method=args.method,
            force=args.force,
            seed=args.seed,
        )
        results.append(not_egg_result)

    if roboflow_api_key is not None:
        rf_result = download_roboflow_dataset(
            api_key=roboflow_api_key,
            workspace=args.roboflow_workspace,
            project=args.roboflow_project,
            version=args.roboflow_version,
            model_format=args.roboflow_format,
            output_dir=args.output_dir,
            force=args.force,
        )
        results.append(rf_result)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(args.output_dir),
        "candidates": [asdict(c) for c in searched_candidates],
        "downloads": results,
    }
    manifest_path = args.output_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    succeeded = [r for r in results if r["status"] in ("downloaded", "cached")]
    failed = [r for r in results if r["status"] == "failed"]

    logger.info(
        "Finished: %d succeeded, %d failed. Manifest saved to %s",
        len(succeeded),
        len(failed),
        manifest_path,
    )
    if not succeeded:
        logger.error("All dataset downloads failed. Check your API tokens and internet access.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
