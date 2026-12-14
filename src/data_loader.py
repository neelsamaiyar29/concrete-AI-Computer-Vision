"""Dataset inspection, integrity checks, and reproducible split creation."""
from __future__ import annotations
import hashlib
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, UnidentifiedImageError

CLASSES = ("no_crack", "crack")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def inspect_dataset(root: Path) -> Dict:
    """Inspect root/class folders and report corrupt files and byte-identical duplicates."""
    root = Path(root)
    counts, corrupt, dimensions, formats, hashes = {}, [], {}, {}, {}
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}. See data/README.md.")
    for label in CLASSES:
        folder = root / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected class directory {folder}. Required layout: <root>/no_crack and <root>/crack.")
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
        counts[label] = len(files)
        for path in files:
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    dimensions[str(im.size)] = dimensions.get(str(im.size), 0) + 1
                    formats[im.format or "unknown"] = formats.get(im.format or "unknown", 0) + 1
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                hashes.setdefault(digest, []).append(str(path))
            except (OSError, UnidentifiedImageError, ValueError):
                corrupt.append(str(path))
    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    return {"counts": counts, "total": sum(counts.values()), "corrupt": corrupt,
            "dimensions": dimensions, "formats": formats, "duplicates": duplicates}


def split_files(root: Path, output: Path, seed: int = 42,
                ratios: Tuple[float, float, float] = (.70, .15, .15)) -> Dict[str, Dict[str, int]]:
    """Make deterministic stratified copies. Exact duplicates stay in one split."""
    if abs(sum(ratios) - 1) > 1e-8 or min(ratios) <= 0:
        raise ValueError("Split ratios must be positive and sum to 1.")
    report = inspect_dataset(root)
    if report["corrupt"]:
        raise ValueError(f"Remove or replace {len(report['corrupt'])} corrupt image(s) before splitting.")
    rng = random.Random(seed)
    groups: Dict[str, List[Path]] = {}
    for label in CLASSES:
        for p in sorted((Path(root) / label).rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                groups.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(p)
    by_class = {c: [] for c in CLASSES}
    # Identical content crossing labels is ambiguous and cannot be safely stratified.
    for files in groups.values():
        labels = {p.parent.name for p in files}
        if len(labels) != 1 or next(iter(labels)) not in by_class:
            raise ValueError(f"Duplicate image content occurs across class labels: {files}")
        by_class[next(iter(labels))].append(files)
    names = ("train", "val", "test")
    counts = {s: {c: 0 for c in CLASSES} for s in names}
    for label, buckets in by_class.items():
        rng.shuffle(buckets)
        n = len(buckets)
        n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
        assignments = (buckets[:n_train], buckets[n_train:n_train+n_val], buckets[n_train+n_val:])
        for split, groups_for_split in zip(names, assignments):
            for group in groups_for_split:
                for source in group:
                    destination = Path(output) / split / label / source.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source.read_bytes())
                    counts[split][label] += 1
    return counts
