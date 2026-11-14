"""Duplicate and near-duplicate detection.

Three distinct, complementary signals are used, per the contract's duplicate
control requirements -- each with a documented blind spot:

1. ``compute_sha256`` -- raw file-byte hash. Catches byte-identical files
   (e.g. the same file copied under a different name), but misses two files
   that decode to the same pixels through a different container/encoding
   (e.g. the same image re-saved as PNG vs JPEG, or with different metadata).
2. ``compute_pixel_hash`` -- hash of the canonical decoded RGB pixel buffer.
   Catches "same pixels, different encoding" duplicates that (1) misses, but
   does NOT catch resized, cropped, rotated, or recompressed duplicates --
   any geometric or lossy transform changes the decoded pixels and therefore
   the hash.
3. ``compute_phash`` / near-duplicate clustering -- perceptual hashing,
   catches resized/recompressed/lightly-edited near-duplicates that (1) and
   (2) miss. This is similarity, not identity: a perceptual-hash match is a
   *candidate* for human/adjudication review, never proof of duplication,
   and distinct source images that happen to look alike can collide.

None of these three signals subsumes another; duplicate control pipelines
should run all three and route near-duplicate candidates to the adjudication
log rather than auto-merging them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class DuplicateCluster:
    """A cluster of duplicate images."""
    cluster_id: str
    image_paths: List[str] = field(default_factory=list)
    sha256: str = ""


@dataclass
class NearDuplicateCluster:
    """A cluster of near-duplicate images."""
    cluster_id: str
    image_paths: List[str] = field(default_factory=list)
    phash: str = ""


class DuplicateDetector:
    """Detects exact and near-duplicate images."""

    def __init__(self, phash_threshold: int = 10) -> None:
        """
        Args:
            phash_threshold: Hamming distance threshold for near-duplicates.
        """
        self.phash_threshold = phash_threshold
        self.exact_duplicates: Dict[str, List[str]] = {}
        self.pixel_duplicates: Dict[str, List[str]] = {}
        self.near_duplicates: Dict[str, List[str]] = {}

    def compute_sha256(self, filepath: Path) -> str:
        """Compute SHA256 hash of a file's raw bytes.

        Catches byte-identical files only; see module docstring for what
        this signal does and does not catch.
        """
        return hashlib.sha256(filepath.read_bytes()).hexdigest()

    def compute_pixel_hash(self, filepath: Path) -> Optional[str]:
        """Compute a hash of the canonical decoded RGB pixel buffer.

        Unlike ``compute_sha256`` (raw file bytes), this decodes the image
        and hashes the resulting pixel data, so two files that are
        byte-different but decode to identical pixels (e.g. the same image
        re-saved as PNG vs JPEG, or with different embedded metadata) hash
        identically. Returns None if the file cannot be decoded as an image.

        Does not catch resized/cropped/rotated/recompressed duplicates --
        any transform that changes the decoded pixels changes this hash.
        """
        try:
            from PIL import Image
            with Image.open(filepath) as img:
                rgb = img.convert("RGB")
                return hashlib.sha256(rgb.tobytes()).hexdigest()
        except Exception:
            return None

    def find_pixel_duplicates(self, image_paths: List[Path]) -> Dict[str, List[str]]:
        """Find duplicates by canonical decoded-pixel hash (see compute_pixel_hash)."""
        hash_to_paths: Dict[str, List[str]] = {}
        for img_path in image_paths:
            if not img_path.exists():
                continue
            pixel_hash = self.compute_pixel_hash(img_path)
            if pixel_hash is None:
                continue
            hash_to_paths.setdefault(pixel_hash, []).append(str(img_path))
        self.pixel_duplicates = {
            h: paths for h, paths in hash_to_paths.items() if len(paths) > 1
        }
        return self.pixel_duplicates

    def compute_phash(self, filepath: Path) -> Optional[str]:
        """Compute perceptual hash of an image."""
        try:
            import imagehash
            from PIL import Image
            img = Image.open(filepath)
            return str(imagehash.phash(img))
        except Exception:
            return None

    def hamming_distance(self, hash1: str, hash2: str) -> int:
        """Compute Hamming distance between two hashes."""
        if len(hash1) != len(hash2):
            return float("inf")
        return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))

    def find_exact_duplicates(self, image_paths: List[Path]) -> Dict[str, List[str]]:
        """Find exact duplicate images using SHA256."""
        hash_to_paths: Dict[str, List[str]] = {}

        for img_path in image_paths:
            if not img_path.exists():
                continue
            file_hash = self.compute_sha256(img_path)
            if file_hash not in hash_to_paths:
                hash_to_paths[file_hash] = []
            hash_to_paths[file_hash].append(str(img_path))

        # Filter to only duplicates (more than one file with same hash)
        self.exact_duplicates = {
            h: paths for h, paths in hash_to_paths.items() if len(paths) > 1
        }
        return self.exact_duplicates

    def find_near_duplicates(self, image_paths: List[Path]) -> Dict[str, List[str]]:
        """Find near-duplicate images using perceptual hashing."""
        # Compute phashes
        phashes: Dict[str, str] = {}
        for img_path in image_paths:
            if not img_path.exists():
                continue
            phash = self.compute_phash(img_path)
            if phash:
                phashes[str(img_path)] = phash

        # Group by similar phash
        clusters: Dict[str, List[str]] = {}
        processed: Set[str] = set()

        for path1, hash1 in phashes.items():
            if path1 in processed:
                continue
            cluster = [path1]
            processed.add(path1)
            for path2, hash2 in phashes.items():
                if path2 in processed:
                    continue
                if self.hamming_distance(hash1, hash2) <= self.phash_threshold:
                    cluster.append(path2)
                    processed.add(path2)
            if len(cluster) > 1:
                cluster_id = f"near_dup_{len(clusters)}"
                clusters[cluster_id] = cluster

        self.near_duplicates = clusters
        return self.near_duplicates

    def assign_duplicate_clusters(self, image_paths: List[Path]) -> Dict[str, str]:
        """Assign duplicate cluster IDs to images.

        Precedence: exact (file-byte) duplicates, then pixel-identical
        duplicates (same decoded pixels, different encoding), then
        perceptual near-duplicates. Each image gets at most one
        ``duplicate_cluster_id`` -- the strongest signal available for it.
        """
        cluster_assignments: Dict[str, str] = {}

        # Exact duplicates (strongest signal: identical bytes)
        for hash_val, paths in self.exact_duplicates.items():
            cluster_id = f"exact_dup_{hash_val[:16]}"
            for path in paths:
                cluster_assignments[path] = cluster_id

        # Pixel-identical duplicates (same decoded pixels, different bytes)
        for hash_val, paths in self.pixel_duplicates.items():
            cluster_id = f"pixel_dup_{hash_val[:16]}"
            for path in paths:
                if path not in cluster_assignments:
                    cluster_assignments[path] = cluster_id

        # Near duplicates (weakest signal: perceptual similarity candidate)
        for cluster_id, paths in self.near_duplicates.items():
            for path in paths:
                if path not in cluster_assignments:
                    cluster_assignments[path] = cluster_id

        return cluster_assignments

    def scan_directory(self, directory: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """Scan a directory for duplicates (exact, pixel-identical, and near)."""
        image_paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif", "*.bmp", "*.gif"]:
            image_paths.extend(directory.rglob(ext))

        self.find_exact_duplicates(image_paths)
        self.find_pixel_duplicates(image_paths)
        self.find_near_duplicates(image_paths)

        return self.exact_duplicates, self.near_duplicates

    def get_summary(self) -> Dict[str, int]:
        """Get summary of duplicate detection."""
        return {
            "exact_duplicate_clusters": len(self.exact_duplicates),
            "exact_duplicate_images": sum(len(paths) for paths in self.exact_duplicates.values()),
            "pixel_duplicate_clusters": len(self.pixel_duplicates),
            "pixel_duplicate_images": sum(len(paths) for paths in self.pixel_duplicates.values()),
            "near_duplicate_clusters": len(self.near_duplicates),
            "near_duplicate_images": sum(len(paths) for paths in self.near_duplicates.values()),
        }
