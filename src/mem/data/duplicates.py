"""Duplicate and near-duplicate detection.

Uses SHA256 for exact duplicates and perceptual hashing for near-duplicates.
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
        self.near_duplicates: Dict[str, List[str]] = {}

    def compute_sha256(self, filepath: Path) -> str:
        """Compute SHA256 hash of a file."""
        return hashlib.sha256(filepath.read_bytes()).hexdigest()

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
        """Assign duplicate cluster IDs to images."""
        cluster_assignments: Dict[str, str] = {}

        # Exact duplicates
        for hash_val, paths in self.exact_duplicates.items():
            cluster_id = f"exact_dup_{hash_val[:16]}"
            for path in paths:
                cluster_assignments[path] = cluster_id

        # Near duplicates
        for cluster_id, paths in self.near_duplicates.items():
            for path in paths:
                if path not in cluster_assignments:
                    cluster_assignments[path] = cluster_id

        return cluster_assignments

    def scan_directory(self, directory: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """Scan a directory for duplicates."""
        image_paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tiff", "*.tif", "*.bmp", "*.gif"]:
            image_paths.extend(directory.rglob(ext))

        self.find_exact_duplicates(image_paths)
        self.find_near_duplicates(image_paths)

        return self.exact_duplicates, self.near_duplicates

    def get_summary(self) -> Dict[str, int]:
        """Get summary of duplicate detection."""
        return {
            "exact_duplicate_clusters": len(self.exact_duplicates),
            "exact_duplicate_images": sum(len(paths) for paths in self.exact_duplicates.values()),
            "near_duplicate_clusters": len(self.near_duplicates),
            "near_duplicate_images": sum(len(paths) for paths in self.near_duplicates.values()),
        }
