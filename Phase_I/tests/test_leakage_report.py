"""
Unit tests for perceptual hash leakage report verification.
Asserts that the original raw split had severe cross-split leakage (before > 0),
and that the cluster-based partition achieves zero leakage (after == 0) at Hamming distance <= 4.
"""

import json
from pathlib import Path
import pytest


@pytest.fixture
def leakage_report():
    report_path = Path("Phase_I/results/leakage_report.json")
    assert report_path.exists(), f"Leakage report not found at {report_path}"
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_leakage_report_structure(leakage_report):
    assert "parameters" in leakage_report
    assert "before_original_split" in leakage_report
    assert "after_cluster_split" in leakage_report
    assert leakage_report["parameters"]["total_images"] == 21527


def test_before_original_split_has_leakage(leakage_report):
    before = leakage_report["before_original_split"]
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]

    for s1, s2 in pairs:
        key = f"{s1}_vs_{s2}"
        assert key in before, f"Missing pair {key} in before_original_split"
        pair_data = before[key]

        # Exact duplicate leakage (Hamming 0)
        h0 = pair_data["hamming_0"]
        assert h0["unique_hashes_shared"] > 0, f"{key} before hamming 0 unique hashes should be > 0"
        assert h0["total_images_affected"] > 0, f"{key} before hamming 0 affected images should be > 0"

        # Near duplicate leakage (Hamming <= 4)
        h4 = pair_data["hamming_le_4"]
        assert h4[f"unique_hashes_{s1}_with_match"] > 0
        assert h4[f"unique_hashes_{s2}_with_match"] > 0
        assert h4["total_images_affected"] > 0
        assert h4["total_cross_split_pairs_le_4"] > 0

    # Specifically verify the raw train vs test 753 exact hashes leakage
    assert before["train_vs_test"]["hamming_0"]["unique_hashes_shared"] == 753
    assert before["train_vs_test"]["hamming_0"]["images_in_test"] == 1185
    assert before["train_vs_test"]["hamming_le_4"]["total_cross_split_pairs_le_4"] == 11941


def test_after_cluster_split_has_zero_leakage(leakage_report):
    after = leakage_report["after_cluster_split"]
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]

    for s1, s2 in pairs:
        key = f"{s1}_vs_{s2}"
        assert key in after, f"Missing pair {key} in after_cluster_split"
        pair_data = after[key]

        # Exact duplicate leakage must be exactly 0
        h0 = pair_data["hamming_0"]
        assert h0["unique_hashes_shared"] == 0, f"{key} after hamming 0 should be 0"
        assert h0["total_images_affected"] == 0

        # Near duplicate leakage must be exactly 0
        h4 = pair_data["hamming_le_4"]
        assert h4[f"unique_hashes_{s1}_with_match"] == 0
        assert h4[f"unique_hashes_{s2}_with_match"] == 0
        assert h4["total_images_affected"] == 0
        assert h4["total_cross_split_pairs_le_4"] == 0

