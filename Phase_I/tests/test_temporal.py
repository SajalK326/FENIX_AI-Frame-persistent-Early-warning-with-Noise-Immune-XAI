"""
Unit Tests for Video-Level Temporal Persistence Simulation.
Tests suppression of sporadic single-frame sensor noise and validation of sustained fire bursts.
Run via: pytest Phase_I/tests/test_temporal.py -v
"""

import numpy as np
import pytest
from Phase_I.src.eval.metrics import simulate_temporal_persistence


def test_isolated_flicker_suppression():
    """Verify that isolated 1-frame flickers produce 0 false alarm triggers."""
    # Synthetic video with sporadic single-frame flash noise
    raw_detections = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    # 3-of-5 temporal persistence filter
    filtered = simulate_temporal_persistence(raw_detections, window_size=5, trigger_threshold=3)

    assert np.all(filtered == 0), f"Isolated flickers should be suppressed, got {filtered}"


def test_two_frame_noise_suppression():
    """Verify that 2-frame glints under threshold k=3 produce 0 triggers."""
    raw_detections = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    filtered = simulate_temporal_persistence(raw_detections, window_size=5, trigger_threshold=3)

    assert np.all(filtered == 0), f"2-frame bursts should be suppressed under k=3, got {filtered}"


def test_sustained_fire_detection():
    """Verify that a genuine wildfire outbreak triggers persistent alert."""
    # Outbreak starting at index 4 and continuing for 6 frames
    raw_detections = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0])
    filtered = simulate_temporal_persistence(raw_detections, window_size=5, trigger_threshold=3)

    # Frame 4: 1 positive (sum=1 < 3) -> 0
    # Frame 5: 2 positives (sum=2 < 3) -> 0
    # Frame 6: 3 positives (sum=3 >= 3) -> 1 (ALERT TRIGGERED)
    # Frame 7: 4 positives (sum=4 >= 3) -> 1
    # Frame 8: 5 positives (sum=5 >= 3) -> 1
    # Frame 9: 5 positives (sum=5 >= 3) -> 1
    assert filtered[4] == 0
    assert filtered[5] == 0
    assert filtered[6] == 1, "Alert must trigger by frame 6"
    assert filtered[7] == 1
    assert filtered[8] == 1
    assert filtered[9] == 1
    assert np.sum(filtered) >= 4, f"Expected sustained alert, got {np.sum(filtered)} alert frames"


def test_false_alarm_rate_reduction_on_noisy_stream():
    """Test on a simulated 1,000-frame surveillance stream with 4% random flicker noise."""
    rng = np.random.RandomState(42)
    # True negative sequence: all ground truth = 0
    # Raw detector has 4% false alarm rate (sporadic Bernoulli noise)
    raw_stream = rng.binomial(1, p=0.04, size=1000)
    raw_far = np.mean(raw_stream)

    filtered_stream = simulate_temporal_persistence(raw_stream, window_size=5, trigger_threshold=3)
    filtered_far = np.mean(filtered_stream)

    # Filtered FAR must be vastly lower than raw FAR
    assert raw_far > 0.03, f"Expected ~4% raw FAR, got {raw_far:.4f}"
    assert filtered_far < 0.005, f"Filtered FAR must be < 0.5%, got {filtered_far:.4f}"
    # Calculate suppression efficiency
    suppression_ratio = (raw_far - filtered_far) / raw_far
    assert suppression_ratio > 0.85, f"Expected >85% noise suppression, got {suppression_ratio*100:.1f}%"

