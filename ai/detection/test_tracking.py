"""Verification unit test for Phase 2 multi-person tracking optimizations."""

import numpy as np
from ai.detection.tracker import SurvivorTracker, get_color_for_id


def test_unique_survivor_counting():
    """Verify that multiple detections of the same survivor ID do not inflate count."""
    tracker = SurvivorTracker(max_trail_length=5, track_buffer=5)

    # Frame 1: Survivor 1 and 2
    f1_detections = [(10, 10, 50, 100, 0.85, 1), (100, 10, 150, 100, 0.90, 2)]
    tracker.update(f1_detections)
    assert tracker.total_unique_count == 2, f"Expected 2, got {tracker.total_unique_count}"

    # Frame 2: Same survivors 1 and 2 moved slightly
    f2_detections = [(12, 12, 52, 102, 0.88, 1), (102, 12, 152, 102, 0.91, 2)]
    tracker.update(f2_detections)
    assert tracker.total_unique_count == 2, "Survivor count should not increase for existing IDs"

    # Frame 3: Survivor 1 leaves, Survivor 3 appears
    f3_detections = [(104, 14, 154, 104, 0.92, 2), (200, 50, 250, 150, 0.79, 3)]
    tracker.update(f3_detections)
    assert tracker.total_unique_count == 3, f"Expected 3 unique survivors, got {tracker.total_unique_count}"


def test_motion_trails():
    """Verify centroid breadcrumb trails accumulate and cap at max_trail_length."""
    tracker = SurvivorTracker(max_trail_length=3, track_buffer=10, draw_trails=True)

    for i in range(5):
        # Move survivor 1 by 10 px each step: centroid starts at (15, 15) -> (25, 25) ...
        step = i * 10
        tracker.update([(10 + step, 10 + step, 20 + step, 20 + step, 0.9, 1)])

    # Trail should contain exactly 3 points (max_trail_length = 3)
    assert len(tracker.trails[1]) == 3, f"Expected 3 trail points, got {len(tracker.trails[1])}"
    # Most recent centroid should be at ((50+60)//2, (50+60)//2) = (55, 55)
    assert tracker.trails[1][-1] == (55, 55)


def test_stale_trail_cleanup():
    """Verify that lost tracks are pruned after track_buffer frames."""
    tracker = SurvivorTracker(max_trail_length=5, track_buffer=2)

    # Frame 1: Survivor 1 appears
    tracker.update([(10, 10, 50, 100, 0.9, 1)])
    assert 1 in tracker.trails

    # Frame 2 & 3: Survivor 1 missing (empty frames)
    tracker.update([])
    tracker.update([])

    # Frame 4: track_buffer (2) exceeded, trail should be cleaned up
    tracker.update([])
    assert 1 not in tracker.trails, "Stale trail was not pruned"
    # But all-time unique count must still preserve the survivor!
    assert tracker.total_unique_count == 1, "Unique survivor history must be preserved"


def test_color_generation():
    """Verify that different IDs produce distinct colors."""
    c1 = get_color_for_id(1)
    c2 = get_color_for_id(2)
    assert c1 != c2, "Different IDs should have distinct colors"
    assert len(c1) == 3 and all(0 <= v <= 255 for v in c1)


def test_drawing_safety():
    """Verify drawing functions do not raise errors on dummy frames."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracker = SurvivorTracker()
    detections = [
        (50, 50, 100, 150, 0.85, 1),
        (55, 55, 105, 155, 0.82, 2),  # Overlapping box to test collision resolution
    ]
    tracker.update(detections)
    tracker.draw(frame, detections)
    # Check that pixels were modified
    assert np.any(frame > 0), "Frame was not drawn on"


if __name__ == "__main__":
    test_unique_survivor_counting()
    test_motion_trails()
    test_stale_trail_cleanup()
    test_color_generation()
    test_drawing_safety()
    print("ALL 5 TRACKER TESTS PASSED SUCCESSFULLY!")
