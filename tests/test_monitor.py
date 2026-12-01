"""Test with generated frames: no downloaded footage, camera, or GUI."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

import analyze_video as monitor


def write_video(path, *, moving=False, size=(160, 120), frames=90):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, size)
    if not writer.isOpened():
        raise RuntimeError("Test environment needs an MP4 writer")
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 25, np.uint8)
        if moving and 30 <= i < 90:
            x = 42 + (i - 30)
            cv2.rectangle(frame, (x, 35), (x + 18, 53), (210, 210, 210), -1)
        writer.write(frame)
    writer.release()


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def analyze(self, **kwargs):
        self.assertTrue(callable(getattr(monitor, "analyze_video", None)),
                        "The monitor needs a headless analysis function with real event outputs")
        return monitor.analyze_video(self.root / "input.mp4", self.root / "out", **kwargs)

    def test_static_clip_has_no_initialization_event_and_preserves_source(self):
        source = self.root / "input.mp4"
        write_video(source)
        original = source.read_bytes()
        summary = self.analyze(technique="none", warmup_frames=20)
        self.assertEqual(summary["event_count"], 0)
        self.assertEqual(summary["frames_processed"], 90)
        self.assertEqual(source.read_bytes(), original)
        with (self.root / "out/events.csv").open(newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        cap = cv2.VideoCapture(str(self.root / "out/annotated.mp4"))
        self.assertTrue(cap.isOpened())
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 90)
        cap.release()

    def test_motion_records_overlapping_regions_and_flushes_at_end_of_file(self):
        write_video(self.root / "input.mp4", moving=True)
        summary = self.analyze(technique="none", warmup_frames=20, motion_threshold=0.01)
        self.assertGreater(summary["event_count"], 0)
        with (self.root / "out/events.csv").open(newline="") as stream:
            events = list(csv.DictReader(stream))
        self.assertIn("R1", events[0]["regions"])
        self.assertIn("R5", events[0]["regions"])
        self.assertGreaterEqual(float(events[0]["start_seconds"]), 1.5)
        self.assertAlmostEqual(float(events[-1]["end_seconds"]), 4.5, places=2)
        self.assertIn("threshold", events[0]["reason"])
        self.assertEqual(json.loads((self.root / "out/summary.json").read_text())["event_count"],
                         len(events))

    def test_all_preprocessing_modes_run_without_display(self):
        write_video(self.root / "input.mp4", frames=25)
        for mode in ("none", "clahe", "negation"):
            with self.subTest(mode=mode):
                summary = self.analyze(technique=mode, warmup_frames=20)
                self.assertEqual(summary["technique"], mode)
                self.assertEqual(summary["event_count"], 0)

    def test_short_clip_reports_incomplete_background_warmup(self):
        write_video(self.root / "input.mp4", frames=5)
        summary = self.analyze(warmup_frames=20)
        self.assertEqual(summary["status"], "insufficient_background")
        self.assertEqual(summary["event_count"], 0)

    def test_missing_video_and_invalid_settings_are_explicit(self):
        self.assertTrue(callable(getattr(monitor, "analyze_video", None)))
        for options in ({"motion_threshold": 0}, {"technique": "typo"}, {"hold_frames": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                monitor.analyze_video(self.root / "missing.mp4", self.root / "out", **options)
        with self.assertRaises((OSError, ValueError)):
            monitor.analyze_video(self.root / "missing.mp4", self.root / "out")

    def test_output_path_cannot_overwrite_source_video(self):
        output = self.root / "out"
        output.mkdir()
        source = output / "annotated.mp4"
        write_video(source, frames=5)
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            monitor.analyze_video(source, output)
        self.assertEqual(source.read_bytes(), original)

    def test_quiet_gap_merge_boundary(self):
        source = self.root / "input.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 120))
        self.assertTrue(writer.isOpened())
        for i in range(40):
            frame = np.full((120, 160, 3), 25, np.uint8)
            if i in (25, 28):  # Two quiet frames between the two triggers.
                x = 10 if i == 25 else 50
                cv2.rectangle(frame, (x, 10), (x + 18, 28), (210, 210, 210), -1)
            writer.write(frame)
        writer.release()
        for hold, expected in ((2, 1), (1, 2), (0, 2)):
            with self.subTest(hold=hold):
                summary = self.analyze(technique="none", warmup_frames=20,
                                       motion_threshold=0.01, hold_frames=hold)
                self.assertEqual(summary["event_count"], expected)
                self.assertEqual(summary["events"][0]["start_frame"], 25)
                self.assertEqual(summary["events"][-1]["end_frame_exclusive"], 29)


if __name__ == "__main__":
    unittest.main()
