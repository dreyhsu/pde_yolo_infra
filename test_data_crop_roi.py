"""Regression tests using temporary datasets, never the user's training data."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import yaml

from data_crop_roi import (
    ROI, Sample, crop_labels, discover_dataset, export_dataset, main, select_roi,
)


class SelectorCV:
    """Run real image rendering with scripted mouse/keyboard input and no window."""

    def __init__(self, actions):
        self.actions = iter(actions)
        self.callback = None
        self.frames = []
        self.closed = False

    def __getattr__(self, name):
        return getattr(cv2, name)

    def namedWindow(self, *args):
        pass

    def setMouseCallback(self, window, callback):
        self.callback = callback

    def imshow(self, window, image):
        self.frames.append(image.shape)

    def waitKey(self, delay):
        action = next(self.actions)
        if callable(action):
            action(self.callback)
            return -1
        return action

    def getWindowProperty(self, *args):
        return 1

    def destroyAllWindows(self):
        self.closed = True


class DatasetROITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "dataset"
        for split in ("train", "val"):
            (self.root / "images" / split / "nested").mkdir(parents=True)
            (self.root / "labels" / split / "nested").mkdir(parents=True)
        self.image = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
        for split in ("train", "val"):
            self.assertTrue(cv2.imwrite(str(self.root / "images" / split / "nested" / "frame.PNG"), self.image))
        (self.root / "data.yaml").write_text(
            "path: /old/dataset\ntrain: images/train\nval: images/val\nnames: {0: detail}\n",
            encoding="utf-8",
        )
        self.label = self.root / "labels" / "train" / "nested" / "frame.txt"
        self.roi = ROI(12, 8, 3, 2, 9, 6)

    def export(self, output=None):
        samples, splits = discover_dataset(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            stats = export_dataset(cv2, yaml, self.root, output or self.base / "output",
                                   samples, splits, self.roi)
        return stats

    def test_clips_renormalizes_and_drops_outside_boxes(self):
        self.label.write_text(
            "0 0.5 0.5 0.25 0.25\n"  # Entirely inside, becomes 0.5 x 0.5.
            "0 0.25 0.5 0.5 0.5\n"  # Half remains: x=[3,6], y=[2,6].
            "0 0.05 0.5 0.1 0.2\n", encoding="utf-8",
        )
        rows, dropped = crop_labels(self.label, self.roi)
        self.assertEqual(dropped, 1)
        np.testing.assert_allclose(list(map(float, rows[0].split()[1:])), [0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(list(map(float, rows[1].split()[1:])), [0.25, 0.5, 0.5, 1])
        rows, dropped = crop_labels(self.label, self.roi, min_visible=0.75)
        self.assertEqual((len(rows), dropped), (1, 2))

    def test_lossless_export_preserves_splits_and_backgrounds_and_metadata(self):
        self.label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        source_bytes = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        stats = self.export()
        output = self.base / "output"
        for split in ("train", "val"):
            crop = cv2.imread(str(output / "images" / split / "nested" / "frame.png"))
            np.testing.assert_array_equal(crop, self.image[2:6, 3:9])
        self.assertEqual((output / "labels/val/nested/frame.txt").read_text(), "")
        metadata = yaml.safe_load((output / "data.yaml").read_text())
        self.assertEqual(metadata, {"path": str(output), "train": "images/train", "val": "images/val", "names": ["detail"]})
        self.assertEqual(stats, {"images": 2, "boxes_kept": 1, "boxes_dropped": 0, "background_images": 1, "missing_labels": 1})
        self.assertEqual(ROI.load(output / "roi.json"), self.roi)
        self.assertEqual(json.loads((output / "crop_report.json").read_text()), stats)
        self.assertEqual(source_bytes, {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()})

    def test_resolution_mismatch_aborts_and_cleans_temporary_export(self):
        cv2.imwrite(str(self.root / "images/val/nested/frame.PNG"), np.zeros((9, 12, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "resolution is 12x9"):
            self.export()
        self.assertFalse((self.base / "output").exists())
        self.assertEqual(list(self.base.glob(".output-*")), [])

    def test_malformed_labels_abort_instead_of_silently_disappearing(self):
        for text in ("0 0.5 0.5 0.2 0.2 0.1", "0 nan 0.5 0.2 0.2", "0 0.5 0.5 0 0.2", "-1 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.2 0.2"):
            with self.subTest(text=text):
                self.label.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse((self.base / "output").exists())
                self.assertEqual(list(self.base.glob(".output-*")), [])

    def test_existing_or_nested_output_is_rejected(self):
        output = self.base / "output"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        for destination in (output, self.root, self.root / "cropped", self.base):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                self.export(destination)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_split_first_layout_optional_test_and_collision(self):
        other = self.base / "split_first"
        for split in ("train", "val", "test"):
            directory = other / split / "images/deep"
            directory.mkdir(parents=True)
            cv2.imwrite(str(directory / "a.jpg"), self.image)
        samples, splits = discover_dataset(other)
        self.assertEqual(splits, ["train", "val", "test"])
        self.assertEqual(samples[0].relative, Path("deep/a.jpg"))
        self.assertEqual(samples[0].label, other / "train/labels/deep/a.txt")
        cv2.imwrite(str(other / "train/images/deep/a.png"), self.image)
        with self.assertRaisesRegex(ValueError, "share a label"):
            discover_dataset(other)

    def test_profile_roundtrip_validation_and_cli_reuse(self):
        profile = self.base / "config/camera_a.json"
        self.roi.save(profile)
        self.assertEqual(ROI.load(profile), self.roi)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.root), "--profile", "camera_a", "--config-dir", str(profile.parent), "--apply"]), 0)
        self.assertTrue((self.base / "dataset_roi_camera_a/images/train/nested/frame.png").is_file())
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            self.assertEqual(main(["--config-dir", str(profile.parent), "--list-profiles"]), 0)
        self.assertIn("camera_a: 12x8", captured.getvalue())
        for args in ((12, 8, 3, 2, 3, 6), (12, 8, 3, 2, 13, 6), (12, 8, 3, 2, 9.0, 6)):
            with self.assertRaises(ValueError):
                ROI(*args)

    def test_4k_preview_mouse_mapping_and_saved_overlay_reuse(self):
        image_path = self.base / "4k.png"
        cv2.imwrite(str(image_path), np.zeros((2160, 3840, 3), np.uint8))
        sample = Sample(image_path, self.base / "none.txt", "train", Path("4k.png"))

        def drag(callback):
            callback(cv2.EVENT_LBUTTONDOWN, 100, 200, 0, None)
            callback(cv2.EVENT_MOUSEMOVE, 300, 400, 0, None)
            callback(cv2.EVENT_LBUTTONUP, 300, 400, 0, None)

        fake = SelectorCV([drag, 13])
        with contextlib.redirect_stdout(io.StringIO()):
            roi, apply = select_roi(fake, [sample])
        self.assertEqual(roi, ROI(3840, 2160, 300, 300, 900, 900))
        self.assertTrue(apply)
        self.assertTrue(fake.closed)
        self.assertEqual(fake.frames[0], (820, 1280, 3))
        for key, select_only, expected_apply in ((13, False, True), (ord("s"), False, False), (13, True, False)):
            with self.subTest(key=key, select_only=select_only), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(select_roi(SelectorCV([key]), [sample], roi, select_only), (roi, expected_apply))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(select_roi(SelectorCV([ord("q")]), [sample], roi))


if __name__ == "__main__":
    unittest.main()
