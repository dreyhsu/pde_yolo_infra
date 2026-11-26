import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

import data_merge_datasets as merge


class MergeDatasetsTests(unittest.TestCase):
    def test_yaml_names_formats_and_id_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.yaml"
            for names in (["cat", "dog"], {1: "dog", 0: "cat"},
                          {"1": "dog", "0": "cat"}):
                with self.subTest(names=names):
                    path.write_text(yaml.safe_dump({"names": names}, sort_keys=False))
                    self.assertEqual(merge.read_classes(tmp), ["cat", "dog"])

    def test_rejects_invalid_metadata(self):
        invalid = [
            {"names": {1: "cat"}},
            {"names": {0: "cat", "0": "dog"}},
            {"names": {False: "cat"}},
            {"names": {0.5: "cat"}},
            {"names": {"bad": "cat"}},
            {"names": []},
            {"names": ["cat", "CAT"]},
            {"names": ["charging-cable", "charging_cable"]},
            {"names": [""]},
            {"names": [0]},
            {"names": ["cat"], "nc": 2},
            {},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for data in invalid:
                with self.subTest(data=data):
                    (Path(tmp) / "data.yaml").write_text(yaml.safe_dump(data))
                    with self.assertRaises(ValueError):
                        merge.read_classes(tmp)

    def test_three_datasets_remap_and_preserve_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = [root / str(i) for i in range(3)]
            classes = [["cat", "dog"], ["DOG", "cat"], ["cat", "dog"]]
            originals = {}
            for i, (folder, names) in enumerate(zip(sources, classes)):
                (folder / "images").mkdir(parents=True)
                (folder / "labels").mkdir()
                (folder / "data.yaml").write_text(yaml.safe_dump({"names": names}))
                (folder / "images" / f"image{i}.jpg").write_bytes(b"image fixture")
                label = folder / "labels" / f"image{i}.txt"
                label.write_text("0 0.5 0.4 0.2 0.1\n1 0.2 0.3 0.1 0.1\n")
                originals[label] = label.read_bytes()
            # Empty labels and images without labels are valid background samples.
            (sources[0] / "images" / "empty.jpg").write_bytes(b"image fixture")
            (sources[0] / "labels" / "empty.txt").write_text("")
            (sources[2] / "images" / "background.jpg").write_bytes(b"image fixture")
            output = root / "merged"
            with patch.multiple(merge, SOURCE_DIRS=sources, REFERENCE_DIR=sources[0],
                                OUTPUT_DIR=output), contextlib.redirect_stdout(io.StringIO()):
                merge.merge_datasets()
            expected = "1 0.5 0.4 0.2 0.1\n0 0.2 0.3 0.1 0.1\n"
            self.assertEqual((output / "labels" / "image1.txt").read_text(), expected)
            self.assertEqual(merge.read_classes(output), ["cat", "dog"])
            self.assertEqual((output / "labels" / "empty.txt").read_text(), "")
            self.assertTrue((output / "images" / "background.jpg").exists())
            for path, original in originals.items():
                self.assertEqual(path.read_bytes(), original)

    def test_rejects_unknown_annotation_ids_before_writing_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.txt"
            output = Path(tmp) / "output.txt"
            for class_id in ("2", "-1", "cat"):
                with self.subTest(class_id=class_id):
                    source.write_text(f"{class_id} 0.5 0.5 0.2 0.2\n")
                    with self.assertRaisesRegex(ValueError, "source.txt:1:"):
                        merge.remap_label_file(source, output, {0: 0, 1: 1})
                    self.assertFalse(output.exists())

    def test_rejects_class_missing_from_reference(self):
        with self.assertRaisesRegex(ValueError, "not found in canonical classes"):
            merge.build_remap(["cat", "dog"], {"cat": 0})


if __name__ == "__main__":
    unittest.main()
