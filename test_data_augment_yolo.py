"""Exercise dataset augmentation with actual Albumentations transformations."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import albumentations as A
import cv2
import numpy as np
import yaml

from data_augment_yolo import main, parse_args


class AugmentDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.source = self.base / 'source'
        self.output = self.base / 'output'
        self.image = np.arange(48 * 80 * 3, dtype=np.uint8).reshape(48, 80, 3)
        for split in ('train', 'val', 'test'):
            images = self.source / 'images' / split / 'nested'
            labels = self.source / 'labels' / split / 'nested'
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            cv2.imwrite(str(images / 'frame.v1.png'), self.image)
            (labels / 'frame.v1.txt').write_text('0 0.35 0.5 0.25 0.25\n', encoding='utf-8')
        (self.source / 'data.yaml').write_text(
            'path: /old/path\ntrain: images/train\nval: images/val\nnames: {0: detail}\n', encoding='utf-8')
        (self.source / 'roi.json').write_text('{"original_roi": true}\n', encoding='utf-8')

    def run_dataset(self, *extra):
        args = parse_args(['--dataset', str(self.source), '--output', str(self.output),
                           '--num_augmentations', '2', *extra])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(args)

    def file_bytes(self, directory):
        return {path.relative_to(directory): path.read_bytes()
                for path in directory.rglob('*') if path.is_file()}

    def test_keeps_originals_adds_train_only_preserves_val_test_and_source(self):
        source_before = self.file_bytes(self.source)
        # Force a known horizontal flip while retaining real bbox transformation.
        flip = A.HorizontalFlip(p=1)
        with patch.object(A, 'HorizontalFlip', return_value=flip), \
             patch.object(A, 'RandomRotate90', return_value=A.NoOp(p=1)), \
             patch.object(A, 'Perspective', return_value=A.NoOp(p=1)), \
             patch.object(A, 'RandomBrightnessContrast', return_value=A.NoOp(p=1)):
            self.assertEqual(self.run_dataset(), 2)
        self.assertEqual(self.file_bytes(self.source), source_before)
        for split in ('val', 'test'):
            for kind in ('images', 'labels'):
                self.assertEqual(self.file_bytes(self.source / kind / split), self.file_bytes(self.output / kind / split))
        original = self.source / 'images/train/nested/frame.v1.png'
        self.assertEqual(original.read_bytes(), (self.output / 'images/train/nested/frame.v1.png').read_bytes())
        for i in range(2):
            image_path = self.output / f'images/train/nested/frame.v1_aug_{i}.png'
            label_path = self.output / f'labels/train/nested/frame.v1_aug_{i}.txt'
            np.testing.assert_array_equal(cv2.imread(str(image_path)), self.image[:, ::-1])
            fields = label_path.read_text().split()
            self.assertEqual(fields[0], '0')
            np.testing.assert_allclose(list(map(float, fields[1:])), [0.65, 0.5, 0.25, 0.25], atol=1e-6)
        metadata = yaml.safe_load((self.output / 'data.yaml').read_text())
        self.assertEqual(metadata, {'path': str(self.output), 'train': 'images/train', 'val': 'images/val',
                                    'test': 'images/test', 'names': ['detail']})
        self.assertEqual((self.output / 'roi.json').read_bytes(), (self.source / 'roi.json').read_bytes())

    def test_split_first_layout_and_background_images(self):
        for split in ('train', 'val', 'test'):
            (self.source / split).mkdir()
            (self.source / 'images' / split).rename(self.source / split / 'images')
            (self.source / 'labels' / split).rename(self.source / split / 'labels')
        cv2.imwrite(str(self.source / 'train/images/negative.png'), self.image)
        cv2.imwrite(str(self.source / 'train/images/missing.png'), self.image)
        (self.source / 'train/labels/negative.txt').write_text('', encoding='utf-8')
        self.assertEqual(self.run_dataset(), 6)
        for stem in ('negative', 'missing'):
            for i in range(2):
                self.assertTrue((self.output / f'images/train/{stem}_aug_{i}.png').is_file())
                self.assertEqual((self.output / f'labels/train/{stem}_aug_{i}.txt').read_text(), '')
        self.assertEqual(len(list((self.output / 'images/val').rglob('*.png'))), 1)

    def test_real_random_and_fixed_rotation_modes(self):
        for flags, expected, pattern in (([], 2, '*_aug_*.png'), (['--rotate_limit', '10'], 2, '*_aug_*.png'),
                                         (['--rotate_step', '90'], 4, '*_rot*.png')):
            with self.subTest(flags=flags):
                self.output = self.base / ('output_' + str(expected) + '_' + str(len(flags)))
                self.assertEqual(self.run_dataset(*flags), expected)
                files = list((self.output / 'images/train').rglob(pattern))
                self.assertEqual(len(files), expected)
                for image in files:
                    self.assertIsNotNone(cv2.imread(str(image)))
                    label = self.output / 'labels/train' / image.relative_to(self.output / 'images/train').with_suffix('.txt')
                    fields = label.read_text().split()
                    self.assertEqual(len(fields), 5)
                    self.assertTrue(all(0 <= float(value) <= 1 for value in fields[1:]))

    def test_existing_or_source_output_is_rejected(self):
        for destination in (self.source, self.source / 'augmented', self.base):
            self.output = destination
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                self.run_dataset()

    def test_collision_aborts_without_partial_output(self):
        cv2.imwrite(str(self.source / 'images/train/nested/frame.v1_aug_0.png'), self.image)
        with self.assertRaisesRegex(ValueError, 'overwrite an existing sample'):
            self.run_dataset()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.base.glob('.output-*')), [])

    def test_bad_annotation_aborts_before_creating_output(self):
        label = self.source / 'labels/train/nested/frame.v1.txt'
        for contents in ('0 0.3 0.5 0.2 0.2 0.1', '0 nan 0.5 0.2 0.2', '1 0.3 0.5 0.2 0.2'):
            label.write_text(contents, encoding='utf-8')
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.run_dataset()
            self.assertFalse(self.output.exists())

    def test_decode_failure_cleans_up_partial_export(self):
        (self.source / 'images/train/nested/frame.v1.png').write_bytes(b'not an image')
        with self.assertRaisesRegex(ValueError, 'Cannot decode image'):
            self.run_dataset()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.base.glob('.output-*')), [])

    def test_directory_mode_still_exports_yolo_and_voc(self):
        args = parse_args(['--images_dir', str(self.source / 'images/train'),
                           '--labels_dir', str(self.source / 'labels/train'),
                           '--output_images', str(self.output / 'images'),
                           '--output_labels', str(self.output / 'labels'),
                           '--num_augmentations', '1'])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 1)
        self.assertTrue((self.output / 'images/nested/frame.v1_aug_0.jpg').is_file())
        self.assertTrue((self.output / 'labels/nested/frame.v1_aug_0.txt').is_file())
        label = self.source / 'labels/train/nested/frame.v1.xml'
        label.write_text(
            '<annotation><object><name>detail</name><bndbox><xmin>20</xmin><ymin>12</ymin>'
            '<xmax>40</xmax><ymax>36</ymax></bndbox></object></annotation>', encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 1)
        xml = self.output / 'labels/nested/frame.v1_aug_0.xml'
        self.assertEqual(ET.parse(xml).findtext('filename'), 'frame.v1_aug_0.jpg')

    def test_invalid_argument_combinations(self):
        for argv in ([], ['--dataset', 'x'], ['--output', 'x'],
                     ['--dataset', 'x', '--output', 'y', '--images_dir', 'z'],
                     ['--dataset', 'x', '--output', 'y', '--rotate_step', '0'],
                     ['--dataset', 'x', '--output', 'y', '--rotate_step', '41'],
                     ['--dataset', 'x', '--output', 'y', '--num_augmentations', '0']):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)


if __name__ == '__main__':
    unittest.main()
