# Dataset ROI profiles

`data_crop_roi.py` browses an existing YOLO detection dataset, saves one rectangular
ROI per named profile in this folder, and exports cropped images with adjusted labels.
Existing scripts and the source dataset are left unchanged.

## First run

Use an environment with desktop OpenCV (not `opencv-python-headless`) and PyYAML:

```bash
python -m pip install opencv-python pyyaml
python data_crop_roi.py /path/to/dataset --profile camera_a
```

The OpenCV window displays a scaled preview of the original image. Drag a rectangle
around the area you need. Coordinates are converted back to original image pixels;
the exported images are cropped at their original resolution, without resizing.

- **N / P**: next / previous image, keeping the same ROI overlaid for comparison.
- **R**: clear the selection.
- **Enter**: save the profile and crop the dataset.
- **S**: save the profile and exit without cropping.
- **Q / Esc / close window**: cancel without saving or cropping.

The default output is a sibling folder named `dataset_roi_camera_a`. Choose a new
output explicitly with `--output /path/to/cropped_dataset`. Existing output folders
are never overwritten. PNG output is lossless, so it can use more disk space than JPEG.

## Reuse or revise an ROI

Open the interface with a saved ROI already drawn:

```bash
python data_crop_roi.py /path/to/dataset --profile camera_a --output /path/to/new_output
```

Press Enter to reuse it, or draw a replacement and save it under that profile.
Choose another `--profile` name to keep a second setting, for example `camera_b`.

Reuse a saved setting without opening the interface:

```bash
python data_crop_roi.py /path/to/another_dataset --profile camera_a --apply
```

Other commands:

```bash
python data_crop_roi.py --list-profiles
python data_crop_roi.py /path/to/dataset --profile camera_a --select-only
```

`--config-dir /path/to/config` changes the config folder. The default folder is
resolved relative to the script, so profiles can be reused from any working directory.
No dataset is exported when selecting with `--select-only`.

## Dataset and annotation handling

Both input layouts are supported, including nested image subfolders:

```text
dataset/                         dataset/
  images/train/...                 train/images/...
  images/val/...                   train/labels/...
  labels/train/...                 val/images/...
  labels/val/...                   val/labels/...
```

An optional `test` split is also processed. Outputs always use `images/<split>`
and `labels/<split>` while preserving split assignments and nested subfolders.
Image stems are retained; image extensions become `.png`.

Only axis-aligned YOLO detection labels (`class cx cy width height`, normalized to
the original image) are supported. Boxes outside the ROI are removed, intersecting
boxes are clipped to its edges, and coordinates are normalized to the crop size.
Images with no remaining boxes are kept as background examples. Missing label files
are also treated as background; their count appears in the final report. Check that
this is intentional for your dataset.

By default every box with positive overlap is retained. Optionally, `--min-visible 0.25`
drops a box if less than 25% of its original area remains. This can leave visible
object fragments unlabeled, so use that setting deliberately.

Class names are read from `data.yaml`, `data.yml`, `dataset.yaml`, `dataset.yml`, or
`classes.txt` in the dataset root. If names are available, a new `data.yaml` and
`classes.txt` are written pointing to the cropped output. Otherwise images/labels
are exported and you must supply a training YAML with your original class names.
Paths in the input YAML do not control discovery; the on-disk split folders above do.

All images must match the saved reference resolution. A mismatch stops the export
and removes its temporary files instead of silently applying the wrong ROI. Use a
separate dataset/profile for each camera geometry. Equal resolution alone does not
guarantee equal framing; check the overlay on several representative images.
EXIF rotation is ignored: labels must refer to the encoded pixel orientation.

Each profile JSON has `version`, `reference_size` as `[width, height]`, and
`roi_xyxy` as `[x1, y1, x2, y2]`. The right and bottom bounds are exclusive, matching
NumPy/OpenCV slicing. The same coordinates can be used when cropping live frames
from that camera at the same resolution and framing. Each export also contains a
copy of the profile (`roi.json`) and counts (`crop_report.json`).
