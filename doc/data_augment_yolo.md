# Augment a dataset that already has train/val splits

Use dataset mode after ROI cropping:

```powershell
python data_augment_yolo.py --dataset "D:\Dre\PDE_yolo_infra\train_dataset\nk_sealant_cropped" --output "D:\Dre\PDE_yolo_infra\train_dataset\nk_sealant_cropped_aug" --num_augmentations 5
```

Replace the input/output paths with your actual folders. The output must be a new
folder outside the source dataset. The source is left unchanged.

The input structure is:

```text
nk_sealant_cropped/
  images/
    train/
    val/
  labels/
    train/
    val/
  data.yaml
```

The output uses the same structure. Dataset mode:

- Copies all original training images and labels, then adds up to five augmented
  copies per training image (controlled by `--num_augmentations`). A positive
  image's attempted augmentation is skipped if all boxes are lost.
- Copies validation images and labels unchanged. An optional test split is also
  copied unchanged. Augmented samples are never added to validation or test.
- Preserves nested subfolders and uses lossless PNG for new augmented images.
- Keeps empty/missing-label training images as background samples and augments
  them with empty label files.
- Writes `data.yaml` pointing to the new output with the original class names,
  writes `classes.txt`, and preserves `roi.json` if present.
- Requires axis-aligned YOLO detection `.txt` labels and class names from
  `data.yaml`, `data.yml`, `dataset.yaml`, `dataset.yml`, or `classes.txt`.
- Rejects existing output folders and filename collisions. A failed export removes
  its temporary output instead of leaving a partial dataset.

The alternative `train/images`, `train/labels`, `val/images`, `val/labels` input
layout is accepted too; output always uses `images/train` and `labels/train`.

The augmentation settings remain available in both modes:

- Default: random quarter-turn rotations, horizontal flips, perspective, and light
  brightness/contrast changes.
- `--rotate_limit 10`: replace quarter-turn rotations with random rotations up to
  10 degrees and affine augmentation; the other transforms remain enabled.
- `--rotate_step 90`: attempt copies at 0, 90, 180, and 270 degrees, each with the
  other transforms; overrides `--num_augmentations`. The step must divide 360.

After exporting, point `train_yolo.py` at the output folder's `data.yaml`.
Cropping comes before these geometric augmentations so the saved camera ROI stays
aligned while it is being applied.

## Existing directory mode

The original four-directory invocation still works and exports augmented samples
only, with the previous JPEG output format. It also supports Pascal VOC/CVAT XML
annotations and now accepts nested image/label subfolders:

```powershell
python data_augment_yolo.py --images_dir "input/images" --labels_dir "input/labels" --output_images "output/images" --output_labels "output/labels" --num_augmentations 5
```

Do not combine these four arguments with `--dataset`/`--output`.

Dependencies: `opencv-python`, `albumentations`, `tqdm`, and, for dataset mode,
`pyyaml`. Keep `data_crop_roi.py` alongside `data_augment_yolo.py`; dataset mode
uses its shared dataset discovery and metadata helpers.
