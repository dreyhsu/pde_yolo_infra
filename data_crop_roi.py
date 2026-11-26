"""Select/reuse a rectangular ROI and export cropped YOLO detection datasets.

Examples:
    python data_crop_roi.py /path/to/dataset --profile camera_a
    python data_crop_roi.py /path/to/dataset --profile camera_a --apply

See config/roi/README.md for controls, dataset layouts, and label handling.
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import tempfile


CONFIG_DIR = Path(__file__).resolve().parent / "config" / "roi"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ROI:
    image_width: int
    image_height: int
    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self):
        values = (self.image_width, self.image_height, *self.bounds)
        if any(type(value) is not int for value in values):
            raise ValueError("ROI dimensions and coordinates must be integers.")
        if not (0 <= self.x1 < self.x2 <= self.image_width
                and 0 <= self.y1 < self.y2 <= self.image_height):
            raise ValueError("ROI must be a nonempty rectangle inside the reference image.")

    @property
    def bounds(self):
        return self.x1, self.y1, self.x2, self.y2

    def to_dict(self):
        return {
            "version": 1,
            "reference_size": [self.image_width, self.image_height],
            "roi_xyxy": list(self.bounds),
        }

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError(f"Unsupported ROI config version in {path}")
        size, bounds = data.get("reference_size"), data.get("roi_xyxy")
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError(f"Invalid reference_size in {path}")
        if not isinstance(bounds, list) or len(bounds) != 4:
            raise ValueError(f"Invalid roi_xyxy in {path}")
        return cls(*size, *bounds)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    split: str
    relative: Path


def discover_dataset(root):
    """Crawl either images/train or train/images, preserving nested subfolders."""
    samples, splits = [], []
    for split in ("train", "val", "test"):
        layouts = [
            (root / "images" / split, root / "labels" / split),
            (root / split / "images", root / split / "labels"),
        ]
        available = [(images, labels) for images, labels in layouts if images.is_dir()]
        if len(available) > 1:
            raise ValueError(f"Ambiguous layout: found both image layouts for {split}.")
        if not available:
            continue
        images, labels = available[0]
        splits.append(split)
        seen = set()
        for image in sorted(images.rglob("*")):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative = image.relative_to(images)
            label_relative = relative.with_suffix(".txt")
            key = label_relative.as_posix().casefold()
            if key in seen:
                raise ValueError(f"Images share a label/output filename: {relative}")
            seen.add(key)
            samples.append(Sample(image, labels / label_relative, split, relative))
    if not {"train", "val"}.issubset(splits):
        raise ValueError("Expected images/train and images/val, or train/images and val/images.")
    if not samples:
        raise ValueError(f"No supported images found under {root}")
    return samples, splits


def crop_labels(path, roi, min_visible=0.0, class_count=None):
    """Intersect xywh boxes with the ROI and normalize against the crop size."""
    if not path.exists():
        return [], 0
    output, dropped = [], 0
    crop_width, crop_height = roi.x2 - roi.x1, roi.y2 - roi.y1
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        location = f"{path}:{line_number}"
        if len(fields) != 5:
            raise ValueError(f"{location}: expected 5 detection fields; segmentation/OBB/pose is unsupported.")
        try:
            class_id = int(fields[0])
            cx, cy, width, height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"{location}: invalid class ID or coordinates.") from error
        if class_id < 0 or (class_count is not None and class_id >= class_count):
            raise ValueError(f"{location}: class ID {class_id} is out of range.")
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in (cx, cy, width, height)):
            raise ValueError(f"{location}: coordinates must be finite and normalized to [0, 1].")
        if width <= 0 or height <= 0:
            raise ValueError(f"{location}: box width and height must be positive.")
        left = (cx - width / 2) * roi.image_width
        top = (cy - height / 2) * roi.image_height
        right = (cx + width / 2) * roi.image_width
        bottom = (cy + height / 2) * roi.image_height
        x1, y1 = max(left, roi.x1), max(top, roi.y1)
        x2, y2 = min(right, roi.x2), min(bottom, roi.y2)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area == 0 or area / ((right - left) * (bottom - top)) < min_visible:
            dropped += 1
            continue
        values = (
            ((x1 + x2) / 2 - roi.x1) / crop_width,
            ((y1 + y2) / 2 - roi.y1) / crop_height,
            (x2 - x1) / crop_width,
            (y2 - y1) / crop_height,
        )
        output.append(str(class_id) + " " + " ".join(f"{value:.10g}" for value in values))
    return output, dropped


def read_image(cv2, path, roi=None):
    # Use encoded pixel orientation consistently, rather than EXIF auto-rotation.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    height, width = image.shape[:2]
    if roi and (width, height) != (roi.image_width, roi.image_height):
        raise ValueError(
            f"{path}: resolution is {width}x{height}, but this ROI requires "
            f"{roi.image_width}x{roi.image_height}. Use separate profiles/datasets for different resolutions."
        )
    return image


def select_roi(cv2, samples, initial=None, select_only=False):
    """Fit large frames on screen while keeping selection in original pixels."""
    index = 0
    image = read_image(cv2, samples[index].image, initial)
    height, width = image.shape[:2]
    selection = list(initial.bounds) if initial else None
    anchor = None
    window = "Dataset ROI - drag to select"
    max_width, max_height, header = 1280, 720, 100
    scale = min(max_width / width, max_height / height, 1.0)
    display_width = max(1, round(width * scale))
    display_height = max(1, round(height * scale))
    status = "Drag a rectangle. The image is only scaled for display."

    def image_point(x, y):
        # Independent ratios handle rounding when fitting the preview.
        return (
            min(width, max(0, round(x * width / display_width))),
            min(height, max(0, round((y - header) * height / display_height))),
        )

    def mouse(event, x, y, flags, param):
        nonlocal anchor, selection, status
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < display_width and header <= y < header + display_height:
            anchor = image_point(x, y)
            selection = None
        elif anchor is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            end = image_point(x, y)
            selection = [min(anchor[0], end[0]), min(anchor[1], end[1]),
                         max(anchor[0], end[0]), max(anchor[1], end[1])]
            if event == cv2.EVENT_LBUTTONUP:
                anchor = None
                status = "Selection updated. Enter: save + crop | S: save only"

    print("ROI window: drag to select; N/P: next/previous image; R: clear; Enter: save + crop; S: save only; Q/Esc: cancel.")
    try:
        # Autosize prevents an extra OS window scaling step from changing mouse coordinates.
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, mouse)
        while True:
            preview = cv2.resize(image, (display_width, display_height), interpolation=cv2.INTER_AREA)
            canvas = cv2.copyMakeBorder(preview, header, 0, 0, max(0, 860 - display_width),
                                        cv2.BORDER_CONSTANT, value=(35, 35, 35))
            lines = [
                f"[{index + 1}/{len(samples)}] {samples[index].split}/{samples[index].relative}",
                "Drag ROI | N/P: browse | R: clear | Enter: save + crop | S: save only | Q: cancel",
                f"{width}x{height} | ROI xyxy: {selection}" if selection else status,
            ]
            if select_only:
                lines[1] = lines[1].replace("save + crop", "save only")
            for row, text in enumerate(lines):
                cv2.putText(canvas, text, (10, 23 + row * 29), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (240, 240, 240), 1, cv2.LINE_AA)
            if selection:
                x1, y1, x2, y2 = selection
                start = (round(x1 * display_width / width), header + round(y1 * display_height / height))
                end = (min(display_width - 1, round(x2 * display_width / width)),
                       header + min(display_height - 1, round(y2 * display_height / height)))
                cv2.rectangle(canvas, start, end, (0, 255, 0), 2)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key in (ord("r"), ord("R")):
                selection, anchor = None, None
            elif key in (ord("n"), ord("N"), ord("p"), ord("P")):
                direction = 1 if key in (ord("n"), ord("N")) else -1
                index = (index + direction) % len(samples)
                image = read_image(cv2, samples[index].image, ROI(width, height, 0, 0, width, height))
                anchor = None
            elif key in (10, 13, ord("s"), ord("S")):
                if anchor is not None or not selection or selection[0] >= selection[2] or selection[1] >= selection[3]:
                    status = "Select a nonempty ROI first."
                    continue
                return ROI(width, height, *selection), key in (10, 13) and not select_only
    except cv2.error as error:
        raise ValueError(
            "OpenCV could not open/update the ROI window. Run in a desktop session "
            "with opencv-python (not opencv-python-headless), or use --apply with a saved profile."
        ) from error
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # Headless builds may not implement window cleanup either.


def read_class_names(root, yaml):
    for name in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
        path = root / name
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or "names" not in data:
                raise ValueError(f"{path}: expected dataset metadata containing names.")
            names = data["names"]
            if isinstance(names, dict):
                names = {int(key): value for key, value in names.items()}
                if set(names) != set(range(len(names))):
                    raise ValueError(f"{path}: class IDs must be consecutive starting at 0.")
                names = [names[i] for i in range(len(names))]
            if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
                raise ValueError(f"{path}: names must be a nonempty list or ID-to-name mapping.")
            return names
    classes = root / "classes.txt"
    if classes.is_file():
        names = [line.strip() for line in classes.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not names:
            raise ValueError(f"{classes} is empty.")
        return names
    return None


def validate_output(root, output):
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("Output must be separate from the source dataset, outside its directory tree.")
    if output.exists():
        raise ValueError(f"Output already exists; choose another --output: {output}")


def export_dataset(cv2, yaml, root, output, samples, splits, roi, min_visible=0.0):
    """Publish only a complete export; failed runs clean up their temporary files."""
    validate_output(root, output)
    names = read_class_names(root, yaml)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=str(output.parent)))
    stats = {"images": 0, "boxes_kept": 0, "boxes_dropped": 0, "background_images": 0, "missing_labels": 0}
    try:
        for split in splits:
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
        for sample in samples:
            image = read_image(cv2, sample.image, roi)
            rows, dropped = crop_labels(sample.label, roi, min_visible, len(names) if names else None)
            image_path = stage / "images" / sample.split / sample.relative.with_suffix(".png")
            label_path = stage / "labels" / sample.split / sample.relative.with_suffix(".txt")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            # Lossless PNG avoids introducing JPEG artifacts in small target details.
            if not cv2.imwrite(str(image_path), image[roi.y1:roi.y2, roi.x1:roi.x2]):
                raise ValueError(f"Failed to write {image_path}")
            label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            stats["images"] += 1
            stats["boxes_kept"] += len(rows)
            stats["boxes_dropped"] += dropped
            stats["background_images"] += not rows
            stats["missing_labels"] += not sample.label.exists()
            if stats["images"] % 100 == 0 or stats["images"] == len(samples):
                print(f"Cropped {stats['images']}/{len(samples)} images", flush=True)
        roi.save(stage / "roi.json")
        if names:
            metadata = {"path": str(output), **{split: f"images/{split}" for split in splits}, "names": names}
            (stage / "data.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8")
            (stage / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        else:
            print("No data.yaml/classes.txt found. Create a training YAML with your original class names for this output.")
        (stage / "crop_report.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"Output appeared during processing; refusing to replace it: {output}")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, nargs="?", help="Dataset root containing train/val images and labels")
    parser.add_argument("--profile", default="default", help="Saved ROI name (default: default)")
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR, help="ROI config folder")
    parser.add_argument("--output", type=Path, help="New output folder; defaults to DATASET_roi_PROFILE")
    parser.add_argument("--list-profiles", action="store_true", help="List saved profiles and exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Crop with the saved profile without opening a window")
    mode.add_argument("--select-only", action="store_true", help="Open the selector and save a profile without exporting")
    parser.add_argument("--min-visible", type=float, default=0.0, help="Minimum retained box area fraction; default 0 keeps every intersecting box")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.profile):
        parser.error("--profile must contain letters, digits, underscores or hyphens, starting with a letter/digit.")
    if not math.isfinite(args.min_visible) or not 0 <= args.min_visible <= 1:
        parser.error("--min-visible must be between 0 and 1.")
    config_path = args.config_dir.expanduser().resolve() / f"{args.profile}.json"
    try:
        if args.list_profiles:
            profiles = sorted(config_path.parent.glob("*.json"))
            for path in profiles:
                roi = ROI.load(path)
                print(f"{path.stem}: {roi.image_width}x{roi.image_height}, xyxy={roi.bounds}")
            if not profiles:
                print(f"No saved profiles in {config_path.parent}")
            return 0
        if args.dataset is None:
            parser.error("dataset is required unless using --list-profiles")
        import cv2
        import yaml

        root = args.dataset.expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Dataset directory does not exist: {root}")
        samples, splits = discover_dataset(root)
        print(f"Found {len(samples)} images in {', '.join(splits)}.")
        output = args.output.expanduser().resolve() if args.output else root.with_name(f"{root.name}_roi_{args.profile}")
        roi = ROI.load(config_path) if config_path.exists() else None
        if args.apply:
            if roi is None:
                raise ValueError(f"No saved ROI: {config_path}. Run without --apply to select one first.")
        else:
            if roi:
                print(f"Loaded {config_path}; keep the green rectangle or draw a replacement.")
            selected = select_roi(cv2, samples, roi, args.select_only)
            if selected is None:
                print("Cancelled. No profile or dataset was written.")
                return 0
            roi, apply = selected
            roi.save(config_path)
            print(f"Saved ROI: {config_path}")
            if not apply:
                return 0
        stats = export_dataset(cv2, yaml, root, output, samples, splits, roi, args.min_visible)
        print(f"Saved cropped dataset: {output}\n{json.dumps(stats, indent=2)}")
        return 0
    except ImportError as error:
        parser.exit(1, f"Missing dependency: {error}. Install: python -m pip install opencv-python pyyaml\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled.\n")


if __name__ == "__main__":
    raise SystemExit(main())
