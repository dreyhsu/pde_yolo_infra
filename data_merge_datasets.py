import os
import shutil

import yaml

# Datasets to merge (in order). Filenames are already prefixed per-dataset,
# so images/labels can be copied flat without renaming.
SOURCE_DIRS = [
    r"D:\Dre\PDE_yolo_infra\train_dataset\ks_vms\KS_honeywell_002_yolo",
    r"D:\Dre\PDE_yolo_infra\train_dataset\ks_vms\KS_honeywell_03_dont_touch_yolo",
    r"D:\Dre\PDE_yolo_infra\train_dataset\ks_vms\KS_honeywell_05_yolo",
]

# Merged output folder.
OUTPUT_DIR = r"D:\Dre\PDE_yolo_infra\train_dataset\ks_vms\KS_honeywell"

# Dataset whose data.yaml defines the canonical class order for the merged set.
REFERENCE_DIR = r"D:\Dre\PDE_yolo_infra\train_dataset\ks_vms\KS_honeywell_002_yolo"

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def normalize(name):
    """Normalize a class name so e.g. 'charging-cable' matches 'chargingcable'."""
    return name.strip().lower().replace('-', '').replace('_', '').replace(' ', '')


def read_classes(dataset_dir):
    """Read data.yaml names as a list ordered by annotation class ID."""
    path = os.path.join(dataset_dir, "data.yaml")
    with open(path, 'r', encoding='utf-8-sig') as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping with 'names'.")

    names = data.get("names")
    if isinstance(names, dict):
        by_id = {}
        for raw_id, name in names.items():
            if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
                raise ValueError(f"{path}: invalid class ID {raw_id!r}.")
            try:
                class_id = int(raw_id)
            except ValueError:
                raise ValueError(f"{path}: invalid class ID {raw_id!r}.") from None
            if class_id < 0 or class_id in by_id:
                raise ValueError(f"{path}: negative or duplicate class ID {raw_id!r}.")
            by_id[class_id] = name
        if set(by_id) != set(range(len(by_id))):
            raise ValueError(f"{path}: class IDs must be consecutive starting at 0.")
        names = [by_id[i] for i in range(len(by_id))]

    if not isinstance(names, list) or not names:
        raise ValueError(f"{path}: 'names' must be a nonempty list or ID mapping.")
    seen = set()
    for name in names:
        if not isinstance(name, str) or not normalize(name):
            raise ValueError(f"{path}: class names must be nonempty strings.")
        key = normalize(name)
        if key in seen:
            raise ValueError(f"{path}: ambiguous class name {name!r} after normalization.")
        seen.add(key)
    if "nc" in data and data["nc"] != len(names):
        raise ValueError(f"{path}: 'nc' does not match the number of names.")
    return names


def build_remap(source_classes, name_to_target):
    """Map each source class id -> canonical target id via normalized name."""
    remap = {}
    for src_id, name in enumerate(source_classes):
        key = normalize(name)
        if key not in name_to_target:
            raise ValueError(
                f"Class '{name}' not found in canonical classes. "
                f"Update {REFERENCE_DIR}/data.yaml or check the source."
            )
        remap[src_id] = name_to_target[key]
    return remap


def remap_label_file(src_path, dst_path, remap):
    """Rewrite the leading class id of each line, preserving bbox coords."""
    with open(src_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    out_lines = []
    for line_number, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        try:
            src_id = int(parts[0])
        except ValueError:
            raise ValueError(
                f"{src_path}:{line_number}: invalid class ID {parts[0]!r}."
            ) from None
        if src_id not in remap:
            raise ValueError(
                f"{src_path}:{line_number}: class ID {src_id} is not defined in data.yaml."
            )
        parts[0] = str(remap[src_id])
        out_lines.append(" ".join(parts))

    with open(dst_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(out_lines))
        if out_lines:
            f.write("\n")


def merge_datasets():
    # Canonical class list + normalized-name lookup.
    canonical = read_classes(REFERENCE_DIR)
    name_to_target = {normalize(n): i for i, n in enumerate(canonical)}
    print(f"Canonical classes ({len(canonical)}): {canonical}")
    # Validate every class list before copying any images or labels.
    source_remaps = [
        (src_dir, build_remap(read_classes(src_dir), name_to_target))
        for src_dir in SOURCE_DIRS
    ]

    out_images = os.path.join(OUTPUT_DIR, "images")
    out_labels = os.path.join(OUTPUT_DIR, "labels")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)

    total_images = 0
    total_labels = 0

    for src_dir, remap in source_remaps:
        is_identity = all(k == v for k, v in remap.items())

        images_dir = os.path.join(src_dir, "images")
        labels_dir = os.path.join(src_dir, "labels")

        img_count = 0
        lbl_count = 0

        for img_name in os.listdir(images_dir):
            if not img_name.lower().endswith(IMAGE_EXTS):
                continue

            # Copy image (keep name; already unique across datasets).
            shutil.copy2(
                os.path.join(images_dir, img_name),
                os.path.join(out_images, img_name),
            )
            img_count += 1

            # Remap matching label if it exists; images without labels are
            # kept as background/negative examples.
            label_name = os.path.splitext(img_name)[0] + ".txt"
            src_label = os.path.join(labels_dir, label_name)
            if os.path.exists(src_label):
                remap_label_file(
                    src_label,
                    os.path.join(out_labels, label_name),
                    remap,
                )
                lbl_count += 1
            else:
                print(f"  Note: no label for {img_name} (kept as background)")

        total_images += img_count
        total_labels += lbl_count
        print(
            f"{src_dir}: {img_count} images, {lbl_count} labels "
            f"({'identity' if is_identity else 'remapped'})"
        )

    # Write merged classes.txt and data.yaml.
    with open(os.path.join(OUTPUT_DIR, "classes.txt"), 'w', encoding='utf-8') as f:
        f.write("\n".join(canonical) + "\n")

    with open(os.path.join(OUTPUT_DIR, "data.yaml"), 'w', encoding='utf-8') as f:
        yaml.safe_dump(
            {"path": os.path.abspath(OUTPUT_DIR), "train": "images", "val": "images",
             "nc": len(canonical), "names": dict(enumerate(canonical))},
            f, sort_keys=False, allow_unicode=True,
        )

    print(
        f"\nDone. Merged {total_images} images and {total_labels} labels "
        f"into {OUTPUT_DIR}."
    )


if __name__ == "__main__":
    merge_datasets()
