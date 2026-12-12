"""Generate deterministic Cityscapes lists for the DeepLab input reader."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


COUNTS = {"train": 2975, "val": 500, "train_extra": 19998, "test": 1525}
LABELS = {
    "train_fine": ("train", "gtFine"),
    "val_fine": ("val", "gtFine"),
    "train_coarse": ("train", "gtCoarse"),
    "val_coarse": ("val", "gtCoarse"),
    "train_extra": ("train_extra", "gtCoarse"),
}


def collect(root, folder, split):
    """Key images and annotations by city and frame, independent of path length."""
    directory = root / folder / split
    suffix = "_leftImg8bit.png" if folder == "leftImg8bit" else "_{}_labelTrainIds.png".format(folder)
    records = {}
    for path in directory.glob("*/*" + suffix):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if any(c.isspace() for c in relative):
            raise ValueError("Whitespace in a dataset entry: " + relative)
        key = (path.parent.name, path.name[:-len(suffix)])
        if not key[1] or key in records:
            raise ValueError("Empty or duplicate frame name: " + relative)
        records[key] = "/" + relative
    return records


def build_lists(root, subset=False):
    root = Path(root)
    images = {split: collect(root, "leftImg8bit", split) for split in COUNTS}
    for split, expected in COUNTS.items():
        count = len(images[split])
        if not count or (not subset and count != expected):
            raise ValueError("Unexpected image count for {}: {}".format(split, count))

    result = {"test": sorted(images["test"].values())}
    for name, (split, folder) in LABELS.items():
        labels = collect(root, folder, split)
        frames = images[split]
        mismatch = frames.keys() ^ labels.keys()
        if mismatch:
            city, frame = min(mismatch)
            raise ValueError("Unpaired {} frame: {}/{}".format(name, city, frame))
        result[name] = [frames[key] + " " + labels[key] for key in sorted(frames)]
    result["train"] = result["train_fine"] + result["train_extra"]
    result["val"] = result["val_fine"]
    return result


def write_lists(output, lists):
    """Stage every list before atomically replacing each destination file."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(output)) as temporary:
        for name, lines in lists.items():
            path = Path(temporary) / (name + ".txt")
            path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        for name in sorted(lists):
            filename = name + ".txt"
            os.replace(str(Path(temporary) / filename), str(output / filename))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("CITYSCAPES_DATASET"),
                        help="Cityscapes directory (default: CITYSCAPES_DATASET)")
    parser.add_argument("--output", help="Destination (default: ROOT/dataset)")
    parser.add_argument("--subset", action="store_true", help="Allow reduced counts for all required splits")
    parser.add_argument("--check-only", action="store_true", help="Validate without changing any lists")
    args = parser.parse_args()
    if not args.root:
        parser.error("Supply --root or set CITYSCAPES_DATASET")
    try:
        lists = build_lists(args.root, subset=args.subset)
        if not args.check_only:
            write_lists(args.output or Path(args.root) / "dataset", lists)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name in sorted(lists):
        print("{}: {} entries".format(name, len(lists[name])))


if __name__ == "__main__":
    main()
