import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import generate_dataset_txt as generator


class ManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="different root ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for folder, split in [("leftImg8bit", name) for name in generator.COUNTS] + [
                (folder, split) for split, folder in generator.LABELS.values()]:
            directory = self.root / folder / split / "city"
            directory.mkdir(parents=True)
            suffix = "" if folder == "leftImg8bit" else "_labelTrainIds"
            for frame in ["002", "001"]:
                (directory / ("city_{}_{}{}.png".format(frame, folder, suffix))).touch()

    def test_subset_and_combined_lists(self):
        lists = generator.build_lists(str(self.root) + os.sep, subset=True)
        self.assertEqual(lists["test"][0], "/leftImg8bit/test/city/city_001_leftImg8bit.png")
        self.assertEqual(lists["train"], lists["train_fine"] + lists["train_extra"])
        self.assertEqual(lists["val"], lists["val_fine"])
        generator.write_lists(self.root / "lists", lists)
        for name, rows in lists.items():
            result = (self.root / "lists" / (name + ".txt")).read_text().splitlines()
            self.assertEqual(rows, result)
            for row in rows:
                for file in row.split():
                    self.assertTrue((self.root / file.lstrip("/")).is_file())

    def test_identical_counts_cannot_hide_wrong_frame(self):
        path = self.root / "gtFine/train/city/city_001_gtFine_labelTrainIds.png"
        path.rename(path.with_name("city_003_gtFine_labelTrainIds.png"))
        with self.assertRaisesRegex(ValueError, "Unpaired train_fine"):
            generator.build_lists(self.root, subset=True)

    def test_strict_counts_survive_optimized_python(self):
        with self.assertRaisesRegex(ValueError, "count"):
            generator.build_lists(self.root)

    def test_environment_and_read_only_check(self):
        with patch.dict(os.environ, {"CITYSCAPES_DATASET": str(self.root)}), patch(
                "sys.argv", ["generate_dataset_txt.py", "--subset", "--check-only"]):
            generator.main()
        self.assertFalse((self.root / "dataset").exists())

    def test_bundled_manifests(self):
        base = Path(__file__).parent
        lists = {path.stem: path.read_text().splitlines() for path in base.glob("*.txt")}
        self.assertEqual(lists["train"], lists["train_fine"] + lists["train_extra"])
        self.assertEqual(lists["val"], lists["val_fine"])
        self.assertEqual(len(set(lists["test"])), generator.COUNTS["test"])
        for name, (split, folder) in generator.LABELS.items():
            self.assertEqual(len(set(lists[name])), generator.COUNTS[split])
            for pair in lists[name]:
                image, label = pair.split()
                self.assertTrue(image.startswith("/leftImg8bit/{}/".format(split)))
                expected = image.replace("/leftImg8bit/", "/" + folder + "/").replace(
                    "_leftImg8bit.png", "_" + folder + "_labelTrainIds.png")
                self.assertEqual(label, expected)
