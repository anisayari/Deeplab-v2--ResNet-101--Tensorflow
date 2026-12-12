"""Exercise both model loops with synthetic masks and no TensorFlow installation."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

network = ModuleType("network")
network.Deeplab_v2 = MagicMock()
with patch.dict("sys.modules", {"network": network, "tensorflow": MagicMock()}):
    from model import Model
    from model_msc import Model_msc
    from utils import image_reader, read_labeled_image_list
    from utils.evaluation import prediction_names


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "entries.txt"
        self.manifest.write_text(
            "/leftImg8bit/test/demo/a.001.png\n/leftImg8bit/test/demo/b.002.png\n", encoding="utf-8"
        )

    def model(self, cls, *, steps=2, visual=False):
        conf = SimpleNamespace(
            num_classes=3, out_dir=str(self.root / cls.__name__), visual=visual,
            valid_step=7, test_step=11, valid_num_steps=steps, test_num_steps=steps,
            test_data_list=str(self.manifest), modeldir="weights",
        )
        model = cls(Mock(), conf)
        model.predict_setup = Mock()
        model.test_setup = Mock()
        model.load = Mock()
        model.loader = object()
        model.coord = Mock()
        model.pred = object()
        model.prediction_images, _ = read_labeled_image_list("", self.manifest)
        model.validation_count = len(model.prediction_images)
        return model

    def test_raw_and_visual_predictions_use_frame_names(self):
        for cls in (Model, Model_msc):
            with self.subTest(model=cls.__name__):
                model = self.model(cls, visual=True)
                root = Path(model.conf.out_dir)
                (root / "prediction").mkdir(parents=True)
                (root / "visual_prediction").mkdir()
                model.sess.run.side_effect = [None, None, *[
                    np.full((1, 2, 2, 1), value, dtype=np.uint8) for value in (1, 2)
                ]]
                model.predict()
                raw = sorted((root / "prediction").glob("*.png"))
                self.assertEqual([p.name for p in raw], ["a.001_mask.png", "b.002_mask.png"])
                for value, path in enumerate(raw, 1):
                    with Image.open(path) as image:
                        self.assertEqual(image.getpixel((0, 0)), value)
                    self.assertTrue((root / "visual_prediction" / path.name.replace("mask", "mask_visual")).exists())
                model.load.assert_called_once_with(model.loader, str(Path("weights") / "model.ckpt-11"))
                model.coord.request_stop.assert_called_once()
                model.coord.join.assert_called_once()

    def test_zero_uses_the_whole_list_and_an_existing_output_root(self):
        for cls in (Model, Model_msc):
            model = self.model(cls, steps=0)
            root = Path(model.conf.out_dir)
            root.mkdir()
            model.sess.run.side_effect = [None, None] + [np.zeros((1, 1, 1, 1), dtype=np.uint8)] * 2
            model.predict()
            self.assertEqual(len(list((root / "prediction").glob("*.png"))), 2)

    def test_invalid_steps_and_collisions_fail_before_loading_weights(self):
        for manifest, steps in [("/a/a.jpg\n/b/b.jpg\n", 3), ("/a/shared.jpg\n/b/shared.png\n", 2)]:
            self.manifest.write_text(manifest, encoding="utf-8")
            model = self.model(Model, steps=steps)
            with self.assertRaises(ValueError):
                model.predict()
            model.load.assert_not_called()

    def test_inference_failure_releases_queue_workers(self):
        model = self.model(Model)
        model.sess.run.side_effect = [None, None, OSError("simulated failure")]
        with self.assertRaises(OSError):
            model.predict()
        model.coord.request_stop.assert_called_once()
        model.coord.join.assert_called_once()

    def test_whitespace_and_relative_entries_are_parsed_as_pairs(self):
        self.manifest.write_bytes("images/a.png   masks/a.png\r\n\n/b.png\t/c.png".encode("utf-8-sig"))
        images, masks = read_labeled_image_list(self.root, self.manifest)
        self.assertEqual(images, [str(self.root / "images/a.png"), str(self.root / "b.png")])
        self.assertEqual(masks, [str(self.root / "masks/a.png"), str(self.root / "c.png")])
        for bad in ["a b c", "a b\nc", "\n"]:
            self.manifest.write_text(bad, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_labeled_image_list("", self.manifest)

    def test_validation_counts_each_frame_once_and_skips_empty_classes(self):
        for cls in (Model, Model_msc):
            model = self.model(cls, steps=0)
            model.accu_update_op = model.mIou_update_op = model.confusion_matrix = object()
            model.accu = model.mIoU = Mock()
            model.accu.eval.return_value = 1.0
            matrix = np.diag([2, 1, 0])
            model.sess.run.side_effect = [None, None, (None, None, None, matrix), (None, None, None, matrix)]
            with redirect_stdout(io.StringIO()) as output:
                model.test()
            self.assertEqual(model.sess.run.call_count, 4)
            self.assertIn("mIoU: 1.000", output.getvalue())
            self.assertNotIn("nan", output.getvalue().lower())
            model.load.assert_called_once_with(model.loader, str(Path("weights") / "model.ckpt-7"))

    def test_graph_setup_uses_real_reader_list_and_requires_validation_masks(self):
        for cls in (Model, Model_msc):
            conf = SimpleNamespace(
                num_classes=3, out_dir=str(self.root / cls.__name__), visual=False,
                test_step=11, test_num_steps=0, ignore_label=255, encoder_name="deeplab",
                data_dir=str(self.root), test_data_list=str(self.manifest),
                valid_data_list=str(self.manifest), modeldir="weights",
            )
            model = cls(Mock(), conf)
            model.sess.run.side_effect = [None, None] + [np.zeros((1, 1, 1, 1), dtype=np.uint8)] * 2
            with patch.object(image_reader, "read_images_from_disk", return_value=(object(), object())):
                model.predict()
                self.assertEqual(len(model.prediction_images), 2)
                self.assertEqual(len(list((Path(conf.out_dir) / "prediction").glob("*.png"))), 2)
                with self.assertRaises(ValueError):
                    model.test_setup()

    def test_bundled_names_remain_unique_and_pascal_names_stay_compatible(self):
        for folder, split, count in [
            ("dataset_cityscapes", "test", 1525), ("dataset_cityscapes", "val", 500),
            ("dataset", "test", 1456), ("dataset", "val", 1449),
        ]:
            path = Path(__file__).parent / folder / f"{split}.txt"
            images, _ = read_labeled_image_list("", path)
            names = prediction_names(images)
            self.assertEqual(len(set(names)), count)
            self.assertEqual(prediction_names(images, 5), names[:5])
            if folder == "dataset":
                self.assertEqual(names, [image.split("/")[2].split(".")[0] for image in images])
