"""Shared validation and prediction loops for both DeepLab graph variants."""

import os
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np
import tensorflow as tf
from PIL import Image

from .label_utils import decode_labels


def _steps(size, requested):
    if not size or not 0 <= requested <= size:
        raise ValueError("Choose zero for the entire list or a positive step count within the list")
    return requested or size


def prediction_names(images, requested=0):
    """Match the unshuffled queue order without assuming a directory depth."""
    count = _steps(len(images), requested)
    names = [PurePosixPath(str(image).replace("\\", "/")).stem for image in images[:count]]
    if not all(names) or len({name.casefold() for name in names}) != count:
        raise ValueError("Input image names must give unique prediction filenames")
    return names


@contextmanager
def _running(model, checkpoint_step):
    model.sess.run(tf.global_variables_initializer())
    model.sess.run(tf.local_variables_initializer())
    checkpoint = os.path.join(str(model.conf.modeldir), "model.ckpt-" + str(checkpoint_step))
    model.load(model.loader, checkpoint)
    threads = tf.train.start_queue_runners(coord=model.coord, sess=model.sess)
    try:
        yield
    finally:
        model.coord.request_stop()
        model.coord.join(threads)


def validate(model):
    count = _steps(model.validation_count, model.conf.valid_num_steps)
    classes = model.conf.num_classes
    matrix = np.zeros((classes, classes), dtype=np.int64)
    with _running(model, model.conf.valid_step):
        for step in range(count):
            _, _, _, batch = model.sess.run([
                model.pred, model.accu_update_op, model.mIou_update_op, model.confusion_matrix,
            ])
            matrix += batch
            if step % 100 == 0:
                print("step", step)
        print("Pixel Accuracy:", format(model.accu.eval(session=model.sess), ".3f"))
        print("Mean IoU:", format(model.mIoU.eval(session=model.sess), ".3f"))
        model.compute_IoU_per_class(matrix)


def report_iou(matrix):
    scores = []
    for index, positive in enumerate(np.diag(matrix)):
        union = matrix[index].sum() + matrix[:, index].sum() - positive
        if union:
            scores.append(positive / union)
            print("class", str(index) + ":", format(scores[-1], ".3f"))
        else:
            print("class", str(index) + ":", "unavailable")
    print("mIoU:", format(np.mean(scores), ".3f") if scores else "unavailable")


def predict(model):
    names = prediction_names(model.prediction_images, model.conf.test_num_steps)
    root = Path(model.conf.out_dir)
    raw = root / "prediction"
    visual = root / "visual_prediction"
    raw.mkdir(parents=True, exist_ok=True)
    if model.conf.visual:
        visual.mkdir(parents=True, exist_ok=True)
    with _running(model, model.conf.test_step):
        for step, name in enumerate(names):
            preds = model.sess.run(model.pred)
            Image.fromarray(preds[0, :, :, 0]).save(str(raw / (name + "_mask.png")))
            if model.conf.visual:
                mask = decode_labels(preds, num_classes=model.conf.num_classes)
                Image.fromarray(mask[0]).save(str(visual / (name + "_mask_visual.png")))
            if step % 100 == 0:
                print("step", step)
    print("Saved", len(names), "predictions to", root)
