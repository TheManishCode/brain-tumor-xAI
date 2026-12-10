"""Test-time views must stay inside the anatomy the scanner can produce.

An axial MRI cannot arrive vertically flipped or rotated by 90 degrees, so a
view that does that asks the network about an image that does not exist.
"""

import numpy as np
import pytest
from PIL import Image

from server.classifier import TumorClassifier


def _band_scan(size: int = 224, band=(40, 70)) -> Image.Image:
    """Bright horizontal band in the upper third, dark elsewhere."""
    array = np.full((size, size), 20, dtype=np.uint8)
    array[band[0]:band[1], :] = 220
    return Image.fromarray(array).convert("RGB")


@pytest.fixture(scope="module")
def classifier(tmp_path_factory):
    return TumorClassifier(models_dir=str(tmp_path_factory.mktemp("models")))


def _profile(tensor):
    """Row and column means of the channel-averaged, still-normalised view."""
    grey = tensor.mean(dim=0).numpy()
    return grey.mean(axis=1), grey.mean(axis=0)


def test_tta_views_keep_the_band_horizontal_and_high(classifier):
    scan = _band_scan()

    for index, transform in enumerate(classifier.tta_transforms):
        rows, columns = _profile(transform(scan))

        assert int(rows.argmax()) < 112, (
            f"view {index} moved the top band to row {int(rows.argmax())}: "
            "a vertical flip or a 180 degree rotation is in the TTA set"
        )
        assert rows[:112].mean() - rows[112:].mean() > 0.2, (
            f"view {index} no longer separates top from bottom: "
            "a 90 or 270 degree rotation is in the TTA set"
        )
        # A small in-plane rotation tilts the band a little; a 90 degree
        # rotation would make whole columns bright and blow this up.
        assert columns.std() < 0.5, (
            f"view {index} turned the horizontal band vertical"
        )


def test_tta_set_is_seven_views(classifier):
    assert len(classifier.tta_transforms) == 7


def test_tta_views_are_three_channel_224(classifier):
    for transform in classifier.tta_transforms:
        assert transform(_band_scan()).shape == (3, 224, 224)
