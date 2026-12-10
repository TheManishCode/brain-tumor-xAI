"""A clone without `git lfs pull` leaves pointer files, not weights.

That is the state that used to answer "glioma" at 25% per class. The classifier
must come up unready and the API must refuse instead.
"""

import io

import numpy as np
from PIL import Image

from server import app as app_module
from server.classifier import TumorClassifier
from server.config import AppSettings

LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
    "size 295171766\n"
)


def test_lfs_pointer_checkpoint_leaves_the_classifier_unready(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "best_resnet50.pth").write_text(LFS_POINTER)

    classifier = TumorClassifier(models_dir=str(models))

    assert classifier.is_ready is False
    assert "resnet50" in classifier.load_errors


def test_api_refuses_with_only_pointer_checkpoints(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "best_resnet50.pth").write_text(LFS_POINTER)
    monkeypatch.setattr(
        app_module, "SETTINGS", AppSettings(models_dir=str(models))
    )
    client = app_module.create_app().test_client()

    buffer = io.BytesIO()
    Image.fromarray(
        (np.random.default_rng(0).random((64, 64)) * 255).astype("uint8")
    ).convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)

    response = client.post(
        "/api/predict",
        data={"file": (buffer, "scan.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert response.get_json()["error"] == "models_not_loaded"
