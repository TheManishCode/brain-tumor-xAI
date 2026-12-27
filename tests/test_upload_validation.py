"""An upload is judged before a model sees it, and a failure does not hand the decoder's error text to the caller."""

import io

import pytest
from PIL import Image

from server import app as app_module
from server.classifier import TumorClassifier
from server.config import AppSettings


def _png(size: int = 224) -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("L", (size, size), color=128).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


@pytest.fixture
def ready_client(tmp_path, monkeypatch):
    """A client whose classifier reports ready, so the upload checks are what the route reaches first."""
    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(TumorClassifier, "is_ready", property(lambda self: True))
    monkeypatch.setattr(
        TumorClassifier,
        "predict",
        lambda self, image, use_tta=True: {
            "predicted_class": "notumor",
            "confidence": 99.0,
            "probabilities": {"notumor": 99.0},
            "metadata": {},
        },
    )
    monkeypatch.setattr(TumorClassifier, "generate_gradcam", lambda self, image: None)
    app = app_module.create_app()
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.mark.parametrize("path", ["/api/predict", "/api/explain", "/api/analyze"])
def test_a_file_that_is_not_an_image_is_refused_with_one_sentence(ready_client, path):
    response = ready_client.post(
        path, data={"file": (io.BytesIO(b"not an image at all"), "scan.png")}, content_type="multipart/form-data"
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body == {"error": "unreadable_image", "detail": "the upload is not a readable image"}
    assert "cannot identify" not in response.get_data(as_text=True)


def test_an_image_format_a_scanner_would_not_produce_is_refused(ready_client):
    buffer = io.BytesIO()
    Image.new("P", (32, 32)).save(buffer, format="GIF")
    buffer.seek(0)
    response = ready_client.post(
        "/api/predict", data={"file": (buffer, "scan.gif")}, content_type="multipart/form-data"
    )
    assert response.status_code == 415
    assert response.get_json()["error"] == "unsupported_image_format"


def test_an_image_that_decodes_larger_than_the_pixel_limit_is_refused(ready_client, monkeypatch):
    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(max_image_pixels=1000))
    response = ready_client.post(
        "/api/predict", data={"file": (_png(224), "scan.png")}, content_type="multipart/form-data"
    )
    assert response.status_code == 413
    body = response.get_json()
    assert body["error"] == "image_too_large" and "50176 pixels" in body["detail"]


def test_a_model_failure_does_not_return_its_own_error_text(ready_client, monkeypatch):
    def explode(self, image, use_tta=True):
        raise RuntimeError("checkpoint tensor shape mismatch at layer 4")

    monkeypatch.setattr(TumorClassifier, "predict", explode)
    response = ready_client.post(
        "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    )
    assert response.status_code == 500
    body = response.get_json()
    assert body["error"] == "prediction_failed"
    assert "shape mismatch" not in response.get_data(as_text=True)


def test_a_readable_scan_still_reaches_the_model(ready_client):
    response = ready_client.post(
        "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    )
    assert response.status_code == 200
    assert response.get_json()["predicted_class"] == "notumor"
