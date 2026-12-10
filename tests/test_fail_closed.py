"""A deployment without checkpoints must refuse to predict, not guess.

Regression cover for the placeholder result the classifier used to return
("glioma" at 25% per class with HTTP 200) when no checkpoint loaded.
"""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from server import app as app_module
from server.classifier import CLASS_NAMES, ModelsNotReadyError, TumorClassifier
from server.config import AppSettings


def _scan(size: int = 224) -> Image.Image:
    """Deterministic greyscale image; contents are irrelevant to these tests."""
    rng = np.random.default_rng(0)
    return Image.fromarray((rng.random((size, size)) * 255).astype("uint8"))


def _upload(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


class _ConstantLogits(torch.nn.Module):
    """Stand-in for a trained network so the ready path stays cheap to test."""

    def forward(self, x):  # noqa: D401 - nn.Module protocol
        return torch.tensor([[0.0, 4.0, -2.0, 1.0]]).repeat(x.shape[0], 1)


# ---------------------------------------------------------------------------
# Classifier level
# ---------------------------------------------------------------------------
def test_classifier_is_not_ready_with_empty_models_dir(tmp_path):
    classifier = TumorClassifier(models_dir=str(tmp_path / "models"))
    assert classifier.is_ready is False
    assert classifier.status()["ready"] is False


def test_predict_raises_when_no_checkpoint_loaded(tmp_path):
    classifier = TumorClassifier(models_dir=str(tmp_path / "models"))
    with pytest.raises(ModelsNotReadyError):
        classifier.predict(_scan())


def test_predict_raises_when_models_dir_is_missing(tmp_path):
    classifier = TumorClassifier(models_dir=str(tmp_path / "does-not-exist"))
    with pytest.raises(ModelsNotReadyError):
        classifier.predict(_scan(), use_tta=False)


def test_gradcam_returns_none_without_checkpoints(tmp_path):
    classifier = TumorClassifier(models_dir=str(tmp_path / "models"))
    assert classifier.generate_gradcam(_scan()) is None


def test_predict_still_works_when_a_model_is_loaded(tmp_path):
    classifier = TumorClassifier(models_dir=str(tmp_path / "models"))
    classifier.models["resnet50"] = _ConstantLogits()

    result = classifier.predict(_scan(), use_tta=False)

    assert result["predicted_class"] in CLASS_NAMES
    assert result["predicted_class"] == "meningioma"
    assert abs(sum(result["probabilities"].values()) - 100.0) < 0.5


# ---------------------------------------------------------------------------
# HTTP level
# ---------------------------------------------------------------------------
@pytest.fixture
def client_without_models(tmp_path, monkeypatch):
    monkeypatch.setattr(
        app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models"))
    )
    app = app_module.create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def _post_scan(client, path):
    return client.post(
        path,
        data={"file": (_upload(_scan()), "scan.png")},
        content_type="multipart/form-data",
    )


@pytest.mark.parametrize("path", ["/api/predict", "/api/explain", "/api/analyze"])
def test_prediction_routes_return_503_without_models(client_without_models, path):
    response = _post_scan(client_without_models, path)

    assert response.status_code == 503
    body = response.get_json()
    assert body["error"] == "models_not_loaded"
    assert "predicted_class" not in body
    assert "glioma" not in response.get_data(as_text=True)


def test_health_reports_degraded_without_models(client_without_models):
    body = client_without_models.get("/api/health").get_json()

    assert body["status"] == "degraded"
    assert body["models_loaded"] is False
    assert body["num_models"] == 0


def test_index_does_not_advertise_prediction_without_models(client_without_models):
    body = client_without_models.get("/").get_json()

    assert body["models_loaded"] is False
    assert body["prediction_available"] is False
