"""One loaded model, one forward pass at a time: a second scan waits, and past the wait limit it is told to retry."""

import io
import threading

import pytest
from PIL import Image

from server import app as app_module
from server.classifier import TumorClassifier
from server.config import AppSettings


def _png() -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("L", (32, 32), color=128).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


@pytest.fixture
def busy_client(tmp_path, monkeypatch):
    """A client whose classifier blocks inside predict until the test releases it, so a second request meets a full slot."""
    monkeypatch.setattr(
        app_module,
        "SETTINGS",
        AppSettings(
            models_dir=str(tmp_path / "models"),
            max_concurrent_inferences=1,
            max_waiting_inferences=0,
        ),
    )
    monkeypatch.setattr(TumorClassifier, "is_ready", property(lambda self: True))
    started = threading.Event()
    release = threading.Event()

    def blocking_predict(self, image, use_tta=True):
        started.set()
        assert release.wait(timeout=10), "the test never released the first scan"
        return {
            "predicted_class": "notumor",
            "confidence": 99.0,
            "probabilities": {"notumor": 99.0},
            "metadata": {},
        }

    monkeypatch.setattr(TumorClassifier, "predict", blocking_predict)
    monkeypatch.setattr(TumorClassifier, "generate_gradcam", lambda self, image: None)
    app = app_module.create_app()
    app.config.update(TESTING=True)
    return app.test_client(), started, release


def test_a_second_scan_while_the_model_is_busy_is_told_to_retry(busy_client):
    client, started, release = busy_client
    first: list[int] = []

    def scan():
        response = client.post(
            "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
        )
        first.append(response.status_code)

    worker = threading.Thread(target=scan)
    worker.start()
    try:
        assert started.wait(timeout=10), "the first scan never reached the model"
        refused = client.post(
            "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
        )
        assert refused.status_code == 503
        assert refused.headers["Retry-After"] == "1"
        assert refused.get_json()["error"] == "server_busy"
    finally:
        release.set()
        worker.join(timeout=10)
    assert first == [200]


def test_the_slot_is_released_after_a_scan_so_the_next_one_runs(busy_client):
    client, _started, release = busy_client
    release.set()  # nothing blocks now: every scan returns immediately
    for _ in range(3):
        assert (
            client.post(
                "/api/predict",
                data={"file": (_png(), "scan.png")},
                content_type="multipart/form-data",
            ).status_code
            == 200
        )


def test_explain_honours_the_use_tta_flag_instead_of_always_using_it(tmp_path, monkeypatch):
    """A caller that asks for a single pass was given test-time augmentation anyway, and nothing said so."""
    seen: dict[str, bool] = {}
    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(TumorClassifier, "is_ready", property(lambda self: True))

    def record(self, image, use_tta=True):
        seen["use_tta"] = use_tta
        return {
            "predicted_class": "notumor",
            "confidence": 99.0,
            "probabilities": {"notumor": 99.0},
            "metadata": {},
        }

    monkeypatch.setattr(TumorClassifier, "predict", record)
    monkeypatch.setattr(TumorClassifier, "generate_gradcam", lambda self, image: None)
    app = app_module.create_app()
    app.config.update(TESTING=True)
    client = app.test_client()

    assert (
        client.post(
            "/api/explain",
            data={"file": (_png(), "scan.png"), "use_tta": "false"},
            content_type="multipart/form-data",
        ).status_code
        == 200
    )
    assert seen["use_tta"] is False
