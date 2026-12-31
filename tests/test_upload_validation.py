"""An upload is judged before a model sees it, and a failure does not hand the decoder's error text to the caller."""

import io
from types import SimpleNamespace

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
        path,
        data={"file": (io.BytesIO(b"not an image at all"), "scan.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body == {
        "success": False,
        "error": "unreadable_image",
        "detail": "the upload is not a readable image",
    }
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


@pytest.fixture
def chat_client(tmp_path, monkeypatch):
    """A client whose chatbot exists, so the chat route reaches its own input checks."""

    class _Echo:
        def chat(self, message, session_id, analysis_context=None):
            return {"answer": f"echo: {message}", "session_id": session_id}

    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    import server.chatbot as chatbot_module

    monkeypatch.setattr(chatbot_module, "create_chatbot", lambda path: _Echo())
    app = app_module.create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_a_chat_message_that_is_not_a_string_is_refused(chat_client):
    response = chat_client.post("/api/chat", json={"message": 5})
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_message"


def test_an_overlong_chat_message_is_refused_with_the_limit(chat_client):
    response = chat_client.post("/api/chat", json={"message": "x" * 5000})
    assert response.status_code == 400
    body = response.get_json()
    assert body["error"] == "message_too_long" and "4000" in body["detail"]


def test_an_overlong_session_id_is_refused(chat_client):
    response = chat_client.post(
        "/api/chat", json={"message": "when is it?", "session_id": "s" * 200}
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_session_id"


def test_a_normal_question_still_reaches_the_chatbot(chat_client):
    response = chat_client.post(
        "/api/chat", json={"message": "how long do you hold seats?", "session_id": "abc"}
    )
    assert response.status_code == 200
    assert response.get_json()["answer"] == "echo: how long do you hold seats?"


def test_a_failed_explanation_reports_it_without_the_error_text(tmp_path, monkeypatch):
    class _Broken:
        def __init__(self, **kwargs):
            raise RuntimeError("cannot load /srv/models/resnet50.pt: unexpected key in state dict")

    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(TumorClassifier, "is_ready", property(lambda self: True))
    monkeypatch.setattr(
        TumorClassifier,
        "predict",
        lambda self, image, use_tta=True: {
            "predicted_class": "notumor",
            "confidence": 99.0,
            "probabilities": {"glioma": 0.0, "meningioma": 0.0, "notumor": 99.0, "pituitary": 1.0},
            "metadata": {},
        },
    )
    import server.explainability as explainability_module

    monkeypatch.setattr(explainability_module, "ExplainabilityEngine", _Broken)
    app = app_module.create_app()
    app.config.update(TESTING=True)
    response = app.test_client().post(
        "/api/analyze", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["explainability_error"] == "the explanation could not be produced"
    assert "state dict" not in response.get_data(as_text=True)
    assert "/srv/models" not in response.get_data(as_text=True)


def test_a_scan_that_carries_its_rotation_in_exif_is_turned_upright():
    """A photograph of a film or a printed scan carries its rotation in EXIF, and the decoder returns it on its side.

    The model was trained on upright images, so a sideways one is a different picture to it than the one the person
    sent. The rotation is applied where the file is decoded, which is the one place every scan passes through.
    """
    buffer = io.BytesIO()
    image = Image.new("RGB", (40, 20), color=128)
    exif = Image.Exif()
    exif[274] = 6  # orientation: rotate 90 degrees clockwise
    image.save(buffer, format="JPEG", exif=exif)
    buffer.seek(0)

    opened = app_module._open_scan(SimpleNamespace(stream=buffer))

    assert opened.size == (20, 40)


def test_an_analysis_says_when_the_server_cannot_explain(tmp_path, monkeypatch):
    """A caller that asked for explainability and received neither an explanation nor a reason cannot tell a server
    without that support from a request that never asked for it, and the panel it draws is simply empty.

    The flag is decided once, when the app is built, so this test builds its own client instead of using the shared one.
    """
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
    real_find_spec = app_module.importlib.util.find_spec
    monkeypatch.setattr(
        app_module.importlib.util,
        "find_spec",
        lambda name, *args, **kwargs: None
        if name == "server.explainability"
        else real_find_spec(name, *args, **kwargs),
    )
    app = app_module.create_app()
    app.config.update(TESTING=True)

    response = app.test_client().post(
        "/api/analyze", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    )
    body = response.get_json()

    assert body["success"] is True
    assert "explainability" not in body
    assert "explainability_error" in body


def test_health_says_when_the_assistant_is_not_configured(tmp_path, monkeypatch):
    """A deployment whose assistant could not be built answered 503 on every chat call while /api/health called itself
    healthy and said nothing about the assistant at all, so a monitor had nothing to watch."""
    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(TumorClassifier, "is_ready", property(lambda self: True))
    from server import chatbot as chatbot_module

    def unavailable(*args, **kwargs):
        raise RuntimeError("no assistant is configured here")

    monkeypatch.setattr(chatbot_module, "create_chatbot", unavailable, raising=False)
    monkeypatch.setattr(chatbot_module, "AIChatbot", unavailable, raising=False)
    app = app_module.create_app()
    app.config.update(TESTING=True)

    body = app.test_client().get("/api/health").get_json()

    assert body["chatbot_available"] is False


def test_a_prediction_says_when_it_carries_no_heat_map(ready_client, monkeypatch):
    """Asked for a heat map and given none, with nothing said: the same silence the analysis route had, on the route a
    client calls most, where the overlay simply never appears."""
    body = ready_client.post(
        "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    ).get_json()
    assert body["success"] is True
    assert "gradcam" not in body
    assert "gradcam_error" in body

    def no_gradients(self, image):
        raise RuntimeError("no gradients here")

    monkeypatch.setattr(TumorClassifier, "generate_gradcam", no_gradients)
    failed = ready_client.post(
        "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    ).get_json()
    assert failed["success"] is True
    assert "gradcam_error" in failed


@pytest.mark.parametrize("path", ["/api/predict", "/api/explain", "/api/analyze"])
def test_an_upload_with_no_filename_is_refused_the_same_way_on_every_route(ready_client, path):
    """`/api/explain` was the one route that skipped the check, so a field with no filename reached the decoder and came
    back as an unreadable image instead of the file that was never named."""
    response = ready_client.post(
        path, data={"file": (io.BytesIO(b"anything"), "")}, content_type="multipart/form-data"
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "file_empty"


def test_an_explanation_says_when_it_carries_no_heat_map(ready_client):
    """This route exists to return a heat map; when the model has none to give it answered `heatmap: null` and nothing
    else, which reads as a broken client rather than as a server that cannot draw one."""
    body = ready_client.post(
        "/api/explain", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    ).get_json()

    assert body["success"] is True
    assert body["heatmap"] is None
    assert "heatmap_error" in body


def test_a_scan_reports_how_long_it_took_on_every_route_that_runs_one(ready_client):
    """`/api/analyze` reported `processing_time` and the two routes that answer faster did not, so a client timing the
    service had to measure around the request instead of reading the answer."""
    for path in ("/api/predict", "/api/explain"):
        body = ready_client.post(
            path, data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
        ).get_json()
        assert body["success"] is True
        assert isinstance(body["processing_time"], float)
        assert body["processing_time"] >= 0


def test_the_explanation_runs_inside_the_one_inference_slot(tmp_path, monkeypatch):
    """The slot exists so one forward pass runs at a time. The analysis route took the slot around the prediction and
    then computed the explanation outside it, and that explanation runs a forward pass per model, so a second scan could
    run beside it on the same weights."""
    import threading

    monkeypatch.setattr(
        app_module,
        "SETTINGS",
        AppSettings(models_dir=str(tmp_path / "models"), max_concurrent_inferences=1, max_waiting_inferences=0),
    )
    monkeypatch.setattr(TumorClassifier, "is_ready", property(lambda self: True))
    names = app_module.CLASS_NAMES
    scores = {name: 100.0 / len(names) for name in names}
    monkeypatch.setattr(
        TumorClassifier,
        "predict",
        lambda self, image, use_tta=True: {
            "predicted_class": names[0],
            "confidence": scores[names[0]],
            "probabilities": scores,
            "metadata": {},
        },
    )
    monkeypatch.setattr(TumorClassifier, "generate_gradcam", lambda self, image: None)
    monkeypatch.setattr(TumorClassifier, "preprocessor", type("P", (), {"preprocess": staticmethod(lambda image: image)})(),
                        raising=False)
    monkeypatch.setattr(TumorClassifier, "transform", staticmethod(lambda image: image), raising=False)
    monkeypatch.setattr(TumorClassifier, "models", {"stub": type("M", (), {
        "__call__": lambda self, tensor: __import__("numpy").zeros((1, 4)),
    })()}, raising=False)
    monkeypatch.setattr(TumorClassifier, "device", "cpu", raising=False)

    inside = threading.Event()
    release = threading.Event()
    seen: list[bool] = []

    class SlowEngine:
        def __init__(self, **kwargs):
            pass

        def explain(self, **kwargs):
            seen.append(True)
            inside.set()
            release.wait(5)
            return {"methods": {}}

    monkeypatch.setattr(app_module, "ExplainabilityEngine", SlowEngine, raising=False)
    import server.explainability as explainability_module

    monkeypatch.setattr(explainability_module, "ExplainabilityEngine", SlowEngine)

    app = app_module.create_app()
    app.config.update(TESTING=True)
    first = app.test_client()
    second = app.test_client()

    result: dict[str, object] = {}

    def analyze():
        result["response"] = first.post(
            "/api/analyze", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
        ).status_code

    worker = threading.Thread(target=analyze)
    worker.start()
    assert inside.wait(5), "the explanation never ran"
    busy = second.post(
        "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
    )
    release.set()
    worker.join(5)

    assert busy.status_code == 503, "a second scan ran while the explanation held the weights"
    assert result["response"] == 200
