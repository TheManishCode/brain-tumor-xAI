"""Every refusal leaves as JSON with a code, including the ones Flask raises before a route runs."""

import io

import pytest
from PIL import Image

from server import app as app_module
from server.classifier import TumorClassifier
from server.config import AppSettings


def _png(size: int = 32) -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("L", (size, size), color=128).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


@pytest.fixture
def ready_client(tmp_path, monkeypatch):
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
def test_a_request_with_no_file_is_refused_with_a_code_and_a_sentence(ready_client, path):
    response = ready_client.post(path, data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.get_json() == {
        "success": False,
        "error": "file_required",
        "detail": "attach the scan as the multipart field named file",
    }


@pytest.mark.parametrize("path", ["/api/predict", "/api/analyze"])
def test_an_upload_with_no_filename_is_refused_with_its_own_code(ready_client, path):
    response = ready_client.post(
        path, data={"file": (_png(), "")}, content_type="multipart/form-data"
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "file_empty"


def test_an_upload_over_the_limit_answers_json_rather_than_flasks_own_page(ready_client):
    ready_client.application.config["MAX_CONTENT_LENGTH"] = 256
    response = ready_client.post(
        "/api/predict", data={"file": (_png(256), "scan.png")}, content_type="multipart/form-data"
    )
    assert response.status_code == 413
    assert response.get_json() == {
        "success": False,
        "error": "upload_too_large",
        "detail": f"uploads are limited to {app_module.SETTINGS.max_upload_bytes} bytes",
    }
    assert "<html" not in response.get_data(as_text=True)


def test_an_unknown_path_and_a_wrong_method_are_json_too(ready_client):
    missing = ready_client.get("/api/does-not-exist")
    assert missing.status_code == 404
    assert missing.get_json()["error"] == "not_found"

    wrong_method = ready_client.get("/api/predict")
    assert wrong_method.status_code == 405
    assert wrong_method.get_json()["error"] == "method_not_allowed"


def test_a_chat_request_with_no_assistant_is_refused_with_a_code(tmp_path, monkeypatch):
    """Both chatbot constructions are made to fail, which is the server whose assistant was never configured."""
    from server import chatbot as chatbot_package

    def unavailable(*args, **kwargs):
        raise RuntimeError("no assistant here")

    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(chatbot_package, "create_chatbot", unavailable)
    monkeypatch.setattr(chatbot_package, "AIChatbot", unavailable)
    app = app_module.create_app()
    app.config.update(TESTING=True)
    client = app.test_client()

    response = client.post("/api/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert response.get_json() == {
        "success": False,
        "error": "chatbot_unavailable",
        "detail": "no assistant is configured on this server, so there is nothing to answer with",
    }
    status = client.get("/api/chat/status")
    assert status.get_json()["available"] is False
    assert status.get_json()["error"] == "chatbot_unavailable"


def test_health_says_whether_the_explainability_engine_loaded(ready_client):
    """A caller that gets a prediction but no explanation should be able to tell that from the health check, rather
    than from an answer that quietly lacks one."""
    body = ready_client.get("/api/health").get_json()
    assert body["explainability_available"] is True


@pytest.mark.parametrize("path", ["/api/predict", "/api/analyze"])
def test_a_form_flag_that_is_not_a_boolean_is_refused_rather_than_read_as_false(ready_client, path):
    """A typo in a form field used to switch the feature off silently, which looks like the model decided not to use it."""
    response = ready_client.post(
        path,
        data={"file": (_png(), "scan.png"), "use_tta": "maybe"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body["error"] == "invalid_flag"
    assert "use_tta" in body["detail"]


def test_an_analysis_payload_that_is_not_an_object_is_refused(ready_client):
    """`analysis` is the analysis result the question is about; a string is a client bug, and passing it through means
    the assistant answers a different question than the caller thinks it asked."""
    refused = ready_client.post(
        "/api/chat", json={"message": "what does this mean?", "analysis": "not-an-object"}
    )
    assert refused.status_code == 400
    assert refused.get_json()["error"] == "invalid_analysis"

    accepted = ready_client.post(
        "/api/chat", json={"message": "what does this mean?", "analysis": {"class": "glioma"}}
    )
    assert accepted.status_code != 400


def test_clearing_a_session_validates_the_session_id_like_the_chat_route_does(ready_client):
    """The chat route refuses a session_id that is not a short string; clear accepted anything and handed it to the
    assistant, so a bad id was discovered later, somewhere else."""
    refused = ready_client.post("/api/chat/clear", json={"session_id": 12345})
    assert refused.status_code == 400
    assert refused.get_json()["error"] == "invalid_session_id"

    assert ready_client.post("/api/chat/clear", json={"session_id": "abc"}).status_code != 400


@pytest.mark.parametrize("path", ["/api/chat/suggestions", "/api/chat/clear"])
def test_a_json_body_that_is_not_an_object_is_a_400_and_not_a_crash(ready_client, path):
    """A list or a string as the body reached `data.get` and raised, which is a 500 for something the caller can fix."""
    response = ready_client.post(path, json=[1, 2, 3])
    assert response.status_code == 400
    assert response.get_json()["error"] == "bad_request"


def test_health_reports_how_many_scans_the_server_will_hold_at_once(ready_client):
    """The slot limits decide whether a burst of scans is queued or refused, so an operator needs them from health."""
    body = ready_client.get("/api/health").get_json()
    assert body["max_concurrent_inferences"] == app_module.SETTINGS.max_concurrent_inferences
    assert body["max_waiting_inferences"] == app_module.SETTINGS.max_waiting_inferences


def test_every_error_body_carries_success_false(ready_client):
    """A result says `success: true`; an error that says nothing leaves a client branching on a key that is not there."""
    bodies = [
        ready_client.post("/api/predict", data={}, content_type="multipart/form-data").get_json(),
        ready_client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"nope"), "x.png")},
            content_type="multipart/form-data",
        ).get_json(),
        ready_client.post(
            "/api/chat", json={"message": "hi", "analysis": "not-an-object"}
        ).get_json(),
        ready_client.post("/api/chat/suggestions", json=[1, 2]).get_json(),
        ready_client.get("/api/does-not-exist").get_json(),
    ]
    assert all(body["success"] is False for body in bodies), bodies
    assert (
        ready_client.post(
            "/api/predict", data={"file": (_png(), "scan.png")}, content_type="multipart/form-data"
        ).get_json()["success"]
        is True
    )


def test_an_analysis_payload_bigger_than_the_limit_is_refused(ready_client):
    """The analysis is copied into the assistant's context, so an unbounded one is an unbounded prompt."""
    huge = {"prediction": {"display_name": "glioma"}, "notes": "x" * 40_000}
    response = ready_client.post(
        "/api/chat", json={"message": "what does this mean?", "analysis": huge}
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "analysis_too_large"


def test_the_suggestion_route_bounds_the_analysis_it_is_given_too(ready_client):
    """The chat route refuses an analysis bigger than the limit; suggestions passed the same object straight to the
    assistant, so the one route with a bound was the one a caller could route around."""
    huge = {"prediction": {"display_name": "glioma"}, "notes": "x" * 40_000}
    response = ready_client.post("/api/chat/suggestions", json={"analysis": huge})
    assert response.status_code == 400
    assert response.get_json()["error"] == "analysis_too_large"
    assert ready_client.post(
        "/api/chat/suggestions", json={"analysis": {"prediction": {"display_name": "glioma"}}}
    ).status_code == 200


def test_every_success_body_says_so(ready_client):
    """An error body carries `success: false` on every route; three success bodies carried no `success` at all, so a
    client branching on that key read them as undefined rather than as a result."""
    bodies = [
        ready_client.get("/api/health").get_json(),
        ready_client.post("/api/chat/suggestions", json={}).get_json(),
        ready_client.get("/api/chat/status").get_json(),
    ]
    for body in bodies:
        assert body.get("success") is True, body


def test_health_is_degraded_when_the_assistant_is_missing(tmp_path, monkeypatch):
    """Health answered `status: healthy` with the models loaded and no assistant at all, while every chat route answered
    503, so a monitor that watched the status saw a healthy service."""
    from server import chatbot as chatbot_module

    monkeypatch.setattr(app_module, "SETTINGS", AppSettings(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(app_module.TumorClassifier, "is_ready", property(lambda self: True))

    def unavailable(*args, **kwargs):
        raise RuntimeError("no assistant is configured here")

    monkeypatch.setattr(chatbot_module, "create_chatbot", unavailable, raising=False)
    monkeypatch.setattr(chatbot_module, "AIChatbot", unavailable, raising=False)
    app = app_module.create_app()
    app.config.update(TESTING=True)

    body = app.test_client().get("/api/health").get_json()

    assert body["models_loaded"] is True
    assert body["chatbot_available"] is False
    assert body["status"] == "degraded"
