"""
MidLens Flask Application
=========================
HTTP API for brain tumor classification, explainability, and AI chatbot.

Routes
------
GET  /                  → Service information
GET  /api/health        → Health check
POST /api/predict       → Classify an MRI image
POST /api/explain       → Generate Grad-CAM explanation
POST /api/analyze       → Full analysis with multi-method XAI
POST /api/chat          → AI chatbot (agentic RAG)
POST /api/chat/suggestions → Suggested questions
POST /api/chat/clear    → Clear chat session
GET  /api/chat/status   → Chatbot status
"""

import importlib.util
import json
import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory  # type: ignore[import-not-found]
from flask_cors import CORS  # type: ignore[import-not-found]
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from .classifier import ModelsNotReadyError, TumorClassifier
from .config import CLASS_NAMES, SETTINGS

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "BMP", "TIFF", "WEBP"})

# One code per refusal, so a client can branch on the error instead of matching prose. Every error body carries the
# same two keys: `error` is the code, `detail` is the sentence a person can read.
FRAMEWORK_ERROR_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    413: "upload_too_large",
    415: "unsupported_media_type",
    500: "server_error",
}


class ServerBusyError(Exception):
    """No inference slot free: the server already holds as many scans in flight as it will, with no room to wait."""


class UploadError(Exception):
    """An upload that is refused before any model sees it: the status, a code and a message safe to show."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


TRUTHY = frozenset({"true", "1", "yes", "on"})
FALSY = frozenset({"false", "0", "no", "off"})


def _flag(form, name: str, *, default: bool) -> bool:
    """One boolean form field, refusing a value that is not a boolean.

    The old reading was ``value == "true"``, which quietly treated every other string - a typo, an empty field, a
    capitalised ``True`` - as false. A feature that silently switches itself off looks like the model decided not to use
    it, so an unreadable value is a 400 naming the field instead.
    """
    raw = form.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in TRUTHY:
        return True
    if value in FALSY:
        return False
    raise UploadError(400, "invalid_flag", f"{name} must be true or false, not {raw.strip()!r}")


def _object_body() -> dict | None:
    """The JSON body when it is an object, and None when it is anything else.

    `request.get_json() or {}` reads as tolerant and is not: a list or a string is truthy, so `data.get` raises
    AttributeError and the caller gets a 500 for a request it could have fixed.
    """
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _bad_body():
    return jsonify({
        "success": False, "error": "bad_request",
        "detail": "the request body must be a JSON object",
    }), 400


def _analysis_from(data: dict):
    """The analysis object a body carries, or the refusal to answer with.

    The analysis is copied into the assistant's context, so it is bounded the same way a message is. Both routes that
    take one go through here: when the bound lived in the chat route alone, the suggestion route took the same object
    with no limit at all.
    """
    analysis = data.get("analysis", None)
    if analysis is None:
        return None, None
    if not isinstance(analysis, dict):
        return None, (jsonify({
            "success": False, "error": "invalid_analysis",
            "detail": "analysis must be the analysis result object, or left out",
        }), 400)
    if len(json.dumps(analysis)) > SETTINGS.max_analysis_chars:
        return None, (jsonify({
            "success": False,
            "error": "analysis_too_large",
            "detail": f"analysis is limited to {SETTINGS.max_analysis_chars} characters of JSON",
        }), 400)
    return analysis, None


def _open_scan(file) -> Image.Image:
    """Decode an upload into an image, refusing what a scanner would not produce.

    The file is decoded here rather than inside the model, so a truncated or malformed upload is a 400 with one
    sentence instead of a 500 carrying the decoder's own error text. A small file can decode into an enormous pixel
    buffer, so the decoded size is capped as well as the upload size.
    """
    try:
        image = Image.open(file.stream)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadError(400, "unreadable_image", "the upload is not a readable image") from exc
    if image.format not in ALLOWED_IMAGE_FORMATS:
        raise UploadError(
            415,
            "unsupported_image_format",
            f"upload a PNG, JPEG, BMP, TIFF or WEBP image, not {image.format or 'an unknown format'}",
        )
    if image.width * image.height > SETTINGS.max_image_pixels:
        raise UploadError(
            413,
            "image_too_large",
            f"the image has {image.width * image.height} pixels; the limit is {SETTINGS.max_image_pixels}",
        )
    # A photograph of a scan carries its rotation in EXIF and the decoder hands back the pixels as stored, so the
    # model would see it on its side. Applied here, at the one place every scan is decoded, rather than in a route.
    return ImageOps.exif_transpose(image)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
def create_app() -> Flask:
    """
    Create and configure the Flask application.

    Returns:
        Configured Flask app with all routes registered.
    """
    app = Flask(__name__)
    CORS(app)
    app.config["MAX_CONTENT_LENGTH"] = SETTINGS.max_upload_bytes

    # ------------------------------------------------------------------
    # Initialise core services
    # ------------------------------------------------------------------
    classifier = TumorClassifier(models_dir=SETTINGS.models_dir)

    # Explainability (optional)
    explainability_available = (
        importlib.util.find_spec("server.explainability") is not None
    )
    if not explainability_available:
        logger.warning("Explainability module not available")

    # Chatbot (primary → fallback)
    chatbot = None
    chatbot_available = False
    knowledge_base_path = str(
        Path(__file__).parent.parent / SETTINGS.knowledge_base_path
    )

    try:
        from .chatbot import create_chatbot
        chatbot = create_chatbot(knowledge_base_path)
        chatbot_available = True
        logger.info("Agentic RAG Chatbot initialised")
    except Exception as exc:
        logger.warning("Chatbot V2 not available: %s", exc)
        try:
            from .chatbot import AIChatbot
            chatbot = AIChatbot(knowledge_base_path=knowledge_base_path)
            chatbot_available = True
            logger.info("Fallback chatbot initialised")
        except Exception as exc2:
            logger.warning("Fallback chatbot also unavailable: %s", exc2)

    # One model, one forward pass at a time. The slot is held only while a scan is being classified, and a request that
    # cannot get a slot in reasonable time is refused with a retry hint rather than left waiting: a queue that never
    # drains reads to a caller exactly like a hang.
    inference_slots = threading.BoundedSemaphore(max(1, SETTINGS.max_concurrent_inferences))
    waiting_inferences = threading.BoundedSemaphore(max(0, SETTINGS.max_waiting_inferences))

    @contextmanager
    def inference_slot():
        """Hold one inference slot, waiting only while there is room in the queue.

        A caller that gets a slot immediately never counts as a waiter, so the waiting limit is a limit on the queue
        rather than on concurrency: with one slot and no queue, a second scan is refused at once instead of waiting for
        a pass that has not started.
        """
        if inference_slots.acquire(blocking=False):
            try:
                yield
            finally:
                inference_slots.release()
            return
        if not waiting_inferences.acquire(blocking=False):
            raise ServerBusyError()
        try:
            inference_slots.acquire()
        except BaseException:
            waiting_inferences.release()
            raise
        try:
            yield
        finally:
            inference_slots.release()
            waiting_inferences.release()

    @app.errorhandler(HTTPException)
    def framework_error(error: HTTPException):
        """Answer with the same JSON shape when the refusal comes from Flask rather than from a route.

        An upload over ``MAX_CONTENT_LENGTH`` never reaches a route: Flask refuses it while reading the request body
        and returns its own HTML page, so a client that parses JSON sees a decode error instead of the reason. The same
        applies to an unknown path or a wrong method.
        """
        status = error.code or 500
        detail = error.description
        if status == 413:
            detail = f"uploads are limited to {SETTINGS.max_upload_bytes} bytes"
        return jsonify({"success": False, "error": FRAMEWORK_ERROR_CODES.get(status, "http_error"), "detail": detail}), status

    def server_busy():
        """503 with a retry hint, for a request that could not get an inference slot.

        A scan is a forward pass through one loaded model, so the work does not get faster by being queued; a caller
        that is told to retry can decide what to do, and one left waiting cannot.
        """
        response = jsonify({
            "success": False, "error": "server_busy",
            "detail": "the server is already classifying as many scans as it will hold at once; retry shortly",
        })
        response.status_code = 503
        response.headers["Retry-After"] = "1"
        return response

    def models_unavailable():
        """503 body used by every route that would otherwise need a model."""
        return jsonify({
            "success": False,
            "error": "models_not_loaded",
            "message": (
                "No model checkpoint is loaded, so no prediction was made. "
                "See /api/health for which checkpoints failed to load."
            ),
            "models_dir": SETTINGS.models_dir,
        }), 503

    # ------------------------------------------------------------------
    # Routes: General
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        return jsonify({
            "service": f"{SETTINGS.service_name} API",
            "version": SETTINGS.version,
            "frontend": "Run 'npm run dev' in frontend/ (http://localhost:5173)",
            "api_docs": {
                "/api/health": "Health check",
                "/api/predict": "POST — Upload MRI image for classification",
                "/api/chat": "POST — AI chatbot for brain tumor questions",
            },
            "models_loaded": classifier.is_ready,
            "prediction_available": classifier.is_ready,
            "chatbot_available": chatbot_available,
        })

    @app.route("/static/<path:filename>")
    def serve_static(filename):
        return send_from_directory("static", filename)

    # ------------------------------------------------------------------
    # Routes: Health
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health_check():
        payload = {
            "success": True,
            # The models decide whether a scan works and the assistant decides whether a question does: a service with
            # one of the two missing answers 503 on half its routes and is not healthy.
            "status": "healthy" if classifier.is_ready and chatbot_available else "degraded",
            "service": SETTINGS.service_name,
            "version": SETTINGS.version,
            "models_loaded": classifier.is_ready,
            "num_models": len(classifier.models),
            "device": str(classifier.device),
            "explainability_available": explainability_available,
            # Every chat route answers 503 when this is false, so a monitor that only reads health could not see it.
            "chatbot_available": chatbot_available,
            "max_concurrent_inferences": SETTINGS.max_concurrent_inferences,
            "max_waiting_inferences": SETTINGS.max_waiting_inferences,
        }
        if not classifier.is_ready:
            payload["detail"] = (
                "No model checkpoint loaded; /api/predict, /api/explain and "
                "/api/analyze return 503."
            )
            payload["load_errors"] = classifier.load_errors
        return jsonify(payload)

    # ------------------------------------------------------------------
    # Routes: Prediction
    # ------------------------------------------------------------------
    @app.route("/api/predict", methods=["POST"])
    def predict():
        if "file" not in request.files:
            return jsonify({
                "success": False, "error": "file_required",
                "detail": "attach the scan as the multipart field named file",
            }), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({
                "success": False, "error": "file_empty",
                "detail": "the uploaded file has no name, so there is nothing to read",
            }), 400

        if not classifier.is_ready:
            return models_unavailable()

        try:
            start_time = time.time()
            image = _open_scan(file)
            use_tta = _flag(request.form, "use_tta", default=True)
            include_gradcam = _flag(request.form, "include_gradcam", default=True)

            with inference_slot():
                result = classifier.predict(image, use_tta=use_tta)
                response = {"success": True, **result, "processing_time": time.time() - start_time}

                if include_gradcam:
                    try:
                        gradcam = classifier.generate_gradcam(image)
                        if gradcam:
                            response["gradcam"] = gradcam
                        else:
                            # Asked for and not given, with nothing said: a client cannot tell this from a request that
                            # never asked, and draws no overlay with no reason for it.
                            response["gradcam_error"] = "the model produced no heat map for this scan"
                    except Exception as grad_err:
                        logger.warning("GradCAM generation failed: %s", grad_err)
                        response["gradcam_error"] = "the heat map could not be produced"

            return jsonify(response)
        except UploadError as exc:
            logger.info("Prediction refused the upload: %s", exc.code)
            return jsonify({"success": False, "error": exc.code, "detail": exc.message}), exc.status
        except ServerBusyError:
            logger.info("Refused a scan: no inference slot free")
            return server_busy()
        except ModelsNotReadyError as exc:
            logger.error("Prediction refused: %s", exc)
            return models_unavailable()
        except Exception:
            logger.exception("Prediction failed")
            return jsonify({"success": False, "error": "prediction_failed", "detail": "the model could not finish this scan"}), 500

    # ------------------------------------------------------------------
    # Routes: Explain (simple Grad-CAM)
    # ------------------------------------------------------------------
    @app.route("/api/explain", methods=["POST"])
    def explain():
        if "file" not in request.files:
            return jsonify({
                "success": False, "error": "file_required",
                "detail": "attach the scan as the multipart field named file",
            }), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({
                "success": False, "error": "file_empty",
                "detail": "the uploaded file has no name, so there is nothing to read",
            }), 400

        if not classifier.is_ready:
            return models_unavailable()

        try:
            start_time = time.time()
            image = _open_scan(file)
            use_tta = _flag(request.form, "use_tta", default=True)
            with inference_slot():
                result = classifier.predict(image, use_tta=use_tta)
                heatmap = classifier.generate_gradcam(image)
            payload = {
                "success": True,
                "prediction": result["predicted_class"],
                "confidence": result["confidence"],
                "heatmap": heatmap,
                "processing_time": time.time() - start_time,
            }
            if heatmap is None:
                # This route exists for the heat map, so a null with no reason reads as a broken client rather than as
                # a server that cannot draw one.
                payload["heatmap_error"] = "the model produced no heat map for this scan"
            return jsonify(payload)
        except UploadError as exc:
            logger.info("Explanation refused the upload: %s", exc.code)
            return jsonify({"success": False, "error": exc.code, "detail": exc.message}), exc.status
        except ServerBusyError:
            logger.info("Refused a scan: no inference slot free")
            return server_busy()
        except ModelsNotReadyError as exc:
            logger.error("Explanation refused: %s", exc)
            return models_unavailable()
        except Exception:
            logger.exception("Explanation failed")
            return jsonify({"success": False, "error": "explanation_failed", "detail": "the explanation could not be produced"}), 500

    # ------------------------------------------------------------------
    # Routes: Advanced Explainability
    # ------------------------------------------------------------------
    @app.route("/api/analyze", methods=["POST"])
    def analyze_with_explainability():
        if "file" not in request.files:
            return jsonify({
                "success": False, "error": "file_required",
                "detail": "attach the scan as the multipart field named file",
            }), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({
                "success": False, "error": "file_empty",
                "detail": "the uploaded file has no name, so there is nothing to read",
            }), 400

        if not classifier.is_ready:
            return models_unavailable()

        try:
            start_time = time.time()
            image = _open_scan(file)

            use_tta = _flag(request.form, "use_tta", default=True)
            with inference_slot():
                result = classifier.predict(image, use_tta=use_tta)

                response = {
                    "success": True,
                    "predicted_class": result["predicted_class"],
                    "metadata": result["metadata"],
                    "confidence": result["confidence"],
                    "probabilities": result["probabilities"],
                    "uncertainty": result.get("uncertainty", 0),
                    "ensemble_info": result.get("ensemble_info", {}),
                    "processing_time": time.time() - start_time,
                }

                include_xai = _flag(request.form, "include_explainability", default=True)

                if include_xai and not explainability_available:
                    # Asked for and not given, with no reason: a client cannot tell this from a request that did not ask,
                    # and draws an empty panel where the explanation goes.
                    response["explainability_error"] = "this server has no explainability support"
                if include_xai and explainability_available and classifier.is_ready:
                    try:
                        from .explainability import ExplainabilityEngine

                        engine = ExplainabilityEngine(
                            models=classifier.models,
                            class_names=CLASS_NAMES,
                            device=str(classifier.device),
                            transform=classifier.transform,
                        )

                        processed_image = classifier.preprocessor.preprocess(image)

                        import torch
                        model_predictions = {}
                        for arch_name, model in classifier.models.items():
                            tensor = (
                                classifier.transform(processed_image)
                                .unsqueeze(0)  # type: ignore[union-attr]
                                .to(classifier.device)
                            )
                            with torch.no_grad():
                                logits = model(tensor)
                                probs = (
                                    F.softmax(logits, dim=1)[0].cpu().numpy()
                                )
                                model_predictions[arch_name] = probs

                        final_probs = np.array([
                            result["probabilities"][cls] / 100
                            for cls in CLASS_NAMES
                        ])

                        explanation = engine.explain(
                            image=image,
                            processed_image=processed_image,
                            model_predictions=model_predictions,
                            final_probs=final_probs,
                            methods=[
                                "gradcam",
                                "integrated_gradients",
                                "saliency",
                                "lime",
                            ],
                        )
                        response["explainability"] = explanation
                    except Exception:
                        logger.exception("Explainability failed")
                        response["explainability_error"] = "the explanation could not be produced"

            return jsonify(response)
        except UploadError as exc:
            logger.info("Analysis refused the upload: %s", exc.code)
            return jsonify({"success": False, "error": exc.code, "detail": exc.message}), exc.status
        except ServerBusyError:
            logger.info("Refused a scan: no inference slot free")
            return server_busy()
        except ModelsNotReadyError as exc:
            logger.error("Analysis refused: %s", exc)
            return models_unavailable()
        except Exception:
            logger.exception("Analysis failed")
            return jsonify({"success": False, "error": "analysis_failed", "detail": "the analysis could not be completed"}), 500

    # ------------------------------------------------------------------
    # Routes: AI Chatbot
    # ------------------------------------------------------------------
    @app.route("/api/chat", methods=["POST"])
    def chat():
        if not chatbot_available:
            return jsonify({
                "success": False, "error": "chatbot_unavailable",
                "detail": "no assistant is configured on this server, so there is nothing to answer with",
            }), 503

        data = request.get_json(silent=True)
        if not isinstance(data, dict) or "message" not in data:
            return jsonify({"success": False, "error": "message_required", "detail": "send {\"message\": \"...\"}"}), 400

        message = data["message"]
        if not isinstance(message, str) or not message.strip():
            return jsonify({"success": False, "error": "invalid_message", "detail": "message must be a non-empty string"}), 400
        if len(message) > SETTINGS.max_chat_chars:
            return jsonify({
                "success": False, "error": "message_too_long",
                "detail": f"messages are limited to {SETTINGS.max_chat_chars} characters",
            }), 400
        session_id = data.get("session_id", "default")
        if (
            not isinstance(session_id, str)
            or not session_id
            or len(session_id) > SETTINGS.max_session_id_chars
        ):
            return jsonify({
                "success": False, "error": "invalid_session_id",
                "detail": f"session_id must be a non-empty string of at most {SETTINGS.max_session_id_chars} characters",
            }), 400
        analysis_context, refusal = _analysis_from(data)
        if refusal is not None:
            return refusal

        try:
            response = chatbot.chat(message, session_id, analysis_context)  # type: ignore[union-attr]
            if hasattr(response, "to_dict"):
                return jsonify(response.to_dict())  # type: ignore[union-attr]
            return jsonify(response)
        except Exception:
            logger.exception("Chat failed")
            return jsonify({"success": False, "error": "chat_failed", "detail": "the assistant could not answer that"}), 500

    @app.route("/api/chat/suggestions", methods=["POST"])
    def chat_suggestions():
        if not chatbot_available:
            return jsonify({
                "success": False, "error": "chatbot_unavailable",
                "detail": "no assistant is configured on this server, so there is nothing to answer with",
            }), 503

        data = _object_body()
        if data is None:
            return _bad_body()
        analysis, refusal = _analysis_from(data)
        if refusal is not None:
            return refusal

        if hasattr(chatbot, "get_suggestions"):
            return jsonify({"success": True, "suggestions": chatbot.get_suggestions(analysis)})  # type: ignore[union-attr]

        suggestions = [
            "What is a brain tumor?",
            "What are the symptoms of brain tumors?",
            "How are brain tumors diagnosed?",
            "What treatment options are available?",
        ]

        if analysis:
            prediction = analysis.get("prediction", {})
            display_name = prediction.get(
                "display_name", prediction.get("class", "")
            )
            if display_name and display_name.lower() not in ("notumor", "no tumor"):
                suggestions = [
                    f"What is {display_name}?",
                    f"What are the symptoms of {display_name}?",
                    f"What are the treatment options for {display_name}?",
                    "Explain my analysis results",
                ]

        return jsonify({"success": True, "suggestions": suggestions})

    @app.route("/api/chat/clear", methods=["POST"])
    def clear_chat():
        if not chatbot_available:
            return jsonify({
                "success": False, "error": "chatbot_unavailable",
                "detail": "no assistant is configured on this server, so there is nothing to answer with",
            }), 503
        data = _object_body()
        if data is None:
            return _bad_body()
        session_id = data.get("session_id", "default")
        if (
            not isinstance(session_id, str)
            or not session_id
            or len(session_id) > SETTINGS.max_session_id_chars
        ):
            return jsonify({
                "success": False, "error": "invalid_session_id",
                "detail": f"session_id must be a non-empty string of at most {SETTINGS.max_session_id_chars} characters",
            }), 400
        chatbot.clear_session(session_id)  # type: ignore[union-attr]
        return jsonify({"success": True, "message": "Session cleared"})

    @app.route("/api/chat/status", methods=["GET"])
    def chat_status():
        if not chatbot_available:
            return jsonify({
                "success": True,
                "available": False,
                "error": "chatbot_unavailable",
                "message": "no assistant is configured on this server",
            })

        providers = getattr(
            getattr(chatbot, "llm", None), "providers", ["local"]
        )
        return jsonify({
            "success": True,
            "available": True,
            "llm_provider": providers[0] if providers else "local",
            "llm_providers": providers,
            "has_llm": any(p in providers for p in ("gemini", "groq")),
            "features": {
                "web_search": True,
                "pubmed_search": True,
                "knowledge_base": True,
                "source_citations": True,
            },
        })

    return app
