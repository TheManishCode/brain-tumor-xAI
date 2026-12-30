"""
MidLens Configuration
=====================
Centralized configuration for model architecture, class metadata,
ensemble weights, and application settings.
"""

from dataclasses import dataclass

# =============================================================================
# TUMOR CLASS CONFIGURATION
# =============================================================================
CLASS_NAMES: list[str] = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_METADATA: dict[str, dict] = {
    "glioma": {
        "display_name": "Glioma",
        "description": (
            "A tumor that originates in the glial cells of the brain. "
            "Can range from low-grade (slow-growing) to high-grade "
            "(aggressive, such as glioblastoma)."
        ),
        "severity": "high",
        "recommendations": [
            "Immediate consultation with a neuro-oncologist recommended",
            "Additional imaging (MRI with contrast) may be needed",
            "Biopsy may be required for definitive diagnosis",
        ],
    },
    "meningioma": {
        "display_name": "Meningioma",
        "description": (
            "A tumor arising from the meninges, the membranes surrounding "
            "the brain. Most are benign and slow-growing."
        ),
        "severity": "moderate",
        "recommendations": [
            "Follow-up imaging recommended",
            "Consultation with neurosurgeon if symptomatic",
            "Many cases can be monitored without immediate intervention",
        ],
    },
    "pituitary": {
        "display_name": "Pituitary Tumor",
        "description": (
            "A growth in the pituitary gland at the base of the brain. "
            "Usually benign, but can affect hormone production."
        ),
        "severity": "moderate",
        "recommendations": [
            "Endocrine evaluation recommended",
            "Hormone level testing advised",
            "Treatment depends on tumor type and hormone involvement",
        ],
    },
    "notumor": {
        "display_name": "No Tumor Detected",
        "description": (
            "The scan appears normal with no detectable tumor masses. "
            "Brain tissue shows typical characteristics."
        ),
        "severity": "normal",
        "recommendations": [
            "No immediate action required",
            "Continue routine health monitoring",
            "Consult physician if symptoms persist",
        ],
    },
}


# =============================================================================
# ENSEMBLE CONFIGURATION
# =============================================================================
# Weights derived from validation F1 scores
MODEL_WEIGHTS: dict[str, float] = {
    "efficientnet_b3": 0.40,
    "resnet50": 0.35,
    "densenet121": 0.25,
}

# Temperature scaling for probability calibration
TEMPERATURE_SCALES: dict[str, float] = {
    "efficientnet_b3": 1.15,
    "resnet50": 1.22,
    "densenet121": 1.28,
}


# =============================================================================
# APPLICATION SETTINGS
# =============================================================================
@dataclass(frozen=True)
class AppSettings:
    """Immutable application settings."""

    service_name: str = "MidLens"
    version: str = "2.0.0"
    host: str = "0.0.0.0"
    port: int = 5000
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MB
    max_image_pixels: int = 40_000_000  # a 50 MB file can still decode into gigabytes of pixels
    max_chat_chars: int = 4000  # a question about a scan is a sentence or two, not a document
    max_session_id_chars: int = 128
    max_analysis_chars: int = 20_000  # the analysis is copied into the assistant's context, so it is bounded like a message
    # One loaded model, one forward pass at a time. A second request waits for the first rather than competing for the
    # same weights, and past this many waiters it is refused with a retry hint instead of being queued indefinitely.
    max_concurrent_inferences: int = 1
    max_waiting_inferences: int = 4
    models_dir: str = "models"
    knowledge_base_path: str = "knowledge_base/medical_knowledge.json"


SETTINGS = AppSettings()
