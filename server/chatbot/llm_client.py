"""
LLM Client - Centralized API Access
====================================
All LLM calls go through this module.

NVIDIA NIM: OpenAI-compatible chat completions at integrate.api.nvidia.com
Gemini: Uses Retry-After header from 429 responses (Google's recommended approach)
Groq: Uses rolling window rate limiter (stateless rate limiting)

Every provider exposes the same signature, so the chatbot does not know which one
answers. NVIDIA is tried first when a key is configured; the Gemini path stays
available and unchanged.
"""

import json
import logging
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .rate_limiter import RollingWindowRateLimiter

logger = logging.getLogger(__name__)


# =============================================================================
# ENVIRONMENT LOADING
# =============================================================================
def _load_env():
    """Load environment variables from .env file."""
    env_path = Path(__file__).parent.parent.parent / '.env'
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())
        logger.info("Loaded environment variables from .env")

_load_env()


# =============================================================================
# GLOBAL RATE LIMITERS
# =============================================================================
# Groq Free Tier: 30 RPM - uses rolling window limiter
# Gemini: Uses Retry-After header from 429 responses (no pre-emptive limiting)

GROQ_LIMITER = RollingWindowRateLimiter(
    max_calls=30,
    window_seconds=60,
    name="groq"
)


# =============================================================================
# SSL CONTEXT (for API calls)
# =============================================================================
_ssl_context = ssl.create_default_context()
_ssl_context.check_hostname = False
_ssl_context.verify_mode = ssl.CERT_NONE


# =============================================================================
# API KEYS
# =============================================================================
def get_gemini_key() -> str:
    return os.environ.get('GEMINI_API_KEY', '')


def get_groq_key() -> str:
    return os.environ.get('GROQ_API_KEY', '')


def get_nvidia_key() -> str:
    return os.environ.get('NVIDIA_API_KEY', '')


def get_nvidia_model() -> str:
    return os.environ.get('NVIDIA_MODEL', DEFAULT_NVIDIA_MODEL)


# =============================================================================
# NVIDIA CLIENT
# =============================================================================
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# A fast instruct model from the NIM catalogue. Some models in the catalogue are
# reasoning models: they spend the token budget in a separate reasoning_content
# field and can return content: null, which this adapter treats as a failure rather
# than passing raw chain-of-thought to a patient-facing answer. Override with
# NVIDIA_MODEL.
DEFAULT_NVIDIA_MODEL = "minimaxai/minimax-m3.1-flash"


def call_nvidia(
    prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 800,
    system: str = ""
) -> str:
    """Call an NVIDIA NIM chat model - single attempt, no retries.

    Raises immediately on failure so the caller can fall back, the same contract
    call_gemini has.

    Args:
        prompt: The prompt to send.
        temperature: Generation temperature.
        max_tokens: Maximum output tokens.
        system: Optional system instruction.

    Returns:
        The generated text.

    Raises:
        ValueError: If no API key is configured.
        RuntimeError: If the call fails or returns no content.
    """
    api_key = get_nvidia_key()
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not configured")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": get_nvidia_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()

    try:
        request = urllib.request.Request(
            NVIDIA_URL,
            data=payload,
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {api_key}',
            }
        )
        with urllib.request.urlopen(request, timeout=30, context=_ssl_context) as resp:
            data = json.loads(resp.read().decode())

        content = data['choices'][0]['message'].get('content')
        if not content:
            raise RuntimeError("NVIDIA returned no content")
        return content.strip()

    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise RuntimeError("NVIDIA rate limited")
        raise RuntimeError(f"NVIDIA API error {e.code}: {e.reason}")

    except RuntimeError:
        raise

    except Exception as e:
        raise RuntimeError(f"NVIDIA API failed: {e}")


# =============================================================================
# GEMINI CLIENT
# =============================================================================
def call_gemini(
    prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 800
) -> str:
    """
    Call Gemini API - single attempt, no retries.

    If rate limited (429), raises immediately to allow fallback to local.

    Args:
        prompt: The prompt to send to Gemini
        temperature: Generation temperature (0.0 - 1.0)
        max_tokens: Maximum output tokens

    Returns:
        The generated text response

    Raises:
        ValueError: If no API key is configured
        RuntimeError: If API call fails (including 429)
    """
    api_key = get_gemini_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY not configured")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"

    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens
        }
    }).encode()

    try:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={'Content-Type': 'application/json'}
        )

        with urllib.request.urlopen(req, timeout=15, context=_ssl_context) as resp:
            data = json.loads(resp.read().decode())

        return data['candidates'][0]['content']['parts'][0]['text']

    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise RuntimeError("Gemini rate limited")
        raise RuntimeError(f"Gemini API error {e.code}: {e.reason}")

    except Exception as e:
        raise RuntimeError(f"Gemini API failed: {e}")


# =============================================================================
# GROQ CLIENT
# =============================================================================
def call_groq(
    prompt: str,
    retries: int = 3,
    temperature: float = 0.7,
    max_tokens: int = 800,
    model: str = "llama-3.3-70b-versatile"
) -> str:
    """
    Call Groq API with automatic rate limiting and retry.

    Args:
        prompt: The prompt to send to Groq
        retries: Number of retry attempts
        temperature: Generation temperature (0.0 - 1.0)
        max_tokens: Maximum output tokens
        model: Groq model to use

    Returns:
        The generated text response

    Raises:
        ValueError: If no API key is configured
        RuntimeError: If all retries fail
    """
    api_key = get_groq_key()
    if not api_key:
        raise ValueError("GROQ_API_KEY not configured")

    url = "https://api.groq.com/openai/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens
    }).encode()

    for attempt in range(retries):
        try:
            # Wait for rate limit clearance
            wait_time = GROQ_LIMITER.wait()
            if wait_time > 0:
                logger.debug(f"[Groq] Rate limit wait: {wait_time:.1f}s")

            logger.debug(f"[Groq] API call (attempt {attempt + 1}/{retries})")

            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    'Authorization': f'Bearer {api_key}',
                    'Content-Type': 'application/json'
                }
            )

            with urllib.request.urlopen(req, timeout=30, context=_ssl_context) as resp:
                data = json.loads(resp.read().decode())

            return data['choices'][0]['message']['content']

        except Exception as e:
            error_str = str(e)

            # Handle 429 with backoff
            if "429" in error_str:
                backoff = 5 * (attempt + 1)
                logger.warning(f"[Groq] 429 error, backing off {backoff}s")
                time.sleep(backoff)
                continue

            if attempt < retries - 1:
                logger.warning(f"[Groq] Error: {e}, retrying...")
                time.sleep(1)
                continue

            raise RuntimeError(f"Groq API failed: {e}")

    raise RuntimeError("Groq API failed after all retries")


# =============================================================================
# MULTI-PROVIDER CALL
# =============================================================================
def call_llm(
    prompt: str,
    prefer_gemini: bool = True,
    temperature: float = 0.7,
    max_tokens: int = 800
) -> tuple[str, str]:
    """
    Call the best available LLM with automatic fallback.

    Order: NVIDIA → Gemini → Groq → raises error

    Args:
        prompt: The prompt to send
        prefer_gemini: Whether to try Gemini first
        temperature: Generation temperature
        max_tokens: Maximum output tokens

    Returns:
        Tuple of (response_text, model_name)

    Raises:
        RuntimeError: If no LLM is available or all fail
    """
    providers = []

    if get_nvidia_key():
        providers.append(('nvidia', call_nvidia, get_nvidia_model()))
    if prefer_gemini and get_gemini_key():
        providers.append(('gemini', call_gemini, "gemini-2.0-flash"))
    if get_groq_key():
        providers.append(('groq', call_groq, "groq-llama3"))
    if not prefer_gemini and get_gemini_key():
        providers.append(('gemini', call_gemini, "gemini-2.0-flash"))

    if not providers:
        raise RuntimeError(
            "No LLM providers configured (need NVIDIA_API_KEY, GEMINI_API_KEY or GROQ_API_KEY)"
        )

    last_error = None

    for name, call_fn, model_name in providers:
        try:
            response = call_fn(prompt, temperature=temperature, max_tokens=max_tokens)
            return response, model_name
        except Exception as e:
            logger.warning(f"[{name}] Failed: {e}")
            last_error = e
            continue

    raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def get_available_providers() -> list:
    """Get list of available LLM providers."""
    providers = []
    if get_nvidia_key():
        providers.append('nvidia')
    if get_gemini_key():
        providers.append('gemini')
    if get_groq_key():
        providers.append('groq')
    return providers


def get_rate_limit_status() -> dict[str, Any]:
    """Get current rate limit status for all providers."""
    return {
        'nvidia': {
            'available': bool(get_nvidia_key()),
            'model': get_nvidia_model(),
            'note': 'OpenAI-compatible chat completions at integrate.api.nvidia.com'
        },
        'gemini': {
            'available': bool(get_gemini_key()),
            'note': 'Uses Retry-After header (no pre-emptive limiting)'
        },
        'groq': {
            'available': bool(get_groq_key()),
            'current_usage': GROQ_LIMITER.current_usage,
            'max_calls': GROQ_LIMITER.max_calls,
            'window_seconds': GROQ_LIMITER.window,
            'time_until_available': GROQ_LIMITER.time_until_available()
        }
    }
