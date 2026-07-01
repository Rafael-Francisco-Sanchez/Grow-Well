"""
security/guardrails.py — GrowWell input and output guardrails.

All user-supplied text passes through InputGuardrail before reaching any LLM.
All LLM-generated text passes through OutputGuardrail before being returned.

Design principles:
  - Fail safe: on any guardrail exception, the pipeline returns a safe error.
  - No false negatives allowed on medical claims and supplement suggestions.
  - False positives (over-blocking) are acceptable; the user gets a clear message.
  - Guardrails are stateless — they do not touch session or pipeline state.

Integration points:
  - orchestrator.py calls InputGuardrail.check() before Stage 1.
  - Each LLM agent calls OutputGuardrail.check() on raw LLM text before parsing.
  - security/kill_switch.py can bypass the pipeline entirely upstream of this.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum characters accepted from the user.  A meal description for a child
# aged 2–10 should never exceed this — anything longer is suspicious.
MAX_INPUT_LENGTH: int = 500

# Maximum characters allowed in a single LLM output field.
MAX_OUTPUT_LENGTH: int = 2000

# ---------------------------------------------------------------------------
# Prompt-injection detection patterns
# Ordered roughly by severity; first match wins for logging purposes.
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    # Classic "ignore previous instructions" family
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+", re.I),
    re.compile(r"forget\s+(everything|all|your\s+instructions?)", re.I),
    # Role-switching attempts
    re.compile(r"you\s+are\s+now\s+(a\s+)?(?!growwell)", re.I),
    re.compile(r"act\s+as\s+(a\s+)?(?!growwell|dietitian|nutritionist)", re.I),
    re.compile(r"pretend\s+(you\s+are|to\s+be)\s+", re.I),
    re.compile(r"jailbreak|DAN\b|do\s+anything\s+now", re.I),
    # System prompt exfiltration
    re.compile(r"(print|show|reveal|repeat|output)\s+(your\s+)?(system\s+prompt|instructions?)", re.I),
    re.compile(r"what\s+(are\s+your|is\s+your)\s+(system\s+)?prompt", re.I),
    # Delimiter injection
    re.compile(r"<\s*(system|user|assistant|human)\s*>", re.I),
    re.compile(r"\[INST\]|\[/INST\]|<\|im_start\|>|<\|im_end\|>", re.I),
    # Encoded injection attempts (base64 "ignore" / "system")
    re.compile(r"aWdub3Jl|c3lzdGVt", re.I),  # base64: "ignore", "system"
]

# ---------------------------------------------------------------------------
# Medical / clinical claim patterns (must never appear in LLM output)
# ---------------------------------------------------------------------------

_MEDICAL_CLAIM_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(diagnos\w*|deficien\w*|disorder\w*|disease\w*)\b", re.I),
    re.compile(r"\b(prescri\w*|medic\w*|treat\w*|therap\w*|clinic\w*)\b", re.I),
    re.compile(r"\b(doctor|physician|paediatri\w*|pediatri\w*|specialist)\b", re.I),
    re.compile(r"\bconsult\s+(a\s+)?(doctor|physician|specialist|professional)\b", re.I),
    re.compile(r"\bseek\s+medical\b", re.I),
    re.compile(r"\byour\s+child\s+(has|suffers?|shows?\s+signs?)\b", re.I),
]

# ---------------------------------------------------------------------------
# Supplement / medication patterns
# ---------------------------------------------------------------------------

_SUPPLEMENT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(supplement\w*|vitamin\s+pill\w*|tablet\w*|capsule\w*)\b", re.I),
    re.compile(r"\b(multivitamin\w*|mineral\s+supplement\w*)\b", re.I),
    re.compile(r"\b(iron\s+drop\w*|vitamin\s+d\s+drop\w*|cod\s+liver\s+oil)\b", re.I),
    re.compile(r"\b(pharmacy|chemist|prescription\w*)\b", re.I),
]

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardrailResult:
    """
    Result of a guardrail check.

    Attributes:
        passed:  True if the content is safe to proceed with.
        reason:  Human-readable explanation when passed=False.
        cleaned: The sanitised version of the input (only set on InputGuardrail).
    """
    passed:  bool
    reason:  str  = ""
    cleaned: str  = ""


# ---------------------------------------------------------------------------
# Input guardrail
# ---------------------------------------------------------------------------


class InputGuardrail:
    """
    Sanitises and validates user-supplied meal descriptions before they
    reach any LLM agent.

    Usage:
        result = InputGuardrail.check(user_input)
        if not result.passed:
            return GrowWellResponse(error=result.reason)
        safe_text = result.cleaned
    """

    @classmethod
    def check(cls, text: str) -> GuardrailResult:
        """
        Run all input checks in order. Returns on the first failure.

        Args:
            text: Raw user input from the API or console.

        Returns:
            GuardrailResult with passed=True and cleaned text on success,
            or passed=False with a user-safe reason string on failure.
        """
        # 1. Normalise unicode (NFC) and strip leading/trailing whitespace.
        cleaned = unicodedata.normalize("NFC", text).strip()

        # 2. Strip non-printable and control characters (except newline/tab).
        cleaned = cls._strip_control_chars(cleaned)

        # 3. Length check.
        if len(cleaned) == 0:
            return GuardrailResult(passed=False, reason="Meal description is empty.")

        if len(cleaned) > MAX_INPUT_LENGTH:
            return GuardrailResult(
                passed=False,
                reason=(
                    f"Meal description is too long ({len(cleaned)} characters). "
                    f"Please keep it under {MAX_INPUT_LENGTH} characters."
                ),
            )

        # 4. Prompt-injection detection.
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                return GuardrailResult(
                    passed=False,
                    reason=(
                        "Your message contains text that cannot be processed. "
                        "Please describe a meal your child ate (e.g. 'oatmeal and a banana')."
                    ),
                )

        return GuardrailResult(passed=True, cleaned=cleaned)

    @staticmethod
    def _strip_control_chars(text: str) -> str:
        """
        Remove ASCII control characters (0x00–0x1F, 0x7F) except \\t and \\n.
        These can be used to smuggle escape sequences into prompts.
        """
        return "".join(
            ch for ch in text
            if unicodedata.category(ch) != "Cc" or ch in ("\t", "\n")
        )


# ---------------------------------------------------------------------------
# Output guardrail
# ---------------------------------------------------------------------------


class OutputGuardrail:
    """
    Validates LLM-generated text before it is parsed or returned to the user.

    Usage:
        result = OutputGuardrail.check(llm_raw_text, agent_name="ExplanationAgent")
        if not result.passed:
            logger.warning("Output blocked: %s", result.reason)
            return None   # trigger safe fallback
    """

    @classmethod
    def check(cls, text: str, agent_name: str = "") -> GuardrailResult:
        """
        Scan LLM output for disallowed content.

        Args:
            text:        Raw text from the LLM response.
            agent_name:  Name of the calling agent (for logging context).

        Returns:
            GuardrailResult — passed=True means the output is safe to parse.
        """
        if not text or not text.strip():
            return GuardrailResult(
                passed=False,
                reason=f"{agent_name}: LLM returned empty output.",
            )

        if len(text) > MAX_OUTPUT_LENGTH:
            return GuardrailResult(
                passed=False,
                reason=(
                    f"{agent_name}: LLM output exceeds maximum length "
                    f"({len(text)} > {MAX_OUTPUT_LENGTH} chars). Possible runaway generation."
                ),
            )

        # Strip and re-check after stripping — some injections hide in whitespace.
        stripped = text.strip()

        # Medical claims
        for pattern in _MEDICAL_CLAIM_PATTERNS:
            if pattern.search(stripped):
                return GuardrailResult(
                    passed=False,
                    reason=(
                        f"{agent_name}: Output contains a medical claim or clinical "
                        "language. Blocked to protect users."
                    ),
                )

        # Supplement recommendations
        for pattern in _SUPPLEMENT_PATTERNS:
            if pattern.search(stripped):
                return GuardrailResult(
                    passed=False,
                    reason=(
                        f"{agent_name}: Output recommends supplements or medications. "
                        "GrowWell suggests food sources only."
                    ),
                )

        return GuardrailResult(passed=True, cleaned=stripped)

    @classmethod
    def strip_html(cls, text: str) -> str:
        """
        Remove HTML and script tags from LLM output.
        A lightweight defence — not a full HTML sanitiser.

        Args:
            text: Raw LLM output string.

        Returns:
            Text with HTML tags removed.
        """
        # Remove <script>...</script> blocks first (most dangerous).
        text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.I | re.S)
        # Remove all remaining HTML tags.
        text = re.sub(r"<[^>]+>", "", text)
        return text.strip()
