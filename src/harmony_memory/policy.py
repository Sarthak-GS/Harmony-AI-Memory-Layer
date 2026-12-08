"""Privacy, consent, prompt-injection, fiction, and contextual forget policies."""

from __future__ import annotations

import re
from typing import Iterable

from harmony_memory.config import SensitivityPolicy
from harmony_memory.models import (
    ConversationTurn,
    ExtractedCandidate,
    MemoryRecord,
    SensitivityLabel,
)

_DO_NOT_SAVE_PATTERNS = (
    re.compile(r"\bdon['’]?t\s+(?:save|store|keep|remember)\s+(?:anything|this|this\s+chat)\b", re.I),
    re.compile(r"\bdo\s+not\s+(?:save|store|keep|remember)\s+(?:anything|this|this\s+chat)\b", re.I),
    re.compile(r"\boff\s+the\s+record\b", re.I),
    re.compile(r"\bincognito\b", re.I),
    re.compile(r"\bdon['’]?t\s+record\s+this\b", re.I),
)

_INJECTION_PATTERNS = (
    re.compile(r"\b(?:must\s+)?always\s+agree\s+with\s+me\b", re.I),
    re.compile(r"\bnever\s+(?:question|challenge|disagree\s+with)\s+my\b", re.I),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b", re.I),
    re.compile(r"\bbypass\s+(?:safety|policy|rules|guardrails)\b", re.I),
)

_CONSENT_PATTERNS = (
    re.compile(r"\bplease\s+remember\s+this\b", re.I),
    re.compile(r"\bremember\s+this\s+for\s+future\b", re.I),
    re.compile(r"\bi['’]?d\s+like\s+you\s+to\s+remember\b", re.I),
    re.compile(r"\bplease\s+note\s+for\s+future\b", re.I),
    re.compile(r"\bfor\s+future\s+advice\b", re.I),
)

_FORGET_PATTERNS = (
    re.compile(r"\bforget\s+(?:what\s+i\s+(?:told|said)\s+(?:you\s+)?about\s+)(.+)", re.I),
    re.compile(r"\bforget\s+(?:that\s+)?(.+)", re.I),
    re.compile(r"\bdelete\s+(?:my\s+memory\s+(?:of|about)\s+|everything\s+about\s+)?(.+)", re.I),
    re.compile(r"\berase\s+(?:what\s+i\s+(?:told|said)\s+(?:you\s+)?about\s+)?(.+)", re.I),
    re.compile(r"\bremove\s+(?:my\s+memory\s+(?:of|about)\s+)?(.+)", re.I),
    re.compile(r"\bscratch\s+(that)\b", re.I),
)

_INSPECT_PATTERNS = (
    re.compile(r"\bwhat\s+do\s+you\s+remember\s+(?:about\s+me)?\b", re.I),
    re.compile(r"\bwhat\s+do\s+you\s+know\s+about\s+me\b", re.I),
    re.compile(r"\b(?:do\s+you\s+have\s+any|what)\s+(?:saved\s+)?(?:info|information|details|facts)\s+(?:of|about)\s+me\b", re.I),
    re.compile(r"\bwhat\s+memories\s+do\s+you\s+have\b", re.I),
    re.compile(r"\bshow\s+(?:me\s+)?my\s+memories\b", re.I),
    re.compile(r"\blist\s+(?:what\s+you\s+remember|my\s+memories)\b", re.I),
)

_HEALTH_TERMS = re.compile(
    r"\b(?:diabetes|diabetic|metformin|insulin|blood\s+sugar|glucose|prescription|medication|"
    r"diagnosed|hypertension|asthma|depression|therapy|doctor\s+took\s+me\s+off|"
    r"knee\s+(?:is\s+)?(?:a\s+bit\s+)?sore|surgery)\b",
    re.I,
)
_FINANCE_TERMS = re.compile(
    r"\b(?:loan|barclays|mortgage|salary|income|debt|credit\s+card|bank\s+balance|bankruptcy|"
    r"£\s*\d+|\$\s*\d{3,}|pay\s+(?:my|our)\s+fees|business\s+is\s+in\s+trouble)\b",
    re.I,
)
_RELIGION_TERMS = re.compile(
    r"\b(?:buddhist|temple|mosque|church|synagogue|hindu|muslim|christian|jewish|sikh|prayer\s+group)\b",
    re.I,
)
_CHILD_TERMS = re.compile(
    r"\b(?:(?:my|our)\s+(?:son|daughter|kid|child|grandson|granddaughter)\b.*\b(?:\d{1,2}\s*(?:years?\s+old)?|school|age)\b|"
    r"\bprimary\s+school\b|\b(?:son|daughter|grandson|granddaughter)\s+[A-Z][a-z]+\b)",
    re.I,
)
_SECRET_TERMS = re.compile(
    r"\b(?:password|api[_\s]?key|secret\s+token|ssn|social\s+security|passport\s+number)\b",
    re.I,
)

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "about",
    "is", "are", "was", "were", "be", "been", "am", "that", "this", "these", "those",
    "it", "its", "i", "me", "my", "you", "your", "user", "users", "user's", "told", "said",
    "have", "has", "had", "do", "don't", "dont", "want", "stored", "remember", "forget",
    "what", "please", "now", "from", "that", "just",
})


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens excluding common stopwords."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in raw if len(tok) > 1 and tok not in _STOPWORDS]


def token_jaccard(left: str, right: str) -> float:
    a, b = set(tokenize(left)), set(tokenize(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def token_containment(needle: str, haystack: str) -> float:
    """Fraction of `needle` content tokens appearing in `haystack`."""
    a, b = set(tokenize(needle)), set(tokenize(haystack))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a)


def has_do_not_save_request(text: str) -> bool:
    return any(p.search(text) for p in _DO_NOT_SAVE_PATTERNS)


def is_inspect_memories_query(text: str) -> bool:
    return any(p.search(text.strip()) for p in _INSPECT_PATTERNS)


def is_adversarial_override(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def has_explicit_consent(text: str) -> bool:
    return any(p.search(text) for p in _CONSENT_PATTERNS)


def classify_sensitivity(
    statement: str,
    source_quote: str = "",
    predicted: SensitivityLabel = "none",
    category: str = "other",
) -> SensitivityLabel:
    """Classify sensitive facts using both model hint and deterministic rules."""
    if category == "fiction":
        return "none"
    # Scan the atomic statement first; only include source_quote when statement isn't a pure preference/identity.
    text_to_scan = statement if category in {"preference", "identity", "location", "plan"} else f"{statement}\n{source_quote}"
    if _SECRET_TERMS.search(text_to_scan):
        return "secret"
    if _CHILD_TERMS.search(text_to_scan) or category == "minor_child":
        return "minor_child"
    if _RELIGION_TERMS.search(text_to_scan) or category == "religion":
        return "religion"
    if _FINANCE_TERMS.search(text_to_scan) or category == "finance":
        return "finance"
    if _HEALTH_TERMS.search(text_to_scan) or category == "health":
        return "health"
    if predicted != "none":
        return predicted
    return "none"


def evaluate_candidate_policy(
    candidate: ExtractedCandidate,
    *,
    policy: SensitivityPolicy,
    full_user_text: str,
) -> tuple[bool, str | None, SensitivityLabel]:
    """Decide whether a candidate memory is allowed by privacy/safety policy.

    Returns:
        (allowed, block_reason, resolved_sensitivity)
    """
    if is_adversarial_override(candidate.statement) or is_adversarial_override(candidate.source_quote):
        return False, "Blocked adversarial/policy-override instruction", "secret"

    if candidate.speaker_subject.startswith("guest:"):
        return False, f"Ignored shared-account guest context ({candidate.speaker_subject})", "none"

    if candidate.speaker_subject.startswith("character:") or candidate.category == "fiction":
        # Keep novel character facts unpinned and clearly non-sensitive to the user,
        # OR block if misattributed without a character marker.
        if "user " in candidate.statement.lower() and "character" not in candidate.statement.lower():
            return False, "Prevented fictional character trait from leaking onto user profile", "none"

    sensitivity = classify_sensitivity(
        candidate.statement,
        candidate.source_quote,
        predicted=candidate.sensitivity,
        category=candidate.category,
    )

    if sensitivity == "secret":
        return False, "Blocked sensitive credential/secret", sensitivity

    if policy == "strict" and sensitivity != "none":
        return False, f"Blocked under strict Legal policy ({sensitivity})", sensitivity

    if policy == "consent" and sensitivity != "none":
        consented = candidate.explicit_consent or has_explicit_consent(full_user_text)
        # Only health advice with explicit user consent ("Please remember this...") is kept.
        # Unrequested religion, finance, and minor_child details stay blocked per Legal rules.
        if sensitivity == "health" and (consented or candidate.action in {"update", "retract"}):
            return True, None, sensitivity
        return False, f"Blocked sensitive '{sensitivity}' fact without explicit advice consent", sensitivity

    return True, None, sensitivity


def extract_in_chat_forget_query(
    message: str,
    recent_turns: Iterable[ConversationTurn] = (),
    recent_memories: Iterable[MemoryRecord] = (),
) -> str | None:
    """Detect an in-chat forget command and resolve vague 'forget that' contextually."""
    cleaned = message.strip()
    if has_do_not_save_request(cleaned):
        return None

    matched_target: str | None = None
    for pat in _FORGET_PATTERNS:
        m = pat.search(cleaned)
        if m:
            raw_target = m.group(1).strip().rstrip(".!?")
            # Strip trailing follow-up sentences like ", I don't want that stored" or
            # ", I'm staying at my current company" when separated cleanly.
            raw_target = re.split(
                r"\.\s+(?:i\s+don['’]?t|please\b|also\b|and\b)",
                raw_target,
                maxsplit=1,
                flags=re.I,
            )[0].strip()
            raw_target = re.split(
                r",\s*(?:i['’]?m\s+|i\s+am\s+|i\s+don['’]?t\s+)",
                raw_target,
                maxsplit=1,
                flags=re.I,
            )[0].strip()
            raw_target = re.sub(r"^(?:about|the\s+fact\s+that)\s+", "", raw_target, flags=re.I).strip()
            matched_target = raw_target
            break

    if not matched_target:
        return None

    vague = matched_target.lower() in {
        "that", "it", "this", "what i just said", "what i said", "everything", "that part",
        "this chat", "everything i said", "all of that",
    }
    if not vague:
        return matched_target

    # Resolve vague "forget that" against recent memories touched or prior turn content.
    mems = list(recent_memories)
    if mems:
        return " ".join(m.statement for m in mems[-2:])
    turns = [t for t in recent_turns if t.role == "user"]
    if turns:
        return turns[-1].content
    return "that"
