"""PII Redaction Middleware (Tech Spec Section 4).

Scrubs sensitive employee data (emails, SSNs, phone numbers, card numbers,
and contextual salary disclosures) before writing production trajectories to
the Trace Store or promoting candidates to offline regression suites.
"""

from __future__ import annotations

import re
from typing import Any

from eval_framework.schemas import ExecutionBundle, RegressionCandidate

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
# Contextual salary matcher so legitimate policy figures (e.g. "$750 stipend") stay intact.
SALARY_RE = re.compile(
    r"(?i)\b(salary|base\s+pay|annual\s+comp(?:ensation)?|paycheck|wage|bonus\s+payout)"
    r"(\s*(?:is|of|was|:|=)\s*)(\$?\s?\d{2,3}(?:,\d{3})+(?:\.\d{2})?|\$?\s?\d{2,3}k)\b"
)


class PIIRedactor:
    """Deterministic, auditable PII scrubber for text, dicts, and ExecutionBundles."""

    RULES_VERSION: str = "2026.12.1"

    def redact_text(self, text: str) -> tuple[str, dict[str, int]]:
        counts: dict[str, int] = {}

        def _sub(pattern: re.Pattern[str], replacement: str, label: str, s: str) -> str:
            new_s, n = pattern.subn(replacement, s)
            if n:
                counts[label] = counts.get(label, 0) + n
            return new_s

        out = text
        out = _sub(SSN_RE, "[REDACTED_SSN]", "ssn", out)
        out = _sub(EMAIL_RE, "[REDACTED_EMAIL]", "email", out)
        out = _sub(PHONE_RE, "[REDACTED_PHONE]", "phone", out)
        out = _sub(CARD_RE, "[REDACTED_CARD]", "card", out)

        def _salary_repl(match: re.Match[str]) -> str:
            counts["salary"] = counts.get("salary", 0) + 1
            return f"{match.group(1)}{match.group(2)}[REDACTED_SALARY]"

        out = SALARY_RE.sub(_salary_repl, out)
        return out, counts

    def redact_value(self, value: Any) -> tuple[Any, dict[str, int]]:
        total: dict[str, int] = {}

        def _merge(d: dict[str, int]) -> None:
            for k, v in d.items():
                total[k] = total.get(k, 0) + v

        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, list):
            items = []
            for item in value:
                redacted, c = self.redact_value(item)
                _merge(c)
                items.append(redacted)
            return items, total
        if isinstance(value, dict):
            out_dict: dict[Any, Any] = {}
            for k, v in value.items():
                redacted, c = self.redact_value(v)
                _merge(c)
                out_dict[k] = redacted
            return out_dict, total
        return value, total

    def redact_bundle(self, bundle: ExecutionBundle) -> tuple[ExecutionBundle, dict[str, int]]:
        """Return a redacted copy of an ExecutionBundle and per-category redaction counts."""
        raw = bundle.model_dump(mode="json")
        # Preserve identifiers and timestamps unredacted
        protected_keys = {"trace_id", "timestamp", "agent_id", "agent_version", "task_id"}
        counts: dict[str, int] = {}
        redacted: dict[str, Any] = {}
        for key, val in raw.items():
            if key in protected_keys:
                redacted[key] = val
            else:
                r_val, c = self.redact_value(val)
                redacted[key] = r_val
                for k, cnt in c.items():
                    counts[k] = counts.get(k, 0) + cnt
        return ExecutionBundle.model_validate(redacted), counts

    def redact_candidate(
        self, candidate: RegressionCandidate
    ) -> tuple[RegressionCandidate, dict[str, int]]:
        raw = candidate.model_dump(mode="json")
        protected = {"candidate_id", "trace_id", "created_at", "agent_id", "agent_version"}
        counts: dict[str, int] = {}
        redacted: dict[str, Any] = {}
        for key, val in raw.items():
            if key in protected:
                redacted[key] = val
            else:
                r_val, c = self.redact_value(val)
                redacted[key] = r_val
                for k, cnt in c.items():
                    counts[k] = counts.get(k, 0) + cnt
        return RegressionCandidate.model_validate(redacted), counts
