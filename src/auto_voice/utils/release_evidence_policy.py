"""Release-grade policy for benchmark dashboard and release-evidence artifacts.

Shared by ``scripts/validate_release_candidate.py``, ``scripts/validate_benchmark_dashboard.py
--release-grade`` and ``scripts/run_completion_matrix.py`` so synthetic smoke benchmark output
can never pass as hardware release evidence. Kept free of ML imports on purpose: the
validators run on hosts without the model stack.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

logger = logging.getLogger(__name__)

SMOKE_FIXTURE_TIER = "smoke"
# At least one of these tiers must be present for evidence to count as release-grade.
RELEASE_GRADE_FIXTURE_TIERS = frozenset({"quality", "full"})
# ``target_hardware`` label that run_completion_matrix.py stamps on dashboards built from
# its synthetic smoke bundles. Matched exactly, never by prefix.
SYNTHETIC_SMOKE_TARGET_HARDWARE = "synthetic (smoke bundles, not hardware-measured)"
# Suffix of the reports/benchmarks/<date>-<sha> folder that smoke runs write to, so they
# never share (or overwrite) the folder that holds real hardware evidence.
SMOKE_ARCHIVE_SUFFIX = "-smoke"

FIXTURE_TIER_ERROR = "release-grade benchmark evidence requires quality or full fixture tiers"
SYNTHETIC_HARDWARE_ERROR = (
    "benchmark evidence is synthetic smoke output (target_hardware "
    f"{SYNTHETIC_SMOKE_TARGET_HARDWARE!r}), not hardware-measured release evidence"
)


def fixture_tier_errors(release_evidence: Mapping[str, Any]) -> list[str]:
    """Reject evidence without a quality/full tier (empty or smoke-only tiers included)."""
    tiers = {str(name) for name in (release_evidence.get("fixture_tiers") or [])}
    if not tiers & RELEASE_GRADE_FIXTURE_TIERS:
        return [FIXTURE_TIER_ERROR]
    return []


def synthetic_hardware_errors(*payloads: Mapping[str, Any]) -> list[str]:
    """Reject evidence whose dashboard or release evidence carries the synthetic smoke label."""
    labels = [payload.get("target_hardware") for payload in payloads]  # may be malformed JSON
    if SYNTHETIC_SMOKE_TARGET_HARDWARE in labels:
        return [SYNTHETIC_HARDWARE_ERROR]
    return []


def release_grade_errors(
    release_evidence: Mapping[str, Any],
    dashboard: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return every reason the evidence is not release-grade; empty means release-grade."""
    payloads = [release_evidence] if dashboard is None else [release_evidence, dashboard]
    return fixture_tier_errors(release_evidence) + synthetic_hardware_errors(*payloads)
