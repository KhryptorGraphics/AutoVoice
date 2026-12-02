"""Unit tests for the shared release-grade benchmark evidence policy."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from auto_voice.utils import release_evidence_policy as policy
from auto_voice.utils.release_evidence_policy import (
    FIXTURE_TIER_ERROR,
    RELEASE_GRADE_FIXTURE_TIERS,
    SMOKE_ARCHIVE_SUFFIX,
    SYNTHETIC_HARDWARE_ERROR,
    SYNTHETIC_SMOKE_TARGET_HARDWARE,
    fixture_tier_errors,
    release_grade_errors,
    synthetic_hardware_errors,
)


class TestFixtureTierRule:
    @pytest.mark.parametrize(
        "tiers",
        [["quality"], ["full"], ["quality", "full"], ["smoke", "quality"], ["full", "smoke"]],
    )
    def test_accepts_any_quality_or_full_tier(self, tiers):
        assert fixture_tier_errors({"fixture_tiers": tiers}) == []

    @pytest.mark.parametrize("tiers", [["smoke"], [], None, ["unspecified"], ["smoke", "unit"]])
    def test_rejects_without_quality_or_full_tier(self, tiers):
        assert fixture_tier_errors({"fixture_tiers": tiers}) == [FIXTURE_TIER_ERROR]

    def test_rejects_missing_fixture_tiers_key(self):
        assert fixture_tier_errors({}) == [FIXTURE_TIER_ERROR]

    def test_error_message_matches_historical_release_grade_wording(self):
        assert FIXTURE_TIER_ERROR == (
            "release-grade benchmark evidence requires quality or full fixture tiers"
        )
        assert RELEASE_GRADE_FIXTURE_TIERS == {"quality", "full"}


class TestSyntheticLabelRule:
    def test_rejects_exact_synthetic_label_on_any_payload(self):
        synthetic = {"target_hardware": SYNTHETIC_SMOKE_TARGET_HARDWARE}
        real = {"target_hardware": "NVIDIA Thor"}
        assert synthetic_hardware_errors(synthetic) == [SYNTHETIC_HARDWARE_ERROR]
        assert synthetic_hardware_errors(real, synthetic) == [SYNTHETIC_HARDWARE_ERROR]

    @pytest.mark.parametrize(
        "label",
        ["NVIDIA Thor", "NVIDIA GeForce RTX 5090", "synthetic", "synthetic (smoke)", None],
    )
    def test_matches_the_constant_exactly_not_a_prefix(self, label):
        assert synthetic_hardware_errors({"target_hardware": label}) == []

    def test_tolerates_malformed_labels(self):
        assert synthetic_hardware_errors({"target_hardware": {"name": "x"}}) == []


class TestReleaseGradeErrors:
    def test_real_tier_real_hardware_is_release_grade(self):
        evidence = {"fixture_tiers": ["quality"], "target_hardware": "NVIDIA Thor"}
        assert release_grade_errors(evidence, {"target_hardware": "NVIDIA Thor"}) == []

    def test_completion_matrix_smoke_output_reports_both_reasons(self):
        evidence = {"fixture_tiers": ["smoke"], "target_hardware": SYNTHETIC_SMOKE_TARGET_HARDWARE}
        assert release_grade_errors(evidence, dict(evidence)) == [
            FIXTURE_TIER_ERROR,
            SYNTHETIC_HARDWARE_ERROR,
        ]

    def test_synthetic_label_on_dashboard_only_is_rejected(self):
        evidence = {"fixture_tiers": ["quality"], "target_hardware": "NVIDIA Thor"}
        dashboard = {"target_hardware": SYNTHETIC_SMOKE_TARGET_HARDWARE}
        assert release_grade_errors(evidence, dashboard) == [SYNTHETIC_HARDWARE_ERROR]
        assert release_grade_errors(evidence) == []

    def test_smoke_archive_suffix_is_distinct(self):
        assert SMOKE_ARCHIVE_SUFFIX == "-smoke"


def test_policy_module_has_no_ml_imports():
    """The validators import this module on hosts without the model stack."""
    tree = ast.parse(Path(policy.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "logging", "typing"}
