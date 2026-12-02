from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from unittest.mock import patch

from auto_voice.evaluation import benchmark_reporting
from auto_voice.evaluation.benchmark_reporting import (
    JETSON_THOR_TARGET_HARDWARE,
    TARGET_HARDWARE_ENV_VAR,
    build_benchmark_dashboard,
    build_release_evidence,
    resolve_target_hardware,
    write_benchmark_dashboard,
)
from auto_voice.experimental_registry import evaluate_evidence_gates
from auto_voice.training.sample_quality import analyze_training_sample, summarize_training_samples
from tests.fixtures.audio import write_voiced_wav

PINNED_TARGET_HARDWARE = "unit-test pinned GPU"
BUILD_DASHBOARD_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "build_benchmark_dashboard.py"
)


@pytest.fixture(autouse=True)
def _pin_benchmark_target_hardware(monkeypatch):
    """Keep dashboard tests independent of the host GPU; detection tests unset this."""
    monkeypatch.setenv(TARGET_HARDWARE_ENV_VAR, PINNED_TARGET_HARDWARE)


def _write_audio(path: Path, samples: np.ndarray, sample_rate: int = 22050) -> None:
    sf.write(path, samples.astype(np.float32), sample_rate)


def _write_fake_nvidia_smi(bin_dir: Path, body: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "nvidia-smi"
    script.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    script.chmod(0o755)


def _simulate_host(
    monkeypatch, tmp_path: Path, *, machine: str, nvidia_smi_body: str | None
) -> None:
    """Unset the label override and present a host with the given arch and nvidia-smi."""
    monkeypatch.delenv(TARGET_HARDWARE_ENV_VAR, raising=False)
    monkeypatch.setattr(benchmark_reporting.platform, "machine", lambda: machine)
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if nvidia_smi_body is not None:
        _write_fake_nvidia_smi(bin_dir, nvidia_smi_body)
    monkeypatch.setenv("PATH", str(bin_dir))


def _load_build_dashboard_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_benchmark_dashboard", BUILD_DASHBOARD_SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _minimal_bundles() -> dict:
    return {
        "quality_seedvc": {"summary": {"sample_count": 1, "speaker_similarity_mean": 0.9}},
        "realtime": {"summary": {"sample_count": 1, "speaker_similarity_mean": 0.88}},
    }


def test_resolve_target_hardware_returns_explicit_label_unchanged(monkeypatch, tmp_path):
    _simulate_host(monkeypatch, tmp_path, machine="x86_64", nvidia_smi_body="exit 1")
    monkeypatch.setenv(TARGET_HARDWARE_ENV_VAR, "env label")

    assert resolve_target_hardware("NVIDIA Thor") == "NVIDIA Thor"
    assert resolve_target_hardware("Custom Rig") == "Custom Rig"
    with pytest.raises(ValueError, match="non-empty"):
        resolve_target_hardware("   ")


def test_resolve_target_hardware_uses_env_override_before_detection(monkeypatch, tmp_path):
    _simulate_host(monkeypatch, tmp_path, machine="x86_64", nvidia_smi_body=None)
    monkeypatch.setenv(TARGET_HARDWARE_ENV_VAR, "  Lab RTX 6000  ")

    assert resolve_target_hardware() == "Lab RTX 6000"


def test_resolve_target_hardware_keeps_thor_label_on_aarch64_without_probing(monkeypatch, tmp_path):
    _simulate_host(monkeypatch, tmp_path, machine="aarch64", nvidia_smi_body=None)

    def _must_not_probe():
        raise AssertionError("aarch64 must keep the historical label without probing GPUs")

    monkeypatch.setattr(benchmark_reporting, "detect_host_gpu_name", _must_not_probe)

    assert resolve_target_hardware() == JETSON_THOR_TARGET_HARDWARE == "NVIDIA Thor"


def test_resolve_target_hardware_reports_host_gpu_from_nvidia_smi(monkeypatch, tmp_path):
    _simulate_host(
        monkeypatch,
        tmp_path,
        machine="x86_64",
        nvidia_smi_body=(
            '[[ "$1" == "--query-gpu=name" && "$2" == "--format=csv,noheader" ]] || exit 9\n'
            'printf "NVIDIA GeForce RTX 5090\\nNVIDIA GeForce RTX 5090\\n"'
        ),
    )

    assert resolve_target_hardware() == "NVIDIA GeForce RTX 5090"


def test_resolve_target_hardware_rejects_mixed_gpu_models(monkeypatch, tmp_path):
    _simulate_host(
        monkeypatch,
        tmp_path,
        machine="x86_64",
        nvidia_smi_body='printf "NVIDIA GeForce RTX 5090\\nNVIDIA RTX A4000\\n"',
    )

    with pytest.raises(RuntimeError, match="multiple GPU models"):
        resolve_target_hardware()


@pytest.mark.parametrize("nvidia_smi_body", [None, "echo 'NVIDIA-SMI has failed' >&2; exit 9"])
def test_resolve_target_hardware_fails_closed_without_detectable_gpu(
    monkeypatch, tmp_path, nvidia_smi_body
):
    _simulate_host(monkeypatch, tmp_path, machine="x86_64", nvidia_smi_body=nvidia_smi_body)

    with patch.dict(sys.modules, {"torch": None}):
        with pytest.raises(RuntimeError) as excinfo:
            resolve_target_hardware()

    message = str(excinfo.value)
    assert "--target-hardware" in message
    assert TARGET_HARDWARE_ENV_VAR in message


def test_benchmark_dashboard_writes_nothing_when_target_hardware_unknown(monkeypatch, tmp_path):
    _simulate_host(monkeypatch, tmp_path, machine="x86_64", nvidia_smi_body=None)
    output_dir = tmp_path / "reports"

    with patch.dict(sys.modules, {"torch": None}):
        with pytest.raises(RuntimeError, match="target hardware"):
            build_benchmark_dashboard(_minimal_bundles())
        with pytest.raises(RuntimeError, match="target hardware"):
            write_benchmark_dashboard(_minimal_bundles(), output_dir)

    assert not output_dir.exists()


def test_build_benchmark_dashboard_cli_records_detected_host_gpu(monkeypatch, tmp_path, capsys):
    _simulate_host(
        monkeypatch,
        tmp_path,
        machine="x86_64",
        nvidia_smi_body='echo "NVIDIA GeForce RTX 5080 Laptop GPU"',
    )
    bundle_path = tmp_path / "quality_seedvc.json"
    bundle_path.write_text(json.dumps(_minimal_bundles()["quality_seedvc"]), encoding="utf-8")
    output_dir = tmp_path / "reports"

    module = _load_build_dashboard_script()
    exit_code = module.main(
        ["--bundle", f"quality_seedvc={bundle_path}", "--output-dir", str(output_dir)]
    )

    assert exit_code == 0
    capsys.readouterr()
    dashboard = json.loads((output_dir / "benchmark_dashboard.json").read_text(encoding="utf-8"))
    release = json.loads((output_dir / "release_evidence.json").read_text(encoding="utf-8"))
    assert dashboard["target_hardware"] == "NVIDIA GeForce RTX 5080 Laptop GPU"
    assert release["target_hardware"] == dashboard["target_hardware"]
    assert "Target Hardware: NVIDIA GeForce RTX 5080 Laptop GPU" in (
        output_dir / "benchmark_dashboard.md"
    ).read_text(encoding="utf-8")


def test_build_benchmark_dashboard_cli_errors_when_target_hardware_unknown(
    monkeypatch, tmp_path, capsys
):
    _simulate_host(monkeypatch, tmp_path, machine="x86_64", nvidia_smi_body=None)
    bundle_path = tmp_path / "quality_seedvc.json"
    bundle_path.write_text(json.dumps(_minimal_bundles()["quality_seedvc"]), encoding="utf-8")
    output_dir = tmp_path / "reports"

    module = _load_build_dashboard_script()
    with patch.dict(sys.modules, {"torch": None}):
        with pytest.raises(SystemExit) as excinfo:
            module.main(
                ["--bundle", f"quality_seedvc={bundle_path}", "--output-dir", str(output_dir)]
            )

    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "Could not determine the benchmark target hardware" in stderr
    assert "--target-hardware" in stderr
    assert not output_dir.exists()

    with patch.dict(sys.modules, {"torch": None}):
        exit_code = module.main(
            [
                "--bundle",
                f"quality_seedvc={bundle_path}",
                "--output-dir",
                str(output_dir),
                "--target-hardware",
                "NVIDIA Thor",
            ]
        )
    assert exit_code == 0
    dashboard = json.loads((output_dir / "benchmark_dashboard.json").read_text(encoding="utf-8"))
    assert dashboard["target_hardware"] == "NVIDIA Thor"


def test_analyze_training_sample_flags_silence_and_short_audio(tmp_path):
    audio_path = tmp_path / "silent.wav"
    _write_audio(audio_path, np.zeros(2000, dtype=np.float32))

    quality = analyze_training_sample(audio_path, provenance="unit-test")

    assert quality["qa_status"] == "fail"
    assert "effectively_silent" in quality["issues"]
    assert quality["provenance"] == "unit-test"


def test_analyze_training_sample_accepts_voiced_fixture(tmp_path):
    audio_path = tmp_path / "voiced.wav"
    write_voiced_wav(audio_path, duration_seconds=2.0, sample_rate=22050)

    quality = analyze_training_sample(audio_path, provenance="unit-test")

    assert quality["qa_status"] in {"pass", "warn"}
    assert quality["duration_seconds"] >= 1.5
    assert "effectively_silent" not in quality["issues"]
    assert "sample_too_short" not in quality["issues"]


def test_summarize_training_samples_reports_recommendations():
    samples = [
        type("Sample", (), {"sample_id": "good", "duration": 2.0, "quality_metadata": {"qa_status": "pass"}})(),
        type(
            "Sample",
            (),
            {
                "sample_id": "bad",
                "duration": 1.0,
                "quality_metadata": {"qa_status": "fail", "recommendations": ["Replace the sample."]},
            },
        )(),
    ]

    summary = summarize_training_samples(samples)

    assert summary["sample_count"] == 2
    assert summary["trainable_sample_count"] == 1
    assert "bad" in summary["failing_sample_ids"]
    assert any("Replace" in item for item in summary["recommendations"])


def test_benchmark_dashboard_and_release_evidence_round_trip(tmp_path):
    dashboard_result = write_benchmark_dashboard(
        {
            "quality_seedvc": {
                "title": "quality_seedvc",
                "fixture_tier": "quality",
                "summary": {
                    "sample_count": 2,
                    "speaker_similarity_mean": 0.91,
                    "pitch_corr_mean": 0.93,
                    "mcd_mean": 4.1,
                    "latency_ms_mean": 120.0,
                },
            },
            "hq_svc": {
                "title": "hq_svc",
                "fixture_tier": "quality",
                "summary": {
                    "sample_count": 2,
                    "speaker_similarity_mean": 0.94,
                    "pitch_corr_mean": 0.95,
                    "mcd_mean": 3.9,
                    "latency_ms_mean": 118.0,
                },
            },
            "realtime": {
                "title": "realtime",
                "fixture_tier": "quality",
                "summary": {
                    "sample_count": 2,
                    "speaker_similarity_mean": 0.87,
                    "pitch_corr_mean": 0.91,
                    "mcd_mean": 4.5,
                    "latency_ms_mean": 42.0,
                },
            },
        },
        tmp_path / "reports",
    )

    dashboard = json.loads(Path(dashboard_result["dashboard_path"]).read_text(encoding="utf-8"))
    release = json.loads(Path(dashboard_result["release_evidence_path"]).read_text(encoding="utf-8"))

    assert dashboard["comparisons"]["hq_svc"]["meets_or_beats_canonical"] is True
    assert release["quality_gate_passed"] is True
    assert dashboard["pipelines"]["quality_seedvc"]["fixture_tier"] == "quality"
    assert release["fixture_tiers"] == ["quality"]
    assert dashboard["provenance"]["schema_version"] == 1
    assert dashboard["provenance"]["generator"]
    assert release["provenance"] == dashboard["provenance"]
    assert dashboard["target_hardware"] == PINNED_TARGET_HARDWARE
    assert release["target_hardware"] == dashboard["target_hardware"]


def test_benchmark_release_evidence_skips_non_applicable_metrics():
    dashboard = build_benchmark_dashboard(
        {
            "quality_seedvc": {
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.91,
                    "pitch_corr_mean": 0.93,
                    "mcd_mean": 999.0,
                    "latency_ms_mean": 120.0,
                },
                "metric_applicability": {"mcd_mean": False},
                "metric_basis": {"mcd_mean": "not_applicable_without_aligned_same_content_target"},
            },
            "realtime": {
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.87,
                    "pitch_corr_mean": 0.91,
                    "mcd_mean": 999.0,
                    "latency_ms_mean": 42.0,
                },
                "metric_applicability": {"mcd_mean": False},
                "metric_basis": {"mcd_mean": "not_applicable_without_aligned_same_content_target"},
            },
        }
    )
    release = build_release_evidence(dashboard)

    metric = dashboard["pipelines"]["quality_seedvc"]["summary"]["mcd_mean"]
    assert metric["target_status"] == "n/a"
    assert metric["applicable"] is False
    assert metric["basis"] == "not_applicable_without_aligned_same_content_target"
    assert {
        "pipeline": "quality_seedvc",
        "metric": "mcd_mean",
        "value": 999.0,
        "basis": "not_applicable_without_aligned_same_content_target",
    } in release["metric_exemptions"]
    assert release["quality_gate_passed"] is True


def test_benchmark_release_evidence_deduplicates_source_bundles(tmp_path):
    source_bundle = tmp_path / "comprehensive_report.json"
    source_bundle.write_text("{}", encoding="utf-8")

    dashboard = build_benchmark_dashboard(
        {
            "quality_seedvc": {
                "summary": {"sample_count": 1, "speaker_similarity_mean": 0.91},
                "source_bundle": str(source_bundle),
            },
            "realtime": {
                "summary": {"sample_count": 1, "speaker_similarity_mean": 0.88},
                "source_bundle": str(source_bundle),
            },
        }
    )

    assert dashboard["provenance"]["source_bundles"] == [str(source_bundle)]


def test_experimental_registry_benchmark_gate_requires_candidate_to_win(tmp_path):
    reports_dir = tmp_path / "reports" / "benchmarks" / "latest"
    reports_dir.mkdir(parents=True)
    dashboard = build_benchmark_dashboard(
        {
            "quality_seedvc": {"summary": {"speaker_similarity_mean": 0.9, "mcd_mean": 4.0, "latency_ms_mean": 100.0}},
            "hq_svc": {"summary": {"speaker_similarity_mean": 0.88, "mcd_mean": 4.5, "latency_ms_mean": 130.0}},
        }
    )
    (reports_dir / "benchmark_dashboard.json").write_text(json.dumps(dashboard), encoding="utf-8")

    registry = {
        "schema_version": 1,
        "features": {
            "hq_svc": {
                "status": "promotable",
                "component_paths": ["README.md"],
                "benchmark_gate": {
                    "dashboard_artifact": "reports/benchmarks/latest/benchmark_dashboard.json",
                    "candidate_pipeline": "hq_svc",
                    "canonical_pipeline": "quality_seedvc",
                },
                "evidence": {
                    "quality": {"artifacts": ["reports/benchmarks/latest/benchmark_dashboard.json"], "notes": ""},
                    "latency": {"artifacts": ["reports/benchmarks/latest/benchmark_dashboard.json"], "notes": ""},
                    "packaging": {"artifacts": ["reports/benchmarks/latest/benchmark_dashboard.json"], "notes": ""},
                    "deployability": {"artifacts": ["reports/benchmarks/latest/benchmark_dashboard.json"], "notes": ""},
                },
            }
        },
    }

    result = evaluate_evidence_gates(registry, root_dir=tmp_path)
    feature = result["features"]["hq_svc"]

    assert feature["benchmark_gate"]["configured"] is True
    assert feature["benchmark_gate"]["satisfied"] is False
    assert feature["gate_passed"] is False


def test_validate_benchmark_dashboard_script_round_trip(tmp_path):
    reports_dir = tmp_path / "reports" / "benchmarks" / "latest"
    reports_dir.mkdir(parents=True)
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps(
            {
                "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
                "required_pipelines": ["quality_seedvc", "realtime"],
                "minimum_sample_count": 1,
                "required_metrics": {
                    "quality_seedvc": ["speaker_similarity_mean", "pitch_corr_mean", "mcd_mean", "latency_ms_mean"],
                    "realtime": ["speaker_similarity_mean", "pitch_corr_mean", "mcd_mean", "latency_ms_mean"],
                },
                "candidate_pipelines": ["hq_svc"],
            }
        ),
        encoding="utf-8",
    )
    result = write_benchmark_dashboard(
        {
            "quality_seedvc": {
                "title": "quality_seedvc",
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.91,
                    "pitch_corr_mean": 0.93,
                    "mcd_mean": 4.1,
                    "latency_ms_mean": 120.0,
                },
            },
            "realtime": {
                "title": "realtime",
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.87,
                    "pitch_corr_mean": 0.91,
                    "mcd_mean": 4.5,
                    "latency_ms_mean": 42.0,
                },
            },
            "hq_svc": {
                "title": "hq_svc",
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.95,
                    "pitch_corr_mean": 0.96,
                    "mcd_mean": 3.8,
                    "latency_ms_mean": 41.0,
                },
            },
        },
        reports_dir,
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            result["dashboard_path"],
            "--release-evidence",
            result["release_evidence_path"],
            "--suite-config",
            str(suite_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True


def test_validate_benchmark_dashboard_requires_basis_for_non_applicable_metric(tmp_path):
    reports_dir = tmp_path / "reports" / "benchmarks" / "latest"
    reports_dir.mkdir(parents=True)
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps(
            {
                "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
                "required_pipelines": ["quality_seedvc"],
                "required_metrics": {"quality_seedvc": ["mcd_mean"]},
            }
        ),
        encoding="utf-8",
    )
    result = write_benchmark_dashboard(
        {
            "quality_seedvc": {
                "title": "quality_seedvc",
                "summary": {"sample_count": 1, "mcd_mean": 999.0},
                "metric_applicability": {"mcd_mean": False},
            },
        },
        reports_dir,
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            result["dashboard_path"],
            "--release-evidence",
            result["release_evidence_path"],
            "--suite-config",
            str(suite_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert any("non-applicable required metric mcd_mean must document basis" in err for err in payload["errors"])


def test_validate_benchmark_dashboard_requires_configured_metric_exemption(tmp_path):
    reports_dir = tmp_path / "reports" / "benchmarks" / "latest"
    reports_dir.mkdir(parents=True)
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps(
            {
                "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
                "required_pipelines": ["quality_seedvc"],
                "required_metrics": {"quality_seedvc": ["mcd_mean"]},
            }
        ),
        encoding="utf-8",
    )
    result = write_benchmark_dashboard(
        {
            "quality_seedvc": {
                "title": "quality_seedvc",
                "summary": {"sample_count": 1, "mcd_mean": 999.0},
                "metric_applicability": {"mcd_mean": False},
                "metric_basis": {"mcd_mean": "not_applicable_without_aligned_same_content_target"},
            },
        },
        reports_dir,
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            result["dashboard_path"],
            "--release-evidence",
            result["release_evidence_path"],
            "--suite-config",
            str(suite_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert any("non-applicable required metric mcd_mean is not allowed" in err for err in payload["errors"])


def test_validate_benchmark_dashboard_accepts_configured_metric_exemption(tmp_path):
    reports_dir = tmp_path / "reports" / "benchmarks" / "latest"
    reports_dir.mkdir(parents=True)
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps(
            {
                "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
                "required_pipelines": ["quality_seedvc"],
                "required_metrics": {"quality_seedvc": ["mcd_mean"]},
                "allowed_metric_exemptions": [
                    {
                        "pipeline": "quality_seedvc",
                        "metric": "mcd_mean",
                        "basis": "not_applicable_without_aligned_same_content_target",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result = write_benchmark_dashboard(
        {
            "quality_seedvc": {
                "title": "quality_seedvc",
                "summary": {"sample_count": 1, "mcd_mean": 999.0},
                "metric_applicability": {"mcd_mean": False},
                "metric_basis": {"mcd_mean": "not_applicable_without_aligned_same_content_target"},
            },
        },
        reports_dir,
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            result["dashboard_path"],
            "--release-evidence",
            result["release_evidence_path"],
            "--suite-config",
            str(suite_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_validate_benchmark_dashboard_rejects_tmp_source_and_sha_drift(tmp_path):
    reports_dir = tmp_path / "reports" / "benchmarks" / "latest"
    reports_dir.mkdir(parents=True)
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps(
            {
                "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
                "required_pipelines": ["quality_seedvc", "realtime"],
                "minimum_sample_count": 1,
                "required_metrics": {
                    "quality_seedvc": ["speaker_similarity_mean", "pitch_corr_mean", "mcd_mean", "latency_ms_mean"],
                    "realtime": ["speaker_similarity_mean", "pitch_corr_mean", "mcd_mean", "latency_ms_mean"],
                },
            }
        ),
        encoding="utf-8",
    )
    result = write_benchmark_dashboard(
        {
            "quality_seedvc": {
                "title": "quality_seedvc",
                "source_bundle": "/tmp/pytest-stale/quality_seedvc.json",
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.91,
                    "pitch_corr_mean": 0.93,
                    "mcd_mean": 4.1,
                    "latency_ms_mean": 120.0,
                },
            },
            "realtime": {
                "title": "realtime",
                "summary": {
                    "sample_count": 1,
                    "speaker_similarity_mean": 0.87,
                    "pitch_corr_mean": 0.91,
                    "mcd_mean": 4.5,
                    "latency_ms_mean": 42.0,
                },
            },
        },
        reports_dir,
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            result["dashboard_path"],
            "--release-evidence",
            result["release_evidence_path"],
            "--suite-config",
            str(suite_path),
            "--expected-git-sha",
            "not-current",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert any("git_sha" in error for error in payload["errors"])
    assert any("/tmp" in error for error in payload["errors"])


def test_validate_benchmark_dashboard_reports_missing_files_as_json(tmp_path):
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps(
            {
                "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
                "required_pipelines": ["quality_seedvc", "realtime"],
            }
        ),
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            str(tmp_path / "missing-dashboard.json"),
            "--release-evidence",
            str(tmp_path / "missing-release.json"),
            "--suite-config",
            str(suite_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert any("file missing" in error for error in payload["errors"])


def test_build_benchmark_dashboard_accepts_comprehensive_report(tmp_path):
    report_path = tmp_path / "comprehensive_report.json"
    report_path.write_text(
        json.dumps(
            {
                "pipelines": {
                    "quality_seedvc": {
                        "pipeline_name": "Quality SeedVC",
                        "success": True,
                        "iterations": 3,
                        "speaker_similarity": 0.91,
                        "pitch_corr": 0.93,
                        "mcd": 4.1,
                        "latency_ms": 120.0,
                        "rtf": 0.8,
                        "gpu_memory_peak_mb": 2048.0,
                    },
                    "realtime": {
                        "pipeline_name": "Realtime",
                        "success": True,
                        "iterations": 3,
                        "speaker_similarity": 0.88,
                        "pitch_corr": 0.91,
                        "mcd": 4.4,
                        "latency_ms": 42.0,
                        "rtf": 0.2,
                        "gpu_memory_peak_mb": 512.0,
                    },
                    "failed_pipeline": {
                        "success": False,
                        "error": "missing model",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "reports"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_benchmark_dashboard.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--comprehensive-report",
            str(report_path),
            "--fixture-tier",
            "quality",
            "--fixture-suite",
            "unit-real-benchmark",
            "--target-hardware",
            "Unit Test GPU",
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    dashboard = json.loads((output_dir / "benchmark_dashboard.json").read_text(encoding="utf-8"))
    release = json.loads((output_dir / "release_evidence.json").read_text(encoding="utf-8"))
    assert set(dashboard["pipelines"]) == {"quality_seedvc", "realtime"}
    assert dashboard["pipelines"]["quality_seedvc"]["fixture_suite"] == "unit-real-benchmark"
    assert release["quality_gate_passed"] is True
    # An explicit label wins over the AUTOVOICE_TARGET_HARDWARE pin and host detection.
    assert dashboard["target_hardware"] == "Unit Test GPU"
    assert release["target_hardware"] == "Unit Test GPU"


@pytest.mark.parametrize(
    ("fixture_tier", "target_hardware", "expected_errors"),
    [
        ("quality", "NVIDIA Thor", []),
        ("full", "NVIDIA GeForce RTX 5090", []),
        (
            "smoke",
            "NVIDIA Thor",
            ["release-grade benchmark evidence requires quality or full fixture tiers"],
        ),
        ("quality", "synthetic", []),  # exact-match label only, never a prefix
        ("quality", "SYNTHETIC_SMOKE", ["synthetic smoke output"]),
        (
            "smoke",
            "SYNTHETIC_SMOKE",
            [
                "release-grade benchmark evidence requires quality or full fixture tiers",
                "synthetic smoke output",
            ],
        ),
    ],
)
def test_validate_benchmark_dashboard_release_grade_policy(
    tmp_path, fixture_tier, target_hardware, expected_errors
):
    from auto_voice.utils.release_evidence_policy import SYNTHETIC_SMOKE_TARGET_HARDWARE

    if target_hardware == "SYNTHETIC_SMOKE":
        target_hardware = SYNTHETIC_SMOKE_TARGET_HARDWARE
    suite_path = tmp_path / "benchmark_suites.json"
    suite_path.write_text(
        json.dumps({"canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"}}),
        encoding="utf-8",
    )
    bundles = {
        name: {"fixture_tier": fixture_tier, "summary": {"sample_count": 1, "mcd_mean": 4.0}}
        for name in ("quality_seedvc", "realtime")
    }
    result = write_benchmark_dashboard(
        bundles, tmp_path / "evidence", target_hardware=target_hardware
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmark_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dashboard",
            result["dashboard_path"],
            "--release-evidence",
            result["release_evidence_path"],
            "--suite-config",
            str(suite_path),
            "--release-grade",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    payload = json.loads(completed.stdout)
    assert payload["release_grade"] is True
    assert payload["ok"] is (not expected_errors), payload["errors"]
    assert completed.returncode == (1 if expected_errors else 0)
    assert len(payload["errors"]) == len(expected_errors), payload["errors"]
    for fragment, error in zip(expected_errors, payload["errors"]):
        assert fragment in error
    if expected_errors and "fixture tiers" in expected_errors[0]:
        # The historical --release-grade wording is unchanged.
        assert payload["errors"][0] == expected_errors[0]
