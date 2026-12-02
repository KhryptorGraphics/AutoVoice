from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        payload = None
        status = 200
        if self.path == "/api/v1/health":
            payload = {"status": "healthy"}
        elif self.path == "/ready":
            payload = {"ready": True}
        elif self.path == "/api/v1/metrics":
            payload = {"total_conversions": 1}
        else:
            status = 404
            payload = {"error": "not found"}

        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A003
        return


def _seed_evidence_files(
    evidence_dir: Path,
    *,
    fixture_tiers: list[str] | None = None,
    target_hardware: str = "NVIDIA Thor",
) -> None:
    """Seed release-grade evidence by default (quality tier, real hardware label)."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    provenance = {
        "schema_version": 1,
        "generator": "tests.test_release_candidate_validation",
        "git_sha": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "source_bundles": ["reports/benchmarks/run-001/summary.json"],
    }
    dashboard = {
        "generated_at": generated_at,
        "provenance": provenance,
        "target_hardware": target_hardware,
        "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
        "pipelines": {
            "quality_seedvc": {"summary": {}, "sample_count": 1},
            "realtime": {"summary": {}, "sample_count": 1},
        },
        "comparisons": {},
        "promotable_candidates": [],
    }
    release_evidence = {
        "generated_at": generated_at,
        "provenance": provenance,
        "target_hardware": target_hardware,
        "health_url": "/api/v1/health",
        "canonical_pipelines": {"offline": "quality_seedvc", "live": "realtime"},
        "pipeline_count": 2,
        "comparison_count": 0,
        "promotable_candidates": [],
        "fixture_tiers": ["quality"] if fixture_tiers is None else fixture_tiers,
        "quality_gate_passed": True,
        "quality_failures": [],
    }
    (evidence_dir / "benchmark_dashboard.json").write_text(json.dumps(dashboard), encoding="utf-8")
    (evidence_dir / "release_evidence.json").write_text(json.dumps(release_evidence), encoding="utf-8")


def test_validate_release_candidate_script(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report_dir = tmp_path / "reports"
        env = os.environ.copy()
        pythonpath = str(PROJECT_ROOT / "src")
        if env.get("PYTHONPATH"):
            pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath

        result = subprocess.run(
            [
                sys.executable,
                "scripts/validate_release_candidate.py",
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--skip-compose",
                "--report-dir",
                str(report_dir),
                "--evidence-dir",
                str(evidence_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 0, result.stderr
        report_path = Path(result.stdout.strip())
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["compose"]["ok"] is True
        assert report["repo_boundaries"]["ok"] is True
        assert all(check["ok"] for check in report["checks"])
        checked_urls = {check["url"] for check in report["checks"]}
        assert any(url.endswith("/api/v1/health") for url in checked_urls)
        assert any(url.endswith("/ready") for url in checked_urls)
    finally:
        server.shutdown()
        server.server_close()


def test_validate_release_candidate_waits_for_endpoints(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir)
    report_dir = tmp_path / "reports"
    env = os.environ.copy()
    pythonpath = str(PROJECT_ROOT / "src")
    if env.get("PYTHONPATH"):
        pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
    env["PYTHONPATH"] = pythonpath

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def _start_server_late():
        import time

        time.sleep(0.5)
        delayed_server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        delayed_server.serve_forever()

    thread = threading.Thread(target=_start_server_late, daemon=True)
    thread.start()

    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate_release_candidate.py",
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--skip-compose",
            "--wait-seconds",
            "2",
            "--poll-interval",
            "0.1",
            "--report-dir",
            str(report_dir),
            "--evidence-dir",
            str(evidence_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_validate_release_candidate_supports_smoke_report_mode(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report_dir = tmp_path / "reports"
        env = os.environ.copy()
        pythonpath = str(PROJECT_ROOT / "src")
        if env.get("PYTHONPATH"):
            pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath

        result = subprocess.run(
            [
                sys.executable,
                "scripts/validate_release_candidate.py",
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--skip-compose",
                "--skip-evidence",
                "--report-dir",
                str(report_dir),
                "--report-name",
                "backend-harness-smoke.json",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 0, result.stderr
        report_path = Path(result.stdout.strip())
        assert report_path.name == "backend-harness-smoke.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["evidence_files"] == {"skipped": True}
        assert all(check["ok"] for check in report["checks"])
    finally:
        server.shutdown()
        server.server_close()


def test_validate_release_candidate_rejects_mismatched_evidence_git_sha(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir)
    dashboard_path = evidence_dir / "benchmark_dashboard.json"
    release_path = evidence_dir / "release_evidence.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    release_evidence = json.loads(release_path.read_text(encoding="utf-8"))
    dashboard["provenance"]["git_sha"] = "deadbeef"
    release_evidence["provenance"]["git_sha"] = "deadbeef"
    dashboard_path.write_text(json.dumps(dashboard), encoding="utf-8")
    release_path.write_text(json.dumps(release_evidence), encoding="utf-8")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report_dir = tmp_path / "reports"
        env = os.environ.copy()
        pythonpath = str(PROJECT_ROOT / "src")
        if env.get("PYTHONPATH"):
            pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath

        result = subprocess.run(
            [
                sys.executable,
                "scripts/validate_release_candidate.py",
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--skip-compose",
                "--report-dir",
                str(report_dir),
                "--evidence-dir",
                str(evidence_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 1
        report = json.loads(Path(result.stdout.strip()).read_text(encoding="utf-8"))
        assert "does not match expected" in report["evidence_files"]["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_validate_release_candidate_rejects_failing_quality_gate(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir)
    release_path = evidence_dir / "release_evidence.json"
    release_evidence = json.loads(release_path.read_text(encoding="utf-8"))
    release_evidence["quality_gate_passed"] = False
    release_evidence["quality_failures"] = [
        {"pipeline": "quality_seedvc", "metric": "mcd_mean", "value": 750.51, "target_status": "fail"}
    ]
    release_path.write_text(json.dumps(release_evidence), encoding="utf-8")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report_dir = tmp_path / "reports"
        env = os.environ.copy()
        pythonpath = str(PROJECT_ROOT / "src")
        if env.get("PYTHONPATH"):
            pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath

        result = subprocess.run(
            [
                sys.executable,
                "scripts/validate_release_candidate.py",
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--skip-compose",
                "--report-dir",
                str(report_dir),
                "--evidence-dir",
                str(evidence_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 1
        report = json.loads(Path(result.stdout.strip()).read_text(encoding="utf-8"))
        assert "quality gate failed" in report["evidence_files"]["error"]
    finally:
        server.shutdown()
        server.server_close()


def _run_validator_against(
    tmp_path: Path, evidence_dir: Path
) -> tuple[subprocess.CompletedProcess, dict]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = os.environ.copy()
        pythonpath = str(PROJECT_ROOT / "src")
        if env.get("PYTHONPATH"):
            pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath
        result = subprocess.run(
            [
                sys.executable,
                "scripts/validate_release_candidate.py",
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--skip-compose",
                "--report-dir",
                str(tmp_path / "reports"),
                "--evidence-dir",
                str(evidence_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
    finally:
        server.shutdown()
        server.server_close()
    report = json.loads(Path(result.stdout.strip()).read_text(encoding="utf-8"))
    return result, report


def test_validate_release_candidate_accepts_real_tier_evidence(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir, fixture_tiers=["quality", "smoke"])

    result, report = _run_validator_against(tmp_path, evidence_dir)

    assert result.returncode == 0, result.stderr
    assert report["evidence_files"]["ok"] is True
    assert report["evidence_files"]["error"] is None
    assert report["evidence_files"]["fixture_tiers"] == ["quality", "smoke"]
    assert report["evidence_files"]["target_hardware"] == "NVIDIA Thor"


def test_validate_release_candidate_rejects_smoke_only_fixture_tiers(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir, fixture_tiers=["smoke"])

    result, report = _run_validator_against(tmp_path, evidence_dir)

    assert result.returncode == 1
    error = report["evidence_files"]["error"]
    assert error.startswith("benchmark evidence is not release-grade: ")
    assert "requires quality or full fixture tiers" in error
    assert report["evidence_files"]["ok"] is False


def test_validate_release_candidate_rejects_evidence_without_fixture_tiers(tmp_path: Path):
    evidence_dir = tmp_path / "evidence"
    _seed_evidence_files(evidence_dir, fixture_tiers=[])

    result, report = _run_validator_against(tmp_path, evidence_dir)

    assert result.returncode == 1
    assert "requires quality or full fixture tiers" in report["evidence_files"]["error"]


def test_validate_release_candidate_rejects_synthetic_smoke_label(tmp_path: Path):
    from auto_voice.utils.release_evidence_policy import SYNTHETIC_SMOKE_TARGET_HARDWARE

    evidence_dir = tmp_path / "evidence"
    # Even with a quality tier, the synthetic smoke label alone disqualifies the evidence.
    _seed_evidence_files(
        evidence_dir,
        fixture_tiers=["quality"],
        target_hardware=SYNTHETIC_SMOKE_TARGET_HARDWARE,
    )

    result, report = _run_validator_against(tmp_path, evidence_dir)

    assert result.returncode == 1
    error = report["evidence_files"]["error"]
    assert "synthetic smoke output" in error
    assert "requires quality or full fixture tiers" not in error


def test_validate_release_candidate_rejects_completion_matrix_smoke_output(
    tmp_path: Path, monkeypatch
):
    """Dashboards built exactly as the completion-matrix smoke lane builds them are rejected."""
    import importlib.util

    def _load(relative: str, name: str):
        spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)  # dataclasses need the module registered
        spec.loader.exec_module(module)
        return module

    matrix = _load("scripts/run_completion_matrix.py", "run_completion_matrix")
    validator = _load("scripts/validate_release_candidate.py", "validate_release_candidate")

    bundle_args: list[str] = []
    for pipeline, path in matrix.generate_smoke_benchmark_bundles(tmp_path / "bundles").items():
        bundle_args.extend(["--bundle", f"{pipeline}={path}"])
    evidence_dir = tmp_path / "smoke-evidence"
    build = subprocess.run(
        [
            sys.executable,
            "scripts/build_benchmark_dashboard.py",
            *bundle_args,
            "--target-hardware",
            matrix.SYNTHETIC_SMOKE_TARGET_HARDWARE,
            "--output-dir",
            str(evidence_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr

    report = validator._validate_evidence_payloads(
        evidence_dir / "benchmark_dashboard.json",
        evidence_dir / "release_evidence.json",
        expected_git_sha=None,
    )

    assert report["ok"] is False
    assert report["fixture_tiers"] == ["smoke"]
    assert "requires quality or full fixture tiers" in report["error"]
    assert "synthetic smoke output" in report["error"]
