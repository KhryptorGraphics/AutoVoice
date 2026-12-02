# Repository Guidelines

## Project Overview

AutoVoice is a GPU-first singing voice conversion (SVC) system. It provides a Flask + Flask-SocketIO backend (`src/auto_voice`), a React/Vite frontend (`frontend/`), and training, inference, karaoke, diarization and YouTube ingestion pipelines. Users build voice profiles from samples, train adapters or full models, and convert songs into a target voice.

The target hardware is a Jetson Thor (aarch64, CUDA 13.0, SM 11.0). The canonical conversion pipelines are **Seed-VC** for offline conversion (`quality_seedvc`) and **`realtime`** for live conversion. The "So-VITS-SVC" description in `CLAUDE.md` and older docs is out of date.

Readiness wording (`docs/current-truth.md`): local single-user use is supported, private hosting is conditional, and public or commercial use is not ready. Never describe the project as "production-ready".

## Architecture & Data Flow

```
autovoice serve (cli.py) → ConfigLoader → create_app() → socketio.run
  REST  /api/v1/*  (api_bp + karaoke/speaker/profiles/training_ui/docs blueprints)
  WS    Socket.IO "/" (job rooms) and "/karaoke"
POST /api/v1/convert/song → app.job_manager.create_job → ThreadPoolExecutor
  → JobManager._convert_with_resolved_pipeline (web/job_manager.py)
      realtime                      → offline_realtime + PipelineFactory("realtime") + trained model
      quality                       → SingingConversionPipeline.convert_song
      quality_seedvc/quality_shortcut → PipelineFactory.get_pipeline(t).set_reference_from_profile_id().convert()
  → progress emitted to the job_id room (job_progress / job_completed / job_failed)
  → output saved under DATA_DIR, served by /api/v1/convert/download/<job_id>
```

- **App factory:** `web/app.py::create_app(config=None, testing=None) -> (Flask, SocketIO)`.
  - Components hang off the `app` object: `app.job_manager`, `app.state_store`, `app.voice_cloner`, `app.singing_conversion_pipeline`, `app.karaoke_manager`, plus the lazily created `app.conversion_workflow_manager` and `app._training_job_manager`.
  - There is no DI container. `_init_components` skips ML components when `testing=True`.
- **Route modules:** `web/api_*.py` each expose `register_*_routes(api_bp)` and reach shared symbols through `_root()`, which lazily imports `web/api.py`.
  - Tests patch `auto_voice.web.api.<Symbol>` (for example `PipelineFactory` or `TORCH_AVAILABLE`), so keep new shared references on `api.py`.
  - Optional imports in `api.py` use `try/except ImportError` and set `*_AVAILABLE` flags.
- **Pipeline registry:** `runtime_contract.PIPELINE_DEFINITIONS` (frozen dataclass `PipelineDefinition`) is the source of truth for pipeline names, sample rates and their canonical or experimental status. Normalize user input with `normalize_pipeline_choice()`.
  - `quality`, `quality_shortcut` and `realtime_meanvc` are experimental.
- **`inference/pipeline_factory.PipelineFactory`:** a singleton (`get_instance()`, `reset_instance()`) that creates pipelines lazily, caches them and tracks GPU memory.
- **Persistence:**
  - `web/persistence.AppStateStore`: JSON files in `DATA_DIR/app_state/`, guarded by an `RLock`.
  - `storage/paths.py::resolve_*_dir`: the canonical directory layout.
  - `storage/voice_profiles.VoiceProfileStore`: JSON, `.npy` embeddings and `.pt` weights.
  - Two separate SQLAlchemy stacks:
    - `profiles/db/session.py`: Postgres via `AUTOVOICE_DATABASE_URL`, migrated with Alembic.
    - `db/schema.py`: tracks and speaker clusters, using MySQL by default (`AUTOVOICE_DB_*`).
- **Config:** `config/loader.ConfigLoader` merges defaults < YAML (`config/*.yaml`) < `AUTOVOICE_*` env vars.
  - `__` nests keys, for example `AUTOVOICE_SERVER_PORT`.
  - The secret key comes from config, then `SECRET_KEY`, then `AUTOVOICE_SECRET_FLASK_SECRET_KEY` (`SecretsManager`).
- **Frontend:** product state comes from the backend (`/api/v1` and Socket.IO). `localStorage` may hold only the `autovoice_*` preference keys listed in `docs/frontend-persistence-boundaries.md`.

## Key Directories

| Path | Purpose |
|---|---|
| `src/auto_voice/web/` | Flask app, `api_*.py` route modules, `job_manager.py`, `persistence.py`, `security.py`, karaoke Socket.IO |
| `src/auto_voice/inference/` | Pipelines (`seed_vc`, `realtime`, `sota`, `trt_*`, `streaming`), `pipeline_factory.py`, `gpu_enforcement.py` |
| `src/auto_voice/models/` | Model definitions (`so_vits_svc.py`, vocoders, encoders) |
| `src/auto_voice/training/` | `TrainingJobManager`, trainer, scheduler, versioning, GPU enforcement |
| `src/auto_voice/audio/` | Separation (Demucs/UVR bridge), diarization, processing |
| `src/auto_voice/profiles/`, `storage/`, `db/` | Voice profiles, filesystem layout, SQLAlchemy |
| `src/auto_voice/gpu/`, `export/` | CUDA kernel wrappers, memory manager, TensorRT export/engines |
| `src/auto_voice/swarm/` | `autovoice swarm` runner (manifests in `config/swarm_manifests/`) |
| `frontend/src/` | React 18 + TS app (`pages/`, `components/`, `services/`, `hooks/`, `contexts/`) |
| `frontend/e2e/` | Playwright specs (`*.smoke.spec.ts`, `*.live.spec.ts`) and `support/mockApi.ts` |
| `tests/` | pytest suite (mostly flat, plus `audio/`, `db/`, `inference/`, `export/`, `profiles/`, `evaluation/`) |
| `scripts/` | Ops, validation, benchmarks, model downloads |
| `models/{seed-vc,meanvc,hq-svc}` | **Git submodules** (vendor code). Run `git submodule update --init` first |
| `models/<artist>/` | Profile artifacts (`profile.json`, `speaker_embedding.npy`, `artifacts/`) |
| `config/` | YAML configs, Prometheus/Grafana, systemd unit |
| `alembic/` | Migrations for the profiles DB |

## Development Commands

Always use the conda env `autovoice-thor` and `PYTHONNOUSERSITE=1`. `scripts/common_env.sh::autovoice_activate_env` sets this up.

```bash
PY=/home/kp/anaconda3/envs/autovoice-thor/bin/python
export PYTHONNOUSERSITE=1 PYTHONPATH=src

# Backend (dev port 10600 matches the Vite proxy; the CLI default is 5000)
autovoice serve --host 127.0.0.1 --port 10600     # or: $PY main.py --port 10600
scripts/start_autovoice.sh                        # persists data/flask_secret.key
scripts/local_https_dev.sh                        # backend :5443 + frontend :3443, self-signed

# Frontend (from frontend/)
npm ci && npm run dev        # Vite on :3443, proxies /api, /health, /socket.io → VITE_BACKEND_URL
npm run lint && npm run typecheck && npm run build

# Tests
./run_tests.sh fast          # smoke | fast (default) | all | coverage | coverage_remaining | cuda
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests/test_web_api.py::TestX::test_y -q

# DB migrations
alembic upgrade head
alembic revision --autogenerate -m "describe change"

# Docker (requires SECRET_KEY; backend on :10001, nginx frontend on :3000)
docker compose up            # the file is docker-compose.yaml; --profile monitoring adds Prometheus/Grafana

# Contracts and audits
$PY scripts/check_dependency_contract.py   # requirements.lock hash contract
$PY scripts/audit_repo_boundaries.py       # no tracked node_modules/, output/, reports/
$PY scripts/audit_vendor_repos.py
```

## Code Conventions & Common Patterns

- **Formatting:** black and isort with line length 100 (`pyproject.toml`). Neither is enforced in CI, and there is no ruff or mypy gate. Format only the code you touch.
  - Frontend: ESLint 9 flat config and strict `tsconfig` (`noUnusedLocals` and `noUnusedParameters`).
- **Logging:** every module uses `logger = logging.getLogger(__name__)`.
- **Errors:**
  - Use domain exceptions where they exist: `ConversionError`, `SeparationError`, `InvalidAudioError`, `ProfileNotFoundError`, `TrainingCancelledError`, `ConfigLoadError`, `SecretError`. Otherwise raise `ValueError` or `RuntimeError`.
  - Web handlers return JSON through `web/utils.py` (`validation_error_response`, `not_found_response`, `service_unavailable_response`, `error_response`). The response shape is `{"error": ...}`, and 5xx bodies are redacted in production.
- **GPU policy (scoped, not blanket):**
  - **CUDA enforced:** `SeedVCPipeline`, `SOTAConversionPipeline`, `HQSVCWrapper` and `TrainingJobManager(require_gpu=True)`. They raise `RuntimeError("CUDA is required…")` through `inference/gpu_enforcement.py` (`require_gpu_for_inference`, `@enforce_inference_gpu`) or `training/gpu_enforcement.py` (`require_cuda`, `@enforce_gpu`).
  - **Device auto-detect (falls back to CPU):** the `PipelineFactory` default device (`pipeline_factory.py:52`), `SingingConversionPipeline` (`:180`) and `create_app` (`web/app.py:258`).
  - **CPU by design:** `realtime_meanvc` and the streaming path (`pipeline_factory.py:178`).
  - **PyTorch fallback when the extension is missing:** `gpu/cuda_kernels.py`.
  - New GPU-only inference or training code should use the enforcement helpers and must not add a silent CPU fallback.
- **Concurrency:**
  - Threads, not asyncio: `ThreadPoolExecutor` in `JobManager`, and `threading.Event` for cancel and resume in training.
  - Socket.IO runs `eventlet` in production and `threading` in tests.
  - Guard shared state with locks, as `AppStateStore` does.
- **Heavy and optional deps** (`tensorrt`, `demucs`, `fairseq`, `sounddevice`) are imported lazily or behind `*_AVAILABLE` flags. Never import them at module top level unguarded.
- **Canonical names** (`docs/current-truth.md`):
  - REST base `/api/v1`; profiles at `/api/v1/voice/profiles/*`.
  - Socket.IO namespaces `/` and `/karaoke` (there is no `/training` namespace).
  - Feature dims: content 768, pitch 768, speaker 256.
  - Artifacts: `{profile}_full_model.pt`, `{profile}_adapter.pt`, `{profile}_adapter_model.pt`, loaded via `build_voice_model_from_checkpoint`.
- **Dependencies:** when you change `requirements-runtime.txt`, `frontend/package-lock.json` or image digests, refresh `requirements.lock` in the same change.

## Important Files

- **Entry points:** `src/auto_voice/cli.py` (`autovoice` console script; `main.py` and `__main__.py` are shims), `src/auto_voice/web/app.py`.
- **Contracts:** `src/auto_voice/runtime_contract.py`, `src/auto_voice/inference/pipeline_factory.py`, `src/auto_voice/web/job_manager.py`, `src/auto_voice/web/persistence.py`, `src/auto_voice/storage/paths.py`.
- **Build:** `setup.py` (CUDA extension `auto_voice._cuda_kernels`, sm_110, built only if `CUDA_HOME` exists and CUDA is available).
  - The `.cu` sources it lists are currently missing; only `src/cuda_kernels/kernel_utils.cuh` exists.
- **Config:** `pyproject.toml`, `pytest.ini`, `.coveragerc`, `environment.autovoice-thor.yml`, `requirements-runtime.txt`, `requirements.txt`, `requirements.lock`, `.env.example`, `config/*.yaml`, `alembic.ini` (its URL is overridden by `get_database_url()`).
- **Deploy:** `Dockerfile` (NGC `nvcr.io/nvidia/pytorch:25.08-py3`; keeps the NGC torch, so torch is not pip-installed), `docker-compose.yaml`, `frontend/Dockerfile.frontend`, `frontend/nginx.conf`, `.github/workflows/ci.yml`.
- **Authoritative docs:** `README.md`, `docs/README.md`, `docs/current-truth.md`, `docs/repo-hygiene.md`, `docs/swarm-operator-contract.md`, `docs/deployment.md`, `docs/api/README.md`, `docs/frontend-persistence-boundaries.md`.
- **Archival (do not treat as current):**
  - `docs/archive/`, `conductor/`, `scripts/ralph/`, date-stamped `docs/*_2026*.md`
  - Root `EXPERIMENT_*`, `BACKGROUND_VOCAL_*`, `TESTING_SUMMARY_*`
  - `architecture.md`, a ~37 MB generated dump. Never read it whole.

## Runtime/Tooling Preferences

- **Python:** 3.12 in conda env `autovoice-thor` (lock: `environment.autovoice-thor-linux-aarch64.lock`). CI runs Python 3.11; `python_requires>=3.10`.
- **CUDA:** 13.0 (`CUDA_HOME=/usr/local/cuda-13.0`, `TORCH_CUDA_ARCH_LIST=11.0`). Do not install torch from a pip `cu121` index.
- **Node:** 20 with **npm** (`package-lock.json`); not bun, not yarn.
- **Ports:** dev backend 10600, Vite 3443, compose backend 10001, frontend 3000, Prometheus 10002, Grafana 10003. Avoid 8000–8004.
- **Never commit:** `data/`, `reports/`, `output/`, `checkpoints/`, `models/pretrained/`, `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `.local/`, `frontend/dist`, `node_modules`, `.gitnexus`, agent-state dotfiles.
  - Changes inside `models/{seed-vc,meanvc,hq-svc}` belong to the submodules. Only commit a gitlink bump on purpose.
- **Release evidence** is valid only when the artifact's embedded git SHA matches the candidate commit. `reports/**/latest/` is a convenience copy, not evidence.

## Testing & QA

- **Backend:** pytest (`pytest.ini`: `testpaths=tests`, `pythonpath=src`) with `unittest.mock`.
  - Coverage uses `coverage run -m pytest -p no:cov`, not pytest-cov.
  - The full suite takes over 2 hours. Run targeted files or `./run_tests.sh fast`.
- **Markers:** `smoke`, `cuda`, `slow`, `very_slow`, `integration`, `performance`, `tensorrt`, `browser`, `benchmark`, `live_youtube`.
  - Markers only filter. GPU and dependency gating happens at runtime through `pytest.skip` or `skipif(not torch.cuda.is_available())`, `importorskip` and `*_AVAILABLE` flags.
  - Env opt-ins: `AUTOVOICE_HQSVC_FULL=1` and `AUTOVOICE_LIVE_YOUTUBE_URL`.
- **Fixtures (`tests/conftest.py`):**
  - App: `flask_app` / `client` (ML disabled), `flask_app_full` / `client_full`.
  - Audio: `sample_audio` (22.05 kHz sine), `short_audio` (16 kHz).
  - `singing_pipeline` (random-weight `SoVitsSvc`) and `profiles_dir`.
  - Autouse teardown resets the separation hooks, leaked `sys.modules` shims, the CUDA cache and the `karaoke_api` globals.
- **Mocking:** use `patch.dict(sys.modules, {"tensorrt": mock_or_None})` for heavy or optional modules. Never assign to `sys.modules` directly.
  - Patch TensorRT per test, not at import time, because import-time mocks break coverage.
  - Prefer synthetic audio generated in the test. Real-audio fixtures must be short, referenced by a test, and rights-cleared.
- **Naming:** `tests/test_<area>_<module>[_comprehensive|_coverage|_e2e].py`, with tests grouped in `Test*` classes.
- **Coverage gate:** there is no global `fail_under`. `scripts/run_remaining_module_coverage.py` (`./run_tests.sh coverage_remaining`) enforces per-module minimums:
  - 80% for `web/app.py`, `web/persistence.py`, `web/utils.py`, `training/*` core and `models/pupu_vocoder.py`.
  - 70% for `web/api.py` and `web/training_ui.py`.
- **CI lanes** (`.github/workflows/ci.yml`):
  - `compileall` plus a contract pytest lane (`test_web_api`, `test_websocket_contract`, `test_api_docs_contract`, …).
  - Frontend lint, typecheck and build.
  - Coverage gate and `validate_experimental_evidence.py`.
  - pip-audit, npm audit and the dependency contract.
  - Compose config and RC validation.
- **Frontend:** Playwright only (no unit-test runner).
  - `npm run test:e2e` runs the smoke specs against a mocked API (`mockCommonApi(page)`), with Vite on :4273.
  - `npm run test:e2e:live` starts the real backend `tests/live_backend_server.py` on :5051.
  - Select elements with `getByTestId`.

## Issue Tracking & Session Completion

This project uses **bd** (beads) for issue tracking (`.beads/issues.jsonl`). Run `bd onboard` to get started.

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --status in_progress  # Claim work
bd close <id>         # Complete work
bd sync               # Sync with git
```

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

1. **File issues for remaining work**: create issues for anything that needs follow-up.
2. **Run quality gates** (if code changed): tests, linters, builds.
3. **Update issue status**: close finished work and update in-progress items.
4. **PUSH TO REMOTE** (MANDATORY):
   ```bash
   git pull --rebase
   bd sync
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up**: clear stashes and prune remote branches.
6. **Verify**: all changes are committed AND pushed.
7. **Hand off**: provide context for the next session.

Never stop before pushing, and never leave the push to the user. If a push fails, resolve the problem and retry until it succeeds.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **AutoVoice** (28860 symbols, 47966 relationships, 300 execution flows). Use the GitNexus MCP tools to understand code, assess impact, and navigate safely.

> Index stale? Run `node .gitnexus/run.cjs analyze` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? `npx gitnexus analyze` (npm 11 crash → `npm i -g gitnexus`; #1939).

## Always Do

- **MUST run impact analysis before editing any symbol.** Before modifying a function, class, or method, run `impact({target: "symbolName", direction: "upstream"})` and report the blast radius (direct callers, affected processes, risk level) to the user.
- **MUST run `detect_changes()` before committing** to verify your changes only affect expected symbols and execution flows. For regression review, compare against the default branch: `detect_changes({scope: "compare", base_ref: "main"})`.
- **MUST warn the user** if impact analysis returns HIGH or CRITICAL risk before proceeding with edits.
- When exploring unfamiliar code, use `query({query: "concept"})` to find execution flows instead of grepping. It returns process-grouped results ranked by relevance.
- When you need full context on a specific symbol — callers, callees, which execution flows it participates in — use `context({name: "symbolName"})`.

## Never Do

- NEVER edit a function, class, or method without first running `impact` on it.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit changes without running `detect_changes()` to check affected scope.

## Resources

|Resource|Use for|
|---|---|
|`gitnexus://repo/AutoVoice/context`|Codebase overview, check index freshness|
|`gitnexus://repo/AutoVoice/clusters`|All functional areas|
|`gitnexus://repo/AutoVoice/processes`|All execution flows|
|`gitnexus://repo/AutoVoice/process/{name}`|Step-by-step execution trace|

## CLI

|Task|Read this skill file|
|---|---|
|Understand architecture / "How does X work?"|`.claude/skills/gitnexus/gitnexus-exploring/SKILL.md`|
|Blast radius / "What breaks if I change X?"|`.claude/skills/gitnexus/gitnexus-impact-analysis/SKILL.md`|
|Trace bugs / "Why is X failing?"|`.claude/skills/gitnexus/gitnexus-debugging/SKILL.md`|
|Rename / extract / split / refactor|`.claude/skills/gitnexus/gitnexus-refactoring/SKILL.md`|
|Tools, resources, schema reference|`.claude/skills/gitnexus/gitnexus-guide/SKILL.md`|
|Index, status, clean, wiki CLI commands|`.claude/skills/gitnexus/gitnexus-cli/SKILL.md`|

<!-- gitnexus:end -->
