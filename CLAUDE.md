# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AutoVoice is a local-first singing voice conversion (SVC) and karaoke system: a Flask + Flask-SocketIO backend (`src/auto_voice`), a React 18 + TypeScript + Vite frontend (`frontend/`), and pipelines for voice-profile training, offline song conversion, live karaoke, speaker diarization and YouTube ingest.

- Canonical pipelines: **`quality_seedvc`** (offline, Seed-VC) and **`realtime`** (live karaoke, and serving of trained profiles). `quality`, `quality_shortcut` and `realtime_meanvc` are experimental. Docs that describe the product as "So-VITS-SVC" are out of date.
- Two deployment platforms: Jetson Thor (aarch64, CUDA 13.0, sm_110), where the project was developed, and x86_64 Linux/WSL2 with an RTX 50-series GPU (sm_120). See `docs/deployment-x86.md`.
- Readiness wording follows `docs/current-truth.md`: local single-user is supported, private hosting is conditional, public/commercial is not ready. Never describe the project as "production-ready".
- `AGENTS.md` is the long-form conventions reference; `docs/README.md` separates canonical from historical docs. Treat `docs/archive/`, date-stamped `docs/*_2026*.md`, `conductor/`, `scripts/ralph/` and root `EXPERIMENT_*` / `BACKGROUND_VOCAL_*` / `TESTING_SUMMARY_*` files as archival. `architecture.md` is a ~37 MB generated dump — never read it whole.

## Environment

Python runs in a per-architecture conda env (Python 3.12; CI runs 3.11, `python_requires>=3.10`): **`autovoice-thor`** on aarch64, **`autovoice-x86`** on x86_64. Always set `PYTHONNOUSERSITE=1` (blocks `~/.local` package contamination) and `PYTHONPATH=src`:

```bash
source scripts/common_env.sh && autovoice_activate_env   # sets PYTHON, PATH (env bin first), PYTHONPATH, CUDA vars
# or by hand:
PY=${AUTOVOICE_PYTHON:-$HOME/anaconda3/envs/autovoice-x86/bin/python}   # autovoice-thor on the Thor
export PYTHONNOUSERSITE=1 PYTHONPATH=src PATH="$(dirname $PY):$PATH"   # env bin: ffmpeg for pydub/torchcodec
```

- **Thor:** `scripts/setup_pytorch_env.sh` (CUDA 13.0, `TORCH_CUDA_ARCH_LIST=11.0`, nightly cu130 torch).
- **x86_64:** `scripts/setup_x86_env.sh [--from-lock|--write-locks|--no-accel]`.
  - Pins: torch 2.11.0+cu130 (`requirements-torch-x86_64-cu130.txt`), which is also the `PIP_CONSTRAINT` for every install and caps `huggingface-hub<1`, `transformers<5` and `librosa<1`.
  - Extra deps: Seed-VC/feature deps (`requirements-models.txt`) and the acceleration stack (`requirements-accel-x86_64.txt`: TensorRT 10.15, torch-tensorrt, onnxruntime-gpu, bitsandbytes, accelerate).
  - Locks: `environment.autovoice-x86-linux-64.lock` and `requirements-x86_64.lock.txt`.
- Never install torch from the `cu121` index, and never let pip resolve torch outside these constraints. The Docker image keeps NGC's torch instead of pip-installing one.
- `scripts/common_env.sh` (`autovoice_activate_env`) picks the env, `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` from `uname -m`. It honours `AUTOVOICE_PYTHON`, `AUTOVOICE_ENV_NAME` and `AUTOVOICE_ENV_PREFIX`; `run_tests.sh`, `start_autovoice.sh` and the side-env scripts use it. `run_tests.sh` exits if the env is missing.
- `scripts/verify_gpu_acceleration.py [--core]` executes every backend on the GPU. `scripts/verify_dependencies.py --require-env [--require-tensorrt]` audits imports.
- Vendor model code lives in git submodules `models/{seed-vc,meanvc,hq-svc}`: run `git submodule update --init --recursive` before working on those paths. The `models/seed-vc` gitlink (`7582054`, adds `modules/shortcut_flow_matching.py`) exists only on the Thor. Elsewhere the checkout lands on upstream `51383ef`; don't commit that gitlink change. Weights: `scripts/download_seed_vc_models.py` and `scripts/download_pretrained_models.py` (into the untracked `models/pretrained/`).
- The so-vits-svc-fork lane and the lead/backing vocal separator run tools from **separate conda envs** (`svcfork`, `uvr`, `basicpitch`) via subprocess. Create them with `scripts/setup_svcfork_env.sh` and `scripts/setup_uvr_env.sh` (they clone the platform's main env); override the binaries with `AUTOVOICE_SVCFORK_BIN`, `AUTOVOICE_UVR_BIN`, `AUTOVOICE_BASIC_PITCH_BIN`.

## Commands

```bash
# Backend. Dev port 10600 matches the Vite proxy (the CLI default is 0.0.0.0:5000).
# Outside tests it needs a Flask secret: SECRET_KEY or AUTOVOICE_SECRET_FLASK_SECRET_KEY.
$PY main.py --host 127.0.0.1 --port 10600   # same as `autovoice serve ...` after `pip install -e .`
scripts/start_autovoice.sh                  # persists a secret in data/flask_secret.key, serves :10600
scripts/local_https_dev.sh                  # self-signed HTTPS: backend :5443, frontend :3443 (browser mic capture)

# Frontend (in frontend/; npm, Node 20 in CI)
npm ci && npm run dev                       # Vite :3443; proxies /api, /health, /socket.io to VITE_BACKEND_URL (default http://localhost:10600)
npm run lint && npm run typecheck && npm run build
npm run test:e2e                            # Playwright *.smoke.spec.ts against a mocked API (Vite :4273)
npm run test:e2e:live                       # *.live.spec.ts against tests/live_backend_server.py (:5051)

# Backend tests
./run_tests.sh [smoke|fast|all|coverage|coverage_remaining|cuda]   # default fast = -m "not slow and not very_slow"
PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests/test_web_api.py::TestClass::test_name -q
PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest -q tests/test_web_utils.py tests/test_web_api.py \
  tests/test_pipeline_status_api.py tests/test_training_ui_routes.py tests/test_web_api_presets.py \
  tests/test_web_app_lifecycle.py tests/test_websocket_contract.py tests/test_api_docs_contract.py   # CI contract lane

# Formatting: black + isort, line length 100 (from `pip install -e .[dev]`). Not enforced in CI and there is
# no mypy/ruff gate — format only the code you touch.
black <files> && isort <files>

# Contract and audit scripts
$PY -m compileall src tests
$PY scripts/run_remaining_module_coverage.py   # per-module coverage minimums (CI gate)
$PY scripts/validate_experimental_evidence.py  # experimental-feature evidence registry (CI gate)
$PY scripts/check_dependency_contract.py       # requirements.lock hash contract
$PY scripts/audit_repo_boundaries.py           # no tracked node_modules/, output/, reports/

# Profiles-DB migrations (URL from AUTOVOICE_DATABASE_URL)
alembic upgrade head
alembic revision --autogenerate -m "describe change"

# Docker: needs SECRET_KEY. Backend :10001, frontend :3000; --profile monitoring adds Prometheus :10002 / Grafana :10003
docker compose up --build
```

## Architecture

### Offline conversion flow

```
autovoice serve (cli.py) → ConfigLoader → create_app() → socketio.run
POST /api/v1/convert/song → app.job_manager (web/job_manager.py, ThreadPoolExecutor)
  → JobManager._convert_with_resolved_pipeline
      realtime                          → web/offline_realtime.py → PipelineFactory("realtime"),
                                          serving {id}_full_model.pt / {id}_adapter_model.pt when present
      quality                           → app.singing_conversion_pipeline.convert_song (SingingConversionPipeline)
      quality_seedvc / quality_shortcut → PipelineFactory.get_pipeline(t).set_reference_from_profile_id(id).convert(...)
  → Socket.IO to the job_id room: job_progress / job_completed / job_failed (plus legacy conversion_* aliases)
  → output under DATA_DIR, served by GET /api/v1/convert/download/<job_id>
```

Routing that is easy to miss:
- A profile whose `active_model_type` is `full_model` and that requests `quality_seedvc`/`quality_shortcut` is **rerouted to `quality`**.
- **`quality` is overloaded**: offline web jobs run `SingingConversionPipeline`, but `PipelineFactory.get_pipeline('quality')` returns `SOTAConversionPipeline` (CoMoSVC), which also backs `StreamingConversionPipeline`.
- **Fork HQ lane**: in `SingingConversionPipeline.convert_song`, a profile with a registry file at `DATA_DIR/fork_models/<id>.json` takes `_convert_song_fork_hq` — so-vits-svc-fork via `inference/svc_fork_bridge.py` (subprocess in the `svcfork` env), 44.1 kHz stereo. Multi-speaker diarization, backing-vocal conversion (`inference/separation_bridge.py`: UVR karaoke model + basic-pitch) and `preserve_speakers` exist only in this lane; `quality_overrides` apply to both. Other profiles take the legacy in-repo lane (`ModelManager`).
- **Live karaoke** (`/karaoke` namespace, `web/karaoke_session.py`): trained profiles (`full_model`/`adapter`) → `RealtimeVoiceConversionPipeline`; otherwise `TRTStreamingPipeline` when TensorRT engines exist, else `StreamingConversionPipeline`.

### Pipelines, models and training
- `runtime_contract.PIPELINE_DEFINITIONS` is the source of truth for pipeline names, modes, sample rates (`realtime` 22.05 kHz, `quality_seedvc`/`quality_shortcut` 44.1 kHz, `quality` 24 kHz, `realtime_meanvc` 16 kHz) and canonical vs. experimental status. Normalize user input with `normalize_pipeline_choice()`. Trained profiles are served by `realtime`; reference-audio (zero-shot) conversion uses `quality_seedvc`.
- `inference/pipeline_factory.PipelineFactory` is a singleton (`get_instance()` / `reset_instance()`) that builds pipelines lazily, caches them and tracks GPU memory.
- Trained artifacts: `{profile}_full_model.pt`, `{profile}_adapter.pt` (LoRA deltas only, for `AdapterManager`) and `{profile}_adapter_model.pt` (self-contained base + LoRA). `inference/model_manager.build_voice_model_from_checkpoint` detects the model family from the state dict and rejects deltas-only payloads.
- `training/job_manager.TrainingJobManager` runs LoRA or full-model jobs in background threads (`threading.Event` for cancel/resume) and can auto-queue full-model training once a profile has enough clean vocals. Jobs with `architecture == "svc_fork"` go to `training/svc_fork_trainer.py`, which trains in the `svcfork` env and writes the `fork_models/` registry that serving reads.

### Web layer
- `web/app.py::create_app(config=None, testing=None) -> (Flask, SocketIO)`. No DI container: components hang off `app` (`app.job_manager`, `app.state_store`, `app.voice_cloner`, `app.singing_conversion_pipeline`, `app.karaoke_manager`; `app.conversion_workflow_manager` and `app._training_job_manager` are created lazily in `web/api.py`). `testing=True` skips ML component init; `testing=True` or a `TESTING` config runs Socket.IO in `threading` mode instead of `eventlet`. Outside testing mode a missing Flask secret raises `SecretError`.
- `web/api.py` owns `api_bp` (`/api/v1`). Each `web/api_*.py` exposes `register_*_routes(api_bp)` and reaches shared symbols through `_root()` (a lazy import of `web/api.py`). Tests patch `auto_voice.web.api.<Symbol>` (e.g. `PipelineFactory`, `PIPELINE_FACTORY_AVAILABLE`), so keep shared references on `api.py`; its optional imports use `try/except ImportError` + `*_AVAILABLE` flags.
- Errors go out as JSON `{"error": ...}` via `web/utils.py` (`validation_error_response`, `not_found_response`, `service_unavailable_response`, `error_response`); 5xx bodies are redacted when `web/security.py` enables response redaction.
- Socket.IO namespaces are `/` (job rooms) and `/karaoke`; there is no `/training` namespace. Profile routes are `/api/v1/voice/profiles/*`; `/api/v1/profiles/*` are compatibility helpers.

### State and config
- `web/persistence.AppStateStore` keeps JSON under `DATA_DIR/app_state/` (RLock-guarded): jobs, presets, history, assets. `storage/paths.py::resolve_*_dir` defines the data layout; `storage/voice_profiles.VoiceProfileStore` holds profile JSON, `.npy` embeddings and `.pt` weights.
- Two independent SQLAlchemy stacks: `profiles/db/session.py` (Postgres via `AUTOVOICE_DATABASE_URL`, Alembic-migrated) and `db/schema.py` (tracks and speaker clusters; MySQL by default, `AUTOVOICE_DB_TYPE=sqlite` for SQLite).
- `config/loader.ConfigLoader` merges defaults < YAML (`config/gpu_config.yaml` by default) < `AUTOVOICE_*` env vars. A flat key matches a known top-level section (`AUTOVOICE_SERVER_PORT` → `server.port`); `__` forces nesting (`AUTOVOICE_GPU__DEVICE` → `gpu.device`).
- Frontend product state comes from the backend (REST via `frontend/src/services/api.ts`, Socket.IO via `services/websocket.ts`). `localStorage` may hold only the `autovoice_*` preference keys listed in `docs/frontend-persistence-boundaries.md`.

## Coding Rules

- **No silent fallbacks**: raise `RuntimeError` or a domain exception (`ConversionError`, `SeparationError`, `InvalidAudioError`, `ProfileNotFoundError`, `TrainingCancelledError`, `ConfigLoadError`, `SecretError`) rather than passing through. CUDA-only classes (`SeedVCPipeline`, `SOTAConversionPipeline`, `HQSVCWrapper`, `TrainingJobManager(require_gpu=True)`) raise `RuntimeError("CUDA is required for …")`; new GPU-only code should use the helpers in `inference/gpu_enforcement.py` / `training/gpu_enforcement.py`. Documented CPU paths: device auto-detect in `PipelineFactory`, `SingingConversionPipeline` and `create_app`; `realtime_meanvc` (CPU by design); and `gpu/cuda_kernels.py`, whose PyTorch fallback is what actually runs because the `.cu` sources listed in `setup.py` don't exist.
- **Speaker embedding**: mel statistics — mean + std over 128 mel bins = 256 dims, L2-normalized (`VoiceCloner._extract_mel_stat_embedding`). Feature contract (`models/feature_contract.py`): content 768, pitch 768, speaker 256.
- **Frame alignment**: `F.interpolate(x.transpose(1, 2), size=target_frames, mode='linear').transpose(1, 2)` for content/pitch (see `inference/model_manager.py`).
- Heavy optional deps (`tensorrt`, `demucs`, `fairseq`, `sounddevice`) are imported lazily or behind `*_AVAILABLE` flags, never unguarded at module top level.
- Concurrency is threads, not asyncio; Socket.IO uses `eventlet` in production. Guard shared state with locks.
- Every module uses `logger = logging.getLogger(__name__)`.
- Changes to `requirements-runtime.txt`, `frontend/package-lock.json` or image digests must refresh `requirements.lock` in the same commit.
- Atomic commits: one feature per commit; run the full test suite first (see Testing for its runtime).

## Testing

- Tests don't depend on pytest plugins: run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, as `run_tests.sh` and CI do. Coverage is `coverage run -m pytest -p no:cov`, not pytest-cov.
- The full suite (~4.6k tests) takes ~2h20m (2026-07-02 run); iterate with targeted files or `./run_tests.sh fast`. The 13 `tests/test_docker_deployment.py` errors are expected without local Docker.
- Markers only filter (`smoke` <5 s, `slow` >30 s, `very_slow` >5 min; also `cuda`, `integration`, `performance`, `tensorrt`, `browser`, `benchmark`, `live_youtube`). GPU and dependency gating happens at runtime via `skipif(not torch.cuda.is_available())`, `importorskip` and `*_AVAILABLE`. Opt-ins: `AUTOVOICE_HQSVC_FULL=1`, `AUTOVOICE_LIVE_YOUTUBE_URL`, `AUTOVOICE_BROWSER_TESTS=1` (host-browser tests in `tests/test_browser_voice_profile_workflow.py`: need Xvfb `:99`, `xdotool`, `chromium-browser`; app URL from `AUTOVOICE_APP_URL`, default `http://localhost:3443`).
- Fixtures (`tests/conftest.py`): `flask_app`/`client` (ML disabled), `flask_app_full`/`client_full`, `sample_audio` (5 s, 22.05 kHz, 440 + 880 Hz), `short_audio` (1 s, 16 kHz), `*_file` variants, `voice_cloner`, `singing_pipeline` (random-weight `SoVitsSvc`, content/pitch dim 768), `profile_store`, `profiles_dir`, multi-speaker fixtures. Autouse teardown resets separation hooks, leaked `sys.modules` shims, the CUDA cache and `karaoke_api` globals.
- Mock heavy modules per test with `patch.dict(sys.modules, {"tensorrt": mock_or_None})`. Never assign to `sys.modules` directly or mock at import time (it breaks coverage).
- Prefer synthetic audio generated in the test; real-audio fixtures must be short, referenced by a test, and rights-cleared. Assert real behavior (shapes, dtypes, non-NaN, device), not just the absence of exceptions.
- Naming: `tests/test_<area>_<module>[_comprehensive|_coverage|_e2e].py`, with tests grouped in `Test*` classes.
- No global `fail_under`; `scripts/run_remaining_module_coverage.py` enforces per-module minimums (80% for `web/app.py`, `web/persistence.py`, `web/utils.py`, core `training/*`, `models/pupu_vocoder.py`; 70% for `web/api.py`, `web/training_ui.py`).
- Frontend has no unit-test runner, only Playwright: select elements with `getByTestId`; mock API helpers live in `frontend/e2e/support/mockApi.ts`.

## Repo Hygiene

- **Push regularly** to `origin` (GitHub): commit verified checkpoints on a feature branch and push them. Before each commit, run the targeted tests and GitNexus `detect_changes`.
- Never commit `data/`, `reports/`, `output/`, `checkpoints/`, `models/pretrained/`, `*.pt`/`*.pth`/`*.ckpt`/`*.bin`, `.local/`, `frontend/dist`, `node_modules`, `.gitnexus` or agent-state dotfiles (policy: `docs/repo-hygiene.md`).
- New files go under `src/`, `tests/`, `docs/`, `scripts/` or `config/`, not the repo root.
- Changes inside `models/{seed-vc,meanvc,hq-svc}` belong to the submodules; only bump a gitlink on purpose.
- Readiness claims must cite artifacts whose embedded git SHA matches the candidate commit (`scripts/run_completion_matrix.py` → `reports/completion/`); `reports/**/latest/` is a convenience copy, not evidence.
- TensorRT engines are tied to GPU arch and TRT version; never copy `.engine` files between the Thor and x86 hosts (the tracked `models/*/artifacts/tensorrt/*.engine` are Thor builds).
- Ports: dev backend 10600, Vite 3443, Playwright 4273, live-test backend 5051, compose backend 10001 / frontend 3000 / Prometheus 10002 / Grafana 10003. Avoid 8000–8004.
- Task tracking uses `bd` (beads; `.beads/issues.jsonl`).

<!-- gitnexus:start -->
## GitNexus — Code Intelligence

This project is indexed by GitNexus as **autovoice** (22200 symbols, 53233 relationships, 577 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only`. No runner? `npx`, `bunx`, or `pnpm dlx`: `bunx gitnexus@latest analyze` (#1939).
> Check staleness.status and branch/lastCommit when present. Re-index only if behind or diverged.
> MCP `<repo>`: match the intended repo via active server `list_repos` (local absolute path; Hub `owner/repo@branch` or ID). Local MCP/CLI only: scope and merge-base examples. Hub `detect_changes({changed_files: ["src/file.ts"], repo: "<repo>"})` uses listed files, not a Git diff.

### Always Do

- **MUST run impact before code/config/test edits.** Use `impact({target: "symbolName", direction: "upstream", repo: "<repo>"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers/processes/risk. Never substitute grep for graph analysis. Docs-only exempt.
- **MUST analyze changes before commit.** Run `detect_changes({scope: "all", repo: "<repo>"})` or `node .gitnexus/run.cjs detect-changes --scope all --repo .`. `partial: true` or `truncated: true` means incomplete; rerun even if zero. For regression review, fetch target branch "main" from its remote; compute its merge base with the reviewed HEAD and pass that SHA to `detect_changes({scope: "compare", base_ref: "<merge-base SHA>", repo: "<repo>"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "<merge-base SHA>" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** The index may miss plain-object property access, dynamic dispatch, or cross-language calls. Read `impact`'s `riskNote` and confirm with text search before edits/deletes; zero alone is inconclusive.
- **MUST use `query({search_query: "concept", repo: "<repo>"})` for concepts/flows, `context({name: "symbolName", repo: "<repo>"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- `explain({target: "fileOrSymbol", repo: "<repo>"})` shows taint (source→sink; needs `analyze --pdg`).

### Never Do

- NEVER edit code/config/tests without MCP/CLI impact.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear: verify it by other means.
- NEVER rename symbols with find-and-replace — use `rename` with `dry_run: true`, review semantic spans and coverage, then apply with `dry_run: false` and its `plan_token`.
- NEVER commit before MCP/CLI graph change analysis.

### Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/autovoice/context` | Overview and index freshness |
| `gitnexus://repo/autovoice/clusters` | All functional areas |
| `gitnexus://repo/autovoice/processes` | All execution flows |
| `gitnexus://repo/autovoice/process/{name}` | Step-by-step execution trace |

### CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
