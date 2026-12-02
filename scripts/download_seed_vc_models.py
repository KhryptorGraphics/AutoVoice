#!/usr/bin/env python3
"""Download the weights that the Seed-VC wrapper (quality_seedvc) loads, where it loads them.

models/seed-vc/seed_vc_wrapper.py (SeedVCWrapper) reads two groups of files:

1. Through ``hf_utils.load_custom_model_from_hf``, which calls ``hf_hub_download`` with
   ``cache_dir="./checkpoints"``: a directory relative to the process **working
   directory**. The app runs from the repo root (scripts/start_autovoice.sh, main.py) and
   from /app in the Docker images, so this is ``<repo>/checkpoints`` on a host and
   ``/app/checkpoints`` in a container. docker-compose.yaml mounts
   ``${AUTOVOICE_SEEDVC_CHECKPOINTS_DIR:-./checkpoints}`` there read-only. The directory
   is gitignored.
2. Through ``from_pretrained`` (transformers' WhisperModel / AutoFeatureExtractor and
   BigVGAN), which use the default Hugging Face cache: ``$HF_HUB_CACHE``, else
   ``$HF_HOME/hub``, else ``~/.cache/huggingface/hub``. In the containers that is the
   ``autovoice-model-cache`` volume, filled at first use.

This script fetches exactly those files into those two places. Run it from anywhere:
the checkpoints directory defaults to ``<repo>/checkpoints``, not to the current
directory. ``--check`` only verifies that every file is already cached (no network), which
is what an ``HF_HUB_OFFLINE=1`` run of the app needs.

Usage:
    PYTHONNOUSERSITE=1 python scripts/download_seed_vc_models.py [--checkpoints-dir DIR] [--check]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Loaded via hf_utils.load_custom_model_from_hf -> hf_hub_download(cache_dir="./checkpoints").
CHECKPOINT_FILES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # SeedVCWrapper._load_base_model (22.05 kHz, Whisper-small content)
    (
        "Plachta/Seed-VC",
        (
            "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
            "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
        ),
    ),
    # SeedVCWrapper._load_f0_model (44.1 kHz, F0-conditioned singing)
    (
        "Plachta/Seed-VC",
        (
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth",
            "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        ),
    ),
    # SeedVCWrapper._load_additional_modules
    ("funasr/campplus", ("campplus_cn_common.bin",)),
    ("lj1995/VoiceConversionWebUI", ("rmvpe.pt",)),
)

# Loaded via from_pretrained -> the default Hugging Face hub cache. Both configs set
# speech_tokenizer.name "openai/whisper-small", and the wrapper falls back to that name.
HUB_CACHE_FILES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("openai/whisper-small", ("config.json", "model.safetensors", "preprocessor_config.json")),
    ("nvidia/bigvgan_v2_22khz_80band_256x", ("config.json", "bigvgan_generator.pt")),
    ("nvidia/bigvgan_v2_44khz_128band_512x", ("config.json", "bigvgan_generator.pt")),
)


def _fetch(
    repo_id: str, filename: str, cache_dir: Path | None, check_only: bool
) -> Path | None:
    """Return the cached path of one file, downloading it unless ``check_only``.

    In check mode a missing file returns None; download errors always raise.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=check_only,
        )
    except LocalEntryNotFoundError:
        if check_only:
            return None
        raise
    return Path(path)


def download_models(checkpoints_dir: Path, check_only: bool = False) -> bool:
    """Fetch (or, with ``check_only``, verify) every file SeedVCWrapper loads.

    Returns True when all files are present afterwards.
    """
    from huggingface_hub import constants

    groups = (
        (f"Seed-VC checkpoints ({checkpoints_dir})", checkpoints_dir, CHECKPOINT_FILES),
        (f"Hugging Face hub cache ({constants.HF_HUB_CACHE})", None, HUB_CACHE_FILES),
    )
    if not check_only:
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []
    for title, cache_dir, entries in groups:
        print(f"\n{title}")
        for repo_id, filenames in entries:
            for filename in filenames:
                path = _fetch(repo_id, filename, cache_dir, check_only)
                if path is None:
                    missing.append(f"{repo_id}/{filename}")
                    print(f"  MISSING  {repo_id}/{filename}")
                    continue
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  ok       {repo_id}/{filename} ({size_mb:.1f} MB)")

    if missing:
        print(f"\n{len(missing)} file(s) missing; run without --check to download them.")
        return False
    print(
        "\nAll Seed-VC weights are in place. The app finds the checkpoints only when it"
        " runs with the repo root as its working directory (/app in Docker)."
    )
    return True


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR,
        help=(
            "Where hf_utils' ./checkpoints resolves for the app: the 'checkpoints' "
            "directory under the app's working directory (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify that every file is cached; do not use the network.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(0 if download_models(args.checkpoints_dir.resolve(), check_only=args.check) else 1)
