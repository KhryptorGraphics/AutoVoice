"""Tests for the fork-backed HQ (stereo, native-rate) conversion lane.

The heavy pieces (separator, fork inference, pitch) are stubbed; the real
stereo/44.1k end-to-end is covered by a live API smoke, not here.
"""
import inspect

import numpy as np
import pytest
import soundfile as sf

from auto_voice.inference.singing_conversion_pipeline import (
    ConversionError,
    SingingConversionPipeline,
)
from auto_voice.inference import svc_fork_bridge


def _pipeline(tmp_path):
    # Pin the multi-speaker toggle: left unset, ENABLE_MULTI_SPEAKER_CONVERSION
    # in the host environment would reroute the lane through diarization.
    return SingingConversionPipeline(
        device="cpu",
        config={"data_dir": str(tmp_path), "enable_multi_speaker_conversion": False},
    )


def _install_fakes(p, monkeypatch):
    """Stub separator, fork inference and pitch; return the recorded pitch calls.

    The pitch fake binds every call against the real ``_extract_pitch``
    signature, so a call site passing an argument the real method rejects
    fails here instead of being silently absorbed by a permissive lambda.
    """
    real_sig = inspect.signature(SingingConversionPipeline._extract_pitch)
    pitch_calls = []

    class FakeSep:
        def separate(self, audio, sr, mono=True):
            n = audio.shape[-1]
            assert mono is False  # HQ lane must request stereo stems
            return {"vocals": (np.random.randn(2, n) * 0.1).astype(np.float32),
                    "instrumental": (np.random.randn(2, n) * 0.1).astype(np.float32)}

    class FakeMM:
        def infer(self, audio, spk, emb, sr):
            return (np.asarray(audio) * 0.5).astype(np.float32)  # mono vocal at sr

    def fake_extract_pitch(*args, **kwargs):
        bound = real_sig.bind(p, *args, **kwargs)
        bound.apply_defaults()
        pitch_calls.append({"n": len(bound.arguments["audio"]),
                            "sr": bound.arguments["sr"],
                            "method": bound.arguments["method"]})
        return np.zeros(8, np.float32)

    monkeypatch.setattr(p, "_get_separator", lambda: FakeSep())
    monkeypatch.setattr(p, "_get_model_manager", lambda: FakeMM())
    monkeypatch.setattr(p, "_extract_pitch", fake_extract_pitch)
    return pitch_calls


def _write_stereo_song(tmp_path, seconds=3, sr=44100):
    song = tmp_path / "song.wav"
    sf.write(str(song), (np.random.randn(sr * seconds, 2) * 0.1).astype(np.float32), sr)
    return song


def test_fork_hq_lane_is_stereo_and_mirrors_contract(tmp_path, monkeypatch):
    song = _write_stereo_song(tmp_path)
    p = _pipeline(tmp_path)
    pitch_calls = _install_fakes(p, monkeypatch)

    res = p._convert_song_fork_hq(str(song), "prof-1", 1.0, 0.9, True, "balanced", 0.0)

    # every key convert_song's consumers read must be present
    for k in ("mixed_audio", "sample_rate", "duration", "metadata",
              "f0_contour", "f0_original", "f0_sample_rate", "stems"):
        assert k in res, f"missing result key {k}"
    mx = res["mixed_audio"]
    assert isinstance(mx, np.ndarray) and mx.ndim == 2 and mx.shape[1] == 2  # STEREO (frames, 2)
    assert res["sample_rate"] == p._output_sample_rate
    assert float(np.abs(mx).max()) <= 0.95 + 1e-6
    md = res["metadata"]
    for k in ("active_model_type", "speaker_id", "quality_post_processing",
              "target_profile_id", "vocal_volume", "instrumental_volume"):
        assert k in md
    assert md["active_model_type"] == "svc_fork"
    # Default config enables no optional quality stage in this lane.
    assert md["quality_post_processing"] == ["svc_fork_hq_stereo"]
    # Source and converted vocal are both pitch-tracked at the native rate with
    # the config-default backend (None -> legacy pyin path).
    n = mx.shape[0]
    assert [c["sr"] for c in pitch_calls] == [p._output_sample_rate] * 2
    assert [c["n"] for c in pitch_calls] == [n, n]
    assert [c["method"] for c in pitch_calls] == [None, None]
    st = res["stems"]
    assert st["vocals"].shape == (n,) and st["instrumental"].shape == (n,)
    assert st["vocals"].dtype == np.float32 and st["instrumental"].dtype == np.float32
    assert np.isfinite(mx).all()


def test_fork_hq_lane_forwards_f0_method_override(tmp_path, monkeypatch):
    song = _write_stereo_song(tmp_path, seconds=1)
    p = _pipeline(tmp_path)
    pitch_calls = _install_fakes(p, monkeypatch)

    res = p._convert_song_fork_hq(str(song), "prof-1", 1.0, 0.9, False, "balanced", 0.0,
                                  quality_overrides={"f0_method": "rmvpe"})

    assert [c["method"] for c in pitch_calls] == ["rmvpe", "rmvpe"]
    assert res["metadata"]["quality_post_processing"] == ["svc_fork_hq_stereo"]
    assert "stems" not in res  # return_stems=False


def test_convert_song_delegates_to_fork_lane_when_available(tmp_path, monkeypatch):
    song = tmp_path / "s.wav"; song.write_bytes(b"x")   # file exists; delegation precedes load
    p = _pipeline(tmp_path)
    sentinel = {"mixed_audio": np.zeros((4, 2), np.float32), "sample_rate": 44100}
    monkeypatch.setattr(svc_fork_bridge, "is_available", lambda pid, dd: True)
    called = {}
    def fake_lane(song_path, profile, vv, iv, rs, preset, ps):
        called["hit"] = (song_path, profile); return sentinel
    monkeypatch.setattr(p, "_convert_song_fork_hq", fake_lane)

    assert p.convert_song(str(song), "prof-1") is sentinel
    assert called["hit"][1] == "prof-1"


def test_convert_song_does_not_delegate_when_not_fork(tmp_path, monkeypatch):
    song = tmp_path / "s.wav"; song.write_bytes(b"x")
    p = _pipeline(tmp_path)
    monkeypatch.setattr(svc_fork_bridge, "is_available", lambda pid, dd: False)
    # legacy path must be taken -> it tries to librosa.load the bogus file and fails
    with pytest.raises(ConversionError, match="Failed to load audio"):
        p.convert_song(str(song), "prof-1")
