"""pYIN voicing decode pinned to the librosa 0.10.2 algorithm.

Why this is vendored: ``_voiced_fraction`` in ``singing_conversion_pipeline``
measures how much of a vocal pyin calls voiced. The calibrated gates in
``config/gpu_config.yaml`` (``multi_speaker_backing_voiced_min`` 0.6,
``multi_speaker_karaoke_leak_voiced_min`` 0.65,
``multi_speaker_backing_whole_voiced_min`` 0.7, plus the code default
``multi_speaker_merge_voiced_min`` 0.65) compare against that number. They
were calibrated on librosa 0.10.x pyin (calibrated leads 0.76-0.87, harmony
stacks and textures 0.14-0.51).

librosa 0.11.0 replaced pyin's windowed YIN difference function
(``win_length = frame_length // 2``) with a full-frame autocorrelation and made
``win_length`` a no-op. For the same audio the voiced fraction moves by up to
about +0.12 on vocals and from 0.0 to 0.43 on white noise, and no pyin argument
restores the old behaviour. Keeping the 0.10.2 decode here means a librosa
upgrade cannot move the gates. The module relies only on numpy, scipy and
public librosa APIs that 0.10 and 0.11 share (``util.frame``,
``util.localmin``, ``sequence.viterbi``, ``sequence.transition_local``,
``sequence.transition_loop``).

``pyin_voiced_flags`` returns frame-for-frame the same voiced flags as
``librosa.pyin(...)[1]`` from librosa 0.10.2.post1 on the same numpy. Changes
from upstream: mono input only; numpy in place of the numba
parabolic-interpolation stencil (same float64 promotion); ``util.expand_to``
and ``util.tiny`` inlined; f0 and voiced probabilities are not returned; and
input validation raises ``ValueError``.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

CALIBRATION_REFERENCE = "librosa 0.10.2.post1 pyin (windowed YIN, win_length=frame_length//2)"


# ---------------------------------------------------------------------------
# Vendored code. Provenance: librosa 0.10.2.post1, file librosa/core/pitch.py
# (functions pyin, __pyin_helper, _cumulative_mean_normalized_difference,
# _pi_stencil, _parabolic_interpolation); git tag 0.10.2.post1 = commit
# c295e2ada7c307bc55765b1fc72ef5c1cb7cbbac (https://github.com/librosa/librosa);
# wheel RECORD sha256 of pitch.py = B2r1_MrYyiycb8ZEi43RElWHf5sIlVehoRfg5QnH1QA.
#
# ISC License
#
# Copyright (c) 2013--2023, librosa development team.
#
# Permission to use, copy, modify, and/or distribute this software for any
# purpose with or without fee is hereby granted, provided that the above
# copyright notice and this permission notice appear in all copies.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
# WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
# ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
# WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
# ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
# OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
# ---------------------------------------------------------------------------


def _difference_function(y_frames, frame_length, win_length, min_period, max_period):
    """Windowed cumulative mean normalized difference (librosa 0.10.x)."""
    a = np.fft.rfft(y_frames, frame_length, axis=-2)
    b = np.fft.rfft(y_frames[..., win_length:0:-1, :], frame_length, axis=-2)
    acf_frames = np.fft.irfft(a * b, frame_length, axis=-2)[..., win_length:, :]
    acf_frames[np.abs(acf_frames) < 1e-6] = 0

    energy_frames = np.cumsum(y_frames**2, axis=-2)
    energy_frames = energy_frames[..., win_length:, :] - energy_frames[..., :-win_length, :]
    energy_frames[np.abs(energy_frames) < 1e-6] = 0

    yin_frames = energy_frames[..., :1, :] + energy_frames - 2 * acf_frames
    yin_numerator = yin_frames[..., min_period : max_period + 1, :]
    tau_range = np.arange(1, max_period + 1).reshape(-1, 1)
    cumulative_mean = np.cumsum(yin_frames[..., 1 : max_period + 1, :], axis=-2) / tau_range
    yin_denominator = cumulative_mean[..., min_period - 1 : max_period, :]
    return yin_numerator / (yin_denominator + np.finfo(yin_denominator.dtype).tiny)


def _parabolic_shifts(x):
    """Per-lag parabolic-interpolation offsets along axis 0 (0 at the edges).

    The arithmetic follows librosa's numba stencil, which promotes the
    ``2 * x`` and ``/ 2`` terms to float64 and stores the result in x's dtype.
    """
    shifts = np.zeros_like(x)
    prev, cur, nxt = x[:-2], x[1:-1], x[2:]
    a = (nxt + prev).astype(np.float64) - 2.0 * cur.astype(np.float64)
    b = (nxt - prev).astype(np.float64) / 2.0
    interior = np.zeros(a.shape, dtype=np.float64)
    ok = np.abs(b) < np.abs(a)
    interior[ok] = -b[ok] / a[ok]
    shifts[1:-1] = interior
    return shifts


def _observation_probs(
    yin_frames,
    parabolic_shifts,
    sr,
    thresholds,
    boltzmann_parameter,
    beta_probs,
    no_trough_prob,
    min_period,
    fmin,
    n_pitch_bins,
    n_bins_per_semitone,
):
    """Per-frame pitch/voicing observation probabilities (librosa __pyin_helper)."""
    import scipy.stats
    from librosa import util

    yin_probs = np.zeros_like(yin_frames)

    for i, yin_frame in enumerate(yin_frames.T):
        is_trough = util.localmin(yin_frame)
        is_trough[0] = yin_frame[0] < yin_frame[1]
        (trough_index,) = np.nonzero(is_trough)
        if len(trough_index) == 0:
            continue

        trough_heights = yin_frame[trough_index]
        trough_thresholds = np.less.outer(trough_heights, thresholds[1:])

        # Prior over troughs: smaller periods are weighted more.
        trough_positions = np.cumsum(trough_thresholds, axis=0) - 1
        n_troughs = np.count_nonzero(trough_thresholds, axis=0)
        trough_prior = scipy.stats.boltzmann.pmf(trough_positions, boltzmann_parameter, n_troughs)
        trough_prior[~trough_thresholds] = 0

        probs = trough_prior.dot(beta_probs)
        global_min = np.argmin(trough_heights)
        n_thresholds_below_min = np.count_nonzero(~trough_thresholds[global_min, :])
        probs[global_min] += no_trough_prob * np.sum(beta_probs[:n_thresholds_below_min])
        yin_probs[trough_index, i] = probs

    yin_period, frame_index = np.nonzero(yin_probs)
    period_candidates = min_period + yin_period
    period_candidates = period_candidates + parabolic_shifts[yin_period, frame_index]
    f0_candidates = sr / period_candidates

    bin_index = 12 * n_bins_per_semitone * np.log2(f0_candidates / fmin)
    bin_index = np.clip(np.round(bin_index), 0, n_pitch_bins).astype(int)

    observation_probs = np.zeros((2 * n_pitch_bins, yin_frames.shape[1]))
    observation_probs[bin_index, frame_index] = yin_probs[yin_period, frame_index]
    voiced_prob = np.clip(np.sum(observation_probs[:n_pitch_bins, :], axis=0), 0, 1)
    observation_probs[n_pitch_bins:, :] = (1 - voiced_prob) / n_pitch_bins
    return observation_probs


def pyin_voiced_flags(
    y: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    sr: int,
    frame_length: int = 2048,
    n_thresholds: int = 100,
    beta_parameters=(2, 18),
    boltzmann_parameter: float = 2,
    resolution: float = 0.1,
    max_transition_rate: float = 35.92,
    switch_prob: float = 0.01,
    no_trough_prob: float = 0.01,
) -> np.ndarray:
    """Per-frame pyin voiced flags with librosa 0.10.x semantics.

    Mono input only. Uses librosa 0.10's defaults: ``win_length =
    frame_length // 2``, ``hop_length = frame_length // 4``, centered frames
    with zero padding, and an initial state distribution that starts unvoiced.
    The result matches ``librosa.pyin(y, fmin=..., fmax=..., sr=...)[1]`` from
    librosa 0.10.2 when both run on the same numpy.

    Raises:
        ValueError: on non-mono or non-finite audio, or infeasible fmin/fmax.
    """
    from librosa import sequence, util

    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"pyin_voiced_flags expects mono audio, got shape {y.shape}")
    if not np.issubdtype(y.dtype, np.floating):
        raise ValueError(f"pyin_voiced_flags expects floating-point audio, got {y.dtype}")
    if not np.all(np.isfinite(y)):
        raise ValueError("pyin_voiced_flags: audio contains non-finite values")
    if fmin <= 0 or fmin >= fmax:
        raise ValueError(f"pyin_voiced_flags: need 0 < fmin < fmax, got {fmin}, {fmax}")
    if fmax > sr / 2:
        raise ValueError(f"pyin_voiced_flags: fmax={fmax} exceeds Nyquist {sr / 2}")

    win_length = frame_length // 2
    hop_length = frame_length // 4
    if frame_length - win_length - 1 <= sr // fmax:
        raise ValueError(
            f"pyin_voiced_flags: fmax={fmax} too small for frame_length={frame_length} "
            f"at sr={sr}"
        )

    y = np.pad(y, (frame_length // 2, frame_length // 2), mode="constant")
    y_frames = util.frame(y, frame_length=frame_length, hop_length=hop_length)

    min_period = int(np.floor(sr / fmax))
    max_period = min(int(np.ceil(sr / fmin)), frame_length - win_length - 1)

    yin_frames = _difference_function(y_frames, frame_length, win_length, min_period, max_period)
    parabolic_shifts = _parabolic_shifts(yin_frames)

    import scipy.stats

    thresholds = np.linspace(0, 1, n_thresholds + 1)
    beta_cdf = scipy.stats.beta.cdf(thresholds, beta_parameters[0], beta_parameters[1])
    beta_probs = np.diff(beta_cdf)

    n_bins_per_semitone = int(np.ceil(1.0 / resolution))
    n_pitch_bins = int(np.floor(12 * n_bins_per_semitone * np.log2(fmax / fmin))) + 1

    observation_probs = _observation_probs(
        yin_frames,
        parabolic_shifts,
        sr,
        thresholds,
        boltzmann_parameter,
        beta_probs,
        no_trough_prob,
        min_period,
        fmin,
        n_pitch_bins,
        n_bins_per_semitone,
    )

    max_semitones_per_frame = round(max_transition_rate * 12 * hop_length / sr)
    transition_width = max_semitones_per_frame * n_bins_per_semitone + 1
    transition = sequence.transition_local(
        n_pitch_bins, transition_width, window="triangle", wrap=False
    )
    transition = np.kron(sequence.transition_loop(2, 1 - switch_prob), transition)

    # librosa 0.10.x starts the decode in the unvoiced states (0.11 uses uniform).
    p_init = np.zeros(2 * n_pitch_bins)
    p_init[n_pitch_bins:] = 1 / n_pitch_bins

    states = sequence.viterbi(observation_probs, transition, p_init=p_init)
    return states < n_pitch_bins
