"""Corpus v8 for Brandy's high register (AV-41e4): two arms on one base.

BASE (both arms)
  * one copy of each performance she is on record singing: brandy.mp4 clips
    (sample_001-064), Brandy/singing Video_1-5 and _7 (sample_071-076) and any
    vocal stems given with --extra. Excluded on purpose: the 16 kHz copies
    (065/066), booktalk speech (067), repeat copies (068-070, 077) and the
    Sing Along take whose singer is not recorded (078).
  * WORLD +12/+16 st copies of a third of the chunks, the high-register
    coverage G_389 was fine-tuned on (experiments/build_corpus_world.py). v6
    and v7 had none.
  * chunks holding real singing at or above 550 Hz are written three times:
    it is the only genuine high material there is.
  * no brightness lift (v5 and v6 failed with it).

world = BASE.  comb = BASE + octave-up copies made with a two-tap comb on her
own recording, (x(t) + x(t - T/2)) / 2, which keeps the even harmonics of f0/2
(the harmonics of 2*f0) and her spectral envelope, with no resynthesis. A comb
copy is kept only if it measures an octave up on most of its voiced frames.

Pitch is torchcrepe, the tracker the training labels come from; pyin's octave
errors selected 25 of 34 "high" chunks that hold no high note. Needs the GPU.

Usage: python experiments/build_corpus_v8.py OUT_ROOT [--extra STEM.wav ...]
Writes OUT_ROOT/{world,comb}/dataset_raw/spk_fb17af66/ and manifest.json
"""
import argparse
import json
import multiprocessing as mp
import os

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torchcrepe
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import map_coordinates, median_filter

# HOP 441 is exactly 160 samples at torchcrepe's 16 kHz. torchcrepe truncates a
# hop to whole 16 kHz samples, so at 512 its frames drifted 41 ms over a chunk.
SR, HOP, NFFT = 44100, 441, 2048
CHUNK_S, MIN_RMS, WALL_DB = 10.0, 1e-3, -100.0
MIN_VOICED_FRAC = 0.2
SHIFTS, SHIFT_FRAC, SEED = (12, 16), 0.33, 0
REAL_HIGH_HZ, REAL_HIGH_MIN_S, REAL_HIGH_COPIES = 550.0, 0.25, 2
COMB_SRC_HZ, COMB_MIN_S, COMB_MAX_CHUNKS = (350.0, 550.0), 1.0, 128
COMB_MIN_OCTAVE_SHARE = 0.75
SPEAKER = "spk_fb17af66"
SAMPLES = "data/samples/fb17af66-8415-4ffe-81b3-600efe75b6d7"
PROFILE_PICK = [*range(1, 65), *range(71, 77)]
FRAME_S = HOP / SR


def walled(y):
    """True for a hard cut such as a 16 kHz file: nothing above 9 kHz.

    The highest-bin test of build_corpus_world.py read four ordinary dark phone
    takes as band-limited and dropped them.
    """
    m = np.abs(librosa.stft(y, n_fft=8192)).mean(1)
    f = librosa.fft_frequencies(sr=SR, n_fft=8192)
    high = m[(f >= 9000) & (f < 16000)].mean()
    return 20 * np.log10(high / m.max() + 1e-12) < WALL_DB


def pitch(y):
    """f0 per HOP frame, NaN where unvoiced or quiet."""
    x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))[None]
    f0, per = torchcrepe.predict(x, SR, HOP, fmin=80, fmax=1600, model="full",
                                 batch_size=1024, device="cuda",
                                 return_periodicity=True)
    f0, per = f0[0].numpy(), per[0].numpy()
    frames = sliding_window_view(np.pad(y, (NFFT // 2, NFFT // 2 + HOP)),
                                 NFFT)[::HOP][: len(f0)]
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    n = len(db)
    voiced = (per[:n] >= 0.6) & (db > np.percentile(db, 95) - 35)
    return np.where(voiced, f0[:n], np.nan)


def world_shift(y, st):
    """Scale f0, keep the spectral envelope (formants do not move)."""
    x = np.asarray(y, dtype=np.float64)
    f0, t = pw.harvest(x, SR, f0_floor=70.0, f0_ceil=1100.0)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = pw.d4c(x, f0, t, SR)
    out = pw.synthesize(f0 * 2.0 ** (st / 12.0), sp, ap, SR)
    return np.asarray(out, dtype=np.float32)


def voiced_runs(voiced, min_gap=3):
    """[start, end) frame runs of voicing, joined across gaps <= min_gap."""
    idx = np.flatnonzero(voiced)
    if not len(idx):
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > min_gap + 1:
            runs.append((s, prev + 1))
            s = i
        prev = i
    runs.append((s, prev + 1))
    return [(s, e) for s, e in runs if e - s >= 3]


def period_track(x, f0, runs, hop=256, win=1024):
    """Per-sample period by normalised autocorrelation within 6 % of pyin's."""
    n = len(x)
    period = np.full(n, np.nan)
    for s, e in runs:
        a0, a1 = s * HOP, min(e * HOP, n)
        pts, vals = [], []
        for c in range(a0, a1, hop):
            fi = min(int(round((c + win / 2) / HOP)), len(f0) - 1)
            if not np.isfinite(f0[fi]):
                continue
            t0 = SR / f0[fi]
            lo, hi = max(int(t0 * 0.94), 2), int(np.ceil(t0 * 1.06))
            if c + hi + win >= n:
                continue
            a = x[c:c + win]
            b = sliding_window_view(x[c + lo:c + hi + win], win)
            r = (b @ a) / np.sqrt((a @ a + 1e-12)
                                  * (np.einsum("ij,ij->i", b, b) + 1e-12))
            j = int(np.argmax(r))
            if r[j] < 0.5:
                continue
            off = 0.0
            if 0 < j < len(r) - 1:
                den = r[j - 1] - 2 * r[j] + r[j + 1]
                if den < 0:
                    off = 0.5 * (r[j - 1] - r[j + 1]) / den
            pts.append(c + win // 2)
            vals.append(lo + j + off)
        if len(pts) >= 2:
            v = median_filter(np.asarray(vals), size=5, mode="nearest")
            period[a0:a1] = np.interp(np.arange(a0, a1), pts, v)
    return period


def comb_octave_up(x, f0):
    """Raise the voiced runs one octave; unvoiced audio is left as recorded."""
    x64 = x.astype(np.float64)
    runs = voiced_runs(np.isfinite(f0))
    period = period_track(x64, f0, runs)
    mask = np.zeros(len(x64))
    fade = int(0.005 * SR)
    for s, e in runs:
        a0, a1 = s * HOP, min(e * HOP, len(x64))
        known = np.flatnonzero(np.isfinite(period[a0:a1]))
        if not len(known):
            continue
        a0, a1 = a0 + known[0], a0 + known[-1] + 1
        k = min(fade, (a1 - a0) // 2)
        mask[a0:a1] = 1.0
        mask[a0:a0 + k] = np.linspace(0, 1, k, endpoint=False)
        mask[a1 - k:a1] = np.linspace(1, 0, k)
    ok = np.flatnonzero((mask > 0) & np.isfinite(period))
    y = x64.copy()
    if not len(ok):
        return x
    delayed = map_coordinates(x64, [ok - period[ok] / 2.0], order=3,
                              mode="nearest")
    y[ok] += mask[ok] * (0.5 * (x64[ok] + delayed) - x64[ok])
    # the comb drops the level 2-3 dB: match the voiced RMS of the original
    y[ok] *= np.sqrt(np.mean(x64[ok] ** 2) / (np.mean(y[ok] ** 2) + 1e-12))
    peak = np.abs(y).max()
    if peak > 0.99:
        y *= 0.99 / peak
    return y.astype(np.float32)


def analyse(seg):
    f0 = pitch(seg)
    v = f0[np.isfinite(f0)]
    return {
        "voiced_frac": float(len(v)) / max(len(f0), 1),
        "high_s": float((v >= REAL_HIGH_HZ).sum()) * FRAME_S,
        "comb_src_s": float(((v >= COMB_SRC_HZ[0])
                             & (v < COMB_SRC_HZ[1])).sum()) * FRAME_S,
        "f0": f0,
    }


def write_shift(job):
    path, seg, st = job
    sh = world_shift(seg, st)
    if np.abs(sh).max() < 1e-4:
        return 0
    sf.write(path, sh, SR)
    return 1


def octave_share(f0_in, f0_out):
    """Share of voiced input frames that read an octave up in the output."""
    n = min(len(f0_in), len(f0_out))
    a, b = f0_in[:n], f0_out[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return 0.0
    return float(np.mean(np.abs(1200 * np.log2(b[ok] / a[ok]) - 1200) < 50))


def comb_job(job):
    seg, f0 = job
    return comb_octave_up(seg, f0)


def sources(extra):
    out = [(f"sample_{i:03d}", f"{SAMPLES}/sample_{i:03d}/vocals.wav")
           for i in PROFILE_PICK]
    for p in extra:
        out.append((os.path.splitext(os.path.basename(p))[0], p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_root")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()

    dirs = {arm: os.path.join(args.out_root, arm, "dataset_raw", SPEAKER)
            for arm in ("world", "comb")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=False)

    step = int(CHUNK_S * SR)
    segs, skipped = {}, []
    for tag, path in sources(args.extra):
        y, _ = librosa.load(path, sr=SR, mono=True)
        if walled(y):
            skipped.append([tag, "walled below 9 kHz"])
            continue
        for i in range(0, max(1, len(y) - step), step):
            seg = y[i:i + step]
            if len(seg) >= step * 0.6 and np.sqrt(np.mean(seg ** 2)) >= MIN_RMS:
                segs[f"{tag}_{i // step:03d}"] = seg

    # the workers are forked before the first CUDA call and never touch it
    with mp.Pool(args.jobs) as pool:
        info = {n: analyse(seg) for n, seg in segs.items()}
        kept = [n for n in segs if info[n]["voiced_frac"] >= MIN_VOICED_FRAC]
        rng = np.random.RandomState(SEED)
        shift_jobs, high = [], []
        for n in kept:
            sf.write(os.path.join(dirs["world"], n + ".wav"), segs[n], SR)
            if rng.rand() < SHIFT_FRAC / (1.0 - SHIFT_FRAC):
                st = SHIFTS[rng.randint(len(SHIFTS))]
                shift_jobs.append((os.path.join(dirs["world"],
                                                f"{n}_ks{st}.wav"), segs[n], st))
            if info[n]["high_s"] >= REAL_HIGH_MIN_S:
                high.append(n)
                for c in range(1, REAL_HIGH_COPIES + 1):
                    sf.write(os.path.join(dirs["world"], f"{n}_hi{c}.wav"),
                             segs[n], SR)
        shifted = sum(pool.map(write_shift, shift_jobs, chunksize=2))

        for f in os.listdir(dirs["world"]):
            os.link(os.path.join(dirs["world"], f),
                    os.path.join(dirs["comb"], f))
        picks = sorted((n for n in kept
                        if info[n]["comb_src_s"] >= COMB_MIN_S),
                       key=lambda n: -info[n]["comb_src_s"])[:COMB_MAX_CHUNKS]
        raised = pool.map(comb_job, [(segs[n], info[n]["f0"]) for n in picks],
                          chunksize=1)

    shares, rejected = {}, []
    for n, y in zip(picks, raised):
        share = octave_share(info[n]["f0"], pitch(y))
        if share < COMB_MIN_OCTAVE_SHARE:
            rejected.append([n, round(share, 2)])
            continue
        shares[n] = round(share, 2)
        sf.write(os.path.join(dirs["comb"], n + "_comb.wav"), y, SR)

    manifest = {
        "plain_chunks": len(kept), "world_shifted": shifted,
        "real_high_chunks": high, "comb_chunks": len(shares),
        "comb_octave_share": shares, "comb_rejected": rejected,
        "comb_octave_share_median": float(np.median(list(shares.values())))
        if shares else 0.0,
        "skipped_sources": skipped,
        "dropped_unvoiced_chunks": len(segs) - len(kept),
        "files": {a: len(os.listdir(d)) for a, d in dirs.items()},
        "extra_sources": args.extra,
    }
    with open(os.path.join(args.out_root, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps({k: len(v) if isinstance(v, (list, dict)) else v
                      for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    main()
