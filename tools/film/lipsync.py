# managed-by: claude
"""
lipsync.py - put a character's locked voice onto the lips of a rendered shot.

The model speaks the scripted words in its own voice, a different one every render. The mouth matches that voice. The
cast recording says the same words with the voice we want. So: find the model's line in the clip, line the cast
recording up with it syllable by syllable, stretch or squeeze the recording to fit (pitch untouched), and use that
instead. The same thing an ADR editor does by hand.

    align(cast, clip)  ->  where every moment of the cast recording belongs in the clip, and how sure we are
    warp(cast, path)   ->  the recording retimed to the lips

numpy only. film.py's `sync` command drives it.
"""
from __future__ import annotations

import numpy as np

SR = 24000
HOP = 240                 # 10 ms
WIN = 720                 # 30 ms


# ------------------------------------------------------------------ features
def _mel(n_fft: int, bands: int, lo: float, hi: float) -> np.ndarray:
    m = lambda f: 2595 * np.log10(1 + f / 700.0)
    inv = lambda x: 700 * (10 ** (x / 2595.0) - 1)
    pts = inv(np.linspace(m(lo), m(hi), bands + 2))
    f = np.fft.rfftfreq(n_fft, 1.0 / SR)
    w = np.zeros((bands, len(f)))
    for i in range(bands):
        a, b, c = pts[i:i + 3]
        w[i] = np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None)
    return w


_W, _MEL = np.hanning(WIN), _mel(1024, 32, 150.0, 7000.0)


def bands(x: np.ndarray) -> np.ndarray:
    """Mel band energies, one row per 10 ms."""
    x = np.concatenate([np.zeros(WIN // 2), np.asarray(x, np.float64), np.zeros(WIN)])
    n = max(1, (len(x) - WIN) // HOP)
    fr = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n] * _W
    return (np.abs(np.fft.rfft(fr, 1024)) ** 2) @ _MEL.T


def room(e: np.ndarray, span: int = 81) -> np.ndarray:
    """The steady noise under every row: the 20th percentile of the 1.6 s around it. Rain counts as noise, syllables don't."""
    p = np.pad(e, ((span, span), (0, 0)), mode="reflect" if len(e) > span else "edge")
    out = np.empty_like(e)
    for b in range(e.shape[1]):
        out[:, b] = np.percentile(np.lib.stride_tricks.sliding_window_view(p[:, b], 2 * span + 1), 20, axis=1)
    return np.maximum(out, 1e-5 * np.percentile(e.sum(1), 99) / e.shape[1])


def voiced(x: np.ndarray) -> np.ndarray:
    """0 to 1 per 10 ms: how strongly the sound repeats at a voice's pitch (60 to 400 Hz). Rain, steam and traffic don't."""
    n = 1200                                                            # 50 ms: three periods of a low male voice
    x = np.concatenate([np.zeros(n // 2), np.asarray(x, np.float64), np.zeros(n + HOP)])
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::HOP] * np.hanning(n)
    S = np.fft.rfft(fr, 4096)
    f = np.fft.rfftfreq(4096, 1.0 / SR)
    S = S * ((f > 100) & (f < 2600))
    r = np.fft.irfft(np.abs(S) ** 2)[:, :420]
    w = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(n), 4096)) ** 2)[:420]
    r = r / (r[:, :1] + 1e-12) / (w / w[0])
    return np.clip(r[:, 60:400].max(1), 0, 1)


def speaking(x: np.ndarray, snr: np.ndarray) -> np.ndarray:
    """0 to 1 per 10 ms: is somebody talking. Voiced, above the room and not far below the loudest voice in the clip,
    plus the consonants up to 0.15 s either side."""
    v = voiced(x)[:len(snr)]
    v = np.pad(v, (0, len(snr) - len(v)))
    hit = np.clip((v - 0.35) / 0.25, 0, 1) * np.clip((snr - 5.0) / 5.0, 0, 1)
    lvl = 10 * np.log10(bands(x).sum(1)[:len(snr)] + 1e-12)
    top = np.percentile(lvl[hit > 0.5], 95) if (hit > 0.5).any() else lvl.max()
    hit = hit * np.clip((lvl - (top - 21)) / 12.0, 0, 1)
    hit = np.minimum(hit, np.convolve(hit, np.ones(7) / 7, "same") * 2)  # single rows are clicks, not vowels
    p = np.pad(hit, 15)
    return np.lib.stride_tricks.sliding_window_view(p, 31).max(1)


def features(x: np.ndarray):
    """(cepstra with deltas, loudness in dB over the room noise), one row per 10 ms. Steady noise is taken out first."""
    e = bands(x)
    floor = room(e)
    snr = 10 * np.log10(np.maximum(e.sum(1), 1e-12) / np.maximum(floor.sum(1), 1e-12))
    c = np.maximum(e - 2.0 * floor, 0.05 * floor)
    lg = np.log(c + 1e-3 * np.percentile(c.sum(1), 95) / c.shape[1])
    k = np.arange(1, 14)[:, None]                                       # drop c0: level differs between the two voices
    d = np.cos(np.pi * k * (np.arange(lg.shape[1]) + 0.5) / lg.shape[1])
    m = lg @ d.T * (1 + 11 * np.sin(np.pi * k[:, 0] / 22))
    talk = snr > max(6.0, np.percentile(snr, 95) - 30)
    if talk.sum() < 10:
        talk = np.ones(len(m), bool)
    m = (m - m[talk].mean(0)) / (m[talk].std(0) + 1e-6)
    p = np.pad(m, ((2, 2), (0, 0)), mode="edge")
    dl = (2 * (p[4:] - p[:-4]) + (p[3:-1] - p[1:-3])) / 10.0
    dl /= dl[talk].std(0) + 1e-6
    lvl = np.clip(snr, 0, 40)[:, None] / 40.0
    return np.concatenate([m, 0.7 * dl, 6.0 * lvl], 1), snr


def silence(x: np.ndarray, below: float = 38.0) -> np.ndarray:
    """True for the 10 ms rows of a clean recording that are pause, not speech."""
    e = 10 * np.log10(bands(x).sum(1) + 1e-12)
    q = e < e.max() - below
    out = q.copy()                                                      # a pause is at least 120 ms long
    i = 0
    while i < len(q):
        j = i
        while j < len(q) and q[j] == q[i]:
            j += 1
        if q[i] and j - i < 12 and 0 < i and j < len(q):
            out[i:j] = False
        i = j
    return out


def joints(x: np.ndarray, sil: np.ndarray, deep: float = 10.0) -> np.ndarray:
    """True for the quietest row of every short dip inside a phrase: where an actor could stop between two words."""
    e = 10 * np.log10(np.convolve(bands(x).sum(1), np.ones(3) / 3, "same") + 1e-12)
    out = np.zeros(len(e), bool)
    for i in range(8, len(e) - 8):
        near = e[max(0, i - 8):i + 9]
        if e[i] == near.min() and not sil[max(0, i - 8):i + 9].any() and min(e[max(0, i - 15):i].max(), e[i + 1:i + 16].max()) - e[i] >= deep:
            out[i] = True
    return out


# ------------------------------------------------------------------ alignment
def align(cast: np.ndarray, clip: np.ndarray):
    """
    Where each 10 ms row of `cast` lands in `clip` (rows), as a non-decreasing array, and a confidence from 0 to 1.
    Speech may run at half to double speed; pauses may shrink to nothing or grow without limit. Between two words the
    clip may also pause where the recording does not; that row then comes back as silence, so the phrase splits there.
    """
    A, _ = features(cast)
    B, snr = features(clip)
    sil = silence(cast)
    stop = joints(cast, sil)
    na, nb = len(A), len(B)
    a = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    b = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    C = 1.0 - a @ b.T                                                   # 0 same sound, 1 unrelated, 2 opposite
    talk = speaking(clip, snr) * np.clip((snr - 4.0) / 8.0, 0.0, 1.0)   # 0 where the clip is just room noise
    C = C + 0.6 * (1 - talk)[None, :]                                   # speech does not belong on silence
    C[sil] = 0.25 + 0.55 * talk[None, :]                                # a pause does not belong on speech
    inf = 1e9
    D = np.full((na, nb), inf)
    P = np.zeros((na, nb), np.int8)
    D[0] = C[0]
    for i in range(1, na):
        o = [np.full(nb, inf) for _ in range(5)]
        o[0][1:] = D[i - 1, :-1] + C[i, 1:]                             # same speed
        o[1][2:] = D[i - 1, :-2] + 0.5 * (C[i, 1:-1] + C[i, 2:]) + 0.18 # clip slower than the recording
        if i > 1:
            o[2][1:] = D[i - 2, :-1] + C[i - 1, 1:] + C[i, 1:] + 0.18   # clip faster
        if sil[i]:
            o[3] = D[i - 1] + 0.12                                      # drop a bit of pause
        s = np.stack(o)
        P[i] = s.argmin(0)
        best = s.min(0)
        if sil[i] or stop[i]:                                           # hold the pause as long as the clip does
            step = (0.004 if sil[i] else 0.02) + (0.04 if sil[i] else 0.4) * talk
            cum = np.cumsum(step)
            run = np.minimum.accumulate(best - cum)
            held = run + cum + (0.0 if sil[i] else 3.0)
            use = held < best - 1e-9
            P[i][use] = 4
            best = np.where(use, held, best)
        D[i] = best
    end = int(D[-1].argmin())
    # walk back
    at, split = np.zeros(na), []
    i, k = na - 1, end
    while i >= 0:
        at[i] = k
        if i == 0:
            break
        p = P[i, k]
        if p == 4:
            while k > 0 and P[i, k] == 4:
                k -= 1
            at[i] = k
            p = P[i, k]
            if stop[i]:
                split.append(i)
        if p == 0:
            i, k = i - 1, k - 1
        elif p == 1:
            i, k = i - 1, k - 2
        elif p == 2:
            at[i - 1] = k
            i, k = i - 2, k - 1
        else:
            i -= 1
        k = max(k, 0)
    say = ~sil
    cost = float(np.mean([C[r, int(at[r])] for r in np.nonzero(say)[0]])) if say.any() else 1.0
    sil[split] = True
    return np.maximum.accumulate(at), cost, sil


def chance(cast: np.ndarray, clip: np.ndarray) -> float:
    """The cost the same search finds for sounds that are not in the clip: the recording reversed, begun at three places."""
    back = np.asarray(cast)[::-1]
    return float(np.mean([align(np.roll(back, len(back) * k // 3), clip)[1] for k in range(3)]))


CLEAR, MAYBE = 0.10, 0.05     # how far under chance the cost is: from CLEAR the line is there, under MAYBE it is not. On five real
#                               clips the right line scored 0.07 to 0.25; of 27 wrong lines per clip the best was 0.05 to 0.08.
#                               A fixed limit on the cost itself does not work: short lines and noisy rooms cost more.


# ------------------------------------------------------------------ retiming
def _runs(mask: np.ndarray):
    """[(start, stop)] of the True stretches"""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _smooth(at: np.ndarray, lo: float = 0.55, hi: float = 1.8) -> np.ndarray:
    """The alignment moves in whole rows; a voice does not. Even it out over 0.2 s and keep the speed within reason."""
    n = len(at)
    if n < 4:
        return np.linspace(at[0], at[0] + max(n - 1, at[-1] - at[0]), n)
    k = min(10, (n - 1) // 2)
    line = np.linspace(at[0], at[-1], n)
    res = np.pad(at - line, k, mode="reflect", reflect_type="odd")
    w = np.hanning(2 * k + 3)[1:-1]
    s = line + np.convolve(res, w / w.sum(), "valid")
    step = np.clip(np.diff(s), lo, hi)
    s = np.concatenate([[0.0], np.cumsum(step)])
    return s + at.mean() - s.mean()


def _stretch(x: np.ndarray, src: np.ndarray, sr: int) -> np.ndarray:
    """WSOLA: src[k] is the sample of x to hear at output sample k * hop. Pitch and timbre stay as they are."""
    win = int(0.040 * sr) // 2 * 2
    hop, reach = win // 2, int(0.010 * sr)
    w = np.hanning(win + 1)[:win]
    pad = win + reach
    y = np.concatenate([np.zeros(pad), x, np.zeros(pad + win)])
    out = np.zeros(len(src) * hop + win)
    prev = None
    for k, s in enumerate(src):
        c = int(round(s)) + pad - hop
        c = min(max(c, reach), len(y) - win - reach - 1)
        if prev is not None and prev + hop + win < len(y):
            want = y[prev + hop:prev + hop + win]                       # what would naturally come next
            zone = y[c - reach:c + reach + win]
            num = np.correlate(zone, want, "valid")
            e = np.concatenate([[0], np.cumsum(zone ** 2)])
            den = np.sqrt(np.maximum(e[win:] - e[:-win], 1e-9))
            c = c - reach + int((num / den).argmax())
        out[k * hop:k * hop + win] += w * y[c:c + win]
        prev = c
    return out[hop:]


def warp(cast: np.ndarray, at: np.ndarray, sil: np.ndarray, sr: int):
    """(audio, start second in the clip): the recording with every phrase moved and stretched onto the clip's."""
    talk = _runs(~sil)
    maps = [(a, b, _smooth(at[a:b])) for a, b in talk]
    edge = 0.06                                                         # breath and tails around each phrase
    room_l = [edge] + [min(edge, (b[0] - a[1] + 1) * 0.005) for a, b in zip(talk, talk[1:])]   # but not into the next word
    room_r = room_l[1:] + [edge]
    t0 = min(m[0] for _, _, m in maps) * 0.01 - edge
    t1 = max(m[-1] for _, _, m in maps) * 0.01 + edge + 0.02
    out = np.zeros(int((t1 - t0) * sr) + 1)
    for (a, b, m), el, er in zip(maps, room_l, room_r):
        s0, s1 = m[0] * 0.01 - el, m[-1] * 0.01 + 0.01 + er
        hop = int(0.040 * sr) // 2
        t = np.arange(s0, s1, hop / sr)
        rows = np.arange(a, b) * 0.01
        src = np.interp(t, m * 0.01, rows)
        src = np.where(t < m[0] * 0.01, rows[0] - (m[0] * 0.01 - t), src)
        src = np.where(t > m[-1] * 0.01, rows[-1] + (t - m[-1] * 0.01), src)
        seg = _stretch(np.asarray(cast, np.float64), src * sr, sr)[:int((s1 - s0) * sr)]
        f = min(int(0.02 * sr), len(seg) // 2)
        r = np.linspace(0, 1, f)
        seg[:f] *= r
        seg[-f:] *= r[::-1]
        i = int(round((s0 - t0) * sr))
        out[i:i + len(seg)] += seg[:len(out) - i]
    return out.astype(np.float32), max(0.0, t0)


def speeds(at: np.ndarray, sil: np.ndarray):
    """How much each phrase had to give: 1.0 = as recorded, 1.3 = 30% slower than recorded, 0.8 = 20% faster."""
    return [round(float((at[b - 1] - at[a] + 1) / (b - a)), 2) for a, b in _runs(~sil)]
