
import json
import math
import os

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

def median(a):
    s = sorted(a)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

def q75(a):
    s = sorted(a)
    return s[min(len(s) - 1, (3 * len(s)) // 4)]

def mad_sigma(a, mu):
    d = sorted(abs(x - mu) for x in a)
    n = len(d)
    m = d[n // 2] if n % 2 else 0.5 * (d[n // 2 - 1] + d[n // 2])
    return 1.4826 * m

class Fits:
    """Prefix sums over (times, log-values) for O(1) split fits."""

    def __init__(self, t, y):
        m = len(y)
        self.t, self.y, self.m = t, y, m
        p1 = [0.0] * (m + 1)
        p2 = [0.0] * (m + 1)
        pt = [0.0] * (m + 1)
        ptt = [0.0] * (m + 1)
        pty = [0.0] * (m + 1)
        for i in range(m):
            p1[i + 1] = p1[i] + y[i]
            p2[i + 1] = p2[i] + y[i] * y[i]
            pt[i + 1] = pt[i] + t[i]
            ptt[i + 1] = ptt[i] + t[i] * t[i]
            pty[i + 1] = pty[i] + t[i] * y[i]
        self.p1, self.p2, self.pt, self.ptt, self.pty = p1, p2, pt, ptt, pty

    def mean(self, a, b):
        k = b - a
        return (self.p1[b] - self.p1[a]) / k if k > 0 else 0.0

    def sse_const(self, a, b):
        k = b - a
        if k <= 0:
            return 0.0
        s1 = self.p1[b] - self.p1[a]
        return (self.p2[b] - self.p2[a]) - s1 * s1 / k

    def sse_step(self, k):
        return self.sse_const(0, k) + self.sse_const(k, self.m)

    def sse_kink(self, k):
        """Continuous kink at t[k]: flat, then a line. Returns (sse, slope)."""
        m, t = self.m, self.t
        if k <= 0 or k >= m:
            return self.sse_const(0, m), 0.0
        tau = t[k]
        npost = m - k
        pt = self.pt[m] - self.pt[k]
        ptt = self.ptt[m] - self.ptt[k]
        pty = self.pty[m] - self.pty[k]
        p1 = self.p1[m] - self.p1[k]
        g02 = pt - tau * npost
        g12 = ptt - tau * pt
        g22 = ptt - 2.0 * tau * pt + tau * tau * npost
        g00 = float(m)
        g01 = self.pt[m]
        g11 = self.ptt[m]
        h0 = self.p1[m]
        h1 = self.pty[m]
        h2 = pty - tau * p1
        d = (g00 * (g11 * g22 - g12 * g12)
             - g01 * (g01 * g22 - g12 * g02)
             + g02 * (g01 * g12 - g11 * g02))
        if abs(d) < 1e-12:
            return self.sse_const(0, m), 0.0
        b0 = (h0 * (g11 * g22 - g12 * g12)
              - g01 * (h1 * g22 - g12 * h2)
              + g02 * (h1 * g12 - g11 * h2)) / d
        b1 = (g00 * (h1 * g22 - g12 * h2)
              - h0 * (g01 * g22 - g12 * g02)
              + g02 * (g01 * h2 - h1 * g02)) / d
        b2 = (g00 * (g11 * h2 - h1 * g12)
              - g01 * (g01 * h2 - h1 * g02)
              + h0 * (g01 * g12 - g11 * g02)) / d
        sse = self.p2[m] - (b0 * h0 + b1 * h1 + b2 * h2)
        if sse < 0.0:
            sse = 0.0
        return sse, b2

def classify(t, v):
    n = len(t)
    y = [math.log10(x) if x > 0 else -12.0 for x in v]

    glitch = [False] * n
    for i in range(n):
        if n < 3:
            break
        if i == 0:
            a, b = y[1], y[2]
        elif i == n - 1:
            a, b = y[n - 2], y[n - 3]
        else:
            a, b = y[i - 1], y[i + 1]
        if (abs(y[i] - a) > 0.7 and abs(y[i] - b) > 0.7
                and abs(a - b) < 0.35):
            glitch[i] = True

    yg = [y[i] for i in range(n) if not glitch[i]]
    floor_cut = None
    if len(yg) >= 4:
        srt = sorted(yg)
        med = median(yg)
        best_gap = 0.0
        for i in range(len(srt) - 1):
            if srt[i + 1] <= med:
                g = srt[i + 1] - srt[i]
                if g > best_gap:
                    best_gap, floor_cut = g, srt[i]
        if best_gap < 0.6:
            floor_cut = None
    floor = [False] * n
    if floor_cut is not None:
        for i in range(n):
            if not glitch[i] and y[i] <= floor_cut:
                floor[i] = True

    active = [i for i in range(n) if not floor[i]]
    shape = [i for i in active if not glitch[i]]
    if not shape:
        shape = active[:]
    if not shape:
        return "insufficient_data", None

    if len(active) < 15:
        return "insufficient_data", None
    if t[active[-1]] - t[active[0]] < 14.0:
        return "insufficient_data", None

    ts = [t[i] for i in shape]
    ys = [y[i] for i in shape]
    m = len(ys)

    if m >= 12:
        base = []
        for i in range(m):
            nb = ys[max(0, i - 20):i] + ys[i + 1:min(m, i + 21)]
            base.append(q75(nb))
        keep = [True] * m
        i = 0
        while i < m:
            if ys[i] - base[i] > 0.12:
                j = i
                while j + 1 < m and ys[j + 1] - base[j + 1] > 0.12:
                    j += 1
                if 2 <= j - i + 1 <= 5 and ts[j] - ts[i] <= 2.5:
                    before = q75(ys[max(0, i - 10):i]) if i > 0 else None
                    after = (q75(ys[j + 1:j + 11])
                             if j + 1 < m else None)
                    if after is not None and (before is None
                                              or abs(before - after)
                                              <= 0.08):
                        for k in range(i, j + 1):
                            keep[k] = False
                i = j + 1
            else:
                i += 1
        if not all(keep):
            shape = [s for s, k in zip(shape, keep) if k]
            ts = [t[i] for i in shape]
            ys = [y[i] for i in shape]
            m = len(ys)

    sm = []
    for i in range(m):
        sm.append(q75(ys[max(0, i - 4):min(m, i + 5)]))

    fs = Fits(ts, sm)
    fr = Fits(ts, ys)

    kmin, kmax = 6, m - 7
    while kmin <= kmax and ts[kmin - 1] - ts[0] < 10.0:
        kmin += 1
    while kmax >= kmin and ts[-1] - ts[kmax] < 14.0:
        kmax -= 1
    if kmin > kmax:
        return "no_change", None

    def scan(fits, kind):
        stride = max(1, (kmax - kmin) // 1500 + 1)
        best = (1e30, kmin)
        k = kmin
        while k <= kmax:
            if kind == 0:
                e = fits.sse_step(k)
                up = fits.mean(k, fits.m) - fits.mean(0, k) > 0
            else:
                e, slope = fits.sse_kink(k)
                up = slope > 0
            if up and e < best[0]:
                best = (e, k)
            k += stride
        for k in range(max(kmin, best[1] - stride),
                       min(kmax, best[1] + stride) + 1):
            if kind == 0:
                e = fits.sse_step(k)
                up = fits.mean(k, fits.m) - fits.mean(0, k) > 0
            else:
                e, slope = fits.sse_kink(k)
                up = slope > 0
            if up and e < best[0]:
                best = (e, k)
        return best

    bs = scan(fs, 0)
    bk = scan(fs, 1)
    ks, kk = bs[1], bk[1]

    def onset_at(fits, kind, k0):
        best = (1e30, k0)
        for k in range(max(kmin, k0 - 8), min(kmax, k0 + 8) + 1):
            e = fits.sse_step(k) if kind == 0 else fits.sse_kink(k)[0]
            if e < best[0]:
                best = (e, k)
        k = best[1]
        return 0.5 * (ts[k - 1] + ts[k])

    tail_n = max(1, m // 7)
    pre_level = q75(sm[:ks]) if ks > 0 else sm[0]
    end_level = q75(sm[-tail_n:])
    peak = max(sm[ks:]) if m - ks > 0 else pre_level

    if bs[0] < 1e29 and peak - pre_level >= 0.25 and \
            peak - end_level >= 0.15 and \
            end_level - pre_level <= 0.5 * (peak - pre_level) and \
            end_level - pre_level <= 0.30:
        elev = [i for i in range(ks, m) if sm[i] > pre_level + 0.15]
        if len(elev) >= 4 and ts[elev[-1]] - ts[elev[0]] >= 2.0:
            return "spike_recovery", onset_at(fr, 0, ks)

    kink_sse, slope = fs.sse_kink(kk)
    rise_total = end_level - fs.mean(0, kk)
    d_step = fs.mean(ks, m) - fs.mean(0, ks)
    if bk[0] < 1e29 and kink_sse <= 0.85 * bs[0] and rise_total >= 0.20:
        tmed = [median(ys[max(0, i - 8):i + 1]) for i in range(m)]
        bm = scan(Fits(ts, tmed), 1)
        if bm[0] < 1e29:
            km = bm[1]
            return "sustained_rise", 0.5 * (ts[km - 1] + ts[km])
        return "sustained_rise", onset_at(fr, 1, kk)
    if bk[0] < 1e29 and kink_sse <= 0.85 * bs[0] and rise_total < 0.20:
        sharp = False
        if d_step >= 0.05:
            before = median(ys[max(0, ks - 5):ks])
            after = median(ys[ks:ks + 5])
            sharp = (after - before >= 0.05
                     and after - before >= 0.6 * d_step)
        if not sharp:
            return "no_change", None

    sig_pre = mad_sigma(sm[:ks], fs.mean(0, ks))
    sig_post = mad_sigma(sm[ks:], fs.mean(ks, m))
    se = math.sqrt(sig_pre * sig_pre / max(1, ks)
                   + sig_post * sig_post / max(1, m - ks))
    tstat = (d_step / se) if se > 0 else 0.0
    if d_step >= 0.05 and tstat >= 5.0:
        post = sm[ks:]
        third = max(1, len(post) // 3)
        early_post = median(post[2:2 + third])
        late_post = median(post[-third:])
        if late_post - early_post >= 0.12:
            return "sustained_rise", onset_at(fr, 0, ks)
        return "step_stable", onset_at(fr, 0, ks)

    for j in (5, 4, 3, 2):
        if m - j < 6:
            continue
        tail = sm[m - j:]
        pre = median(sm[max(0, m - j - 10):m - j])
        early = median(sm[:max(1, (m - j) // 2)])
        if median(tail) - pre < 0.20:
            continue
        if median(tail) - early < 0.15:
            continue
        if sm[-1] < sm[m - j] - 0.2:
            continue
        first_tail = shape[m - j]
        prev = [i for i in active if i < first_tail]
        if not prev:
            continue
        mid = 0.5 * (t[prev[-1]] + t[first_tail])
        if t[active[-1]] - mid < 7.0:
            return "insufficient_data", None

    return "no_change", None

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        names = sorted(f for f in os.listdir(IN_DIR) if f.endswith(".in"))
    except FileNotFoundError:
        names = []
    for name in names:
        stem = name[:-3]
        with open(os.path.join(IN_DIR, name), "r", encoding="utf-8") as fh:
            case = json.loads(fh.read())
        t = [float(x) for x in case["timestamps"]]
        v = [float(x) for x in case["values"]]
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(OUT_DIR, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")

if __name__ == "__main__":
    main()
