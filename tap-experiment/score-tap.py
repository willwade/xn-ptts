"""Score each tapped layer for word-alignment signal (#109 research).

Per frame and head, the attention-weighted centroid over the text
positions; a good aligner has the centroid rising monotonically with
the frame index (Spearman ~ 1). Reports mean-over-heads and the best
single head per layer.
"""
import glob
import struct

H = 8
TOKS = ["the","quick","bro","wn","f","ox","jump","s","over","the","la","zy","dog"]
N_TEXT = len(TOKS)


def load(path):
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 0)[0]
    off, rows = 4, []
    for _ in range(n):
        ln = struct.unpack_from("<I", data, off)[0]
        off += 4
        rows.append(struct.unpack_from(f"<{ln}f", data, off))
        off += 4 * ln
    return rows


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


for path in sorted(glob.glob("/tmp/opencode/tap-L*.bin")):
    rows = load(path)
    frames = list(range(len(rows)))
    per_head = []
    for h in range(H):
        cent = []
        for row in rows:
            kv = len(row) // H
            w = row[h * kv:(h + 1) * kv][:N_TEXT]
            m = sum(w) or 1.0
            cent.append(sum(p * wp for p, wp in enumerate(w)) / m)
        per_head.append(spearman(frames, cent))
    avg_row = []
    for row in rows:
        kv = len(row) // H
        w = [sum(row[h * kv + p] for h in range(H)) / H for p in range(N_TEXT)]
        m = sum(w) or 1.0
        avg_row.append(sum(p * wp for p, wp in enumerate(w)) / m)
    best = max(range(H), key=lambda h: per_head[h])
    print(
        f"{path.split('/')[-1]}: mean-heads rho={spearman(frames, avg_row):+.2f} | "
        f"best head {best} rho={per_head[best]:+.2f} | per-head "
        + " ".join(f"{r:+.1f}" for r in per_head)
    )
