"""The unchanged half-height calculation from the dee7568 carveout probe."""

import statistics as st


def cliff(points):
    """The L1 cliff of one launch shape, as collect_profile.py computes
    threshold_bytes_per_sm: per sample, L1 is the median of the first three points, L2 of
    the last four, the cliff the first crossing of their midpoint; then the median over
    samples."""
    pts = sorted(points, key=lambda p: p["ws_bytes"])
    n = min(len(p["latency_ns_samples"]) for p in pts)
    wss = [float(p["ws_bytes"]) for p in pts]
    knees = []
    for si in range(n):
        lats = [float(p["latency_ns_samples"][si]) for p in pts]
        l1, l2 = st.median(lats[:3]), st.median(lats[-4:])
        mid = 0.5 * (l1 + l2)
        knee = wss[0]
        for i in range(1, len(pts)):
            if lats[i - 1] <= mid <= lats[i] and lats[i] > lats[i - 1]:
                frac = (mid - lats[i - 1]) / (lats[i] - lats[i - 1])
                knee = wss[i - 1] + frac * (wss[i] - wss[i - 1])
                break
        else:
            if lats[-1] <= mid:
                knee = wss[-1]
        knees.append(float(round(knee)))
    return st.median(knees)
