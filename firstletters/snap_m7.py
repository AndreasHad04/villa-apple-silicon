"""snap a tifxyz segment onto the organisers' m7 surface prediction of its scan, so reader-v3's depth window sits on
the inked sheet surface.

Why: reader-v3 reads letters only within about 7 layers of the right depth (PHerc. 343: half contrast from -7.2 to
+6.9 layers). Public segments of the First Letters scrolls sit within 1 layer of the m7 surface on under half of their
vertices. On PHerc. 343 the letters sit on m7 (the letter mesh peaks at k = 0, strongest inside the letter boxes).

How: per valid vertex, the m7 values at k = -15..+15 layers along the renderer's vertex normal (render_tifxyz), split
into runs of values >= PEAK. Modes:
  nearest  each vertex takes the run centre nearest to the mesh
  track    grow from the vertex whose run is nearest the mesh, a neighbour takes its run centre nearest to the one it
           is reached from (at most JUMP layers away)
  band     (default) like track, but a neighbour takes the run that shares the most layers with the run it is reached
           from, and only if they share one. Run centres jitter by 3 to 8 layers inside one band (about 4 layers
           thick), while runs of different sheets are separated by a gap, so shared layers follow one band where a
           centre distance cuts it. Offsets are then smoothed inside the band (Jacobi steps, clipped to the vertex's
           own run +-1 layer).
Neighbours that do not link start separate components, components under MIN_VERTS are dropped, and a vertex with a
4-neighbour in another component is dropped (no rendered quad spans two sheets). The vertex moves to P + o n.

Checked on PHerc. 343: the letter mesh moved +6, +9 or -12 layers along its normals loses the letters (letter-box AUC
0.63 to 0.53), snapped back it reads them as well as the original (0.74). Moved +12 it lands on the next sheet up:
the capture radius is about half the sheet spacing.

usage: python snap_m7.py MESH_DIR VOLUME_URL OUT_DIR [--mode band|track|nearest]
       (VOLUME_URL: the scan's OME-Zarr level 0 on the open data bucket, as rendered. Needs numpy, tifffile, zarr 3,
       s3fs. Writes x.tif, y.tif, z.tif with -1 where dropped, and meta.json with a snap_m7 record.)
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_tifxyz as rt  # noqa: E402

KS = np.arange(-15, 16)                     # layers sampled along the normal
BUCKET = 'vesuvius-challenge-open-data'
_pred = {}


def prediction(volume_url):
    """the m7 surface zarr of the unit's scan: same scroll, name starting with the scan id"""
    rest = volume_url.split('.amazonaws.com/', 1)[1]
    scroll, scan = rest.split('/')[0], rest.split('/volumes/')[1].split('-')[0]
    if scan in _pred:
        return _pred[scan]
    import s3fs
    import zarr
    fs = s3fs.S3FileSystem(anon=True)
    cands = [p for p in fs.ls(f'{BUCKET}/{scroll}/representations/predictions/surfaces/')
             if p.endswith('.zarr') and p.split('/')[-1].startswith(scan) and 'surface-m7' in p]
    assert len(cands) == 1, (scroll, scan, cands)
    zarr.config.set({'async.concurrency': 48})
    arr = zarr.open_group(store=zarr.storage.FsspecStore.from_url('s3://' + cands[0], storage_options={'anon': True}),
                          mode='r')['0']
    _pred[scan] = (cands[0], arr)
    return _pred[scan]


def profile(u):
    d = Path(u['src_dir'])
    X, Y, Z = (tifffile.imread(d / f'{c}.tif').astype(np.float64) for c in 'xyz')
    P = np.stack([X, Y, Z], -1)
    valid = (X > 0) & (Y > 0) & (Z > 0)
    n, ok = rt.vertex_normals(P, valid)
    name, arr = prediction(u['volume_url'])
    vs = np.nonzero(ok)
    p, nn = P[vs], n[vs]
    pts = np.rint(p[:, None, :] + KS[None, :, None] * nn[:, None, :]).astype(np.int64)     # (v, k, xyz)
    shp = np.array(arr.shape)[::-1]                                                          # x, y, z bounds
    inb = ((pts >= 0) & (pts < shp)).all(-1)
    q = np.where(inb[..., None], pts, 0).reshape(-1, 3)
    t0 = time.time()
    vals = np.asarray(arr.vindex[q[:, 2], q[:, 1], q[:, 0]]).reshape(pts.shape[:2])
    vals = np.where(inb, vals, 0).astype(np.uint8)
    return name, vs, vals, time.time() - t0



PEAK = 128
JUMP = 3.0
MIN_VERTS = 200
BF_ITERS = 60
BF_W = 4.0


def offsets(vals):
    """value-weighted centre of the run (vals >= PEAK) nearest to k = 0, NaN without a run"""
    K = KS.astype(np.float64)
    out = np.full(len(vals), np.nan)
    hit = vals >= PEAK
    for i in np.nonzero(hit.any(1))[0]:
        h = hit[i]
        edges = np.flatnonzero(np.diff(np.r_[0, h.astype(np.int8), 0]))
        best = None
        for a, b in zip(edges[::2], edges[1::2]):
            w = vals[i, a:b].astype(np.float64)
            c = float((K[a:b] * w).sum() / w.sum())
            if best is None or abs(c) < abs(best):
                best = c
        out[i] = best
    return out


def peaks(vals):
    """value-weighted centres of every run (vals >= PEAK) per vertex"""
    K = KS.astype(np.float64)
    out = []
    for row in vals:
        h = row >= PEAK
        e = np.flatnonzero(np.diff(np.r_[0, h.astype(np.int8), 0]))
        out.append([float((K[a:b] * row[a:b]).sum() / row[a:b].sum()) for a, b in zip(e[::2], e[1::2])])
    return out


def track(shape, vs, pk):
    """tracking mode: grow from the vertex whose peak is nearest the mesh, each neighbour takes its peak nearest to
    the offset of the vertex it is reached from (at most JUMP away), so one sheet is followed even where the mesh
    drifts more than half a sheet spacing from it. Unreached vertices seed new components, nearest-to-mesh first"""
    import heapq
    H, W = shape
    cand = np.empty(shape, object)
    cand.fill(None)
    for y, x, p in zip(vs[0], vs[1], pk):
        if p:
            cand[y, x] = p
    O = np.full(shape, np.nan)
    seeds = sorted(((min(abs(c) for c in cand[y, x]), y, x) for y in range(H) for x in range(W) if cand[y, x]))
    for d0, y0, x0 in seeds:
        if not np.isnan(O[y0, x0]):
            continue
        O[y0, x0] = min(cand[y0, x0], key=abs)
        heap = [(0.0, y0, x0)]
        while heap:
            _, y, x = heapq.heappop(heap)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and cand[yy, xx] and np.isnan(O[yy, xx]):
                    c = min(cand[yy, xx], key=lambda v: abs(v - O[y, x]))
                    if abs(c - O[y, x]) <= JUMP:
                        O[yy, xx] = c
                        heapq.heappush(heap, (abs(c - O[y, x]), yy, xx))
    return O


def runs(vals):
    """every run (vals >= PEAK) per vertex as (first k, last k, value-weighted centre)"""
    K = KS.astype(np.float64)
    out = []
    for row in vals:
        h = row >= PEAK
        e = np.flatnonzero(np.diff(np.r_[0, h.astype(np.int8), 0]))
        out.append([(K[a], K[b - 1], float((K[a:b] * row[a:b]).sum() / row[a:b].sum())) for a, b in zip(e[::2], e[1::2])])
    return out


def track_overlap(shape, vs, rn):
    """overlap mode: like track, but a neighbour takes the run that shares the most layers with the run of the vertex
    it is reached from, and only if they share at least one layer. Run centres jitter by 3 to 8 layers inside one band
    (bands are about 4 layers thick), while runs of different sheets are separated by a gap, so shared layers follow
    one band where centre distance cuts it. Returns centre, first and last layer of the chosen run per vertex."""
    import heapq
    H, W = shape
    cand = np.empty(shape, object)
    cand.fill(None)
    for y, x, r in zip(vs[0], vs[1], rn):
        if r:
            cand[y, x] = r
    O, A, B = (np.full(shape, np.nan) for _ in range(3))
    seeds = sorted(((min(abs(c) for _, _, c in cand[y, x]), y, x) for y in range(H) for x in range(W) if cand[y, x]))
    for d0, y0, x0 in seeds:
        if not np.isnan(O[y0, x0]):
            continue
        A[y0, x0], B[y0, x0], O[y0, x0] = min(cand[y0, x0], key=lambda r: abs(r[2]))
        heap = [(0.0, y0, x0)]
        while heap:
            _, y, x = heapq.heappop(heap)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and cand[yy, xx] and np.isnan(O[yy, xx]):
                    a, b, c = max(cand[yy, xx], key=lambda r: (min(r[1], B[y, x]) - max(r[0], A[y, x]), -abs(r[2] - O[y, x])))
                    if min(b, B[y, x]) - max(a, A[y, x]) >= 0:
                        A[yy, xx], B[yy, xx], O[yy, xx] = a, b, c
                        heapq.heappush(heap, (abs(c - O[y, x]), yy, xx))
    return O, A, B


def shifted(F, dy, dx, fill=0):
    """G[y, x] = F[y + dy, x + dx], fill outside the grid"""
    H, W = F.shape
    G = np.full(F.shape, fill, F.dtype)
    G[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)] = F[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
    return G


def bandfit(O, A, B, keep, lab, iters=None, w=None):
    """band mode: smooth the offsets without leaving the m7 band. Jacobi steps move each kept vertex to the weighted
    mean of its own run centre (weight 1) and the mean of its same-component 4-neighbours (weight w), clipped to its
    own run's first and last layer +-1, so the surface stays inside the band where a median would leave a thin one"""
    iters, w = BF_ITERS if iters is None else iters, BF_W if w is None else w   # read at call time, so tunable
    lo, hi = A - 1, B + 1
    C = np.where(keep, O, 0.0)
    L = np.where(keep, lab, 0)
    F = C.copy()
    for _ in range(iters):
        s, cnt = np.zeros(F.shape), np.zeros(F.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            same = keep & (shifted(L, dy, dx) == L)
            s += np.where(same, shifted(F, dy, dx), 0.0)
            cnt += same
        F = np.where(keep, np.clip((C + w * np.where(cnt > 0, s / np.maximum(cnt, 1), C)) / (1 + w), lo, hi), 0.0)
    return np.where(keep, F, np.nan)


def roughness(Om, keep, lab):
    """mean |offset step| between kept 4-neighbours of one component"""
    L = np.where(keep, lab, 0)
    d = []
    for dy, dx in ((1, 0), (0, 1)):
        same = keep & (shifted(L, dy, dx) == L)
        d.append(np.abs(shifted(np.nan_to_num(Om), dy, dx) - np.nan_to_num(Om))[same])
    d = np.concatenate(d)
    return round(float(d.mean()), 3) if d.size else None


def curvature(Om, keep, lab):
    """mean |second offset difference| along rows and columns inside one component: bumps, where roughness also
    counts a steady tilt of the sheet against the mesh"""
    L = np.where(keep, lab, 0)
    F = np.nan_to_num(Om)
    d = []
    for dy, dx in ((1, 0), (0, 1)):
        same = keep & (shifted(L, dy, dx) == L) & (shifted(L, -dy, -dx) == L)
        d.append(np.abs(shifted(F, dy, dx) - 2 * F + shifted(F, -dy, -dx))[same])
    d = np.concatenate(d)
    return round(float(d.mean()), 3) if d.size else None


def band_of(O, vs, rn):
    """first and last layer of the run each vertex's offset came from (track mode), for the in-band share"""
    A, B = np.full(O.shape, np.nan), np.full(O.shape, np.nan)
    for y, x, r in zip(vs[0], vs[1], rn):
        if not np.isnan(O[y, x]):
            for a, b, c in r:
                if abs(c - O[y, x]) < 1e-9:
                    A[y, x], B[y, x] = a, b
                    break
    return A, B


def snap(src, url, dst, mode='nearest'):
    src, dst = Path(src), Path(dst)
    X, Y, Z = (tifffile.imread(src / f'{c}.tif').astype(np.float64) for c in 'xyz')
    P = np.stack([X, Y, Z], -1)
    valid = (X > 0) & (Y > 0) & (Z > 0)
    n, ok = rt.vertex_normals(P, valid)
    name, vs, vals, secs = profile(dict(src_dir=str(src), volume_url=url))
    O = np.full(X.shape, np.nan)
    A = B = None
    if mode == 'track':
        O = track(X.shape, vs, peaks(vals))
        A, B = band_of(O, vs, runs(vals))
    elif mode in ('overlap', 'band'):
        O, A, B = track_overlap(X.shape, vs, runs(vals))
    else:
        O[vs] = offsets(vals)
    have = ~np.isnan(O)

    def linked(y, x, yy, xx):
        if mode in ('overlap', 'band'):
            return min(B[y, x], B[yy, xx]) - max(A[y, x], A[yy, xx]) >= 0
        return abs(O[yy, xx] - O[y, x]) <= JUMP
    # components of vertices whose offsets agree with a 4-neighbour (within JUMP, or sharing a band layer)
    lab = np.zeros(X.shape, np.int32)
    nxt = 0
    H, W = X.shape
    for y0 in range(H):
        for x0 in range(W):
            if not have[y0, x0] or lab[y0, x0]:
                continue
            nxt += 1
            lab[y0, x0] = nxt
            stack = [(y0, x0)]
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and have[yy, xx] and not lab[yy, xx] and linked(y, x, yy, xx):
                        lab[yy, xx] = nxt
                        stack.append((yy, xx))
    sizes = np.bincount(lab.ravel())
    keep = have & (sizes[lab] >= MIN_VERTS)
    lab = np.where(keep, lab, 0)
    tear = np.zeros(X.shape, bool)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sh = np.full(X.shape, -1, np.int32)
        ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
        xs, xd = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
        sh[yd, xd] = lab[ys, xs]
        tear |= keep & (sh > 0) & (sh != lab)
    keep &= ~tear
    Lp = np.pad(np.where(keep, lab, 0), 1)                     # 3x3 median over same-component neighbours only
    Op = np.pad(np.where(keep, O, np.nan), 1, constant_values=np.nan)
    stack = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb = Op[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            same = Lp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] == lab
            stack.append(np.where(same, nb, np.nan))
    with np.errstate(all='ignore'):
        Om = np.where(keep, np.nanmedian(np.stack(stack), 0), np.nan)
    if mode == 'band':
        Om = bandfit(O, A, B, keep, lab)
    Q = np.where(keep[..., None], P + np.nan_to_num(Om)[..., None] * np.nan_to_num(n), -1.0)
    tmp = dst.with_name(dst.name + '.partial')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for i, c in enumerate('xyz'):
        tifffile.imwrite(tmp / f'{c}.tif', Q[..., i].astype(np.float32))
    meta = json.loads((src / 'meta.json').read_text())
    o = Om[keep]
    meta['snap_m7'] = dict(source=str(src), prediction=name, mode=mode, peak=PEAK, jump=JUMP, min_verts=MIN_VERTS,
                           vertices_valid=int(valid.sum()), vertices_kept=int(keep.sum()), components=int(len(np.unique(lab[keep]))),
                           in_band_share=(round(float(np.mean((Om[keep] >= A[keep] - 1) & (Om[keep] <= B[keep] + 1))), 3)
                                          if A is not None and o.size else None),
                           roughness=roughness(Om, keep, lab),
                           curvature=curvature(Om, keep, lab),
                           offset_median=round(float(np.median(o)), 2) if o.size else None,
                           offset_abs_p90=round(float(np.percentile(np.abs(o), 90)), 2) if o.size else None)
    meta['uuid'] = meta['name'] = dst.name
    (tmp / 'meta.json').write_text(json.dumps(meta, indent=1))
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return meta['snap_m7']


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='snap a tifxyz segment onto the m7 surface prediction of its scan')
    ap.add_argument('mesh')
    ap.add_argument('volume_url')
    ap.add_argument('out')
    ap.add_argument('--mode', default='band', choices=('band', 'track', 'nearest', 'overlap'))
    a = ap.parse_args()
    print(json.dumps(snap(a.mesh, a.volume_url, a.out, mode=a.mode)))
