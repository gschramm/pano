#!/usr/bin/env python3
"""pano - CPU-only panorama stitcher for rotation-only JPEG/PNG sequences.

    python pano.py DSCF08*.JPG -o pano.jpg

Model: every frame shares one lens (focal length f, principal point at the
centre, optionally one radial distortion term k1) and differs only by a rotation. Steps:
SIFT -> two-point rotation RANSAC -> bundle adjustment -> full-resolution
optical-flow refinement -> bundle adjustment -> vignetting/gain fit ->
a single Lanczos warp -> graph-cut seams -> multiband blending.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- input
def load(path):
    """Return RGB uint8 array, ICC profile and the EXIF values we use."""
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        ex = dict(im.getexif().get_ifd(0x8769))
        im = ImageOps.exif_transpose(im).convert("RGB")
        a = np.asarray(im).copy()

    def num(tag):
        try:
            return float(ex[tag])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None

    meta = dict(exposure=num(0x829A), fnumber=num(0x829D), iso=num(0x8827),
                focal=num(0x920A), focal35=num(0xA405), wb=num(0xA403))
    return a, icc, meta


def check_settings(names, metas):
    for key in ("exposure", "fnumber", "iso", "focal"):
        vals = {n: m[key] for n, m in zip(names, metas) if m[key]}
        if len(set(vals.values())) > 1:
            log(f"WARNING: {key} differs between frames: {vals}")
    if any(m["wb"] == 0 for m in metas):
        log("WARNING: auto white balance was used; colours may shift between frames")


# ---------------------------------------------------------------- camera
class Lens:
    """x_dist = x * (1 + k1 r^2), r in units of the half diagonal."""

    def __init__(self, w, h, f, k1=0.0):
        self.w, self.h, self.f, self.k1 = w, h, f, k1
        self.c = np.array([(w - 1) / 2, (h - 1) / 2])
        self.rn = np.hypot(w, h) / 2

    def rays(self, px):
        d = (px - self.c) / self.rn
        u = d
        for _ in range(6):
            u = d / (1 + self.k1 * (u ** 2).sum(-1, keepdims=True))
        v = np.concatenate([u * self.rn / self.f, np.ones(u.shape[:-1] + (1,))], -1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def project(self, v):
        u = v[..., :2] / v[..., 2:] * (self.f / self.rn)
        return u * (1 + self.k1 * (u ** 2).sum(-1, keepdims=True)) * self.rn + self.c


# ---------------------------------------------------------------- sky
def sky_mask(img, width=320):
    """True where there is sky. Clouds drift between frames, so they must not
    take part in the registration. One boundary per column, found by dynamic
    programming on a two-region Gaussian colour model."""
    h0, w0 = img.shape[:2]
    h = round(h0 * width / w0)
    lab = cv2.cvtColor(cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
                       cv2.COLOR_RGB2LAB).astype(float)
    none = np.zeros((h0, w0), bool)

    def cost(sel):
        mu = lab[sel].mean(0)
        C = np.cov(lab[sel].T) + 4 * np.eye(3)
        d = lab - mu
        return 0.5 * np.einsum("yxi,ij,yxj->yx", d, np.linalg.inv(C), d) + 0.5 * np.log(np.linalg.det(C))

    L = lab[..., 0]
    rows = np.arange(h)[:, None]
    # start from the horizontal line that splits the brightness best
    cut = range(int(0.1 * h), int(0.9 * h))
    between = [y * (h - y) * (L[:y].mean() - L[y:].mean()) * abs(L[:y].mean() - L[y:].mean()) for y in cut]
    if max(between) <= 0:
        return none
    b = np.full(width, cut[int(np.argmax(between))])
    step = 12
    jump = np.arange(-step, step + 1)[:, None]
    # entry of the padded cost vector reached from row y by each jump
    src = np.arange(h + 1) - jump + step
    for _ in range(8):
        sky = rows < b
        if not 0.03 < sky.mean() < 0.97:
            return none
        diff = np.vstack([np.zeros(width), np.cumsum(np.clip(cost(sky) - cost(~sky), -8, 8), 0)])
        acc, back = diff[:, 0].copy(), []
        for x in range(1, width):
            opt = np.pad(acc, step, constant_values=np.inf)[src] + 1.5 * abs(jump)
            q = opt.argmin(0)
            back.append(q - step)
            acc = opt[q, np.arange(h + 1)] + diff[:, x]
        new = np.empty(width, int)
        new[-1] = acc.argmin()
        for x in range(width - 1, 0, -1):
            new[x - 1] = new[x] - back[x - 1][new[x]]
        if np.array_equal(new, b):
            break
        b = new
    sky = rows < b
    if not 0.03 < sky.mean() < 0.97 or L[sky].mean() - L[~sky].mean() < 12:
        return none  # no convincing sky
    m = cv2.dilate(sky.astype(np.uint8), np.ones((5, 5), np.uint8))
    return cv2.resize(m, (w0, h0), interpolation=cv2.INTER_NEAREST) > 0


# ---------------------------------------------------------------- coordinate maps
GRID = 16  # px; the maps are so smooth that interpolating them costs < 0.01 px


def upsample(c, x, y, w, h):
    """Bilinear lookup in a node grid (first node at 0, spacing GRID) for the
    w x h block of pixels whose top left corner is (x, y)."""
    M = np.float32([[1 / GRID, 0, x / GRID], [0, 1 / GRID, y / GRID]])
    return cv2.warpAffine(c, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def project_nodes(lens, v):
    """Project rays; directions beside or behind the camera land far outside."""
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    front = v[..., 2] > 0.05
    m = lens.project(np.where(front[..., None], v, [0, 0, 1]))
    side = v[..., :2] / np.maximum(np.linalg.norm(v[..., :2], axis=-1, keepdims=True), 1e-9)
    return np.where(front[..., None], m, side * 20 * lens.f + lens.c), front


# ---------------------------------------------------------------- matching
def features(img, mpix, nfeat, skip):
    s = min(1.0, np.sqrt(mpix * 1e6 / (img.shape[0] * img.shape[1])))
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    # local contrast helps in dark foregrounds and hazy distance
    g = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    kp, de = cv2.SIFT_create(nfeat, contrastThreshold=0.02).detectAndCompute(
        g, cv2.resize((~skip).astype(np.uint8) * 255, g.shape[::-1], interpolation=cv2.INTER_NEAREST))
    if de is None or len(kp) < 2:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    sx, sy = img.shape[1] / g.shape[1], img.shape[0] / g.shape[0]
    p = np.array([k.pt for k in kp])
    p = (p + 0.5) * [sx, sy] - 0.5
    de = np.sqrt(de / (de.sum(1, keepdims=True) + 1e-9)).astype(np.float32)  # RootSIFT
    return p, de


def match(da, db, ratio=0.75):
    if min(len(da), len(db)) < 2:
        return np.zeros((0, 2), int)
    m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64)).knnMatch(da, db, k=2)
    good = [(a.queryIdx, a.trainIdx, a.distance) for a, b in m if a.distance < ratio * b.distance]
    best = {}
    for q, t, d in good:  # keep one match per target keypoint
        if t not in best or d < best[t][1]:
            best[t] = (q, d)
    return np.array([(q, t) for t, (q, _) in best.items()], int).reshape(-1, 2)


def kabsch(a, b):
    """Rotation(s) R with b ~ R a; a, b have shape (..., n, 3)."""
    U, _, Vt = np.linalg.svd(np.swapaxes(b, -1, -2) @ a)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.zeros(U.shape)
    D[..., 0, 0] = D[..., 1, 1] = 1
    D[..., 2, 2] = d
    return U @ D @ Vt


def ransac(ra, rb, thr, rng, n=1500):
    """Two-point rotation RANSAC on unit rays; thr in radians."""
    if len(ra) < 8:
        return np.eye(3), np.zeros(len(ra), bool)
    idx = rng.integers(0, len(ra), (n, 2))
    idx = idx[idx[:, 0] != idx[:, 1]]
    R = kabsch(ra[idx], rb[idx])
    count = np.zeros(len(R), int)
    for s in range(0, len(R), 250):
        e = np.linalg.norm(np.einsum("rij,nj->rni", R[s:s + 250], ra) - rb, axis=-1)
        count[s:s + 250] = (e < thr).sum(1)
    R = R[count.argmax()]
    for _ in range(3):
        ok = np.linalg.norm(ra @ R.T - rb, axis=1) < thr
        if ok.sum() < 3:
            break
        R = kabsch(ra[ok], rb[ok])
    return R, np.linalg.norm(ra @ R.T - rb, axis=1) < thr


# ---------------------------------------------------------------- adjustment
def bundle(R, lens, obs, f0, sf, loss_px, fit_k1=True):
    """obs: list of (i, j, xi, xj). R[i] maps world rays to camera i."""
    n = len(R)
    # equalise pairs, so that a pair with many points does not dominate
    w = [np.full(len(o[2]), 1 / np.sqrt(max(len(o[2]), 50) / 300)) for o in obs]

    def unpack(p):
        rot = [R[0]] + [Rotation.from_rotvec(p[3 * k:3 * k + 3]).as_matrix() @ R[k + 1]
                        for k in range(n - 1)]
        return rot, Lens(lens.w, lens.h, f0 * np.exp(p[-2]), p[-1] if fit_k1 else 0.0)

    def raw(p):
        rot, L = unpack(p)
        return [L.project(L.rays(xi) @ (rot[j] @ rot[i].T).T) - xj for i, j, xi, xj in obs]

    def fun(p):
        out = []
        for r, wi in zip(raw(p), w):
            s = (r ** 2).sum(1) / loss_px ** 2
            # Cauchy on the 2-D distance
            g = np.sqrt(np.log1p(s) / np.maximum(s, 1e-12))
            out.append((r / loss_px * (g * wi)[:, None]).ravel())
        prior = [p[-2] / sf * 3, p[-1] / 0.01 * 3]
        return np.concatenate(out + [prior])

    p0 = np.zeros(3 * (n - 1) + 2)
    p0[-2] = np.log(lens.f / f0)
    p0[-1] = lens.k1
    sol = least_squares(fun, p0, x_scale=np.r_[np.full(3 * (n - 1), 1e-3), 1e-2, 1e-3])
    rot, L = unpack(sol.x)
    return rot, L, [np.linalg.norm(r, axis=1) for r in raw(sol.x)]


def refine_pair(gi, gj, Ri, Rj, lens, skip, npts=1500):
    """Warp j into frame i, measure what misalignment is left by optical flow.
    Only the part of the overlap that is not sky is touched."""
    h, w = gi.shape
    gx, gy = np.meshgrid(np.arange(0, w + GRID, GRID), np.arange(0, h + GRID, GRID))
    nodes, front = project_nodes(lens, lens.rays(np.stack([gx, gy], -1).astype(float)) @ (Rj @ Ri.T).T)
    none = np.zeros((0, 2)), np.zeros((0, 2))
    b = 24
    good = front & (nodes > b).all(-1) & (nodes < [w - b, h - b]).all(-1)
    good &= ~skip[np.minimum(gy, h - 1), np.minimum(gx, w - 1)]
    if good.sum() < 20:
        return none
    ys, xs = np.nonzero(good)
    x0, x1 = xs.min() * GRID, min(w, xs.max() * GRID + 1)
    y0, y1 = ys.min() * GRID, min(h, ys.max() * GRID + 1)
    cw, ch = x1 - x0, y1 - y0
    if min(cw, ch) < 64:
        return none
    ok = upsample(good.astype(np.float32), x0, y0, cw, ch) > 0.999
    ok = cv2.erode((ok & ~skip[y0:y1, x0:x1]).astype(np.uint8), np.ones((25, 25), np.uint8), borderValue=0)
    if ok.sum() < 1000:
        return none
    ci = gi[y0:y1, x0:x1]
    cj = cv2.remap(gj, upsample(nodes.astype(np.float32), x0, y0, cw, ch), None, cv2.INTER_CUBIC)
    # corners per grid cell, so points spread over the whole overlap
    pts, ny = [], 10
    nx = min(60, max(2, round(ny * cw / ch)))
    ey, ex = np.linspace(0, ch, ny + 1).astype(int), np.linspace(0, cw, nx + 1).astype(int)
    for a, c in zip(ey[:-1], ey[1:]):
        for d, e in zip(ex[:-1], ex[1:]):
            if ok[a:c, d:e].any():
                q = cv2.goodFeaturesToTrack(ci[a:c, d:e], max(5, npts // (nx * ny)), 0.02, 8, mask=ok[a:c, d:e])
                if q is not None:
                    pts.append(q.reshape(-1, 2) + [d, a])
    if not pts:
        return none
    p = np.concatenate(pts).astype(np.float32).reshape(-1, 1, 2)
    kw = dict(winSize=(21, 21), maxLevel=2, criteria=(3, 40, 0.003))
    q, s1, _ = cv2.calcOpticalFlowPyrLK(ci, cj, p, None, **kw)
    back, s2, _ = cv2.calcOpticalFlowPyrLK(cj, ci, q, None, **kw)
    fine = (s1.ravel() > 0) & (s2.ravel() > 0) & (np.linalg.norm(back - p, axis=2).ravel() < 0.2)
    p, q = p[fine, 0].astype(float) + [x0, y0], q[fine, 0].astype(float) + [x0, y0]
    # q lives in frame i's geometry; carry it over to j's own pixels
    return p, lens.project(lens.rays(q) @ (Rj @ Ri.T).T)


# ---------------------------------------------------------------- photometry
def to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_gamma(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def fit_photometry(imgs, R, lens, pairs, rng):
    """Shared vignetting polynomial plus small per-frame RGB gains (log space)."""
    n = len(imgs)
    small = [cv2.GaussianBlur(im, (0, 0), 4) for im in imgs]
    A, y = [], []
    for i, j in pairs:
        x = rng.uniform([0, 0], [lens.w - 1, lens.h - 1], (20000, 2))
        v = lens.rays(x) @ (R[j] @ R[i].T).T
        z = lens.project(v)
        ok = (v[:, 2] > 0) & (z > 0).all(1) & (z < [lens.w - 1, lens.h - 1]).all(1)
        x, z = x[ok], z[ok]
        a = small[i][x[:, 1].astype(int), x[:, 0].astype(int)] / 255.0
        b = small[j][z[:, 1].astype(int), z[:, 0].astype(int)] / 255.0
        ok = (np.minimum(a, b).min(1) > 0.1) & (np.maximum(a, b).max(1) < 0.97)
        x, z, a, b = x[ok], z[ok], a[ok], b[ok]
        ri = ((x - lens.c) ** 2).sum(1) / lens.rn ** 2
        rj = ((z - lens.c) ** 2).sum(1) / lens.rn ** 2
        for c in range(3):
            M = np.zeros((len(x), 3 + 3 * n))
            M[:, 0], M[:, 1], M[:, 2] = ri - rj, ri ** 2 - rj ** 2, ri ** 3 - rj ** 3
            M[:, 3 + 3 * i + c], M[:, 3 + 3 * j + c] = 1, -1
            A.append(M)
            y.append(np.log(to_linear(a[:, c])) - np.log(to_linear(b[:, c])))
    A, y = np.concatenate(A), np.concatenate(y)
    if len(y) < 500:
        return np.zeros(3), np.zeros((n, 3))
    reg = np.diag(np.r_[np.full(3, 1.0), np.full(3 * n, 3.0)]) * np.sqrt(len(y)) * 0.02
    p, w = np.zeros(A.shape[1]), np.ones(len(y))
    for _ in range(15):  # iteratively reweighted, ignores moving clouds and branches
        Aw = A * w[:, None]
        p = np.linalg.solve(Aw.T @ A + reg.T @ reg, Aw.T @ y)
        w = 1 / (1 + ((A @ p - y) / 0.05) ** 2)
    return p[:3], p[3:].reshape(n, 3)


# ---------------------------------------------------------------- output geometry
def straighten(R, roll=0.0, pitch=0.0):
    """World frame with 'up' orthogonal to the cameras' horizontal axes."""
    X = np.array([r[0] for r in R])
    Z = np.array([r[2] for r in R])
    Y = np.mean([r[1] for r in R], 0)
    if len(R) > 1:
        # the horizontal axes only define a plane if the camera was panned
        ev, V = np.linalg.eigh(X.T @ X)
        down = V[:, 0] if ev[1] > 20 * ev[0] and ev[1] > 1e-3 * len(R) else Y
    else:
        down = Y
    down = down / np.linalg.norm(down) * np.sign(down @ Y)
    fwd = Z.mean(0)
    fwd = fwd - (fwd @ down) * down
    if np.linalg.norm(fwd) < 0.1:  # full circle: start at the middle frame
        fwd = Z[len(Z) // 2] - (Z[len(Z) // 2] @ down) * down
    fwd /= np.linalg.norm(fwd)
    W = np.stack([np.cross(down, fwd), down, fwd])
    W = Rotation.from_euler("zx", [roll, pitch], degrees=True).as_matrix() @ W
    return [r @ W.T for r in R]


PROJ = {
    "cylindrical": (lambda v: np.tan(v), lambda y: np.arctan(y)),
    "equirectangular": (lambda v: v, lambda y: y),
    "mercator": (lambda v: np.arcsinh(np.tan(v)), lambda y: np.arctan(np.sinh(y))),
}


def forward(v, proj):
    if proj == "rectilinear":
        return v[..., 0] / v[..., 2], v[..., 1] / v[..., 2]
    lat = np.arctan2(v[..., 1], np.hypot(v[..., 0], v[..., 2]))
    return np.arctan2(v[..., 0], v[..., 2]), PROJ[proj][0](lat)


def inverse(x, y, proj):
    if proj == "rectilinear":
        return np.stack([x, y, np.ones_like(x)], -1)
    lat = PROJ[proj][1](y)
    return np.stack([np.sin(x) * np.cos(lat), np.sin(lat), np.cos(x) * np.cos(lat)], -1)


def border(lens, n=200):
    t = np.linspace(0, 1, n)
    o, l = np.zeros(n), np.ones(n)
    e = np.concatenate([np.stack(p, 1) for p in ((t, o), (t, l), (o, t), (l, t))])
    return lens.rays(e * [lens.w - 1, lens.h - 1])


def extent(R, lens, proj):
    if proj == "rectilinear":
        for r in R:
            if (border(lens) @ r)[:, 2].min() < 0.2:
                sys.exit("error: field of view too wide for a rectilinear projection")
    boxes = []
    for r in R:
        x, y = forward(border(lens) @ r, proj)
        if proj != "rectilinear" and np.ptp(x) > np.pi:  # frame crosses the +-180 deg cut
            x = np.array([-np.pi, np.pi])
        boxes.append((x.min(), x.max(), y.min(), y.max()))
    return boxes


def warp(img, R, lens, proj, scale, x0, y0, W, H, box, vig, gain):
    """One Lanczos resampling, in linear light; returns the ROI only."""
    a = max(0, int(np.floor(box[0] * scale - x0)))
    b = min(W, int(np.ceil(box[1] * scale - x0)) + 1)
    c = max(0, int(np.floor(box[2] * scale - y0)))
    d = min(H, int(np.ceil(box[3] * scale - y0)) + 1)
    w, h = b - a, d - c
    lin = LUT[img]
    gx, gy = np.meshgrid((np.arange(0, w + GRID, GRID) + a + x0) / scale,
                         (np.arange(0, h + GRID, GRID) + c + y0) / scale)
    nodes, front = project_nodes(lens, inverse(gx, gy, proj) @ R.T)
    r2 = np.minimum(((nodes - lens.c) ** 2).sum(-1) / lens.rn ** 2, 1.1)
    corr = np.exp(-(vig[0] * r2 + vig[1] * r2 ** 2 + vig[2] * r2 ** 3))
    nodes, front, corr = nodes.astype(np.float32), front.astype(np.float32), corr.astype(np.float32)
    g = np.exp(-gain).astype(np.float32)
    out = np.empty((h, w, 3), np.float32)
    mask = np.empty((h, w), np.uint8)

    def strip(s):
        n = min(256, h - s)
        m = upsample(nodes, 0, s, w, n)
        t = cv2.remap(lin, m, None, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
        t *= upsample(corr, 0, s, w, n)[..., None] * g
        # gamma by table; indexing it by the square root keeps the shadows exact
        np.clip(t, 0, 1, out=t)
        np.sqrt(t, out=t)
        t *= 65535
        t += 0.5
        np.take(GAMMA, t.astype(np.uint16), out=out[s:s + n], mode="clip")
        mask[s:s + n] = cv2.inRange(m, (1, 1, 0, 0), (lens.w - 2, lens.h - 2, 0, 0))
        mask[s:s + n][upsample(front, 0, s, w, n) < 0.5] = 0

    with ThreadPoolExecutor() as ex:
        list(ex.map(strip, range(0, h, 256)))
    return out, mask, (a, c)


LUT = to_linear(np.arange(256) / 255.0).astype(np.float32)
GAMMA = to_gamma(np.linspace(0, 1, 65536) ** 2).astype(np.float32)


# ---------------------------------------------------------------- compositing
def seams(warped, seam_mpix, total):
    """Graph-cut label masks, computed small and scaled back up."""
    s = min(1.0, np.sqrt(seam_mpix * 1e6 / total))
    ims, masks, corners = [], [], []
    for im, m, (x, y) in warped:
        w, h = max(2, round(m.shape[1] * s)), max(2, round(m.shape[0] * s))
        ims.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) * 255)
        masks.append((cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) == 255).astype(np.uint8) * 255)
        corners.append((round(x * s), round(y * s)))
    found = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD").find(
        [i.astype(np.float32) for i in ims], corners, [cv2.UMat(m) for m in masks])
    found = [m.get() if isinstance(m, cv2.UMat) else m for m in (found if found is not None else masks)]
    out = []
    for (im, m, _), f in zip(warped, found):
        # grow a little so that the upscaled labels leave no gaps
        f = cv2.dilate(f, np.ones((3, 3), np.uint8))
        out.append(cv2.resize(f, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR_EXACT) & m)
    return out


def blend(warped, labels, W, H, bands):
    Q = 64.0  # 14-bit working precision inside the 16-bit blender
    b = cv2.detail_MultiBandBlender(0, bands)
    b.prepare((0, 0, W, H))
    for (im, _, corner), lab in zip(warped, labels):
        b.feed(cv2.UMat((im * 255 * Q).astype(np.int16)), cv2.UMat(lab), corner)
    res, mask = b.blend(None, None)
    res = res.get() if isinstance(res, cv2.UMat) else res
    mask = mask.get() if isinstance(mask, cv2.UMat) else mask
    return np.clip(res.astype(np.float32) / (255 * Q), 0, 1), mask


def inner_rect(mask):
    """Largest axis-parallel rectangle without empty pixels."""
    s = max(1, int(np.ceil(max(mask.shape) / 1500)))
    h, w = mask.shape[0] // s, mask.shape[1] // s
    m = mask[:h * s, :w * s].reshape(h, s, w, s).min((1, 3)) > 0
    best, height = (0, 0, 0, 0, 0), np.zeros(w + 1, int)
    for y in range(h):
        height[:w] = np.where(m[y], height[:w] + 1, 0)
        stack = []
        for x in range(w + 1):
            start = x
            while stack and stack[-1][1] >= height[x]:
                start, hh = stack.pop()
                if hh * (x - start) > best[0]:
                    best = (hh * (x - start), start, y - hh + 1, x, y + 1)
            stack.append((start, height[x]))
    return [v * s for v in best[1:]]


def save(path, img, icc, quality):
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        import tifffile
        tags = [(34675, "B", len(icc), icc, True)] if icc else []
        tifffile.imwrite(path, np.rint(img * 65535).astype(np.uint16), photometric="rgb",
                         compression="zlib", extratags=tags)
        return
    rng = np.random.default_rng(0)
    out = np.empty(img.shape, np.uint8)
    for s in range(0, len(img), 512):  # dither, so that smooth skies do not band
        t = img[s:s + 512] * 255
        out[s:s + 512] = np.clip(np.rint(t + rng.uniform(-0.5, 0.5, t.shape)), 0, 255)
    kw = dict(quality=quality, subsampling=0) if ext in (".jpg", ".jpeg") else {}
    if kw and max(out.shape) > 65500:
        sys.exit("error: too large for JPEG, use a .tif output")
    Image.fromarray(out).save(path, icc_profile=icc, **kw)


# ---------------------------------------------------------------- diagnostics
def heat(v, vmax):
    """Scalar map -> colours (blue = 0, red = vmax and above)."""
    v = np.asarray(v, float)
    u = np.clip(np.atleast_1d(v) / vmax * 255, 0, 255).astype(np.uint8)
    c = cv2.applyColorMap(u.reshape(len(u), -1), cv2.COLORMAP_TURBO)
    return c[..., ::-1].reshape(v.shape + (3,)).copy()


def text(img, s, x, y, size=1.0, color=(255, 255, 255)):
    t = max(1, round(2 * size))
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)):
        c = color if dx == dy == 0 else (0, 0, 0)
        cv2.putText(img, s, (int(x) + dx, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, size, c, t, cv2.LINE_AA)


def titled(img, title, vmax=None, unit=""):
    """Add a header line and, for heat maps, a colour scale."""
    head = np.full((70, img.shape[1], 3), 30, np.uint8)
    text(head, title, 15, 45, 0.9)
    if vmax:
        w, x = 300, img.shape[1] - 480
        head[20:50, x:x + w] = heat(np.linspace(0, vmax, w), vmax)[None]
        text(head, "0", x - 30, 45, 0.8)
        text(head, f">={vmax:g} {unit}", x + w + 10, 45, 0.8)
    return np.vstack([head, img])


def debug_images(folder, imgs_small, skips, names, R, lens, obs, warped, labels, blended, proj, scale, x0, y0):
    """Write the diagnostic images; everything is on the uncropped canvas."""
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, img):
        Image.fromarray(img).save(folder / name, quality=90)

    H, W = blended.shape[:2]
    n, s = len(R), min(1.0, 4000 / W)
    size = (round(W * s), round(H * s))
    final = np.rint(blended * 255).astype(np.uint8)
    small = cv2.resize(final, size, interpolation=cv2.INTER_AREA)
    dim = np.repeat((cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) * 0.45).astype(np.uint8)[..., None], 3, 2)

    # residual vectors j - i for every tie point
    res = [lens.project(lens.rays(a) @ (R[j] @ R[i].T).T) - b for i, j, a, b in obs]

    # 1: what the alignment looked at
    tiles = []
    for k in range(n):
        t = imgs_small[k].copy()
        f = t.shape[1] / lens.w
        sk = cv2.resize(skips[k].astype(np.uint8), t.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        t[sk] = (t[sk] * 0.6 + np.array([110, 30, 30])).clip(0, 255).astype(np.uint8)
        for (i, j, a, b), r in zip(obs, res):
            if k in (i, j):
                for p, e in zip(a if k == i else b, np.linalg.norm(r, axis=1)):
                    cv2.circle(t, (int(p[0] * f), int(p[1] * f)), 3, (60, 255, 60) if e < 1.5 else (255, 160, 0), -1)
        text(t, names[k], 15, 40)
        tiles.append(t)
    cols = int(np.ceil(np.sqrt(n)))
    tiles += [np.zeros_like(tiles[0])] * (-n % cols)
    write("1_tie_points.jpg", titled(np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]),
                                     "red tint: sky, ignored   green: error < 1.5 px   orange: larger error, down-weighted"))

    # 2: residual vectors on the panorama
    t = dim.copy()
    for (i, j, a, b), r in zip(obs, res):
        def canvas(v):
            x, y = forward(v @ R[i], proj)
            return np.stack([x * scale - x0, y * scale - y0], -1) * s
        ri = lens.rays(a)
        rj = lens.rays(b) @ (R[i] @ R[j].T).T  # where frame j sees the same point
        p, q = canvas(ri), canvas(rj)
        d = q - p
        e = np.linalg.norm(r, axis=1)
        for u, v, c in zip(p, p + d * 10, heat(e, 5).tolist()):
            if np.abs(v - u).max() < size[0] / 4:
                cv2.line(t, tuple(int(z) for z in u), tuple(int(z) for z in v), c, 1, cv2.LINE_AA)
            cv2.circle(t, tuple(int(z) for z in u), 2, c, -1)
    write("2_alignment_error.jpg", titled(t, "alignment error at the tie points, lines drawn 10x too long", 5, "px"))

    # 3: how much overlapping frames disagree (computed at full resolution)
    diff = np.zeros((H, W), np.float32)
    over = np.zeros((H, W), np.uint8)
    for (ia, ma, (xa, ya)), (ib, mb, (xb, yb)) in combinations(warped, 2):
        l, u = max(xa, xb), max(ya, yb)
        r, d = min(xa + ma.shape[1], xb + mb.shape[1]), min(ya + ma.shape[0], yb + mb.shape[0])
        if r <= l or d <= u:
            continue
        A, B = np.s_[u - ya:d - ya, l - xa:r - xa], np.s_[u - yb:d - yb, l - xb:r - xb]
        both = (ma[A] > 0) & (mb[B] > 0)
        dd = cv2.cvtColor(cv2.absdiff(ia[A], ib[B]), cv2.COLOR_RGB2GRAY) * 255 * both
        diff[u:d, l:r] = np.maximum(diff[u:d, l:r], dd)
        over[u:d, l:r] |= both.astype(np.uint8)
    ds = heat(cv2.resize(diff, size, interpolation=cv2.INTER_AREA), 25)
    ov = cv2.resize(over, size, interpolation=cv2.INTER_NEAREST) > 0
    write("3_overlap_difference.jpg", titled(np.where(ov[..., None], ds, dim),
                                             "brightness difference between overlapping frames, before blending", 25, "of 255"))

    # 4: seams and frame outlines
    lab = np.zeros((H, W), np.uint8)
    hard = np.zeros((H, W, 3), np.uint8)
    for k, ((im, _, (x, y)), m) in enumerate(zip(warped, labels)):
        on = m > 127
        lab[y:y + m.shape[0], x:x + m.shape[1]][on] = k + 1
        hard[y:y + m.shape[0], x:x + m.shape[1]][on] = np.rint(im[on] * 255).astype(np.uint8)
    colors = [heat(0.08 + 0.84 * ((k * 0.382) % 1), 1) for k in range(n)]
    t = small.copy()
    ls = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
    for k in range(n):
        t[ls == k + 1] = (t[ls == k + 1] * 0.75 + colors[k] * 0.25).astype(np.uint8)
    for k, r in enumerate(R):
        x, y = forward(border(lens, 400) @ r, proj)
        for u, v in np.stack([x * scale - x0, y * scale - y0], -1) * s:
            cv2.circle(t, (int(u), int(v)), 1, colors[k].tolist(), -1)
    edge = cv2.morphologyEx(ls, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    t[edge] = 255
    for k in range(n):
        ys, xs = np.nonzero(ls == k + 1)
        if len(xs):
            text(t, names[k], max(5, np.median(xs) - 130), size[1] // 2 + 45 * (k % 2), 1.3)
    write("4_seams.jpg", titled(t, "white: seams   tint and outline: source frame"))

    # 5: what the blending changed compared with a hard cut along the seams
    chg = cv2.cvtColor(cv2.absdiff(final, hard), cv2.COLOR_RGB2GRAY).astype(np.float32)
    cs = cv2.resize(chg, size, interpolation=cv2.INTER_AREA)
    write("5_blending_effect.jpg", titled(np.where((cs > 0.7)[..., None], heat(cs, 10), dim),
                                          "change made by blending, compared with a hard cut", 10, "of 255"))

    # 6: the worst spots of every seam at 100 %: hard cut left, blended right
    local = cv2.blur(diff, (31, 31))
    cw, ch = min(700, W), min(360, H)
    pair = np.zeros((H, W), np.uint16)
    pair[:, 1:] = np.where(lab[:, 1:] != lab[:, :-1],
                           np.minimum(lab[:, 1:], lab[:, :-1]) * 256.0 + np.maximum(lab[:, 1:], lab[:, :-1]), 0)
    v = np.where(lab[1:] != lab[:-1], np.minimum(lab[1:], lab[:-1]) * 256.0 + np.maximum(lab[1:], lab[:-1]), 0)
    pair[1:] = np.maximum(pair[1:], v.astype(np.uint16))
    for code in np.unique(pair):
        a, b = divmod(int(code), 256)
        ys, xs = np.nonzero(pair == code)
        if a == 0 or len(xs) < 100:
            continue
        rows, left = [], local[ys, xs].copy()
        for _ in range(4):
            k = int(left.argmax())
            if left[k] < 0:
                break
            cx, cy = int(xs[k]), int(ys[k])
            l, u = min(max(cx - cw // 2, 0), W - cw), min(max(cy - ch // 2, 0), H - ch)
            row = []
            for src, what in ((hard, "hard cut"), (final, "blended")):
                c = (255 * (src[u:u + ch, l:l + cw] / 255.0) ** 0.7).astype(np.uint8)  # brighter shadows
                for yy in np.unique(ys[(ys >= u) & (ys < u + ch) & (abs(xs - cx) < cw // 2)])[[0, -1]]:
                    q = xs[(ys == yy) & (abs(xs - cx) < cw // 2)]
                    cv2.drawMarker(c, (int(q[0] - l), int(yy - u)), (255, 0, 0), cv2.MARKER_TRIANGLE_UP
                                   if yy > cy else cv2.MARKER_TRIANGLE_DOWN, 16, 2)
                text(c, f"{what}  (x={cx}, y={cy})", 10, 25, 0.6)
                row.append(c)
            rows.append(np.hstack([row[0], np.full((ch, 6, 3), 255, np.uint8), row[1]]))
            left[(abs(xs - cx) < cw // 2) & (abs(ys - cy) < ch)] = -1
        write(f"6_seam_{Path(names[a - 1]).stem}_{Path(names[b - 1]).stem}.jpg",
              titled(np.vstack(rows), "worst spots along this seam, 100 %, red marks: seam"))
    log(f"wrote diagnostics to {folder}/")


# ---------------------------------------------------------------- main
def initial_focal(args, meta, w, h):
    """Focal length in pixels, relative prior width, and where it came from."""
    long = max(w, h)
    if args.focal35:
        return args.focal35 / 36 * long, 0.03, "--focal35"
    if meta["focal"]:
        if args.sensor:
            return meta["focal"] / args.sensor * long, 0.03, "EXIF focal length and --sensor"
        if meta["focal35"]:
            return meta["focal35"] / 36 * long, 0.03, "EXIF 35 mm equivalent"
        return meta["focal"] / 23.5 * long, 0.03, "EXIF, assuming APS-C"
    return None, 0.10, "image content"


def register(imgs, args, metas, names, rng):
    n = len(imgs)
    h, w = imgs[0].shape[:2]
    skip = [np.zeros((h, w), bool)] * n
    with ThreadPoolExecutor() as ex:
        if not args.use_sky:
            skip = list(ex.map(sky_mask, imgs))
            log("sky ignored for alignment: " + ", ".join(f"{100 * s.mean():.0f}%" for s in skip))
        feats = list(ex.map(lambda im, s: features(im, args.match_mpix, args.features, s), imgs, skip))
    log("SIFT keypoints: " + ", ".join(str(len(f[0])) for f in feats))
    cand = list(combinations(range(n), 2))
    with ThreadPoolExecutor() as ex:
        mm = list(ex.map(lambda ij: match(feats[ij[0]][1], feats[ij[1]][1]), cand))

    f0, sf, src = initial_focal(args, metas[0], w, h)
    thr_px = 3.0 * max(w, h) / 6000 + 2

    def verify(f, trials):
        L, res = Lens(w, h, f), {}
        for (i, j), m in zip(cand, mm):
            if len(m) >= 12:
                a, b = feats[i][0][m[:, 0]], feats[j][0][m[:, 1]]
                Rij, ok = ransac(L.rays(a), L.rays(b), thr_px / f, rng, trials)
                # accept only clearly non-random pairs (Brown & Lowe)
                if ok.sum() > 8 + 0.3 * 0.25 * len(m) and ok.sum() >= 12:
                    res[i, j] = Rij, a[ok], b[ok]
        return res

    if f0 is None:
        grid = np.geomspace(18, 200, 28) / 36 * max(w, h)
        score = [sum(len(v[1]) for v in verify(f, 300).values()) for f in grid]
        f0 = grid[int(np.argmax(score))]
    log(f"initial focal length {f0:.0f} px = {f0 / max(w, h) * 36:.1f} mm equiv. (from {src})")
    ver = verify(f0, 1500)

    # maximum spanning tree gives the starting rotations
    R = {0: np.eye(3)}
    todo = dict(ver)
    start = max(range(n), key=lambda k: sum(len(v[1]) for p, v in ver.items() if k in p))
    R = {start: np.eye(3)}
    while True:
        edges = [(len(v[1]), p) for p, v in todo.items() if (p[0] in R) != (p[1] in R)]
        if not edges:
            break
        _, (i, j) = max(edges)
        if i in R:
            R[j] = todo[i, j][0] @ R[i]
        else:
            R[i] = todo[i, j][0].T @ R[j]
    used = sorted(R)
    if len(used) < n and args.match_mpix < 4:
        log("not all frames connected; retrying with more detail")
        args.match_mpix, args.features = 4.0, 8000
        return register(imgs, args, metas, names, rng)
    if len(used) < 2:
        sys.exit("error: no overlapping frames found")
    for k in set(range(n)) - set(used):
        log(f"WARNING: {names[k]} does not overlap the others and is left out")
    pos = {k: q for q, k in enumerate(used)}
    imgs = [imgs[k] for k in used]
    names = [names[k] for k in used]
    skip = [skip[k] for k in used]
    R = [R[k] for k in used]
    obs = [(pos[i], pos[j], v[1], v[2]) for (i, j), v in ver.items() if i in pos and j in pos]
    lens = Lens(w, h, f0)
    for loss in (thr_px, 1.5):
        R, lens, err = bundle(R, lens, obs, f0, sf, loss, args.fit_k1)
    log(f"after SIFT: f = {lens.f:.1f} px, k1 = {lens.k1:+.5f}, "
        f"median error {np.median(np.concatenate(err)):.2f} px")

    if not args.no_refine:
        with ThreadPoolExecutor() as ex:
            gray = list(ex.map(lambda im: cv2.createCLAHE(3.0, (8, 8)).apply(
                cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)), imgs))
        for it in range(2):
            with ThreadPoolExecutor() as ex:
                res = list(ex.map(lambda o: refine_pair(gray[o[0]], gray[o[1]], R[o[0]], R[o[1]],
                                                        lens, skip[o[0]]), obs))
            new = [(o[0], o[1], p, q) for o, (p, q) in zip(obs, res) if len(p) >= 30]
            linked = {x for o in new for x in o[:2]}
            if len(linked) < len(imgs):
                log("refinement skipped: too little texture in an overlap")
                break
            obs = new
            for loss in ((2.0, 0.5) if it == 0 else (0.5,)):
                R, lens, err = bundle(R, lens, obs, f0, sf, loss, args.fit_k1)
        log(f"after refinement: f = {lens.f:.1f} px = {lens.f / max(w, h) * 36:.2f} mm equiv., k1 = {lens.k1:+.5f}")
    for (i, j, a, _), e in zip(obs, err):
        log(f"  {names[i]} - {names[j]}: {len(e)} points, median error {np.median(e):.2f} px, "
            f"{100 * np.mean(e < 1):.0f}% below 1 px")
    return imgs, names, R, lens, obs, err, skip


def parse(argv=None):
    p = argparse.ArgumentParser(description="CPU-only panorama stitcher for rotation-only JPEG/PNG sequences")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("pano.jpg"), help=".jpg, .png (8 bit) or .tif (16 bit)")
    p.add_argument("-p", "--projection", default="cylindrical", choices=[*PROJ, "rectilinear"])
    p.add_argument("--focal35", type=float, help="35 mm equivalent focal length, if EXIF is missing or wrong")
    p.add_argument("--sensor", type=float, help="sensor long side in mm, used with the EXIF focal length")
    p.add_argument("--no-crop", action="store_true", help="keep the ragged border")
    p.add_argument("--roll", type=float, default=0, help="extra horizon rotation in degrees")
    p.add_argument("--pitch", type=float, default=0, help="extra horizon bend correction in degrees")
    p.add_argument("--scale", type=float, default=1.0, help="output size relative to full resolution")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality")
    p.add_argument("--bands", type=int, default=5, help="blending bands")
    p.add_argument("--match-mpix", type=float, default=0.6, help="image size for SIFT; raise it for thin overlaps")
    p.add_argument("--features", type=int, default=2500)
    p.add_argument("--use-sky", action="store_true", help="also align on the sky (if the land has no texture)")
    p.add_argument("--fit-k1", action="store_true",
                   help="fit lens distortion; only for JPEGs the camera has not corrected (e.g. adapted lenses)")
    p.add_argument("--no-refine", action="store_true", help="skip the optical-flow refinement")
    p.add_argument("--no-photometric", action="store_true", help="skip vignetting and gain correction")
    p.add_argument("--debug", action="store_true",
                   help="also write diagnostic images of alignment, seams and blending to <output>_debug/")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    paths = sorted(args.images)
    if len(paths) < 2:
        sys.exit("error: need at least two images")
    if args.output.resolve() in [p.resolve() for p in paths]:
        sys.exit("error: the output would overwrite an input image")
    rng = np.random.default_rng(0)
    cv2.setRNGSeed(0)
    with ThreadPoolExecutor() as ex:
        data = list(ex.map(load, paths))
    imgs, iccs, metas = [d[0] for d in data], [d[1] for d in data], [d[2] for d in data]
    names = [p.name for p in paths]
    if len({im.shape for im in imgs}) > 1:
        sys.exit("error: all images must have the same size and orientation")
    log(f"{len(imgs)} images, {imgs[0].shape[1]} x {imgs[0].shape[0]} px")
    check_settings(names, metas)

    imgs, names, R, lens, obs, err, skip = register(imgs, args, metas, names, rng)
    vig, gain = np.zeros(3), np.zeros((len(imgs), 3))
    if not args.no_photometric:
        vig, gain = fit_photometry(imgs, R, lens, [o[:2] for o in obs], rng)
        log(f"corner falloff left in the JPEGs {100 * (1 - np.exp(vig.sum())):.1f}%, "
            f"largest frame gain {100 * np.abs(np.exp(gain) - 1).max():.1f}%")

    R = straighten(R, args.roll, args.pitch)
    boxes = extent(R, lens, args.projection)
    scale = lens.f * args.scale
    B = np.array(boxes)
    x0, y0 = np.floor(B[:, 0].min() * scale), np.floor(B[:, 2].min() * scale)
    W = int(np.ceil(B[:, 1].max() * scale) - x0) + 1
    H = int(np.ceil(B[:, 3].max() * scale) - y0) + 1
    log(f"canvas {W} x {H} px ({W * H / 1e6:.0f} MP, {np.degrees(W / scale):.0f} deg wide), {args.projection}")
    warped = [warp(im, r, lens, args.projection, scale, x0, y0, W, H, b, vig, g)
              for im, r, b, g in zip(imgs, R, boxes, gain)]
    thumbs = [cv2.resize(im, (1500, round(1500 * lens.h / lens.w)), interpolation=cv2.INTER_AREA)
              for im in imgs] if args.debug else None
    del imgs
    log("warped")
    labels = seams(warped, 0.6, W * H)
    log("seams found")
    out, mask = blend(warped, labels, W, H, args.bands)
    if args.debug:
        debug_images(args.output.with_name(args.output.stem + "_debug"), thumbs, skip, names, R, lens, obs,
                     warped, labels, out, args.projection, scale, x0, y0)
    if not args.no_crop:
        a, b, c, d = inner_rect(mask)
        out = out[b:d, a:c]
    save(args.output, out, iccs[0], args.quality)
    log(f"wrote {args.output} ({out.shape[1]} x {out.shape[0]} px)")
    return dict(R=R, lens=lens, names=names, obs=obs, err=err, warped=warped, labels=labels,
                origin=(x0, y0), size=(W, H), scale=scale)


if __name__ == "__main__":
    main()
