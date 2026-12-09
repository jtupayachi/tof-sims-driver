"""Matplotlib figures for a PCA result (see :func:`tof_sims_driver.pca.compute_pca`).

Each figure is returned as ``{id, title, caption, formula, formula_png, png, pdf}``: ``pdf`` is a vector PDF
data URI (used for downloads and export), ``png`` is a PNG data URI for inline preview in the browser, and
``formula`` / ``formula_png`` are the mathtext (LaTeX) lines behind the plot.
"""
import base64
import colorsys
import io
import math
import re
import textwrap
import threading

import numpy as np

# Every label / PC / peak gets its own colour AND its own marker, so no two ever look the same: the first 12 colours
# are hand-picked, after that new hues are generated (golden-angle steps, never repeating). The same rule is used by
# the interactive biplot in static/app.html (styleColor / styleSymbol), so a label looks the same everywhere.
PAL = ["#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1", "#319795", "#d53f8c", "#718096",
       "#dd6b20", "#1a202c", "#8c4a2f", "#7cb518"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "p", "h", "<", ">"]
_FIG_LOCK = threading.Lock()


def style_color(k):
    """Colour number `k` (0, 1, 2, ...); different for every k."""
    if k < len(PAL):
        return PAL[k]
    j = k - len(PAL)
    h, l, s = (0.11 + j * 0.6180339887498949) % 1.0, (0.36, 0.5)[j % 2], 0.7
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))


def style_marker(k):
    """Marker number `k`; together with :func:`style_color` every k has a look of its own."""
    return MARKERS[k % len(MARKERS)]


def _fmt(name):
    """C_13H_18N_2O- -> mathtext subscripts / charge superscript; plain text if it does not parse."""
    from matplotlib.mathtext import MathTextParser
    plain = str(name or "").replace("$", "")
    s = re.sub(r"_(\d+)", r"$_{\1}$", plain)
    s = re.sub(r"([+-])$", r"$^{\1}$", s)
    try:
        MathTextParser("path").parse(s)
        return s
    except Exception:
        return plain


def _grid_size(k, base=2.6, total=22.0, lo=1.5):
    """Cell size (inches) of a k x k panel matrix, shrinking so the figure stays <= `total` inches."""
    return max(lo, min(base, total / max(k, 1)))


def _dpi_for(fig, cap_px=9000, hi=120):
    """Highest dpi (<= hi) that keeps the longest side of the PNG under cap_px pixels."""
    w, h = fig.get_size_inches()
    return int(max(60, min(hi, cap_px / max(w, h))))


def _tex_png(lines):
    """Render mathtext (LaTeX subset) lines to a PNG data URI; offline, no LaTeX install needed."""
    from matplotlib.figure import Figure
    from matplotlib.mathtext import MathTextParser
    n = len(lines)
    fig = Figure(figsize=(14, 0.55 * n + 0.2), facecolor="#f7f8fb")
    for i, s in enumerate(lines):
        try:
            MathTextParser("path").parse(s)
        except Exception:
            s = re.sub(r"[$\\{}]", "", s)
        fig.text(0.0, 1 - (i + 0.5) / n, s, fontsize=16, va="center", ha="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", pad_inches=0.1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# (dx, dy) offsets in points tried in order; dy is flipped for labels that go below their point
_CANDS = [(0, 5), (6, 5), (-6, 5), (0, 15), (12, 15), (-12, 15), (0, 26), (20, 26), (-20, 26), (0, 38),
          (30, 38), (-30, 38), (34, 0), (-34, 0), (0, 52), (40, 52), (-40, 52)]


class _Packer:
    """Greedy label placement: a label is kept only where it overlaps no earlier label and stays inside
    its axes (or the figure). Labels that do not fit are counted in ``skipped``."""

    def __init__(self, fig):
        fig.draw_without_rendering()                      # resolve the constrained layout first
        self.fig, self.r, self.taken, self.skipped = fig, fig._get_renderer(), [], 0

    def put(self, ax, xy, s, cands=None, fs=8, rot=0, color="#222", within="ax", down=False):
        from matplotlib.transforms import offset_copy
        box = ax.get_window_extent(self.r) if within == "ax" else self.fig.bbox
        for dx, dy in (cands or _CANDS):
            dy = -dy if down else dy
            ha = "left" if dx > 1 else "right" if dx < -1 else "center"
            va = "bottom" if dy > 1 else "top" if dy < -1 else "center"
            t = ax.text(xy[0], xy[1], s, fontsize=fs, rotation=rot, color=color, ha=ha, va=va, zorder=5,
                        clip_on=False, transform=offset_copy(ax.transData, fig=self.fig, x=dx, y=dy, units="points"))
            bb = t.get_window_extent(self.r).expanded(1.05, 1.15)
            if (bb.x0 < box.x0 or bb.x1 > box.x1 or bb.y0 < box.y0 or bb.y1 > box.y1
                    or any(bb.overlaps(o) for o in self.taken)):
                t.remove()
                continue
            self.taken.append(bb)
            if np.hypot(dx, dy) > 16:
                ax.annotate("", xy, xytext=(dx, dy), textcoords="offset points", zorder=4,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color="#888"))
            return True
        self.skipped += 1
        return False


LEADER = "#8a8f98"                         # grey of the line joining a label name to the centre of its files


def place_group_names(fig, ax, labels, points, curves, fs=8, point_r_pt=4.0, grow=1.3, tries=4):
    """Put every label name of one scores panel where it touches nothing - no dot, no ellipse outline, no zero line,
    no other name or leader line, inside the axes - as close to the centre of its files as possible, joined to that
    centre by a thin grey line. When a panel is too crowded its axis limits are widened (by `grow`, up to `tries` times)
    to make room; only if that still fails is a name put where it overlaps least. Never drops a name.

    `labels` = [(name, (x, y) centre in data units, colour)], `points` = (N, 2) data coordinates of the dots,
    `curves` = list of (M, 2) data-coordinate polylines (the ellipse outlines). The figure layout must be final
    (call ``fig.draw_without_rendering()`` and freeze it first). Returns (names that had to overlap, axes were widened)."""
    if not labels:
        return 0, False
    r = fig._get_renderer()
    px = fig.dpi / 72.0
    sizes = []
    for name, _, _ in labels:                             # text size in pixels (+ a small margin)
        t = ax.text(0, 0, name, fontsize=fs)
        bb = t.get_window_extent(r)
        t.remove()
        sizes.append((bb.width + 4.0, bb.height + 3.0))
    points = np.asarray(points, float).reshape(-1, 2)
    for k in range(tries + 1):
        out = _place_names(ax, labels, sizes, points, curves, point_r_pt * px, allow_overlap=k == tries)
        if out is not None:
            break
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * grow, (y1 - y0) / 2 * grow
        ax.set_xlim(cx - hx, cx + hx)
        ax.set_ylim(cy - hy, cy + hy)
    ax.set_autoscale_on(False)                            # the leader lines must not move the limits again
    inv = ax.transData.inverted()
    box = ax.get_window_extent(r)
    n_overlap = 0
    for (name, xy, color), (tx, ty, ex, ey, ok) in zip(labels, out):
        n_overlap += not ok
        if ex is not None:
            e = inv.transform((box.x0 + ex, box.y0 + ey))
            ax.plot([xy[0], e[0]], [xy[1], e[1]], color=LEADER, lw=0.7, zorder=2.6, solid_capstyle="round")
            ax.plot([xy[0]], [xy[1]], marker="o", ms=2.2, color=LEADER, zorder=2.6)
        d = inv.transform((box.x0 + tx, box.y0 + ty))
        ax.text(d[0], d[1], name, fontsize=fs, color=color, ha="center", va="center", zorder=6, clip_on=False)
    return n_overlap, k > 0


def _place_names(ax, labels, sizes, points, curves, prad, allow_overlap):
    """One placement pass in pixel space (see :func:`place_group_names`). Returns [(text x, y, leader end x, y, free)]
    in pixels relative to the axes corner, or None when a name finds no free spot (and `allow_overlap` is off)."""
    r = ax.figure._get_renderer()
    box = ax.get_window_extent(r)
    W, H = int(math.ceil(box.width)) + 1, int(math.ceil(box.height)) + 1
    T = ax.transData
    grid = np.zeros((H, W), bool)                         # True = taken (dot, outline, zero line, name, leader)
    names = np.zeros((H, W), bool)                        # True = a name (leader lines must not cross these)

    def to_px(xy):
        return T.transform(np.asarray(xy, float).reshape(-1, 2)) - (box.x0, box.y0)

    def mark(g, p, rad=1):
        xi, yi = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                x_, y_ = xi + dx, yi + dy
                ok = (x_ >= 0) & (x_ < W) & (y_ >= 0) & (y_ < H)
                g[y_[ok], x_[ok]] = True

    def dense(p, step=0.5):                               # resample a polyline so no gap is wider than `step` pixels
        if len(p) < 2:
            return p
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        u = np.arange(0.0, s[-1] + step, step)
        return np.column_stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])])

    if len(points):
        mark(grid, to_px(points), int(math.ceil(prad)) + 1)
    for c in curves:
        mark(grid, dense(to_px(c)), 1)
    x_, y_ = ax.get_xlim(), ax.get_ylim()                 # the zero lines (crosshair)
    if min(x_) <= 0 <= max(x_):
        mark(grid, dense(to_px([[0.0, y_[0]], [0.0, y_[1]]])), 1)
    if min(y_) <= 0 <= max(y_):
        mark(grid, dense(to_px([[x_[0], 0.0], [x_[1], 0.0]])), 1)

    rr = np.arange(0.0, math.hypot(W, H), 3.0)            # rings around the centre, 3 px apart
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    out = []
    for (name, xy, _), (w, h) in zip(labels, sizes):
        a = to_px(xy)[0]
        cx = (a[0] + rr[:, None] * np.cos(th + rr[:, None] * 0.05)).ravel()   # a slight twist per ring: no blind spokes
        cy = (a[1] + rr[:, None] * np.sin(th + rr[:, None] * 0.05)).ravel()
        x0 = np.floor(cx - w / 2).astype(int); x1 = np.ceil(cx + w / 2).astype(int)
        y0 = np.floor(cy - h / 2).astype(int); y1 = np.ceil(cy + h / 2).astype(int)
        inside = (x0 >= 2) & (y0 >= 2) & (x1 <= W - 3) & (y1 <= H - 3)
        sat = np.pad(grid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        c0, c1, r0, r1 = (np.clip(v, 0, n) for v, n in ((x0, W), (x1, W), (y0, H), (y1, H)))
        cnt = sat[r1, c1] - sat[r0, c1] - sat[r1, c0] + sat[r0, c0]
        order = np.flatnonzero(inside & (cnt == 0))
        chosen = None
        for i in order:                                   # nearest free spot whose leader crosses no other name
            ex, ey = min(max(a[0], x0[i]), x1[i]), min(max(a[1], y0[i]), y1[i])
            seg = dense(np.array([a, (ex, ey)]), 1.0)[:-2]
            xi, yi = np.clip(np.rint(seg[:, 0]).astype(int), 0, W - 1), np.clip(np.rint(seg[:, 1]).astype(int), 0, H - 1)
            if len(seg) == 0 or not names[yi, xi].any():
                chosen, free = i, True
                break
        if chosen is None:
            if not allow_overlap:
                return None
            cand = np.flatnonzero(inside) if inside.any() else np.arange(len(cx))
            chosen, free = cand[np.argmin(cnt[cand])], False      # least overlap (nearest among equals)
        i = chosen
        ex, ey = min(max(a[0], x0[i]), x1[i]), min(max(a[1], y0[i]), y1[i])
        inbox = x0[i] <= a[0] <= x1[i] and y0[i] <= a[1] <= y1[i]
        ys, xs = slice(max(0, y0[i]), min(H, y1[i] + 1)), slice(max(0, x0[i]), min(W, x1[i] + 1))
        grid[ys, xs] = True
        names[ys, xs] = True
        if not inbox:
            mark(grid, dense(np.array([a, (ex, ey)])), 1)        # later names keep off this leader line
        out.append((float(cx[i]), float(cy[i]), None if inbox else float(ex), None if inbox else float(ey), free))
    return out


CHI2_90 = -2.0 * math.log(0.10)           # chi-square quantile (2 degrees of freedom, 90%) = 4.605


def ellipse_params(x, y):
    """90% ellipse of a group of points: the covariance ellipse scaled by sqrt(CHI2_90).
    Returns ``dict(n, cx, cy, semi_major, semi_minor, angle_deg)`` (angle of the major axis from the x axis, degrees),
    or None for fewer than 3 points or points on a line. For groups of 6 or fewer points every point lies inside by construction
    (a point's squared distance from the group centre is at most (n-1)^2/n, which is below CHI2_90 up to n = 6)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)                      # ascending
    if vals[0] <= 1e-12 * max(vals[1], 1e-300):
        return None
    k = math.sqrt(CHI2_90)
    return dict(n=int(len(x)), cx=float(x.mean()), cy=float(y.mean()), semi_major=k * math.sqrt(vals[1]),
                semi_minor=k * math.sqrt(vals[0]), angle_deg=math.degrees(math.atan2(vecs[1, 1], vecs[0, 1])))


def label_loadings(res):
    """Which features and PCs characterise each label group.

    The scores are mean-centred, so a group's mean score vector ``tbar_g`` places the group relative to the average file, and
    ``d_gj = sum_k tbar_gk * p_kj`` is how much feature j of that group's average spectrum lies above (+) or below (-) the
    all-file average in the PCA's units (the PCA's own reconstruction of the group). Term k of the sum is the part PC k carries.
    Returns None when there is no labelled group to contrast with the rest, otherwise a dict with ``groups``, ``n`` (files per
    group), ``tbar`` (groups x PCs), ``z`` (``tbar`` in units of each PC's score SD), ``share`` (groups x PCs, share of
    ``|tbar_g|^2`` per PC, rows sum to 1), ``d`` (groups x features) and ``parts`` (groups x PCs x features)."""
    scores = np.asarray(res["scores"], float)
    comps = np.asarray(res["comps"], float)
    n = len(res["names"])
    lab = [str(v).strip() for v in res.get("labels", [])] + [""] * n
    lab = lab[:n]
    groups = [g for g in dict.fromkeys(lab) if g]
    if not groups or (len(groups) == 1 and lab.count(groups[0]) == n):
        return None
    tbar = np.array([scores[[i for i in range(n) if lab[i] == g]].mean(0) for g in groups])
    sd = scores.std(0, ddof=1) if n > 1 else np.ones(scores.shape[1])
    sd = np.where(sd > 0, sd, 1.0)
    norm = (tbar ** 2).sum(1, keepdims=True)
    share = np.where(norm > 0, tbar ** 2 / np.where(norm > 0, norm, 1.0), 0.0)
    parts = tbar[:, :, None] * comps[None, :, :]
    return dict(groups=groups, n=[lab.count(g) for g in groups], tbar=tbar, z=tbar / sd, share=share,
                d=parts.sum(1), parts=parts)


def make_figures(res):
    """Render every PCA figure with matplotlib. Returns [{id, title, caption, formula, formula_png, png, pdf}]."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    nc = res["n_components"]
    AX = str(res.get("axis") or "PC")          # "PC" for PCA, "z" for the autoencoder latent axes
    AXNAME = "Principal component" if AX == "PC" else "Latent axis"
    n_lab = max(0, int(res.get("n_labels", 12)))
    ev = [100.0 * e for e in res["explained"]]
    scores = np.asarray(res["scores"], float)
    comps = np.asarray(res["comps"], float)
    mz = np.asarray(res["peak_mz"], float)
    pn = res["peak_names"]
    names = res["names"]
    n = len(names)
    glabels = [(str(lb).strip() or "(unlabeled)") for lb in res.get("labels", [])]
    glabels += ["(unlabeled)"] * (n - len(glabels))
    groups = list(dict.fromkeys(glabels))
    multi = len(groups) > 1
    gmark = {g: style_marker(k) for k, g in enumerate(groups)}      # every label: its own colour and its own marker
    gcol = {g: style_color(k) for k, g in enumerate(groups)}

    def fmz(x):                                           # integers without trailing ".0"
        x = float(x)
        return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.2f}"

    def png(fig, hi=120):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=_dpi_for(fig, hi=hi), bbox_inches="tight")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def pdf(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="pdf", bbox_inches="tight")
        return "data:application/pdf;base64," + base64.b64encode(buf.getvalue()).decode()

    def slab(i):                                          # short label: name + m/z
        return f"{_fmt(pn[i])} {fmz(mz[i])}" if pn[i] else fmz(mz[i])

    def left_out(pk):
        return (f" {pk.skipped} label(s) were left out because they would overlap." if pk.skipped else "")

    def span(j):                                          # m/z range of a feature: "22-23" for a bin, "218.14" for a narrow window
        lo, hi = float(res["peak_lo"][j]), float(res["peak_hi"][j])
        return f"{lo:g}-{hi:g}" if hi - lo >= 0.4 else f"{(lo + hi) / 2:.2f}"

    out = []

    def add(fid, title, caption, formula, fig, hi=120, formula_png=None):
        out.append(dict(id=fid, title=title, caption=f"Figure {len(out) + 1}. {caption}",
                        formula=formula, formula_png=_tex_png(formula) if formula_png is None else formula_png,
                        png=png(fig, hi), pdf=pdf(fig)))

    def ellipse90(ax, x, y, color, lw=1.4, zorder=2):
        """Outline the 90% ellipse of a group of points (see :func:`ellipse_params`); None when it cannot be drawn,
        else the (181, 2) outline. Drawn as a line (no fill) so that the axes autoscale to include the whole ellipse."""
        e = ellipse_params(x, y)
        if e is None:
            return None
        t_ = np.linspace(0, 2 * np.pi, 181)
        th = math.radians(e["angle_deg"])
        u, w = e["semi_major"] * np.cos(t_), e["semi_minor"] * np.sin(t_)
        xs_ = e["cx"] + u * math.cos(th) - w * math.sin(th)
        ys_ = e["cy"] + u * math.sin(th) + w * math.cos(th)
        ax.plot(xs_, ys_, color=color, lw=lw, zorder=zorder)
        return np.column_stack([xs_, ys_])

    def sparse(ax, nx=5, ny=5):
        """Few, well-separated ticks on both axes."""
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nx))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=ny))

    def stick_panel(ax, c, fs=10):
        """One PC's loadings as a stick spectrum (positive up, negative down) in a framed panel with a zero line."""
        w = comps[c]
        ax.vlines(mz, 0, w, colors="#333", lw=0.9 if len(mz) > 120 else 1.5)
        ax.axhline(0, color="#888", lw=0.8)
        lim = float(np.abs(w).max()) or 1.0
        ax.set_ylim(-1.45 * lim, 1.45 * lim)
        ax.set_xlim(max(0.0, float(mz.min()) - 0.02 * float(mz.max())), float(mz.max()) * 1.04)
        sparse(ax, 8, 5)
        ax.tick_params(labelsize=fs - 1)
        ax.set_xlabel("m/z", fontsize=fs)
        ax.set_ylabel(f"{AX}{c + 1} Loadings ({ev[c]:.1f} %)", fontsize=fs)

    def label_sticks(pk, ax, c, fs=8):
        for i in np.argsort(-np.abs(comps[c]))[:n_lab]:
            pk.put(ax, (mz[i], comps[c][i]), slab(i), fs=fs, rot=90,
                   cands=[(0, 3), (5, 3), (-5, 3), (0, 36), (6, 36), (-6, 36), (0, 70), (6, 70), (-6, 70)],
                   down=bool(comps[c][i] < 0))

    LL = label_loadings(res)

    with _FIG_LOCK:
        # 1 - scree: explained variance of every PC and, per label, how its separation is shared between the PCs
        t = "Scree plot"
        two = LL is not None
        fig = Figure(figsize=(16 if two else 9, 5.6), layout="constrained")
        axs = fig.subplots(1, 2 if two else 1, squeeze=False)[0]
        ax = axs[0]
        xs = np.arange(1, nc + 1)
        step = 1 if nc <= 12 else 2
        ax.plot(xs, ev, color=PAL[0], lw=1, marker="o", ms=9, label="per component")
        for x_, v_ in zip(xs, ev):
            ax.annotate(f"{v_:.1f}%", (x_, v_), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
        ax.plot(xs, np.cumsum(ev), color=PAL[1], lw=1, marker="s", ms=6, label="cumulative")
        ax.set_xticks(xs[::step], [f"{AX}{i}" for i in xs[::step]])
        ax.set_xlabel(AXNAME, fontsize=11)
        ax.set_ylabel("Explained variance (%)", fontsize=11)
        ax.set_ylim(0, 112)
        ax.grid(alpha=0.3)
        ax.set_title("All samples", fontsize=11)
        ax.legend(loc="center right")
        if two:
            ax = axs[1]
            for q, g in enumerate(LL["groups"]):
                ax.plot(xs, 100 * LL["share"][q], color=gcol[g], lw=1, marker=gmark[g], ms=8, label=g)
            ax.set_xticks(xs[::step], [f"{AX}{i}" for i in xs[::step]])
            ax.set_xlabel(AXNAME, fontsize=11)
            ax.set_ylabel("Share of the label's separation (%)", fontsize=11)
            ax.set_ylim(0, 105)
            ax.grid(alpha=0.3)
            ax.set_title("Per label", fontsize=11)
            if len(LL["groups"]) <= 14:
                ax.legend(title="label", fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.suptitle(t, fontweight="bold", fontsize=13)
        add("scree", t, "Left: percentage of the total variance captured by each component (large dots) and their running "
            "total (small dots); components after the elbow carry mostly noise. "
            + ("Right: for each label (group), how its distance from the average file is shared between the PCs; "
               "a label whose dots peak at PCk is separated from the others mainly by PCk." if two else
               "Give the files labels to also see, per label, which PCs separate it."),
            [r"$\lambda_k = s_k^2\,/\,(n-1)$   ($s_k$ = $k$-th singular value of the mean-centred matrix $Z$)",
             r"$\mathrm{EV}_k = 100\,\lambda_k\,/\,\sum_l \lambda_l$  (%);   cumulative$_k = \sum_{l \leq k}\ \mathrm{EV}_l$",
             r"per label: $100\,\bar t_{gk}^2\ /\ \sum_l \bar t_{gl}^2$  ($\bar t_{gk}$ = mean score of label $g$ on PC $k$)"], fig)

        # 2 - scores of every pair of PCs: one independent full-size figure per pair, stacked vertically
        if nc >= 2:
            kk = min(nc, 10)
            pairs = [(a, b) for a in range(kk) for b in range(a + 1, kk)]
            scores_formula = [
                r"$t_i = (t_{i1},\ldots,t_{iK}) = z_i V$  (scores)",
                r"ellipse of a group: $(t - \bar t)^T S^{-1} (t - \bar t) \leq \chi^2_{2,\,0.90}$",
                r"$\bar t$, $S$ = mean and covariance of the group's two scores;  $\chi^2_{2,\,0.90} = -2\ln 0.10 \approx 4.61$",
            ]
            scores_fpng = _tex_png(scores_formula)
            for a, b in pairs:
                t = f"Scores: {AX}{a + 1} vs {AX}{b + 1}"
                fig = Figure(figsize=(9.5, 6.8), layout="constrained")
                ax = fig.add_subplot()
                curves = []
                drawn = 0
                for g in groups:
                    ii = [i for i in range(n) if glabels[i] == g]
                    cur = ellipse90(ax, scores[ii, a], scores[ii, b], gcol[g]) if g != "(unlabeled)" else None
                    if cur is not None:
                        drawn += 1
                        curves.append(cur)
                    ax.scatter(scores[ii, a], scores[ii, b], s=46, color=gcol[g], marker=gmark[g], edgecolor="white", lw=0.5, zorder=3)
                ax.axhline(0, color="#222", lw=0.8); ax.axvline(0, color="#222", lw=0.8)
                sparse(ax, 6, 6)
                ax.tick_params(labelsize=10)
                ax.set_xlabel(f"{AX}{a + 1} Scores ({ev[a]:.1f} %)", fontsize=11)
                ax.set_ylabel(f"{AX}{b + 1} Scores ({ev[b]:.1f} %)", fontsize=11)
                ax.set_title(t, fontweight="bold", fontsize=13)
                if multi and len(groups) <= 14:
                    fig.legend(handles=[Line2D([], [], marker=gmark[g], ls="", color=gcol[g], label=g) for g in groups],
                               title="label", loc="outside right upper", fontsize=9)
                fig.draw_without_rendering()                # final layout, then frozen so pixel positions stay valid
                fig.set_layout_engine("none")
                labs = [(g, (float(scores[[i for i in range(n) if glabels[i] == g], a].mean()),
                             float(scores[[i for i in range(n) if glabels[i] == g], b].mean())), gcol[g])
                        for g in groups if g != "(unlabeled)"]
                crowded, widened = place_group_names(fig, ax, labs, scores[:, [a, b]], curves, fs=9)
                add(f"scores_pc{a + 1}_pc{b + 1}", t,
                    f"Scores of {AX}{a + 1} ({ev[a]:.1f} %) vs {AX}{b + 1} ({ev[b]:.1f} %). "
                    "One dot per file, coloured by its label (every label has its own colour and marker). Every label is named "
                    "in free space next to its files: the name never covers a dot, an ellipse, a zero line or another name, and a thin grey line "
                    "runs from the name to the centre (mean) of that label's files, marked with a small grey dot. "
                    "The outlined ellipse around each label group is its 90% confidence ellipse, drawn from that group's own spread. "
                    "An ellipse needs at least 3 files. With 6 or fewer files in a group every one of "
                    "them always lies inside, so there the ellipse shows where the group sits and whether groups overlap, not outliers. "
                    + ("No labels were given, so no ellipse is drawn: type a label (group) for each file to get one. " if all(g == "(unlabeled)" for g in glabels)
                       else "No labelled group has 3 or more files here, so no ellipse is drawn. " if not drawn
                       else "Files without a label have no ellipse. " if "(unlabeled)" in glabels else "")
                    + ("The axes were widened to make room for the names. " if widened else "")
                    + (f"In {crowded} case(s) there was no free spot even then, so that name overlaps as little as possible." if crowded else ""),
                    scores_formula, fig, formula_png=scores_fpng)

        # 3 - for every PC: one independent figure with scores (left) next to loadings stick spectrum (right)
        pos = {i: k_ + 1 for k_, i in enumerate(sorted(range(n), key=lambda i: groups.index(glabels[i])))}   # files grouped by label
        centres = [(np.mean([pos[i] for i in range(n) if glabels[i] == g]), g) for g in groups]
        pcload_formula = [
            r"left: points $(i,\ t_{ik})$ for every file $i$ (files ordered by label)",
            r"right: sticks $(m_j,\ p_{kj})$ for every feature $j$,  $\|p_k\| = 1$",
            r"score $t_{ik} = \sum_j z_{ij}\,p_{kj}$, so $p_{kj} > 0$ raises the score of files rich in $j$",
        ]
        pcload_fpng = _tex_png(pcload_formula)
        for c in range(nc):
            t = f"{AX}{c + 1} scores & loadings"
            fig = Figure(figsize=(18, 5.2), layout="constrained")
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 3.2])
            a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
            for g in groups:
                ii = [i for i in range(n) if glabels[i] == g]
                xs_ = [pos[i] for i in ii]
                a.axvspan(min(xs_) - 0.5, max(xs_) + 0.5, color=gcol[g], alpha=0.07, lw=0)
                a.scatter(xs_, scores[ii, c], s=48, color=gcol[g], marker=gmark[g], edgecolor="white", lw=0.4, zorder=3)
            a.axhline(0, color="#888", lw=1.0)
            a.set_xticks([x_ for x_, _ in centres], [g for _, g in centres], rotation=30 if len(groups) > 4 else 0,
                         ha="right" if len(groups) > 4 else "center")
            a.yaxis.set_major_locator(MaxNLocator(nbins=5))
            a.set_xlim(0.3, n + 0.7)
            a.tick_params(labelsize=10)
            a.set_xlabel("Label", fontsize=11)
            a.set_ylabel(f"{AX}{c + 1} Scores ({ev[c]:.1f} %)", fontsize=11)
            stick_panel(b, c)
            corner = []
            if LL is not None:                              # labels on the positive side of this PC top left, negative side bottom left
                tb, z = LL["tbar"][:, c], LL["z"][:, c]
                up = [q for q in np.argsort(-tb) if tb[q] > 0 and abs(z[q]) >= 0.5][:6]
                dn = [q for q in np.argsort(tb) if tb[q] < 0 and abs(z[q]) >= 0.5][:6]
                for j, q in enumerate(up):
                    corner.append(b.text(0.012, 0.97 - 0.075 * j, LL["groups"][q], transform=b.transAxes, ha="left", va="top", fontsize=10,
                                         color=gcol[LL["groups"][q]], fontweight="bold"))
                for j, q in enumerate(dn):
                    corner.append(b.text(0.012, 0.03 + 0.075 * j, LL["groups"][q], transform=b.transAxes, ha="left", va="bottom", fontsize=10,
                                         color=gcol[LL["groups"][q]], fontweight="bold"))
            if multi and len(groups) <= 14:
                fig.legend(handles=[Line2D([], [], marker=gmark[g], ls="", color=gcol[g], label=g) for g in groups],
                           title="label", loc="outside right upper", fontsize=9)
            fig.suptitle(t, fontweight="bold", fontsize=13)
            pk = _Packer(fig)
            pk.taken.extend(tx.get_window_extent(pk.r) for tx in corner)       # keep the m/z labels clear of the label names
            label_sticks(pk, b, c)
            add(f"pcloadings_pc{c + 1}", t, f"{AX}{c + 1} ({ev[c]:.1f} % variance). Left: the {AX}{c + 1} score of every file (one dot each, files grouped under their label, "
                "shaded bands mark the labels); dots above the zero line are on the positive side of the PC, dots below on the "
                "negative side. Right: the loadings of PC" + str(c + 1) + ", one stick per m/z; sticks up are higher in files on the positive side, sticks down in files on the "
                "negative side. "
                + ("The label names in the corners of the right panel say which labels are on that side: labels named at the top sit on the positive side "
                   "(rich in the upward m/z), labels named at the bottom on the negative side (rich in the downward m/z); only labels whose mean score is at least "
                   "half a standard deviation from zero are named. " if LL is not None else "")
                + f"The {n_lab} largest |loadings| are labelled with their m/z." + left_out(pk),
                pcload_formula, fig, hi=140, formula_png=pcload_fpng)

        # 4 - driving peaks across all PCs (dot plot)
        t = "Driving peaks"
        drivers = list(dict.fromkeys(int(j) for c in range(nc) for j in np.argsort(-np.abs(comps[c]))[:3]))
        xs = np.arange(1, nc + 1)
        nb = max(1, len(drivers))
        bw = 0.8 / nb
        fig = Figure(figsize=(min(40.0, max(18.0, 3.6 * nc + 4)), 10))
        ax = fig.add_subplot()
        for k_, i in enumerate(drivers):                  # every peak: its own colour and marker
            ax.scatter(xs + (k_ - (nb - 1) / 2) * bw, comps[:, i], s=52, color=style_color(k_), marker=style_marker(k_),
                       edgecolor="white", lw=0.5, zorder=3)
        for c in range(nc):                               # a band per PC so the columns of dots are clearly separated
            if c % 2 == 0:
                ax.axvspan(c + 0.5, c + 1.5, color="#8a94a6", alpha=0.10, lw=0)
            ax.axvline(c + 1.5, color="#555", lw=1.0, ls="--")
        ax.set_xlim(0.5, nc + 0.5)
        ax.axhline(0, color="#999", lw=0.8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xticks(xs, [f"{AX}{i}\n({ev[i - 1]:.1f}%)" for i in xs], fontsize=11)
        lim = float(np.abs(comps[:, drivers]).max()) or 1.0
        ax.set_ylim(-1.7 * lim, 1.7 * lim)
        ax.set_xlabel(AXNAME + " (explained variance)\nDots: the 3 peaks with the largest |loading| on each PC, drawn on every PC", fontsize=11)
        ax.set_ylabel("Loading (eigenvector weight)", fontsize=12)
        ax.set_title(t, fontweight="bold", fontsize=14)
        fig.tight_layout()
        pk = _Packer(fig)
        for c in range(nc):                               # every dot is labelled with its own m/z (no legend)
            for k_ in np.argsort(-np.abs(comps[c, drivers]))[:n_lab]:
                h = comps[c, drivers[k_]]
                pk.put(ax, (c + 1 + (k_ - (nb - 1) / 2) * bw, h), slab(drivers[k_]), cands=[(0, 5)], fs=7,
                       rot=90, within="fig", down=bool(h < 0))
        add("drivers", t, f"How it is built: for every PC the 3 features with the largest absolute loading are taken "
            f"and pooled into one set of {len(drivers)} driving peaks (each peak has its own colour and marker, no legend: every dot "
            "carries the m/z of its peak). For each PC "
            "(x-axis) a column of dots shows the loading of every driving peak on that PC. A dot far from zero at PCk means "
            "the peak is a main driver of PCk; the sign shows the direction (positive = richer in subsamples with "
            "high PCk scores). A peak with dots far from zero on several PCs contributes to all of them. "
            "Loadings are weights, not percentages: squaring a loading gives the fraction of that PC carried by the peak (all squares of a PC add up to 1). "
            "The dashed lines and grey bands separate the PCs. "
            f"The {n_lab} largest dots of every PC are labelled." + left_out(pk),
            [r"$D = \bigcup_{k=1}^{K}\ \mathrm{top}_3\,|p_{kj}|$   (over $j$)",
             r"dot $(k,\ j)$ sits at height $p_{kj}$,  $j \in D$",
             r"$\sum_j p_{kj}^2 = 1$, so $p_{kj}^2$ is the share of PC$k$ carried by peak $j$"], fig)

        if LL is not None:
            G = len(LL["groups"])
            top_n = n_lab or 10
            pcc = [style_color(c) for c in range(nc)]      # one colour per PC, never repeated
            norm_on, sqrt_on = str(res.get("normalize")) == "tic", bool(res.get("sqrt", True))
            unit_txt = ("\u221a(share of total ions)" if norm_on and sqrt_on else "share of total ions" if norm_on
                        else "\u221a(counts)" if sqrt_on else "counts")           # what one unit of d means for these settings

            # 5 - label x PC heat map: which PCs separate each label from the average file
            t = "Label by PC heat map"
            fig = Figure(figsize=(max(8.0, 1.3 * nc + 4.5), max(4.0, 0.7 * G + 2.4)), layout="constrained")
            ax = fig.add_subplot()
            zmax = float(np.abs(LL["z"]).max()) or 1.0
            im = ax.imshow(LL["z"], cmap="RdBu_r", vmin=-zmax, vmax=zmax, aspect="auto")
            ax.set_xticks(range(nc), [f"{AX}{c + 1}\n{ev[c]:.1f}%" for c in range(nc)], fontsize=10)
            ax.set_yticks(range(G), [f"{g} (n={m})" for g, m in zip(LL["groups"], LL["n"])], fontsize=10)
            ax.set_xlabel(AXNAME + " (explained variance)", fontsize=11)
            ax.set_ylabel("Label", fontsize=11)
            if G * nc <= 150:
                for r in range(G):
                    for c in range(nc):
                        ax.text(c, r, f"{LL['z'][r, c]:+.1f}", ha="center", va="center", fontsize=9,
                                color="white" if abs(LL["z"][r, c]) > 0.6 * zmax else "#222")
            fig.colorbar(im, ax=ax, label="mean score / SD of the PC")
            ax.set_title(t, fontweight="bold", fontsize=12)
            add("labelpc", t, "One row per label, one column per PC. The number is the average score of that label's files on the PC, "
                "in units of the standard deviation of all scores on that PC. It says where the label sits along the PC, not how much of "
                "the PC 'explains' it. Red: the label's files sit on the positive side of the PC; "
                "blue: on the negative side; white: no different from the average file. A strongly coloured cell means this PC "
                "separates the label from the others. How to read it: a red cell means the label is rich in the m/z with positive loadings on that PC "
                "and poor in those with negative loadings; a blue cell is the reverse. Look those m/z up in the loadings of that PC "
                "(scores and loadings figure). "
                "Replicates of one label should agree: if they are spread over both signs of a PC, that PC is not what defines the label.",
                [r"$\bar t_{gk} = \frac{1}{n_g}\sum_{i \in g} t_{ik}$   (mean score of label $g$ on PC $k$)",
                 r"cell $= \bar t_{gk}\ /\ \mathrm{SD}(t_{\cdot k})$"], fig)

            # 6 - per label: one independent figure for each label's defining features, coloured by the PC that carries them
            seen_ll = set()
            for q in range(G):
                g = LL["groups"][q]
                slug = re.sub(r"[^a-z0-9]+", "_", g.lower()).strip("_")[:24] or str(q + 1)
                fid = f"labelload_{slug}"
                if fid in seen_ll:
                    fid = f"{fid}_{q + 1}"
                seen_ll.add(fid)
                t = f"Top loadings: {g}" if len(g) <= 18 else f"Top loadings: {g[:17]}\u2026"
                fig = Figure(figsize=(max(9.0, 0.65 * top_n + 3.2), 6.0), layout="constrained")
                ax = fig.add_subplot()
                d, parts = LL["d"][q], LL["parts"][q]
                sel = np.argsort(-np.abs(d))[:top_n]                # largest first, left to right
                main = np.argmax(np.abs(parts[:, sel]), axis=0)     # PC that carries most of each feature
                for sgn, mk in ((1, "^"), (-1, "v")):
                    m_ = (d[sel] >= 0) if sgn > 0 else (d[sel] < 0)
                    if m_.any():
                        ax.scatter(np.flatnonzero(m_), np.abs(d[sel])[m_], s=76, marker=mk, c=[pcc[c] for c in main[m_]],
                                   edgecolor="white", lw=0.6, zorder=3)
                used = sorted({int(c) for c in main})
                for x_, j in enumerate(sel):                        # the plotted value on top of every dot
                    ax.annotate(f"{abs(d[j]):.3g}", (x_, abs(d[j])), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
                ax.set_xticks(range(len(sel)), [slab(j) for j in sel], rotation=90, fontsize=10)
                ax.set_xlim(-0.6, len(sel) - 0.4)
                ax.set_ylim(0, 1.2 * (float(np.abs(d[sel]).max()) or 1.0))
                ax.grid(alpha=0.3)
                top_pc = np.argsort(-LL["share"][q])[:2]
                ax.set_title(f"{g} (n={LL['n'][q]}):  " + ", ".join(f"{AX}{c + 1} {100 * LL['share'][q, c]:.0f}%" for c in top_pc),
                             fontsize=12, fontweight="bold")
                ax.set_xlabel("m/z of the peak", fontsize=10)
                ax.set_ylabel(f"|label minus average file|  ({unit_txt})", fontsize=10)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.tick_params(axis="y", labelsize=10)
                fig.legend(handles=[Line2D([], [], marker="^", ls="", color="#555", label="richer than average"),
                                    Line2D([], [], marker="v", ls="", color="#555", label="poorer than average")]
                           + [Line2D([], [], marker="o", ls="", color=pcc[c], label=f"mostly {AX}{c + 1}") for c in used],
                           title="dot", loc="outside right upper", fontsize=8.5)
                # a worked example from the data itself: the strongest peak of this label, term by term
                j0 = int(np.argmax(np.abs(d)))
                tb0, part0 = LL["tbar"][q], parts[:, j0]
                big = [int(k) for k in np.argsort(-np.abs(part0))[:3]]
                rest = float(part0.sum() - part0[big].sum())
                ex_txt = " + ".join(f"{AX}{k + 1}: ({tb0[k]:+.3f} x {comps[k][j0]:+.3f})" for k in big) \
                    + (f" + ({rest:+.4f}) from the other PCs" if nc > 3 else "") + f" = {d[j0]:+.4f}"
                ex_tex = r"$d = " + " + ".join(rf"({tb0[k]:+.3f}\times{comps[k][j0]:+.3f})" for k in big) \
                    + (rf" + ({rest:+.4f})" if nc > 3 else "") + rf" = {d[j0]:+.4f}$"
                fig.supxlabel(r"dot height $= |d_{gj}|$,   $d_{gj} = \sum_{k}\ \bar t_{gk}\, p_{kj}$   "
                              r"($\bar t_{gk}$ = mean score of label $g$ on PC $k$,  $p_{kj}$ = loading of m/z $j$ on PC $k$,  sum over all PCs)"
                              f"\nunit of d: {unit_txt}   |   example, {g}, m/z {fmz(mz[j0])}:  {ex_txt}",
                              fontsize=9.5)
                add(fid, t, f"Label '{g}' (n={LL['n'][q]}). Each dot is one of the {top_n} features that most distinguish this label's average spectrum "
                    "from the average of all files, computed for each m/z separately; the number above a dot is its height. The height is the size (absolute value) of that difference, the highest dot is the most "
                    "characteristic peak. The triangle gives the sign: pointing up = richer in this label, pointing down = poorer. "
                    "The colour is the PC that carries most of the feature; a feature that sits on a PC that also separates the label "
                    "(see the heat map) is a real marker of it. The title gives the two PCs that carry most of the label's separation "
                    "(share of its squared distance from the average file). "
                    f"Unit: d is the label's average minus the all-file average of the pre-processed value of that m/z, i.e. in {unit_txt}"
                    + (" (the share of the file's ions that fall in that m/z bucket, square-rooted); " if norm_on and sqrt_on else "; ")
                    + "it has no other scale, so compare heights within a figure, not across runs with different settings. "
                    f"Worked example from your data, label '{g}', m/z {fmz(mz[j0])}: {ex_txt}. "
                    "Because the model keeps the first PCs only, d is the PCA's own reconstruction of that difference; with every PC kept it equals "
                    "the plain difference of the two averages.",
                    [r"1. counts $c_{ij}$ of file $i$, feature $j$" + (r";  share $x_{ij} = c_{ij}\,/\,\sum_{j'} c_{ij'}$" if norm_on else "")
                     + (r";  $x_{ij} \leftarrow \sqrt{x_{ij}}$" if sqrt_on else ""),
                     r"2. mean-centre: $z_{ij} = x_{ij} - \bar x_j$,   $\bar x_j = \frac{1}{n}\sum_i x_{ij}$",
                     r"3. PCA of $Z$: loadings $p_{kj}$ (unit length), scores $t_{ik} = \sum_j z_{ij}\,p_{kj}$",
                     r"4. mean score of label $g$ ($n_g$ files): $\bar t_{gk} = \frac{1}{n_g}\sum_{i \in g} t_{ik}$",
                     r"5. $d_{gj} = \sum_{k=1}^{K} \bar t_{gk}\, p_{kj}\ \approx\ \frac{1}{n_g}\sum_{i \in g} x_{ij} - \bar x_j$   (label average minus all-file average)",
                     r"6. dot height $= |d_{gj}|$, triangle = sign of $d_{gj}$, colour = PC $k$ with the largest $|\bar t_{gk}\, p_{kj}|$",
                     r"7. example: " + ex_tex,
                     r"share of PC $k$ $= \bar t_{gk}^2\ /\ \sum_l \bar t_{gl}^2$"], fig)
    return out


def tune_figure(info):
    """Figure of the learning step (see :mod:`tof_sims_driver.tune`); returns a PNG data URI.

    Top left: distance of the A and B centroids on every PC (in SDs of that PC; greyed = too little variance to compare).
    Top right: loading spectrum of the chosen PC. Below: pair plot of the first PCs and the chosen one, centroids as stars,
    a dashed line between them; red frames = the chosen PC."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    A, B = info["refs"]
    S, evr, dz, pc = info["scores"], info["evr"], info["dz"], info["pc"]
    K = S.shape[1]
    lab = np.array(info["labels"])
    col = {A: PAL[0], B: PAL[1]}
    mk = {A: "o", B: "s"}
    shown = sorted(set(range(min(K, 4))) | {pc})
    nP = len(shown)
    best = info["best"]
    elig = evr >= info["min_var"]
    with _FIG_LOCK:
        cell = 2.7
        nG = nP - 1                                       # pair plot: PC pairs only (lower triangle)
        fig = Figure(figsize=(max(12.0, cell * nG), 4.4 + cell * nG), layout="constrained")
        gs = fig.add_gridspec(nG + 1, max(2, nG), height_ratios=[1.7] + [1] * nG)
        half = max(1, max(2, nG) // 2)
        ax = fig.add_subplot(gs[0, :half])
        xs = np.arange(1, K + 1)
        ax.bar(xs, dz, color=[("#c53030" if k == pc else PAL[0]) if elig[k] else "#cbd5e0" for k in range(K)])
        for k in range(K):
            ax.annotate(f"{dz[k]:.2f}\n{100 * evr[k]:.0f}%", (xs[k], dz[k]), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8)
        ax.set_xticks(xs, [f"PC{k}" for k in xs], fontsize=9)
        ax.set_ylabel("centroid distance (SD of the PC)", fontsize=10)
        ax.set_ylim(0, 1.25 * float(dz.max()) if dz.max() > 0 else 1)
        ax.set_title(f"Centroid distance per PC (label: distance, % variance;\ngrey = under {100 * info['min_var']:.0f}% variance, not compared)",
                     fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
        ax2 = fig.add_subplot(gs[0, half:])
        mz, ld = np.asarray(info["mz"]), np.asarray(info["loading"])
        ax2.vlines(mz, 0, ld, color=PAL[2], lw=1.0)
        ax2.axhline(0, color="#555", lw=0.6)
        for j in np.argsort(-np.abs(ld))[:8]:
            ax2.annotate(f"{mz[j]:g}", (mz[j], ld[j]), textcoords="offset points", xytext=(0, 4 if ld[j] >= 0 else -11),
                         ha="center", fontsize=8)
        ax2.set_xlabel("m/z", fontsize=10)
        ax2.set_ylabel("loading", fontsize=10)
        ax2.set_title(f"Loadings of PC{pc + 1} ({100 * evr[pc]:.1f}% of the variance):\nthe m/z to analyse", fontsize=10, fontweight="bold")
        ax2.grid(alpha=0.3)
        for r_ in range(nG):
            for c_ in range(max(2, nG)):
                a = fig.add_subplot(gs[r_ + 1, c_])
                if c_ > r_:
                    a.set_visible(False)
                    continue
                i, j = shown[r_ + 1], shown[c_]
                cen = {}
                for g in (A, B):
                    m = lab == g
                    a.scatter(S[m, j], S[m, i], s=40, c=col[g], marker=mk[g], edgecolor="white", lw=0.5, zorder=3,
                              label=f"{g} (n={int(m.sum())})")
                    cen[g] = (S[m, j].mean(), S[m, i].mean())
                a.plot([cen[A][0], cen[B][0]], [cen[A][1], cen[B][1]], ls="--", lw=1.0, color="#333", zorder=2)
                for g in (A, B):
                    a.scatter(*cen[g], s=230, marker="*", c=col[g], edgecolor="black", lw=1.0, zorder=5)
                a.grid(alpha=0.3)
                a.tick_params(labelsize=7)
                a.set_xlabel(f"PC{j + 1} ({100 * evr[j]:.1f}%)", fontsize=9)
                a.set_ylabel(f"PC{i + 1} ({100 * evr[i]:.1f}%)", fontsize=9)
                if r_ == 0 and c_ == 0:
                    a.legend(fontsize=7, loc="best")
                if pc in (i, j):
                    for sp in a.spines.values():
                        sp.set_edgecolor("#c53030")
                        sp.set_linewidth(2.0)
        fig.suptitle(f"{info['title']}: PC{pc + 1} is the closest PC (distance {dz[pc]:.2f} SD)\n"
                     f"bin {best['bin']:g}, NBR \u2265 {best['ratio_min']:g}, TIC \u2265 {100 * best['frac_min']:g}%, {best['n_features']} bins",
                     fontsize=11, fontweight="bold")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=_dpi_for(fig, hi=100), bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

