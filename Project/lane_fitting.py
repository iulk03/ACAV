import matplotlib.pyplot as plt
import numpy as np
import cv2
from lane_pipeline import X_RANGE, Z_RANGE, PX_PER_M

# ---------------- 1) Estrazione rette: RANSAC e voto direzionale ----------------
MARGIN_PX = 6               # esclude i pixel troppo vicini ai bordi della BEV
INLINER_TRESHOLD_M = 0.06   # soglia in metri per essere inlier
MIN_SEPARATION_M = 4.0      # estensione minima in z per coppia RANSAC e rifinitura pendenza
SUCCESS_PROBABILITY = 0.99  # probabilita' di successo RANSAC
MAX_ITER = 500              # iterazioni massime RANSAC
MIN_INLIERS = 25            # punti minimi per retta / parabola
MAX_SLOPE = 0.55            # pendenza massima plausibile |dx/dz| (~29 gradi)
SLOPE_TOL = 0.10            # scarto massimo di pendenza da riferimento o tra i due bordi
DIR_AGREE = 0.15            # scarto massimo di pendenza tra bordi sinistro e destro di una maschera

N_CANDIDATES = 5            # numero massimo di rette candidate da estrarre
VOTE_BIN_M = 0.10           # larghezza dei bin dell'istogramma laterale raddrizzato
VOTE_MIN_ROWS = 20          # righe BEV distinte minime per avere un picco candidato
VOTE_NMS_M = 0.35           # soppressione non-massimi e semi-larghezza banda di purezza (m)
VOTE_BAND_M = 0.15          # banda attorno al picco / modello parabolico per rifinitura e crescita

# ---------------- 2) Fit parabolico e traiettoria ----------------
MIN_POLY_SPAN_FRAC = 0.35   # frazione minima della profondita' BEV per accettare una parabola
MAX_CURVATURE = 0.05        # curvatura massima |kappa| [1/m] (R >= 20 m)
CURV_AGREE = 0.01           # differenza massima |c_sx - c_dx| (e curvatura minima per bordi maschera)
LOOKAHEAD_M = 12.0          # distanza di lookahead d_la dall'asse posteriore al punto target (m)
EGO_Z_M = 0.0               # origine longitudinale BEV (usata da obstacle_detection)
REAR_AXLE_Z_M = -0.81       # posizione longitudinale asse posteriore nel frame BEV (da Tr_imu_to_velo)
WHEELBASE_M = 2.71          # passo VW Passat B6 KITTI: distanza asse posteriore-anteriore (m)
STEERING_RATIO = 16.0       # rapporto di sterzo nominale volante/ruote (VW Passat B6 ~16:1)
COG_Z_M = REAR_AXLE_Z_M + 0.5 * WHEELBASE_M  # baricentro (CoG) stimato a meta' passo nel frame BEV (m)
CAM_DRAW_START_Z_M = 4.5    # inizio disegno della traiettoria in avanti (m)

# ---------------- 3) Selezione unificata della corsia ego ----------------
Z_REF = 0.5 * (Z_RANGE[0] + Z_RANGE[1])
LANE_WIDTH_M = 3.2          # larghezza nominale di una corsia (m)
LANE_W_MIN = 2.35           # larghezza minima plausibile (m)
LANE_W_MAX = 4.2            # larghezza massima senza conferma della guida ego (m)
EGO_GUIDE_MAX_W_M = 5.5     # oltre questa larghezza (p75) la maschera ego copre tutta la strada -> declassata
MASK_MIN_ROWS = 40          # righe minime valide per fittare un bordo di maschera
CAR_TOL_M = 0.15            # tolleranza laterale per il vincolo di auto dentro la corsia (m)
HALF_CAR_M = 0.70           # semi-larghezza minima attorno a x=0 per lati stimati e ostacoli laterali (m)
W_SUPPORT_CAP = 220.0       # tetto al supporto pesato di una singola retta
W_CENTER = 55.0             # penalita' per metro di scostamento del centro corsia dal veicolo
W_WIDTH = 120.0             # penalita' per metro di scostamento da LANE_WIDTH_M
W_GUIDE = 80.0              # penalita' per metro di disaccordo con i bordi della guida ego
GUIDE_REJECT_M = 1.0        # scarto massimo (m) ammesso rispetto a una guida ego affidabile
ROAD_MIN_FRAC = 0.70        # frazione minima della corsia che deve ricadere nella road_mask
W_ROAD = 300.0              # penalita' per frazione fuori strada (oltre una tolleranza di bordo del 5%)

# ---------------- 4) Integrazione ostacoli ----------------
OBS_BORDER_TOL_PX = 2       # tolleranza (px) attorno a obs_body per ignorare i rientri della U-Net
W_OBS_SLICE = 250.0         # penalita' se un bordo corsia attraversa fisicamente un veicolo
W_OBS_PARKED = 120.0        # penalita' se una corsia ingloba un veicolo laterale/parcheggiato

N_ROWS = int(round((Z_RANGE[1] - Z_RANGE[0]) * PX_PER_M))
_Z_ROW = Z_RANGE[1] - np.arange(N_ROWS) / PX_PER_M


# ---------------- da immagine binaria a coordinate strada ----------------
def points_in_meters(img_tresh, px_per_m=PX_PER_M, x_range=X_RANGE, z_range=Z_RANGE, margin_px=MARGIN_PX):
    height, width = img_tresh.shape
    row, column = np.nonzero(img_tresh)
    ok = (row >= margin_px) & (row < height - margin_px) & (column >= margin_px) & (column < width - margin_px)
    row, column = row[ok], column[ok]
    x = x_range[0] + column / px_per_m
    z = z_range[1] - row / px_per_m
    return dict(x=x, z=z)


def near_weights(pts):
    """Per-point weight: 3.0 at the closest z, linearly down to 1.0 at the farthest z."""
    t = (Z_RANGE[1] - pts[:, 1]) / (Z_RANGE[1] - Z_RANGE[0])
    return 1.0 + 2.0 * np.clip(t, 0.0, 1.0)


W_ROW = near_weights(np.column_stack((np.zeros(N_ROWS), _Z_ROW)))


# ---------------- RANSAC e voto direzionale (estrazione rette candidate) ----------------
def n_iteration(p, w, n_points=2):
    w_n = w ** n_points
    if w_n >= 1.0:
        return 1
    if w_n <= 0.0:
        return MAX_ITER
    return int(np.ceil(np.log(1.0 - p) / np.log(1.0 - w_n)))


def line_distance(points, a, b):
    return np.abs(points[:, 0] - (a * points[:, 1] + b)) / np.sqrt(a ** 2 + 1)


def slope_ok(a, slope_ref=None, max_slope=MAX_SLOPE, tol=SLOPE_TOL):
    return abs(a) <= max_slope if slope_ref is None else abs(a - slope_ref) <= tol


def ransac(points, threshold=INLINER_TRESHOLD_M, min_inliers=MIN_INLIERS, max_iter=MAX_ITER,
           p=SUCCESS_PROBABILITY, max_slope=MAX_SLOPE, sep_min=MIN_SEPARATION_M, seed=0, slope_ref=None):
    N = len(points)
    if N < max(2, min_inliers):
        return None
    rng = np.random.default_rng(seed)
    best, n_best, best_mask = None, 0, None
    k, n_iter, attempts = max_iter, 0, 0
    while n_iter < min(k, max_iter) and attempts < 50 * max_iter:
        attempts += 1
        i, j = rng.integers(0, N, size=2)
        dz = points[j, 1] - points[i, 1]
        if abs(dz) < sep_min:
            continue
        a = (points[j, 0] - points[i, 0]) / dz
        if not slope_ok(a, slope_ref, max_slope):
            continue
        b = points[i, 0] - a * points[i, 1]
        n_iter += 1
        inliers = line_distance(points, a, b) <= threshold
        n_inliers = int(inliers.sum())
        if n_inliers > n_best:
            best, n_best, best_mask = (a, b), n_inliers, inliers
            k = n_iteration(p, n_best / N)
    if best is None or n_best < min_inliers:
        return None
    a, b = np.polyfit(points[best_mask, 1], points[best_mask, 0], 1)
    if not slope_ok(a, slope_ref, max_slope):
        return None
    best_mask = line_distance(points, a, b) <= threshold
    if int(best_mask.sum()) < min_inliers:
        return None
    return dict(a=float(a), b=float(b), inliers=best_mask, n_iter=n_iter)


def score_candidate(pts, rows_all, a, b):
    """Supporto pesato per una retta candidata: righe distinte pesate per distanza * purezza^2.
    La purezza (punti inlier / punti nella banda +-VOTE_NMS_M) penalizza ombre maculate, crepe e zigzag."""
    d = line_distance(pts, a, b)
    inl = d <= INLINER_TRESHOLD_M
    if not inl.any():
        return None
    rows_in = np.unique(rows_all[inl])
    in_z = (rows_all >= rows_in.min()) & (rows_all <= rows_in.max())
    n_wide = int(((d <= VOTE_NMS_M) & in_z).sum())
    purity = int(inl.sum()) / max(n_wide, 1)
    return dict(a=float(a), b=float(b), inliers=inl, n_iter=0, w_inl=float(W_ROW[rows_in].sum()) * purity ** 2)


def ransac_1pt(points, slope, threshold=INLINER_TRESHOLD_M, min_inliers=MIN_INLIERS,
               max_iter=MAX_ITER, p=SUCCESS_PROBABILITY, seed=0):
    """RANSAC adattivo a 1 punto con pendenza nota (1 parametro b -> n_points=1):
    estrae tratteggi corti paralleli senza limiti di estensione minima sep_min."""
    N = len(points)
    if N < max(1, min_inliers):
        return None
    rng = np.random.default_rng(seed)
    a = float(slope)
    best_b, n_best, best_mask = None, 0, None
    k, n_iter = max_iter, 0
    while n_iter < min(k, max_iter):
        i = int(rng.integers(0, N))
        b = float(points[i, 0] - a * points[i, 1])
        n_iter += 1
        inliers = line_distance(points, a, b) <= threshold
        n_inliers = int(inliers.sum())
        if n_inliers > n_best:
            best_b, n_best, best_mask = b, n_inliers, inliers
            k = n_iteration(p, n_best / N, n_points=1)
    if best_b is None or n_best < min_inliers:
        return None
    b = float(np.median(points[best_mask, 0] - a * points[best_mask, 1]))
    best_mask = line_distance(points, a, b) <= threshold
    if int(best_mask.sum()) < min_inliers:
        return None
    return dict(a=a, b=b, inliers=best_mask, n_iter=n_iter)


def find_candidates(points, n=N_CANDIDATES, slope_ref=None):
    """Estrattore primario basato su RANSAC adattivo (algoritmico):
      1) Passaggio 1: RANSAC a 2 punti (sep_min=MIN_SEPARATION_M) per estrarre tutte le strisce principali,
         filtrando gli spigoli trasversali/ombre fuori tolleranza rispetto a slope_ref (se noto).
      2) Passaggio 2: sui punti rimasti, RANSAC a 1 punto parallelo alla linea dominante trovata al
         passaggio 1 (o ripiego slope_ref) per catturare anche tratteggi corti (< 4 m)."""
    if len(points) < MIN_INLIERS:
        return []
    rows_all = np.clip(np.round((Z_RANGE[1] - points[:, 1]) * PX_PER_M).astype(int), 0, N_ROWS - 1)
    cands = []
    remaining = np.arange(len(points))

    for _ in range(n):
        if len(remaining) < MIN_INLIERS:
            break
        sub = points[remaining]
        r = ransac(sub, slope_ref=slope_ref, sep_min=MIN_SEPARATION_M)
        if r is None:
            break
        cand = score_candidate(points, rows_all, r["a"], r["b"])
        if cand is not None:
            cand["n_iter"] = r["n_iter"]
            cands.append(cand)
        remaining = remaining[line_distance(sub, r["a"], r["b"]) > VOTE_NMS_M]

    if len(cands) < n and len(remaining) >= MIN_INLIERS:
        strong = [c for c in cands if c["w_inl"] >= W_SUPPORT_CAP]
        slope_hint = max(strong, key=lambda c: c["w_inl"])["a"] if strong else slope_ref
        if slope_hint is not None:
            for _ in range(n - len(cands)):
                if len(remaining) < MIN_INLIERS:
                    break
                sub = points[remaining]
                r = ransac_1pt(sub, slope_hint)
                if r is None and slope_ref is not None and slope_ref != slope_hint:
                    r = ransac_1pt(sub, slope_ref)
                if r is None:
                    break
                cand = score_candidate(points, rows_all, r["a"], r["b"])
                if cand is not None:
                    cand["n_iter"] = r["n_iter"]
                    cands.append(cand)
                remaining = remaining[line_distance(sub, r["a"], r["b"]) > VOTE_NMS_M]
    return cands


def vote_candidates(pts, a_ref, n=N_CANDIDATES):
    """Candidate lines guided by road slope a_ref via straightened lateral histogram u = x - a_ref * z."""
    if len(pts) < VOTE_MIN_ROWS:
        return []
    rows_all = np.clip(np.round((Z_RANGE[1] - pts[:, 1]) * PX_PER_M).astype(int), 0, N_ROWS - 1)
    remaining = np.ones(len(pts), dtype=bool)
    cands = []
    a_paint = None
    for _ in range(n):
        rem_pts = pts[remaining]
        if len(rem_pts) < VOTE_MIN_ROWS:
            break
        u = rem_pts[:, 0] - a_ref * rem_pts[:, 1]
        rows = rows_all[remaining]
        u0 = u.min()
        bins = ((u - u0) / VOTE_BIN_M).astype(int)
        nb = int(bins.max()) + 1

        occ = np.zeros((nb + 2, N_ROWS), bool)
        occ[bins + 1, rows] = True
        occ3 = occ[:-2] | occ[1:-1] | occ[2:]
        count = occ3.sum(1)
        score = (occ3 * W_ROW).sum(1)
        score[count < VOTE_MIN_ROWS] = 0.0

        b_idx = int(np.argmax(score))
        if score[b_idx] <= 0:
            break
        u_c = u0 + (b_idx + 0.5) * VOTE_BIN_M
        near = np.abs(u - u_c) <= VOTE_BAND_M
        sel = rem_pts[near]
        a, c = float(a_ref), float(np.median(sel[:, 0] - a_ref * sel[:, 1]))
        tight = sel[np.abs(sel[:, 0] - (a * sel[:, 1] + c)) <= INLINER_TRESHOLD_M]
        fitted = False
        if len(tight) >= MIN_INLIERS and np.ptp(tight[:, 1]) >= MIN_SEPARATION_M:
            a_fit, c_fit = np.polyfit(tight[:, 1], tight[:, 0], 1)
            if abs(a_fit - a_ref) <= SLOPE_TOL:
                a, c = float(a_fit), float(c_fit)
                fitted = True
        elif len(tight) > 0:
            zc, xc = float(np.mean(tight[:, 1])), float(np.mean(tight[:, 0]))
            cone = np.abs(rem_pts[:, 0] - (a_ref * (rem_pts[:, 1] - zc) + xc)) <= INLINER_TRESHOLD_M + SLOPE_TOL * np.abs(rem_pts[:, 1] - zc)
            r = ransac(rem_pts[cone], slope_ref=a_ref)
            if r is not None:
                row_weight = lambda aa, cc: W_ROW[np.unique(rows[line_distance(rem_pts, aa, cc) <= INLINER_TRESHOLD_M])].sum()
                if row_weight(r["a"], r["b"]) > 1.2 * row_weight(a, c):
                    a, c = r["a"], r["b"]
                    fitted = True
        if not fitted and a_paint is not None and len(tight) > 0:
            a, c = a_paint, float(np.median(tight[:, 0] - a_paint * tight[:, 1]))

        cand = score_candidate(pts, rows_all, a, c)
        if cand is None:
            remaining[np.flatnonzero(remaining)[near]] = False
            continue
        if fitted and a_paint is None and cand["w_inl"] >= W_SUPPORT_CAP:
            a_paint = a
        cands.append(cand)
        remaining &= line_distance(pts, a, c) > VOTE_NMS_M
    return cands


# ---------------- fit parabolico (linee di vernice e bordi maschera curvi) ----------------
def grow_support(p0, pts):
    """Grow support along a curve starting from straight RANSAC inliers."""
    depth = Z_RANGE[1] - Z_RANGE[0]
    zlo, zhi = float(p0[:, 1].min()), float(p0[:, 1].max())
    a, b = np.polyfit(p0[:, 1], p0[:, 0], 1)
    coef = np.array([0.0, a, b])
    p = p0
    for _ in range(4):
        zlo, zhi = max(Z_RANGE[0], zlo - 2.0), min(Z_RANGE[1], zhi + 2.0)
        near = (pts[:, 1] >= zlo) & (pts[:, 1] <= zhi) & (np.abs(pts[:, 0] - np.polyval(coef, pts[:, 1])) <= VOTE_BAND_M)
        q = pts[near]
        if len(q) < MIN_INLIERS:
            break
        if np.ptp(q[:, 1]) >= MIN_POLY_SPAN_FRAC * depth:
            new = np.polyfit(q[:, 1], q[:, 0], 2)
        else:
            new = np.array([0.0, *np.polyfit(q[:, 1], q[:, 0], 1)])
        if abs(2 * new[0]) > MAX_CURVATURE:
            break
        converged = len(q) == len(p) and np.allclose(new, coef, atol=1e-4)
        p, coef = q, new
        if converged:
            break
    return p


def fit_boundary_poly(line, pts, allow_weak=False):
    """Quadratic x = c*z^2 + a*z + b for a detected line or a curved mask border."""
    straight = dict(c=0.0, a=line["a"], b=line["b"], zr=Z_RANGE, kind="weak")
    is_mask = False
    if line.get("inliers") is not None:
        p0, pool = pts[line["inliers"]], pts
    elif line.get("mask_pts") is not None and line.get("mask_inliers") is not None:
        p0, pool = line["mask_pts"][line["mask_inliers"]], line["mask_pts"]
        is_mask = True
    else:
        return straight
    if len(p0) < MIN_INLIERS:
        return straight
    p = grow_support(p0, pool)
    if len(p) < MIN_INLIERS or np.ptp(p[:, 1]) < MIN_POLY_SPAN_FRAC * (Z_RANGE[1] - Z_RANGE[0]):
        return straight
    straight["kind"] = "straight"
    z, x = p[:, 1], p[:, 0]
    c, a, b = np.polyfit(z, x, 2)
    if abs(2 * c) > MAX_CURVATURE:
        return straight
    rss_lin = np.sum((x - np.polyval(np.polyfit(z, x, 1), z)) ** 2)
    rss_quad = np.sum((x - np.polyval([c, a, b], z)) ** 2)
    weak_straight = (not is_mask) and line.get("w_inl", 0.0) < W_GUIDE
    if weak_straight and not allow_weak:
        return straight
    if is_mask or weak_straight:
        if abs(c) < CURV_AGREE or rss_quad > 0.25 * rss_lin:
            if is_mask and len(pool) >= MASK_MIN_ROWS:
                za, xa = pool[:, 1], pool[:, 0]
                ca, aa, ba = np.polyfit(za, xa, 2)
                if CURV_AGREE <= abs(ca) <= 0.5 * MAX_CURVATURE:
                    rl_a = np.sum((xa - np.polyval(np.polyfit(za, xa, 1), za)) ** 2)
                    rq_a = np.sum((xa - np.polyval([ca, aa, ba], za)) ** 2)
                    if rq_a <= 0.20 * rl_a and float(np.max(np.abs(xa - np.polyval([ca, aa, ba], za)))) <= 2.0 * VOTE_BAND_M:
                        return dict(c=float(ca), a=float(aa), b=float(ba), zr=(float(za.min()), float(za.max())),
                                    kind="curved", n=int(len(pool)), rq_rl=float(rq_a / max(rl_a, 1e-9)))
            return straight
    elif rss_quad > 0.40 * rss_lin:
        return straight
    return dict(c=float(c), a=float(a), b=float(b), zr=(float(z.min()), float(z.max())),
                kind="curved", n=int(len(p)), rq_rl=float(rss_quad / max(rss_lin, 1e-9)))


def _geom_curvature_ok(c, a, z_mid):
    """Verifica la curvatura geometrica reale |kappa| = |2c| / (1 + x'(z)^2)^(3/2) <= MAX_CURVATURE."""
    slope = 2.0 * c * z_mid + a
    kappa = abs(2.0 * c) / (1.0 + slope ** 2) ** 1.5
    return kappa <= MAX_CURVATURE and abs(2.0 * c) <= 1.5 * MAX_CURVATURE


def _grow_seeded_curve(p0, pts, c_seed):
    """Cresce il supporto curvo di un candidato partendo dalla curvatura di una linea parallela."""
    depth = Z_RANGE[1] - Z_RANGE[0]
    zlo, zhi = float(p0[:, 1].min()), float(p0[:, 1].max())
    a_s, b_s = np.polyfit(p0[:, 1], p0[:, 0] - c_seed * p0[:, 1] ** 2, 1)
    coef = np.array([c_seed, a_s, b_s])
    if float(np.mean(np.abs(p0[:, 0] - np.polyval(coef, p0[:, 1])))) > INLINER_TRESHOLD_M:
        return None, None
    p = p0
    for _ in range(5):
        z_p_lo, z_p_hi = float(p[:, 1].min()), float(p[:, 1].max())
        zlo, zhi = max(Z_RANGE[0], zlo - 2.0), min(Z_RANGE[1], zhi + 2.0)
        d_cur = np.abs(pts[:, 0] - np.polyval(coef, pts[:, 1]))
        in_old = (pts[:, 1] >= z_p_lo) & (pts[:, 1] <= z_p_hi)
        band = np.where(in_old, VOTE_BAND_M, 2.5 * VOTE_BAND_M)
        near = (pts[:, 1] >= zlo) & (pts[:, 1] <= zhi) & (d_cur <= band)
        q = pts[near]
        if len(q) < MIN_INLIERS or np.ptp(q[:, 1]) < MIN_POLY_SPAN_FRAC * depth:
            break
        new = np.polyfit(q[:, 1], q[:, 0], 2)
        if not _geom_curvature_ok(new[0], new[1], float(np.mean(q[:, 1]))):
            break
        q_tight = pts[
            (pts[:, 1] >= zlo) & (pts[:, 1] <= zhi)
            & (np.abs(pts[:, 0] - np.polyval(new, pts[:, 1])) <= VOTE_BAND_M)
        ]
        if len(q_tight) < MIN_INLIERS or np.ptp(q_tight[:, 1]) < MIN_POLY_SPAN_FRAC * depth:
            break
        new = np.polyfit(q_tight[:, 1], q_tight[:, 0], 2)
        if not _geom_curvature_ok(new[0], new[1], float(np.mean(q_tight[:, 1]))):
            break
        converged = len(q_tight) == len(p) and np.allclose(new, coef, atol=1e-4)
        p, coef = q_tight, new
        if converged:
            break
    if p is p0 or len(p) <= len(p0) or np.ptp(p[:, 1]) < MIN_POLY_SPAN_FRAC * depth:
        return None, None
    return p, coef


def upgrade_curved_cands(cands, pts):
    """Calcola il supporto curvo lungo la parabola per candidati chiaramente curvi (|c|>=CURV_AGREE, rq/rl<=0.25)."""
    if not cands or len(pts) == 0:
        return
    rows_all = np.clip(np.round((Z_RANGE[1] - pts[:, 1]) * PX_PER_M).astype(int), 0, N_ROWS - 1)
    for c in cands:
        p = fit_boundary_poly(c, pts, allow_weak=True)
        if p["kind"] != "curved" or abs(p["c"]) < CURV_AGREE or p.get("rq_rl", 1.0) > 0.25:
            continue
        x_hat = boundary_x(p, pts[:, 1])
        d = np.abs(pts[:, 0] - x_hat)
        inl = (d <= INLINER_TRESHOLD_M) & (pts[:, 1] >= p["zr"][0]) & (pts[:, 1] <= p["zr"][1])
        if int(inl.sum()) < MIN_INLIERS:
            continue
        rows_in = np.unique(rows_all[inl])
        in_z = (rows_all >= rows_in.min()) & (rows_all <= rows_in.max())
        n_wide = int(((d <= VOTE_NMS_M) & in_z).sum())
        purity = int(inl.sum()) / max(n_wide, 1)
        w_crv = float(W_ROW[rows_in].sum()) * purity ** 2
        if max(w_crv, c["w_inl"]) < W_GUIDE:
            continue
        c["poly"] = p
        if w_crv > c["w_inl"]:
            c["w_inl"] = w_crv
    # Propaga la parabola da un candidato fortemente curvo a linee parallele occluse vicino all'auto
    curved_refs = [c for c in cands if c.get("poly") is not None and abs(c["poly"]["c"]) >= CURV_AGREE]
    if not curved_refs:
        return
    def _propagate_from(refs, min_w):
        for c in cands:
            if c.get("poly") is not None or c["w_inl"] < min_w:
                continue
            inl_pts = pts[c["inliers"]]
            if len(inl_pts) < MIN_INLIERS or float(inl_pts[:, 1].min()) <= Z_RANGE[0] + 3.0:
                continue
            zm = float(np.mean(inl_pts[:, 1]))
            xm = c["a"] * zm + c["b"]
            for ref in refs:
                if abs(c["a"] - ref["a"]) > SLOPE_TOL:
                    continue
                rp = ref["poly"]
                cand_p = dict(rp)
                cand_p["b"] = rp["b"] + (xm - float(boundary_x(rp, np.array([zm]))[0]))
                if float(np.mean(np.abs(inl_pts[:, 0] - boundary_x(cand_p, inl_pts[:, 1])))) <= INLINER_TRESHOLD_M:
                    c["poly"] = cand_p
                    d = np.abs(pts[:, 0] - boundary_x(cand_p, pts[:, 1]))
                    inl = (d <= INLINER_TRESHOLD_M) & (pts[:, 1] >= cand_p["zr"][0]) & (pts[:, 1] <= cand_p["zr"][1])
                    if int(inl.sum()) >= MIN_INLIERS:
                        rows_in = np.unique(rows_all[inl])
                        in_z = (rows_all >= rows_in.min()) & (rows_all <= rows_in.max())
                        n_wide = int(((d <= VOTE_NMS_M) & in_z).sum())
                        purity = int(inl.sum()) / max(n_wide, 1)
                        c["w_inl"] = max(c["w_inl"], float(W_ROW[rows_in].sum()) * purity ** 2)
                    break

    _propagate_from(curved_refs, W_GUIDE)
    # Se un lato curvo esce presto dalla BEV, usa la sua curvatura come seed per crescere bordi paralleli piu' estesi
    seeded_refs = []
    for c in cands:
        if c.get("poly") is not None or c["w_inl"] < W_GUIDE:
            continue
        inl_pts = pts[c["inliers"]]
        if len(inl_pts) < MIN_INLIERS:
            continue
        for ref in curved_refs:
            if abs(c["a"] - ref["a"]) > SLOPE_TOL:
                continue
            rp = ref["poly"]
            p_g, coef = _grow_seeded_curve(inl_pts, pts, rp["c"])
            if p_g is None or coef[0] * rp["c"] <= 0.0:
                continue
            z, x = p_g[:, 1], p_g[:, 0]
            rl = float(np.sum((x - np.polyval(np.polyfit(z, x, 1), z)) ** 2))
            rq = float(np.sum((x - np.polyval(coef, z)) ** 2))
            if abs(coef[0]) < CURV_AGREE or rq > 0.25 * rl:
                continue
            poly = dict(
                c=float(coef[0]), a=float(coef[1]), b=float(coef[2]),
                zr=(float(z.min()), float(z.max())), kind="curved",
                n=int(len(p_g)), rq_rl=float(rq / max(rl, 1e-9)),
            )
            x_hat = boundary_x(poly, pts[:, 1])
            slope_hat = 2.0 * poly["c"] * np.clip(pts[:, 1], *poly["zr"]) + poly["a"]
            d_perp = np.abs(pts[:, 0] - x_hat) / np.hypot(1.0, slope_hat)
            inl = (d_perp <= INLINER_TRESHOLD_M) & (pts[:, 1] >= poly["zr"][0]) & (pts[:, 1] <= poly["zr"][1])
            if int(inl.sum()) < MIN_INLIERS:
                continue
            rows_in = np.unique(rows_all[inl])
            in_z = (rows_all >= rows_in.min()) & (rows_all <= rows_in.max())
            n_wide = int(((d_perp <= VOTE_NMS_M) & in_z).sum())
            purity = int(inl.sum()) / max(n_wide, 1)
            w_crv = float(W_ROW[rows_in].sum()) * purity ** 2
            if max(w_crv, c["w_inl"]) >= W_GUIDE:
                c["poly"] = poly
                c["w_inl"] = max(c["w_inl"], w_crv)
                seeded_refs.append(c)
                break
    if seeded_refs:
        _propagate_from(seeded_refs, 0.5 * W_GUIDE)


def boundary_x(line, z=_Z_ROW):
    """x del bordo per ogni z: parabola dentro il supporto, tangente lineare fuori."""
    zc = np.clip(z, *line["zr"])
    c = line["c"]
    return c * zc ** 2 + line["a"] * zc + line["b"] + (2 * c * zc + line["a"]) * (z - zc)


def curved_pair(l, r, pts):
    """Fit parabolico dei due bordi con condivisione della curvatura."""
    raw = (l, r)
    curved = [x["poly"] if (x.get("poly") is not None and (x["poly"]["c"] != 0.0 or x.get("inliers") is None))
              else fit_boundary_poly(x, pts) for x in raw]
    has_pts = [x.get("inliers") is not None or x.get("mask_inliers") is not None or
               (x.get("poly") is not None and x["poly"]["c"] != 0.0) for x in raw]
    for i in (0, 1):
        if not has_pts[i] and has_pts[1 - i]:
            other = curved[1 - i]
            curved[i] = dict(
                c=other["c"],
                a=other["a"] + (raw[i]["a"] - raw[1 - i]["a"]),
                b=other["b"] + (raw[i]["b"] - raw[1 - i]["b"]),
                zr=other["zr"],
            )
    for i in (0, 1):
        j = 1 - i
        strong_crv = raw[j].get("poly") is not None and (
            raw[j].get("w_inl", 0.0) >= W_SUPPORT_CAP
            or (raw[j].get("w_inl", 0.0) >= 0.5 * W_SUPPORT_CAP and curved[j].get("rq_rl", 1.0) <= 0.15)
        )
        if (curved[i]["c"] == 0.0 and curved[j]["c"] != 0.0
                and raw[i].get("inliers") is None
                and raw[j].get("inliers") is not None
                and (abs(curved[j]["c"]) <= CURV_AGREE or strong_crv)):
            other = curved[j]
            z_n = Z_RANGE[0]
            dx_n = (raw[i]["a"] * z_n + raw[i]["b"]) - float(boundary_x(other, np.array([z_n]))[0])
            curved[i] = dict(c=other["c"], a=other["a"], b=other["b"] + dx_n, zr=other["zr"])
    if abs(curved[0]["c"] - curved[1]["c"]) > CURV_AGREE:
        curved = [dict(c=0.0, a=x["a"], b=x["b"], zr=Z_RANGE) for x in raw]
    return curved


# ---------------- bordi di maschera e selezione unificata della corsia ----------------
def x_at(line, z=Z_REF):
    return line["a"] * z + line["b"]


def eval_x(line, z, use_poly=True):
    """x(z) usando la parabola gia' fittata (per bordi maschera curvi) oppure la retta."""
    poly = line.get("poly") if use_poly else None
    if poly is not None and poly["c"] != 0.0:
        return float(boundary_x(poly, np.array([z]))[0])
    return float(line["a"] * z + line["b"])


def is_lead_box(box, slope=0.0):
    """True se l'ostacolo e' un veicolo davanti nella nostra corsia (non parcheggiato di lato)."""
    dx = slope * box["z_min"]
    x_lo, x_hi = box["x_min"] - dx, box["x_max"] - dx
    return abs(0.5 * (x_lo + x_hi)) < HALF_CAR_M or (x_lo < 0.5 * HALF_CAR_M and x_hi > -0.5 * HALF_CAR_M)


def clip_side_obstacles(mask, obs_body, obs_boxes, slope=0.0):
    """Ritaglia i veicoli parcheggiati lateralmente dalla maschera BEV cosi' il bordo corsia li costeggia."""
    if mask is None or not mask.any() or not obs_boxes:
        return mask, obs_body
    m = mask.copy()
    ob = obs_body.copy() if obs_body is not None else None
    h, w = m.shape
    for box in obs_boxes:
        if is_lead_box(box, slope):
            continue
        r0 = max(0, int(round((Z_RANGE[1] - box["z_max"]) * PX_PER_M)))
        r1 = min(h, int(round((Z_RANGE[1] - box["z_min"]) * PX_PER_M)))
        if r1 <= r0:
            continue
        if box["x_min"] > 0.0:
            if slope > 0.0:
                for r in range(r0, r1):
                    z_r = Z_RANGE[1] - r / PX_PER_M
                    c = int(round((box["x_min"] + slope * max(0.0, z_r - box["z_min"]) - X_RANGE[0]) * PX_PER_M))
                    if 0 < c < w:
                        m[r, c:] = 0
                        if ob is not None:
                            ob[r, max(0, c - OBS_BORDER_TOL_PX - 1):min(w, c + OBS_BORDER_TOL_PX + 1)] = 0
            else:
                c = int(round((box["x_min"] - X_RANGE[0]) * PX_PER_M))
                if 0 < c < w:
                    m[r0:r1, c:] = 0
                    if ob is not None:
                        ob[r0:r1, max(0, c - OBS_BORDER_TOL_PX - 1):min(w, c + OBS_BORDER_TOL_PX + 1)] = 0
        elif box["x_max"] < 0.0:
            if slope < 0.0:
                for r in range(r0, r1):
                    z_r = Z_RANGE[1] - r / PX_PER_M
                    c = int(round((box["x_max"] + slope * max(0.0, z_r - box["z_min"]) - X_RANGE[0]) * PX_PER_M))
                    if 0 < c < w:
                        m[r, :c] = 0
                        if ob is not None:
                            ob[r, max(0, c - OBS_BORDER_TOL_PX - 1):min(w, c + OBS_BORDER_TOL_PX + 1)] = 0
            else:
                c = int(round((box["x_max"] - X_RANGE[0]) * PX_PER_M))
                if 0 < c < w:
                    m[r0:r1, :c] = 0
                    if ob is not None:
                        ob[r0:r1, max(0, c - OBS_BORDER_TOL_PX - 1):min(w, c + OBS_BORDER_TOL_PX + 1)] = 0
    return m, ob


def mask_border_line(mask, side, obs_body=None, source="road", max_slope=MAX_SLOPE):
    """Fit x = a*z + b (piu' parabola se curvo) sul bordo sinistro/destro di una maschera BEV."""
    if mask is None or not mask.any():
        return None
    h, w = mask.shape
    pts = []
    for r in range(MARGIN_PX, h - MARGIN_PX):
        cols = np.flatnonzero(mask[r])
        if len(cols) == 0:
            continue
        c = cols[0] if side == "left" else cols[-1]
        if c <= MARGIN_PX or c >= w - 1 - MARGIN_PX:
            continue
        if obs_body is not None and obs_body[r, max(0, c - OBS_BORDER_TOL_PX):min(w, c + OBS_BORDER_TOL_PX + 1)].any():
            continue
        pts.append((X_RANGE[0] + c / PX_PER_M, Z_RANGE[1] - r / PX_PER_M))
    if len(pts) < MASK_MIN_ROWS:
        return None
    arr = np.array(pts)
    res = ransac(arr, min_inliers=MASK_MIN_ROWS, max_slope=max_slope)
    if res is None and source == "road":
        res = ransac(arr, threshold=2.0 * INLINER_TRESHOLD_M, min_inliers=MASK_MIN_ROWS, max_slope=max_slope)
    if res is None:
        return None
    res["stimata"] = True
    res["source"] = source
    res["mask_pts"] = arr
    res["mask_inliers"] = res["inliers"]
    res["inliers"] = None
    res["poly"] = fit_boundary_poly(res, None)
    if res["poly"]["c"] != 0.0 and int(res["mask_inliers"].sum()) < 0.60 * len(arr):
        p = res["poly"]
        zs = np.linspace(*p["zr"], 20)
        a_f, b_f = np.polyfit(zs, boundary_x(p, zs), 1)
        if abs(a_f) <= max_slope:
            res["a"], res["b"] = float(a_f), float(b_f)
    if source == "road" and res["poly"]["c"] == 0.0 and int(res["mask_inliers"].sum()) < 0.60 * len(arr):
        res2 = ransac(arr, threshold=2.0 * INLINER_TRESHOLD_M, min_inliers=MASK_MIN_ROWS, max_slope=max_slope)
        if res2 is not None and int(res2["inliers"].sum()) >= 0.75 * len(arr):
            res2["stimata"] = True
            res2["source"] = source
            res2["mask_pts"] = arr
            res2["mask_inliers"] = res2["inliers"]
            res2["inliers"] = None
            res2["poly"] = fit_boundary_poly(res2, None)
            if res2["poly"]["c"] == 0.0:
                res = res2
    if abs(res["a"]) > MAX_SLOPE and res["poly"]["c"] == 0.0:
        a_ols, b_ols = np.polyfit(arr[:, 1], arr[:, 0], 1)
        if abs(a_ols) <= max_slope:
            res["a"], res["b"] = float(a_ols), float(b_ols)
            res["poly"] = dict(c=0.0, a=float(a_ols), b=float(b_ols), zr=Z_RANGE, kind="straight")
    return res


def mask_direction(ml, mr):
    """Direzione di riferimento (pendenza dx/dz) dai bordi della maschera.
    Se i due bordi divergono (es. incrocio laterale o auto parcheggiata), usa il bordo con piu' inlier."""
    ls = [l for l in (ml, mr) if l is not None]
    if not ls:
        return None
    if len(ls) == 2 and abs(ls[0]["a"] - ls[1]["a"]) > DIR_AGREE:
        ls = [max(ls, key=lambda l: int(l["mask_inliers"].sum()))]
    w = [int(l["mask_inliers"].sum()) for l in ls]
    return float(np.average([l["a"] for l in ls], weights=w))


def shift_line(line, dx, source="default", mask_sup=0.0):
    """Copia parallela di `line` traslata lateralmente di `dx` metri (preservando la curva se da maschera)."""
    out = dict(a=line["a"], b=line["b"] + dx, inliers=None, n_iter=0,
               stimata=True, source=source, mask_sup=mask_sup)
    if line.get("mask_pts") is not None:
        mpts = line["mask_pts"].copy()
        mpts[:, 0] += dx
        out["mask_pts"] = mpts
        out["mask_inliers"] = line["mask_inliers"]
    if line.get("poly") is not None:
        p = dict(line["poly"])
        p["b"] = p["b"] + dx
        out["poly"] = p
    return out


def mid_road_line(ml, mr, source="road"):
    """Mezzeria virtuale della carreggiata a meta' tra bordo stradale sinistro e destro."""
    if ml is None or mr is None:
        return None
    w = x_at(mr) - x_at(ml)
    pl, pr = ml["poly"], mr["poly"]
    both_curved = pl["c"] * pr["c"] > 0.0 and abs(pl["c"] - pr["c"]) <= CURV_AGREE
    if w <= LANE_W_MAX or (abs(ml["a"] - mr["a"]) > DIR_AGREE and (not both_curved or ml["a"] - mr["a"] > DIR_AGREE)):
        return None
    if both_curved:
        zr = (max(pl["zr"][0], pr["zr"][0]), min(pl["zr"][1], pr["zr"][1]))
        cm, am, bm = 0.5 * (pl["c"] + pr["c"]), 0.5 * (pl["a"] + pr["a"]), 0.5 * (pl["b"] + pr["b"])
        return dict(
            a=0.5 * (ml["a"] + mr["a"]), b=0.5 * (ml["b"] + mr["b"]),
            inliers=None, n_iter=0, stimata=True, source=source,
            mask_pts=ml["mask_pts"], mask_inliers=None, mask_sup=W_GUIDE,
            poly=dict(c=cm, a=am, b=bm, zr=zr, kind="curved"),
        )
    a_m, b_m = 0.5 * (ml["a"] + mr["a"]), 0.5 * (ml["b"] + mr["b"])
    return dict(
        a=a_m, b=b_m, inliers=None, n_iter=0, stimata=True, source=source,
        mask_pts=ml["mask_pts"], mask_inliers=None, mask_sup=W_GUIDE,
        poly=dict(c=0.0, a=a_m, b=b_m, zr=Z_RANGE, kind="straight"),
    )


def mask_lane_hypotheses(ml, mr, source, xr_anchor=None):
    """Ipotesi di corsia ego dai bordi maschera.
    Se la strada e' larga quanto una corsia usa (ml, mr); su strade a doppio senso non marcate ancora
    il bordo esterno al cordolo reale (preferendo la meta' destra [mezzeria, cordolo dx]) e tiene il
    clamp centrato sull'auto solo come ripiego."""
    hyps = []
    if ml is not None and mr is not None:
        pl, pr = ml["poly"], mr["poly"]
        orig_ml = ml
        nl_p = len(ml["mask_pts"]) if ml.get("mask_pts") is not None else 0
        nr_p = len(mr["mask_pts"]) if mr.get("mask_pts") is not None else 0
        keep_l = pl["c"] != 0.0 and pr["c"] == 0.0 and nr_p < 0.60 * nl_p
        keep_r = pr["c"] != 0.0 and pl["c"] == 0.0 and nl_p < 0.60 * nr_p
        if mr["a"] - ml["a"] > DIR_AGREE and pl["c"] <= -CURV_AGREE and pr["c"] == 0.0:
            xr_ref = min(eval_x(mr, Z_RANGE[0], False), xr_anchor) if (xr_anchor is not None and xr_anchor >= HALF_CAR_M) else eval_x(mr, Z_RANGE[0], False)
            dx_c = xr_ref - eval_x(orig_ml, Z_RANGE[0], True)
            r_c = shift_line(orig_ml, dx_c, source, W_GUIDE)
            hyps.append((shift_line(r_c, -LANE_WIDTH_M, source, W_GUIDE), r_c, f"mask-right-curve:{source}"))
        if not (pl["c"] * pr["c"] > 0.0 and abs(pl["c"] - pr["c"]) <= CURV_AGREE):
            if pl["c"] != 0.0 and not keep_l:
                ml = {**ml, "poly": dict(c=0.0, a=ml["a"], b=ml["b"], zr=Z_RANGE, kind="straight")}
            if pr["c"] != 0.0 and not keep_r:
                mr = {**mr, "poly": dict(c=0.0, a=mr["a"], b=mr["b"], zr=Z_RANGE, kind="straight")}
        w = x_at(mr) - x_at(ml)
        if LANE_W_MIN < w <= LANE_W_MAX:
            if keep_r:
                w_n = eval_x(mr, Z_RANGE[0], True) - eval_x(ml, Z_RANGE[0])
                if w_n > LANE_W_MAX:
                    w_use = float(np.clip(0.5 * w_n, LANE_W_MIN, LANE_W_MAX))
                    hyps.append((shift_line(mr, -w_use, source, W_GUIDE), mr, f"mask-right-half:{source}"))
                else:
                    hyps.append((shift_line(mr, -min(w, LANE_WIDTH_M), source, W_GUIDE), mr, f"mask-right:{source}"))
            elif keep_l:
                w_n = eval_x(mr, Z_RANGE[0]) - eval_x(ml, Z_RANGE[0], True)
                if w_n > LANE_W_MAX:
                    w_use = float(np.clip(0.5 * w_n, LANE_W_MIN, LANE_W_MAX))
                    hyps.append((ml, shift_line(ml, w_use, source, W_GUIDE), f"mask-left-half:{source}"))
                else:
                    hyps.append((ml, shift_line(ml, min(w, LANE_WIDTH_M), source, W_GUIDE), f"mask-left:{source}"))
            elif abs(ml["a"] - mr["a"]) <= DIR_AGREE:
                hyps.append((ml, mr, f"mask:{source}"))
                if w > LANE_WIDTH_M + HALF_CAR_M:
                    hyps.append((shift_line(mr, -LANE_WIDTH_M, source, 0.0), mr, f"mask-right-nom:{source}"))
            elif ml["poly"]["c"] != 0.0 or mr["poly"]["c"] != 0.0:
                ref = ml if abs(ml["poly"]["c"]) >= abs(mr["poly"]["c"]) else mr
                if ref is ml:
                    hyps.append((ml, shift_line(ml, w, source, W_GUIDE), f"mask:{source}"))
                else:
                    hyps.append((shift_line(mr, -w, source, W_GUIDE), mr, f"mask:{source}"))
            elif source == "lane" and ml.get("mask_pts") is not None and mr.get("mask_pts") is not None:
                lm = {round(float(z), 3): float(x) for x, z in ml["mask_pts"]}
                rm = {round(float(z), 3): float(x) for x, z in mr["mask_pts"]}
                zs_m = sorted(set(lm) & set(rm))
                zc = np.array([z for z in zs_m if LANE_W_MIN <= rm[z] - lm[z] <= LANE_W_MAX])
                if len(zc) >= MASK_MIN_ROWS and np.ptp(zc) >= MIN_POLY_SPAN_FRAC * (Z_RANGE[1] - Z_RANGE[0]):
                    xc = np.array([0.5 * (lm[z] + rm[z]) for z in zc])
                    cc, ac, bc = np.polyfit(zc, xc, 2)
                    rl_c = float(np.sum((xc - np.polyval(np.polyfit(zc, xc, 1), zc)) ** 2))
                    rq_c = float(np.sum((xc - np.polyval([cc, ac, bc], zc)) ** 2))
                    if CURV_AGREE <= abs(cc) <= MAX_CURVATURE and rq_c <= 0.25 * rl_c:
                        a_c, b_c = np.polyfit(zc, xc, 1)
                        zs_ok = np.array([z for z in zs_m if rm[z] - lm[z] >= LANE_W_MIN])
                        xl_ok = np.array([lm[z] for z in zs_ok])
                        cl_i, al_i, bl_i = np.polyfit(zs_ok, xl_ok, 2)
                        keep_l_m = np.abs(xl_ok - np.polyval([cl_i, al_i, bl_i], zs_ok)) <= VOTE_NMS_M
                        zl_k, xl_k = (zs_ok[keep_l_m], xl_ok[keep_l_m]) if int(keep_l_m.sum()) >= MASK_MIN_ROWS else (zs_ok, xl_ok)
                        zr_k, xr_k = mr["mask_pts"][:, 1], mr["mask_pts"][:, 0]
                        n_l, n_r = len(zl_k), len(zr_k)
                        A_sh = np.zeros((n_l + n_r, 5))
                        A_sh[:n_l, 0], A_sh[:n_l, 1], A_sh[:n_l, 2] = zl_k ** 2, zl_k, 1.0
                        A_sh[n_l:, 0], A_sh[n_l:, 3], A_sh[n_l:, 4] = zr_k ** 2, zr_k, 1.0
                        c_sh, aL_s, bL_s, aR_s, bR_s = np.linalg.lstsq(A_sh, np.concatenate((xl_k, xr_k)), rcond=None)[0]
                        if CURV_AGREE <= abs(c_sh) <= 0.5 * MAX_CURVATURE:
                            pl_c = dict(c=float(c_sh), a=float(aL_s), b=float(bL_s), zr=(float(zl_k.min()), float(zl_k.max())), kind="curved")
                            pr_c = dict(c=float(c_sh), a=float(aR_s), b=float(bR_s), zr=(float(zr_k.min()), float(zr_k.max())), kind="curved")
                            xl_mid = float(boundary_x(pl_c, np.array([Z_REF]))[0])
                            xr_mid = float(boundary_x(pr_c, np.array([Z_REF]))[0])
                            l_c = dict(a=float(a_c), b=xl_mid - float(a_c) * Z_REF, inliers=None, n_iter=0, stimata=True, source=source, mask_sup=W_GUIDE, poly=pl_c)
                            r_c = dict(a=float(a_c), b=xr_mid - float(a_c) * Z_REF, inliers=None, n_iter=0, stimata=True, source=source, mask_sup=W_GUIDE, poly=pr_c)
                            hyps.append((l_c, r_c, f"mask-curve:{source}"))
                        else:
                            w_n = float(np.clip(np.median([rm[z] - lm[z] for z in zc[:max(1, len(zc) // 3)]]), LANE_WIDTH_M - HALF_CAR_M, LANE_W_MAX))
                            ctr = dict(a=float(a_c), b=float(b_c), inliers=None, n_iter=0, stimata=True, source=source,
                                       mask_sup=W_GUIDE, poly=dict(c=float(cc), a=float(ac), b=float(bc), zr=(float(zc[0]), float(zc[-1])), kind="curved"))
                            hyps.append((shift_line(ctr, -0.5 * w_n, source, W_GUIDE), shift_line(ctr, 0.5 * w_n, source, W_GUIDE), f"mask-curve:{source}"))
        elif w > LANE_W_MAX:
            z_n = Z_RANGE[0]
            xln, xrn = eval_x(ml, z_n), eval_x(mr, z_n)
            w_half = float(np.clip(0.5 * w, LANE_W_MIN, LANE_W_MAX)) if 0.5 * w <= LANE_W_MAX else LANE_WIDTH_M
            mid = mid_road_line(ml, mr, source)
            flaring = False
            if abs(ml["a"] - mr["a"]) <= DIR_AGREE:
                refs, sides = [mr if abs(xrn) <= abs(xln) else ml], (mr, ml)
            elif ml["poly"]["c"] == 0.0 and mr["poly"]["c"] == 0.0:
                opp_div = ml["a"] < -SLOPE_TOL and mr["a"] > SLOPE_TOL
                opp_conv = ml["a"] > SLOPE_TOL and mr["a"] < -SLOPE_TOL and abs(xln) > LANE_W_MAX and abs(xrn) > LANE_W_MAX
                if opp_div or opp_conv:
                    a_mid = 0.0 if opp_conv else float(np.clip(0.5 * (ml["a"] + mr["a"]), -SLOPE_TOL, SLOPE_TOL))
                    ref = dict(a=a_mid, b=0.0, inliers=None, n_iter=0, stimata=True, source=source,
                               poly=dict(c=0.0, a=a_mid, b=0.0, zr=Z_RANGE, kind="straight"))
                    refs, sides, flaring = [ref], (), opp_div
                    if opp_div and ml.get("mask_pts") is not None and mr.get("mask_pts") is not None:
                        lm = {round(float(z), 3): float(x) for x, z in ml["mask_pts"]}
                        rm = {round(float(z), 3): float(x) for x, z in mr["mask_pts"]}
                        zs_m = np.array(sorted(set(lm) & set(rm)))
                        if len(zs_m) >= MASK_MIN_ROWS and np.ptp(zs_m) >= MIN_POLY_SPAN_FRAC * (Z_RANGE[1] - Z_RANGE[0]):
                            xc = np.array([0.5 * (lm[z] + rm[z]) for z in zs_m])
                            cc, ac, bc = np.polyfit(zs_m, xc, 2)
                            rl_c = float(np.sum((xc - np.polyval(np.polyfit(zs_m, xc, 1), zs_m)) ** 2))
                            rq_c = float(np.sum((xc - np.polyval([cc, ac, bc], zs_m)) ** 2))
                            if abs(cc) >= CURV_AGREE and rq_c <= 0.30 * rl_c:
                                cc_u = float(np.clip(cc, -0.65 * MAX_CURVATURE, 0.65 * MAX_CURVATURE))
                                ac_u, bc_u = np.polyfit(zs_m, xc - cc_u * zs_m ** 2, 1)
                                a_c, b_c = np.polyfit(zs_m, xc, 1)
                                ctr = dict(
                                    a=float(a_c), b=float(b_c), inliers=None, n_iter=0, stimata=True, source=source,
                                    mask_sup=W_GUIDE, poly=dict(c=cc_u, a=float(ac_u), b=float(bc_u), zr=(float(zs_m[0]), float(zs_m[-1])), kind="curved"),
                                )
                                hyps.append((shift_line(ctr, -0.5 * LANE_WIDTH_M, source, W_GUIDE),
                                             shift_line(ctr, 0.5 * LANE_WIDTH_M, source, W_GUIDE), f"mask-curve:{source}"))
                else:
                    ref = max((ml, mr), key=lambda l: int(l["mask_inliers"].sum()))
                    refs, sides = [ref], (ref,)
                    if mr["a"] - ml["a"] > DIR_AGREE and ref is ml:
                        flaring = True
            else:
                refs, sides = [mr, ml], (mr, ml)

            if mid is not None and LANE_W_MIN < 0.5 * w <= LANE_W_MAX:
                pl_p, pr_p = ml["poly"], mr["poly"]
                if pl_p["c"] * pr_p["c"] > 0.0 and abs(pl_p["c"] - pr_p["c"]) <= CURV_AGREE and abs(pr_p["c"]) > 1.3 * abs(pl_p["c"]):
                    w_out = float(np.median(mr["mask_pts"][:, 0] - boundary_x(pl_p, mr["mask_pts"][:, 1])))
                    w_out = float(np.clip(w_out, 2.0 * LANE_W_MIN, 2.0 * LANE_W_MAX))
                    hyps.append((shift_line(ml, 0.5 * w_out, source, W_GUIDE), shift_line(ml, w_out, source, W_GUIDE), f"mask-right-half:{source}"))
                elif keep_r:
                    hyps.append((shift_line(mr, -w_half, source, W_GUIDE), mr, f"mask-right-half:{source}"))
                elif keep_l:
                    hyps.append((ml, shift_line(ml, w_half, source, W_GUIDE), f"mask-left-half:{source}"))
                else:
                    hyps.append((mid, mr, f"mask-right-half:{source}"))
                hyps.append((ml, mid, f"mask-left-half:{source}"))
            if mr in sides:
                hyps.append((shift_line(mr, -w_half, source, 0.5 * W_GUIDE), mr, f"mask-right:{source}"))
                if abs(w_half - LANE_WIDTH_M) > 0.15:
                    hyps.append((shift_line(mr, -LANE_WIDTH_M, source, 0.5 * W_GUIDE), mr, f"mask-right-nom:{source}"))
            if ml in sides:
                hyps.append((ml, shift_line(ml, w_half, source, 0.5 * W_GUIDE), f"mask-left:{source}"))
                if abs(w_half - LANE_WIDTH_M) > 0.15:
                    hyps.append((ml, shift_line(ml, LANE_WIDTH_M, source, 0.5 * W_GUIDE), f"mask-left-nom:{source}"))
            for ref in refs:
                ref_x_n = eval_x(ref, z_n)
                x_c = float(np.clip(0.0, xln + 0.5 * LANE_WIDTH_M, xrn - 0.5 * LANE_WIDTH_M))
                dl = (x_c - 0.5 * LANE_WIDTH_M) - ref_x_n
                dr = (x_c + 0.5 * LANE_WIDTH_M) - ref_x_n
                hyps.append((shift_line(ref, dl, source, 0.0), shift_line(ref, dr, source, 0.0), f"mask-clamp:{source}"))
                if flaring and xrn > HALF_CAR_M:
                    dr_r = min(xrn, LANE_WIDTH_M - HALF_CAR_M) - ref_x_n
                    hyps.append((shift_line(ref, dr_r - LANE_WIDTH_M, source, 0.5 * W_GUIDE),
                                 shift_line(ref, dr_r, source, 0.5 * W_GUIDE), f"mask-right-flare:{source}"))
    elif mr is not None:
        w_s = LANE_WIDTH_M * float(np.hypot(1.0, mr["a"])) if abs(mr["a"]) > MAX_SLOPE else LANE_WIDTH_M
        hyps.append((shift_line(mr, -w_s, source, 0.5 * W_GUIDE), mr, f"mask-right:{source}"))
    elif ml is not None:
        w_s = LANE_WIDTH_M * float(np.hypot(1.0, ml["a"])) if abs(ml["a"]) > MAX_SLOPE else LANE_WIDTH_M
        hyps.append((ml, shift_line(ml, w_s, source, 0.5 * W_GUIDE), f"mask-left:{source}"))
    return hyps


def car_inside(l, r, tol=CAR_TOL_M, use_poly=True):
    z_near = Z_RANGE[0]
    xl_near, xr_near = eval_x(l, z_near, use_poly), eval_x(r, z_near, use_poly)
    xl_mid = 0.5 * (eval_x(l, 0.0, use_poly) + xl_near)
    xr_mid = 0.5 * (eval_x(r, 0.0, use_poly) + xr_near)
    a_mean = 0.5 * (l["a"] + r["a"])
    tol_l = tol + max(0.0, 0.5 * a_mean * z_near)
    tol_r = tol + max(0.0, -0.5 * a_mean * z_near)
    contains_car = (xl_mid < 0.0 or xl_near < 0.0) and (xr_mid > 0.0 or xr_near > 0.0)
    return contains_car and (xl_near < tol_l and xr_near > -tol_r) and (xl_mid < tol_r and xr_mid > -tol_l)


def obstacle_penalty(l, r, obs_boxes, use_poly=True):
    """Penalizza ipotesi i cui bordi attraversano un ostacolo o inglobano veicoli laterali/parcheggiati."""
    if not obs_boxes:
        return 0.0
    pen = 0.0
    a_lane = 0.5 * (l["a"] + r["a"])
    for box in obs_boxes:
        if is_lead_box(box, a_lane):
            continue
        zs = np.array([box["z_min"], 0.5 * (box["z_min"] + box["z_max"]), box["z_max"]])
        pl = l.get("poly") if use_poly else None
        pr = r.get("poly") if use_poly else None
        xl = boundary_x(pl, zs) if (pl is not None and pl["c"] != 0.0) else (l["a"] * zs + l["b"])
        xr = boundary_x(pr, zs) if (pr is not None and pr["c"] != 0.0) else (r["a"] * zs + r["b"])
        x_obs_c = 0.5 * (box["x_min"] + box["x_max"])
        dx_o = a_lane * (zs - box["z_min"]) if (box["x_min"] > 0.0 and a_lane > 0.0) or (box["x_max"] < 0.0 and a_lane < 0.0) else 0.0
        tol_o = CAR_TOL_M if box["z_min"] > Z_REF else 0.0
        hit_l = (box["x_min"] + dx_o + tol_o < xl) & (xl < box["x_max"] + dx_o - tol_o)
        hit_r = (box["x_min"] + dx_o + tol_o < xr) & (xr < box["x_max"] + dx_o - tol_o)
        if hit_l.any() or hit_r.any():
            pen += W_OBS_SLICE * float(max(hit_l.mean(), hit_r.mean()))
        elif np.all((xl <= x_obs_c) & (x_obs_c <= xr)) and abs(x_obs_c) >= HALF_CAR_M:
            pen += W_OBS_PARKED
    return pen


def lane_road_frac(l, r, road, valid, use_poly=True):
    """Frazione del poligono corsia (parte visibile in BEV) che ricade sulla road_mask."""
    pl = l.get("poly") if use_poly else None
    pr = r.get("poly") if use_poly else None
    xl = boundary_x(pl) if (pl is not None and pl["c"] != 0.0) else (l["a"] * _Z_ROW + l["b"])
    xr = boundary_x(pr) if (pr is not None and pr["c"] != 0.0) else (r["a"] * _Z_ROW + r["b"])
    cl, cr = (xl - X_RANGE[0]) * PX_PER_M, (xr - X_RANGE[0]) * PX_PER_M
    cols = np.arange(road.shape[1])[None, :] + 0.5
    lane = (cols >= cl[:, None]) & (cols <= cr[:, None]) & valid
    area = int(lane.sum())
    return float((lane & (road > 0)).sum() / area) if area > 0 else 0.0


# ---------------- centerline, curvatura, lookahead e Pure Pursuit ----------------
def ego_centerline(curved):
    """Mezzeria geometrica reale della corsia ego x_lane(z) = c*z^2 + a*z + b [m]."""
    z = np.linspace(Z_RANGE[0], Z_RANGE[1], 100)
    x = 0.5 * (boundary_x(curved[0], z) + boundary_x(curved[1], z))
    c_l, a_l, b_l = [float(v) for v in np.polyfit(z, x, 2)]
    return dict(c=c_l, a=a_l, b=b_l)


def eval_centerline(center, z):
    z_arr = np.asarray(z, dtype=float)
    return center["c"] * z_arr ** 2 + center["a"] * z_arr + center["b"]


def curvature_at(center, z):
    """Curvatura con segno ISO [1/m] (+ curva a sinistra, - a destra) e raggio [m] alla quota z."""
    slope = 2.0 * center["c"] * z + center["a"]
    d2x = 2.0 * center["c"]
    kappa = 0.0 if d2x == 0.0 else -d2x / (1.0 + slope ** 2) ** 1.5
    radius = 1.0 / abs(kappa) if abs(kappa) > 1e-6 else 1e6
    return float(kappa), float(min(radius, 1e6))


def lookahead_point(center, lookahead=LOOKAHEAD_M, rear_axle_z=REAR_AXLE_Z_M):
    """Punto target (x_la, z_la) in coordinate BEV sulla centerline reale a distanza `lookahead`
    dall'asse posteriore (0, rear_axle_z)."""
    z = np.linspace(CAM_DRAW_START_Z_M, Z_RANGE[1], 400)
    x = eval_centerline(center, z)
    dist = np.hypot(x, z - rear_axle_z)
    ok = np.flatnonzero(dist >= lookahead)
    if not len(ok):
        return float(x[-1]), float(z[-1])
    i = int(ok[0])
    if i == 0:
        return float(x[0]), float(z[0])
    d0, d1 = float(dist[i - 1]), float(dist[i])
    t = (lookahead - d0) / (d1 - d0) if d1 > d0 else 0.0
    x_la = float(x[i - 1] + t * (x[i] - x[i - 1]))
    z_la = float(z[i - 1] + t * (z[i] - z[i - 1]))
    return x_la, z_la


def pure_pursuit_steering(target, center=None, wheelbase=WHEELBASE_M, rear_axle_z=REAR_AXLE_Z_M,
                          cog_z=COG_Z_M, steering_ratio=STEERING_RATIO):
    """Calcola lo steering angle alle ruote anteriori e al volante con Pure Pursuit (sez. 5.2.1) e gli errori
    in coordinate del path (sez. 5.2.2: e_cog, e_la, delta_psi, rho_t).
    Convenzione ISO/appunti: X in avanti, Y a sinistra -> valori > 0 a sinistra, < 0 a destra."""
    x_bev, z_bev = float(target[0]), float(target[1])
    x_iso = z_bev - float(rear_axle_z)      # distanza longitudinale dall'asse posteriore [m]
    y_iso = -x_bev                          # scostamento laterale al lookahead (+ sinistra, - destra) [m]
    d_la = float(np.hypot(x_iso, y_iso))

    # Errori in coordinate del path al baricentro CoG (sez. 5.2.2.2-5.2.2.6)
    e_cog = 0.0
    delta_psi_rad = 0.0
    rho_t = 0.0
    if center is not None:
        zc = float(cog_z)
        x_cog = float(eval_centerline(center, zc))
        slope_cog = float(2.0 * center["c"] * zc + center["a"])
        delta_psi_rad = float(np.arctan(-slope_cog))
        e_cog = float(-x_cog * np.cos(delta_psi_rad))
        rho_t, _ = curvature_at(center, z_bev)

    if d_la < 1e-6:
        return dict(delta_rad=0.0, delta_deg=0.0, steering_wheel_deg=0.0, direction="STRAIGHT",
                    alpha_rad=0.0, alpha_deg=0.0, d_la=0.0, kappa=0.0, radius_m=float("inf"),
                    x_iso=0.0, y_iso=0.0, e_la=0.0, e_cog=e_cog, delta_psi_rad=delta_psi_rad,
                    delta_psi_deg=float(np.degrees(delta_psi_rad)), rho_t=rho_t)
    alpha_rad = float(np.arctan2(y_iso, x_iso))
    kappa = float((2.0 * y_iso) / (d_la ** 2))
    delta_rad = float(np.arctan(wheelbase * kappa))
    delta_deg = float(np.degrees(delta_rad))
    direction = "L" if delta_deg > 0.15 else ("R" if delta_deg < -0.15 else "STRAIGHT")
    radius_m = float(1.0 / abs(kappa)) if abs(kappa) > 1e-6 else float("inf")
    return dict(
        delta_rad=delta_rad,
        delta_deg=delta_deg,
        steering_wheel_deg=float(delta_deg * steering_ratio),
        direction=direction,
        alpha_rad=alpha_rad,
        alpha_deg=float(np.degrees(alpha_rad)),
        d_la=d_la,
        kappa=kappa,
        radius_m=radius_m,
        x_iso=float(x_iso),
        y_iso=float(y_iso),
        e_la=float(y_iso),
        e_cog=e_cog,
        delta_psi_rad=delta_psi_rad,
        delta_psi_deg=float(np.degrees(delta_psi_rad)),
        rho_t=float(rho_t),
    )


def draw_prediction(img, M_inv, center, target, steering=None):
    h, w = img.shape[:2]

    # 1) Mezzeria geometrica reale della corsia (blu)
    z_lane = np.linspace(Z_RANGE[0], Z_RANGE[1], 250)
    x_lane = eval_centerline(center, z_lane)
    pts_lane = project_bev_xz(x_lane, z_lane, M_inv)
    in_lane = (pts_lane[:, 0] >= 0) & (pts_lane[:, 0] < w) & (pts_lane[:, 1] >= 0) & (pts_lane[:, 1] < h)
    if in_lane.sum() >= 2:
        cv2.polylines(img, [pts_lane[in_lane].astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA)

    # 2) Arco circolare Pure Pursuit dall'auto fino al punto di lookahead (ciano)
    if steering is not None and target[1] > CAM_DRAW_START_Z_M:
        k_bev = -steering["kappa"]
        z_arc = np.linspace(CAM_DRAW_START_Z_M, float(target[1]), 150)
        dz = z_arc - REAR_AXLE_Z_M
        valid_arc = (k_bev * dz) ** 2 < 1.0
        if valid_arc.sum() >= 2:
            dz_v = dz[valid_arc]
            x_arc = (k_bev * dz_v ** 2) / (1.0 + np.sqrt(1.0 - (k_bev * dz_v) ** 2))
            pts_arc = project_bev_xz(x_arc, z_arc[valid_arc], M_inv)
            in_arc = (pts_arc[:, 0] >= 0) & (pts_arc[:, 0] < w) & (pts_arc[:, 1] >= 0) & (pts_arc[:, 1] < h)
            if in_arc.sum() >= 2:
                cv2.polylines(img, [pts_arc[in_arc].astype(np.int32)], False, (0, 230, 255), 3, cv2.LINE_AA)

    # 3) Punto di lookahead rosso sulla mezzeria reale
    u, v = project_bev_xz([target[0]], [target[1]], M_inv)[0]
    if 0 <= u < w and 0 <= v < h:
        cv2.circle(img, (int(u), int(v)), 8, (255, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (int(u), int(v)), 10, (255, 255, 255), 1, cv2.LINE_AA)

    # 4) HUD compatto in alto a sinistra: sterzo Pure Pursuit + errori laterali (sez. 5.2.1-5.2.2)
    if steering is not None:
        deg = steering["delta_deg"]
        direction = "L" if deg > 0.15 else ("R" if deg < -0.15 else "STRAIGHT")
        r_m = steering["radius_m"]
        r_txt = f"{r_m:.0f}m" if np.isfinite(r_m) and r_m < 1000.0 else "inf"
        line1 = f"Steer: {deg:+.2f} deg ({direction})"
        line2 = f"d_la={steering['d_la']:.1f}m  alpha={steering['alpha_deg']:+.1f}deg  R={r_txt}"
        line3 = f"e_cog={steering['e_cog']:+.2f}m  e_la={steering['e_la']:+.2f}m  dpsi={steering['delta_psi_deg']:+.1f}deg"

        font = cv2.FONT_HERSHEY_SIMPLEX
        (w1, h1), _ = cv2.getTextSize(line1, font, 0.62, 2)
        (w2, h2), _ = cv2.getTextSize(line2, font, 0.46, 1)
        (w3, h3), _ = cv2.getTextSize(line3, font, 0.46, 1)
        box_w = min(max(w1, w2, w3) + 20, w - 24)
        box_h = min(h1 + h2 + h3 + 34, h - 24)
        x0, y0 = 12, 12
        roi = img[y0:y0 + box_h, x0:x0 + box_w]
        bg = np.zeros_like(roi)
        img[y0:y0 + box_h, x0:x0 + box_w] = cv2.addWeighted(roi, 0.35, bg, 0.65, 0)
        cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (0, 230, 255), 1)
        cv2.putText(img, line1, (x0 + 10, y0 + h1 + 8), font, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, line2, (x0 + 10, y0 + h1 + h2 + 17), font, 0.46, (210, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(img, line3, (x0 + 10, y0 + h1 + h2 + h3 + 26), font, 0.46, (210, 255, 225), 1, cv2.LINE_AA)


# ---------------- disegno e prospettiva ----------------
def line_on_image(line, M_inv, x_range=X_RANGE, z_range=Z_RANGE, px_per_m=PX_PER_M):
    z = np.linspace(z_range[0], z_range[1], 100)
    zc = np.clip(z, *line.get("zr", z_range))
    c = line.get("c", 0.0)
    x = c * zc ** 2 + line["a"] * zc + line["b"] + (2 * c * zc + line["a"]) * (z - zc)
    col = (x - x_range[0]) * px_per_m
    row = (z_range[1] - z) * px_per_m
    points_px = np.column_stack((col, row)).astype(np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points_px, M_inv).reshape(-1, 2)


def lane_polygon(line_lft, line_rgt, M_inv):
    lf = line_on_image(line_lft, M_inv)
    rg = line_on_image(line_rgt, M_inv)
    return np.vstack((lf, rg[::-1])).astype(np.int32)


def draw_line(img, M_inv, line_lft, line_rgt, alpha=0.35):
    lf = line_on_image(line_lft, M_inv)
    rg = line_on_image(line_rgt, M_inv)
    area = np.vstack((lf, rg[::-1])).astype(np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [area], (0, 255, 0))
    out = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.polylines(out, [lf.astype(np.int32)], False, (255, 0, 0), 3)
    cv2.polylines(out, [rg.astype(np.int32)], False, (0, 0, 255), 3)
    return out


# ---------------- funzione principale di fitting ----------------
def lane_fitting(img_tresh, img, M_inv, guide=None):
    pts_dict = points_in_meters(img_tresh)
    pts = np.column_stack((pts_dict["x"], pts_dict["z"]))

    road = guide.get("road") if guide is not None else None
    valid = guide.get("valid") if guide is not None else None
    obs_body = guide.get("obs_body") if guide is not None else None
    obs_boxes = guide.get("obs_boxes", ()) if guide is not None else ()
    have_road = road is not None and valid is not None and road.any()

    # 1) Bordi maschera strada (ritagliati su ostacoli laterali) e validazione guida ego
    valid_rf = valid
    if have_road and obs_boxes:
        lead_zs = [b["z_min"] for b in obs_boxes if is_lead_box(b)]
        if lead_zs and min(lead_zs) > Z_RANGE[0] + 1.5:
            valid_rf = valid & (_Z_ROW[:, None] <= min(lead_zs))
    road_c, ob_road = clip_side_obstacles(road, obs_body, obs_boxes) if have_road else (None, obs_body)
    road_gl = mask_border_line(road_c, "left", obs_body=ob_road, source="road") if have_road else None
    road_gr = mask_border_line(road_c, "right", obs_body=ob_road, source="road") if have_road else None
    road_mid = mid_road_line(road_gl, road_gr, "road") if have_road else None

    gl = gr = None
    ego_wide = False
    ego_narrow = False
    ego_turn_bay = None
    ego_narrow_r = None
    if guide is not None and guide.get("mask") is not None and guide.get("source") == "lane":
        widths = (guide["mask"] > 0).sum(1) / PX_PER_M
        widths = widths[widths > 0]
        p75_w = float(np.percentile(widths, 75)) if len(widths) else 0.0
        ego_slope = 0.0
        if obs_boxes:
            has_r = any(b["x_min"] > 0.0 and not is_lead_box(b) for b in obs_boxes)
            has_l = any(b["x_max"] < 0.0 and not is_lead_box(b) for b in obs_boxes)
            if has_r != has_l:
                ref_side = mask_border_line(guide["mask"], "left" if has_r else "right", obs_body=obs_body, source="lane")
                if ref_side is not None:
                    ego_slope = ref_side["a"]
            elif has_r and has_l:
                raw_el = mask_border_line(guide["mask"], "left", obs_body=obs_body, source="lane")
                raw_er = mask_border_line(guide["mask"], "right", obs_body=obs_body, source="lane")
                a_e = mask_direction(raw_el, raw_er)
                if a_e is not None:
                    ego_slope = a_e
        ego_c, ob_ego = clip_side_obstacles(guide["mask"], obs_body, obs_boxes, slope=ego_slope)
        egl = mask_border_line(ego_c, "left", obs_body=ob_ego, source="lane")
        egr = mask_border_line(ego_c, "right", obs_body=ob_ego, source="lane")
        narrow_near = (egl is not None and egr is not None and x_at(egr) - x_at(egl) <= LANE_W_MIN)
        ego_narrow = narrow_near and p75_w <= EGO_GUIDE_MAX_W_M
        if narrow_near and (p75_w > EGO_GUIDE_MAX_W_M or egl["poly"]["c"] >= CURV_AGREE):
            ego_turn_bay = egl
        elif ego_narrow and eval_x(egl, Z_RANGE[0]) > 0.0 and eval_x(egr, Z_RANGE[0]) >= HALF_CAR_M:
            ego_narrow_r = egr
        bad_w = narrow_near or (egl is not None and egr is not None and x_at(egr) - x_at(egl) > EGO_GUIDE_MAX_W_M)
        ego_road_frac = float((guide["mask"] > 0).sum() / max((road > 0).sum(), 1)) if have_road else 0.0
        whole_road_ego = ego_road_frac >= ROAD_MIN_FRAC and p75_w > LANE_W_MAX
        if p75_w > EGO_GUIDE_MAX_W_M or bad_w or whole_road_ego:
            ego_wide = True
            guide = {**guide, "source": "road", "mask": road if have_road else None}
        else:
            gl, gr = egl, egr

    # 2) Direzione di riferimento sempre ricavata dalla guida valida o dalla maschera strada
    a_ref = mask_direction(gl, gr) if (gl is not None or gr is not None) else mask_direction(road_gl, road_gr)
    if ego_turn_bay is not None and a_ref is not None and a_ref - ego_turn_bay["a"] > DIR_AGREE:
        a_ref = ego_turn_bay["a"]

    # 3) Estrazione rette candidate: RANSAC adattivo come metodo primario,
    #    voto direzionale solo come ripiego se RANSAC non trova candidati, poi upgrade parabolico
    cands = find_candidates(pts, slope_ref=a_ref)
    if not cands and a_ref is not None:
        cands = vote_candidates(pts, a_ref)
    if not cands and a_ref is not None:
        cands = find_candidates(pts)
    upgrade_curved_cands(cands, pts)

    guided = gl is not None and gr is not None
    hits = [any(abs(x_at(c) - x_at(g)) < 0.6 for c in cands) for g in (gl, gr) if g is not None]
    strong_hits = [
        any(abs(x_at(c) - x_at(g)) < 0.6 and (c["w_inl"] >= W_GUIDE or (c["w_inl"] >= 0.5 * W_GUIDE and np.ptp(pts[c["inliers"], 1]) >= 0.5 * (Z_RANGE[1] - Z_RANGE[0]))) for c in cands)
        for g in (gl, gr)
    ] if guided else [False, False]
    odd_w = guided and abs(x_at(gr) - x_at(gl) - LANE_WIDTH_M) > GUIDE_REJECT_M
    guide_trusted = guided and any(strong_hits) and (all(hits) if odd_w else True)
    if guided and not guide_trusted and a_ref is not None:
        a_road = mask_direction(road_gl, road_gr)
        if a_road is not None and 0.5 * SLOPE_TOL < abs(a_road - a_ref) <= DIR_AGREE:
            cands_r = find_candidates(pts, slope_ref=a_road)
            if cands_r and max(c["w_inl"] for c in cands_r) >= W_SUPPORT_CAP and max(c["w_inl"] for c in cands_r) > max((c["w_inl"] for c in cands), default=0.0):
                a_ref, cands = a_road, cands_r
                upgrade_curved_cands(cands, pts)

    # 4) Generazione unificata delle ipotesi di corsia ego: (sx, dx, sel, tag, is_single_default)
    hyps = []
    for i, l in enumerate(cands):
        for j, r in enumerate(cands):
            if i != j and x_at(l) < x_at(r):
                hyps.append((l, r, dict(left=i, right=j), "pair", False))
    for i, c in enumerate(cands):
        for b_r in (gr, road_gr, road_mid):
            if b_r is not None and x_at(c) < x_at(b_r):
                tag = "single+road-mid" if b_r is road_mid else f"single+{b_r['source']}"
                hyps.append((c, b_r, dict(left=i, right=None), tag, False))
        for b_l in (gl, road_gl, road_mid):
            if b_l is not None and x_at(b_l) < x_at(c):
                tag = "single+road-mid" if b_l is road_mid else f"single+{b_l['source']}"
                hyps.append((b_l, c, dict(left=None, right=i), tag, False))
    for i, c in enumerate(cands):
        hyps.append((c, shift_line(c, LANE_WIDTH_M, "default"), dict(left=i, right=None), "single+default", True))
        hyps.append((shift_line(c, -LANE_WIDTH_M, "default"), c, dict(left=None, right=i), "single+default", True))
        if ((c.get("poly") is not None and c["poly"]["c"] != 0.0) or (road_mid is None and c["w_inl"] >= W_GUIDE)) and road_gl is not None:
            w_road = eval_x(c, Z_RANGE[0]) - eval_x(road_gl, Z_RANGE[0])
            if LANE_W_MAX < w_road <= 2.0 * LANE_W_MAX:
                w_h = float(np.clip(0.5 * w_road, LANE_W_MIN, LANE_W_MAX))
                hyps.append((shift_line(c, -w_h, "road", 0.5 * W_GUIDE), c, dict(left=None, right=i), "single+road-half", False))
        if road_gr is not None and (
            (c.get("poly") is not None and c["poly"]["c"] != 0.0)
            or (c["w_inl"] >= W_GUIDE and (road_gr["poly"]["c"] != 0.0 or (ego_narrow and (c["a"] - road_gr["a"] > 0.0 or road_gr["a"] - c["a"] > 0.5 * SLOPE_TOL))))
        ):
            w_r = (x_at(road_gr) - x_at(c)) if (ego_narrow and road_gr["a"] - c["a"] > 0.5 * SLOPE_TOL) else (eval_x(road_gr, Z_RANGE[0]) - eval_x(c, Z_RANGE[0]))
            min_wr = (LANE_W_MIN - HALF_CAR_M) if ego_narrow else LANE_W_MIN
            if min_wr < w_r <= LANE_W_MAX:
                hyps.append((c, shift_line(c, min(w_r, LANE_WIDTH_M), "road", W_GUIDE), dict(left=i, right=None), "single+road-right", False))
        if c["w_inl"] >= W_SUPPORT_CAP and obs_boxes:
            r_gaps = [b["x_min"] - eval_x(c, b["z_max"]) for b in obs_boxes if b["x_min"] > 0.0 and not is_lead_box(b, c["a"])]
            if r_gaps and LANE_W_MIN < min(r_gaps) < LANE_WIDTH_M:
                hyps.append((c, shift_line(c, min(r_gaps) - CAR_TOL_M, "default"), dict(left=i, right=None), "single+default", True))
    if gl is not None or gr is not None:
        for l, r, tag in mask_lane_hypotheses(gl, gr, "lane"):
            hyps.append((l, r, dict(left=None, right=None), tag, False))
    if ego_turn_bay is not None:
        mp_tb = ego_turn_bay["mask_pts"]
        p1 = np.polyfit(mp_tb[:, 1], mp_tb[:, 0], 2)
        inl_tb = np.abs(mp_tb[:, 0] - np.polyval(p1, mp_tb[:, 1])) <= 2.0 * VOTE_BAND_M
        if int(inl_tb.sum()) >= 0.75 * len(mp_tb):
            z2, x2 = mp_tb[inl_tb, 1], mp_tb[inl_tb, 0]
            ct, at, bt = np.polyfit(z2, x2, 2)
            rlt = np.sum((x2 - np.polyval(np.polyfit(z2, x2, 1), z2)) ** 2)
            rqt = np.sum((x2 - np.polyval([ct, at, bt], z2)) ** 2)
            if CURV_AGREE <= abs(ct) <= 0.5 * MAX_CURVATURE and rqt <= 0.25 * rlt:
                ego_turn_bay = {**ego_turn_bay, "poly": dict(c=float(ct), a=float(at), b=float(bt), zr=(float(z2.min()), float(z2.max())), kind="curved")}
        hyps.append((ego_turn_bay, shift_line(ego_turn_bay, LANE_WIDTH_M - HALF_CAR_M, "lane", W_GUIDE), dict(left=None, right=None), "mask-half:lane", False))
    if ego_narrow_r is not None:
        hyps.append((shift_line(ego_narrow_r, -LANE_WIDTH_M, "lane", W_GUIDE), ego_narrow_r, dict(left=None, right=None), "mask-right-nom:lane", False))
    if have_road:
        xr_anc = None
        if gr is not None and gr.get("mask_pts") is not None:
            near_gr = gr["mask_pts"][gr["mask_pts"][:, 1] <= Z_RANGE[0] + 2.0, 0]
            if len(near_gr):
                xr_anc = float(np.median(near_gr))
        for l, r, tag in mask_lane_hypotheses(road_gl, road_gr, "road", xr_anchor=xr_anc):
            hyps.append((l, r, dict(left=None, right=None), tag, False))

    # 5) Valutazione unificata con vincoli fisici (larghezza, parallelismo, auto dentro, su strada, ostacoli)
    depth = Z_RANGE[1] - Z_RANGE[0]
    arrow_cands = set()
    for i, ca in enumerate(cands):
        za = pts[ca["inliers"], 1]
        if ca["w_inl"] >= W_SUPPORT_CAP or np.ptp(za) >= 0.40 * depth or za.min() <= Z_RANGE[0] + 2.5 or za.max() >= Z_RANGE[1] - 3.5:
            continue
        for j, cb in enumerate(cands):
            if j <= i or cb["w_inl"] >= W_SUPPORT_CAP:
                continue
            zb = pts[cb["inliers"], 1]
            if np.ptp(zb) >= 0.40 * depth or zb.min() <= Z_RANGE[0] + 2.5 or zb.max() >= Z_RANGE[1] - 3.5:
                continue
            if 0.4 <= abs(x_at(ca) - x_at(cb)) <= 1.5 and min(za.max(), zb.max()) > max(za.min(), zb.min()):
                arrow_cands.update((i, j))

    def side_sup(line):
        if line.get("inliers") is not None:
            return min(line.get("w_inl", 0.0), W_SUPPORT_CAP)
        if "mask_sup" in line:
            return line["mask_sup"]
        return W_GUIDE if line.get("mask_pts") is not None else 0.0

    def eval_hyp(l, r, tag_h, is_single_default, use_guide):
        xl, xr = x_at(l), x_at(r)
        larg = xr - xl
        strong_pair = tag_h == "pair" and min(l.get("w_inl", 0.0), r.get("w_inl", 0.0)) >= W_SUPPORT_CAP
        merge_pair = False
        if (
            strong_pair and arrow_cands
            and LANE_W_MAX < larg <= 6.0
            and l["a"] > r["a"] and abs(l["a"] - r["a"]) <= SLOPE_TOL
            and np.ptp(pts[l["inliers"], 1]) >= 0.60 * depth
            and np.ptp(pts[r["inliers"], 1]) >= 0.60 * depth
        ):
            inside_cands = [k for k, c in enumerate(cands) if c is not l and c is not r and (xl + HALF_CAR_M) < x_at(c) < (xr - HALF_CAR_M)]
            if any(k in arrow_cands for k in inside_cands) and not any(k not in arrow_cands and cands[k]["w_inl"] >= W_GUIDE for k in inside_cands):
                merge_pair = True
        narrow_ok = ego_narrow and (
            (tag_h == "pair" and min(l.get("w_inl", 0.0), r.get("w_inl", 0.0)) >= W_GUIDE
             and np.ptp(pts[l["inliers"], 1]) >= MIN_SEPARATION_M and np.ptp(pts[r["inliers"], 1]) >= MIN_SEPARATION_M)
            or (tag_h in ("single+road", "single+road-right") and max(l.get("w_inl", 0.0), r.get("w_inl", 0.0)) >= W_GUIDE)
        )
        min_w = (LANE_W_MIN - HALF_CAR_M) if narrow_ok else LANE_W_MIN
        max_w = 6.05 if merge_pair else ((LANE_W_MAX + HALF_CAR_M) if strong_pair else (EGO_GUIDE_MAX_W_M if (use_guide and guided) else LANE_W_MAX))
        if not (min_w < larg < max_w):
            return -np.inf, 0.0, 0.0
        has_mask = bool(l.get("mask_pts") is not None or r.get("mask_pts") is not None)
        if abs(l["a"] - r["a"]) > (DIR_AGREE if has_mask else SLOPE_TOL):
            return -np.inf, 0.0, 0.0
        lc = l["poly"]["c"] if l.get("poly") is not None else 0.0
        rc = r["poly"]["c"] if r.get("poly") is not None else 0.0
        l_pts = l.get("inliers") is not None or l.get("mask_inliers") is not None or lc != 0.0
        r_pts = r.get("inliers") is not None or r.get("mask_inliers") is not None or rc != 0.0
        l_sc = l.get("poly") is not None and (l.get("w_inl", 0.0) >= W_SUPPORT_CAP or (l.get("w_inl", 0.0) >= 0.5 * W_SUPPORT_CAP and l["poly"].get("rq_rl", 1.0) <= 0.15))
        r_sc = r.get("poly") is not None and (r.get("w_inl", 0.0) >= W_SUPPORT_CAP or (r.get("w_inl", 0.0) >= 0.5 * W_SUPPORT_CAP and r["poly"].get("rq_rl", 1.0) <= 0.15))
        will_curve = (
            (lc != 0.0 and rc != 0.0 and abs(lc - rc) <= CURV_AGREE)
            or (lc != 0.0 and not r_pts)
            or (rc != 0.0 and not l_pts)
            or (lc != 0.0 and l.get("inliers") is not None and rc == 0.0 and r.get("inliers") is None and (abs(lc) <= CURV_AGREE or l_sc))
            or (rc != 0.0 and r.get("inliers") is not None and lc == 0.0 and l.get("inliers") is None and (abs(rc) <= CURV_AGREE or r_sc))
        )
        if not car_inside(l, r, use_poly=will_curve):
            return -np.inf, 0.0, 0.0
        z_n = Z_RANGE[0]
        if tag_h == "pair" and have_road:
            wl_p, wr_p = l.get("w_inl", 0.0), r.get("w_inl", 0.0)
            if max(wl_p, wr_p) < 0.5 * W_GUIDE or (
                min(wl_p, wr_p) < 0.5 * W_GUIDE
                and (eval_x(l, z_n, will_curve) > -HALF_CAR_M or eval_x(r, z_n, will_curve) < HALF_CAR_M)
            ) or (
                float(pts[l["inliers"], 1].min()) > z_n + 4.0 and float(pts[r["inliers"], 1].min()) > z_n + 4.0
                and abs(l["a"]) <= SLOPE_TOL and abs(r["a"]) <= SLOPE_TOL
                and (eval_x(r, Z_RANGE[1], will_curve) < 0.0 or eval_x(l, Z_RANGE[1], will_curve) > 0.0)
            ):
                return -np.inf, 0.0, 0.0
        if is_single_default:
            real_sd = l if l.get("inliers") is not None else (r if r.get("inliers") is not None else None)
            if have_road and (max(l.get("w_inl", 0.0), r.get("w_inl", 0.0)) < 0.5 * W_GUIDE or (
                real_sd is not None and real_sd.get("w_inl", 0.0) < W_GUIDE and np.ptp(pts[real_sd["inliers"], 1]) < MIN_SEPARATION_M
            )):
                return -np.inf, 0.0, 0.0
            xl_n, xr_n = eval_x(l, z_n, will_curve), eval_x(r, z_n, will_curve)
            if will_curve:
                if xl_n > -HALF_CAR_M or xr_n < HALF_CAR_M:
                    return -np.inf, 0.0, 0.0
            else:
                xl_m, xr_m = 0.5 * (eval_x(l, 0.0, False) + xl_n), 0.5 * (eval_x(r, 0.0, False) + xr_n)
                if max(xl_n, xl_m) > -HALF_CAR_M or min(xr_n, xr_m) < HALF_CAR_M:
                    return -np.inf, 0.0, 0.0
        is_left_half = tag_h.startswith("mask-left") or (tag_h == "single+road-mid" and r.get("inliers") is None)
        if is_left_half and eval_x(r, z_n, will_curve) < HALF_CAR_M:
            return -np.inf, 0.0, 0.0
        if (tag_h.startswith("mask-right") or (tag_h in ("single+road", "single+lane", "single+road-mid") and max(l.get("w_inl", 0.0), r.get("w_inl", 0.0)) < W_GUIDE)) and not will_curve and 0.5 * (eval_x(l, 0.0, False) + eval_x(l, z_n, False)) > HALF_CAR_M:
            return -np.inf, 0.0, 0.0
        if tag_h == "mask:lane" and road_gr is not None:
            xr_n_m = eval_x(r, z_n, will_curve)
            if (xr_n_m < 0.5 * HALF_CAR_M and eval_x(road_gr, z_n) - xr_n_m >= LANE_W_MIN) or (
                xr_n_m > eval_x(road_gr, z_n) + HALF_CAR_M and eval_x(l, z_n, will_curve) > -HALF_CAR_M
            ):
                return -np.inf, 0.0, 0.0
        if tag_h in ("single+lane", "single+road") and not will_curve:
            real_s = l if l.get("inliers") is not None else (r if r.get("inliers") is not None else None)
            if real_s is not None and real_s.get("w_inl", 0.0) < 2.0 * W_GUIDE and np.ptp(pts[real_s["inliers"], 1]) < MIN_SEPARATION_M:
                return -np.inf, 0.0, 0.0
        if tag_h == "single+road-mid" and l.get("inliers") is None and (
            (eval_x(l, z_n, will_curve) > -0.5 * HALF_CAR_M and eval_x(l, Z_RANGE[1], will_curve) > 0.0)
            or (xr < HALF_CAR_M and eval_x(r, Z_RANGE[1], will_curve) < 0.0 and abs(0.5 * (l["a"] + r["a"])) <= SLOPE_TOL)
        ):
            return -np.inf, 0.0, 0.0
        if not strong_pair:
            w_n = eval_x(r, z_n, will_curve) - eval_x(l, z_n, will_curve)
            w_f = eval_x(r, Z_RANGE[1], will_curve) - eval_x(l, Z_RANGE[1], will_curve)
            if max(w_n, w_f) > EGO_GUIDE_MAX_W_M or min(w_n, w_f) < min_w - HALF_CAR_M:
                return -np.inf, 0.0, 0.0

        g_pen = 0.0
        if use_guide and guided and tag_h != "mask-curve:lane" and not merge_pair:
            dl, dr = abs(xl - x_at(gl)), abs(xr - x_at(gr))
            if (dl > GUIDE_REJECT_M and not (strong_pair and not strong_hits[0])) or (dr > GUIDE_REJECT_M and not (strong_pair and not strong_hits[1])):
                return -np.inf, 0.0, 0.0
            g_pen = W_GUIDE * (dl + dr)

        rf = lane_road_frac(l, r, road, valid_rf, use_poly=will_curve) if have_road else 1.0
        if have_road and rf < ROAD_MIN_FRAC:
            both_real = (not l.get("stimata")) and (not r.get("stimata"))
            if not (both_real and min(l.get("w_inl", 0.0), r.get("w_inl", 0.0)) >= 100.0 and rf >= 0.50):
                return -np.inf, rf, 0.0

        sup = side_sup(l) + side_sup(r)
        if tag_h == "single+road" and r is road_gr and rf >= 0.95 and abs(l["a"] - r["a"]) <= SLOPE_TOL:
            m_r = [c["w_inl"] for c in cands if c is not l and c["w_inl"] >= W_GUIDE and abs(x_at(c) - xr) < 0.6 and x_at(c) - xl >= LANE_W_MAX]
            if m_r:
                sup += min(max(m_r), W_SUPPORT_CAP) - side_sup(r)
        if tag_h.startswith("mask-right") or tag_h == "single+road-right":
            sup += 0.25 * W_GUIDE  # guida a destra: leggera preferenza sulla meta' destra a parita' di supporto
        a_lane = 0.5 * (l["a"] + r["a"])
        if will_curve or abs(a_lane) > 2.0 * DIR_AGREE:
            c_mid = 0.5 * (eval_x(l, z_n, will_curve) + eval_x(r, z_n, will_curve))
        else:
            c_mid = 0.25 * (eval_x(l, 0.0, False) + eval_x(r, 0.0, False) + eval_x(l, z_n, False) + eval_x(r, z_n, False))
        obs_pen = obstacle_penalty(l, r, obs_boxes, use_poly=will_curve)
        pen = W_CENTER * abs(c_mid)
        left_curb_hug = (
            not (use_guide and guided) and road_gl is not None and road_gr is not None
            and x_at(road_gr) - x_at(road_gl) > LANE_W_MAX
            and l.get("inliers") is not None and l.get("w_inl", 0.0) < W_SUPPORT_CAP
            and r.get("w_inl", 0.0) < W_GUIDE
            and xl < x_at(road_gl) + 0.5 * HALF_CAR_M and c_mid < -HALF_CAR_M
        )
        if is_left_half or left_curb_hug:
            pen += W_GUIDE  # guida a destra: evita la meta' sinistra contromano su strade larghe non marcate
        for k_c, c in enumerate(cands):
            if c is l or c is r or c["w_inl"] < W_GUIDE or (merge_pair and k_c in arrow_cands):
                continue
            xc = x_at(c)
            long_div = c["w_inl"] >= W_SUPPORT_CAP and c.get("inliers") is not None and np.ptp(pts[c["inliers"], 1]) >= 0.5 * (Z_RANGE[1] - Z_RANGE[0])
            if abs(c["a"] - a_lane) <= SLOPE_TOL and (abs(xc) >= HALF_CAR_M or long_div) and (xl + HALF_CAR_M) < xc < (xr - HALF_CAR_M):
                pen += min(c["w_inl"], W_SUPPORT_CAP)
        is_half_road = ("half" in tag_h) or ("road-mid" in tag_h)
        if not (use_guide and guided) and not is_half_road and not narrow_ok and not merge_pair:
            pen += W_WIDTH * abs(larg - LANE_WIDTH_M)
        if not strong_pair:
            pen += W_WIDTH * max(0.0, LANE_W_MIN - min(w_n, w_f))
        pen += g_pen + W_ROAD * max(0.0, 0.95 - rf) + obs_pen
        return sup - pen, rf, obs_pen

    best_choice = None
    best_overall_s = -np.inf
    for use_guide in ([True, False] if guide_trusted else [False]):
        best_s = -np.inf
        cur = None
        cur_obs = 0.0
        for l, r, sel_h, tag_h, is_sd in hyps:
            s, rf, op = eval_hyp(l, r, tag_h, is_sd, use_guide)
            if s > best_s:
                best_s = s
                cur = (l, r, sel_h, tag_h, rf)
                cur_obs = op
        if cur is not None and best_s > best_overall_s:
            best_overall_s = best_s
            best_choice = cur
        if cur is not None and cur_obs < W_OBS_SLICE:
            break

    if best_choice is None and have_road:
        fallback_hyps = mask_lane_hypotheses(gl, gr, "lane") + mask_lane_hypotheses(road_gl, road_gr, "road")
        if not any(car_inside(h[0], h[1]) for h in fallback_hyps):
            rgl_s = mask_border_line(road_c, "left", obs_body=ob_road, source="road", max_slope=2.0 * MAX_SLOPE)
            rgr_s = mask_border_line(road_c, "right", obs_body=ob_road, source="road", max_slope=2.0 * MAX_SLOPE)
            fallback_hyps = mask_lane_hypotheses(rgl_s, rgr_s, "road")
            if rgr_s is not None and rgl_s is None and len(pts) >= MIN_INLIERS:
                w_perp = ((rgr_s["a"] * pts[:, 1] + rgr_s["b"]) - pts[:, 0]) / float(np.hypot(1.0, rgr_s["a"]))
                sel_p = (w_perp >= LANE_W_MIN) & (w_perp <= LANE_W_MAX)
                if int(sel_p.sum()) >= MIN_INLIERS and np.ptp(pts[sel_p, 1]) >= 2.0:
                    a_p, b_p = np.polyfit(pts[sel_p, 1], pts[sel_p, 0], 1)
                    d_p = line_distance(pts[sel_p], a_p, b_p)
                    if abs(a_p - rgr_s["a"]) <= 2.0 * SLOPE_TOL and float(np.median(d_p)) <= INLINER_TRESHOLD_M:
                        l_p = dict(
                            a=float(a_p), b=float(b_p), inliers=sel_p, n_iter=0, stimata=False, source="paint",
                            poly=dict(c=0.0, a=float(a_p), b=float(b_p), zr=Z_RANGE, kind="straight"),
                        )
                        fallback_hyps.append((l_p, rgr_s, "mask-right-paint:road"))
        if not any(car_inside(h[0], h[1]) for h in fallback_hyps):
            a_fb = a_ref if a_ref is not None else (cands[0]["a"] if cands else 0.0)
            x_c = 0.0
            vis_rows = np.flatnonzero(road_c.any(1))
            if len(vis_rows):
                cols = np.flatnonzero(road_c[vis_rows[-min(len(vis_rows), 20):]].any(0))
                if len(cols):
                    xl_v = X_RANGE[0] + cols[0] / PX_PER_M
                    xr_v = X_RANGE[0] + cols[-1] / PX_PER_M
                    x_c = float(np.clip(0.0, xl_v + 0.5 * LANE_WIDTH_M, xr_v - 0.5 * LANE_WIDTH_M)) if xr_v - xl_v >= LANE_WIDTH_M else 0.5 * (xl_v + xr_v)
            base = dict(a=a_fb, b=x_c - a_fb * Z_RANGE[0], inliers=None, n_iter=0, stimata=True, source="road",
                        poly=dict(c=0.0, a=a_fb, b=x_c - a_fb * Z_RANGE[0], zr=Z_RANGE, kind="straight"))
            fallback_hyps = [(shift_line(base, -0.5 * LANE_WIDTH_M, "road"),
                              shift_line(base, 0.5 * LANE_WIDTH_M, "road"), "mask-clamp:road")]
        if fallback_hyps:
            def _fb_key(h):
                rf_h = lane_road_frac(h[0], h[1], road, valid_rf)
                has_paint = (not h[0].get("stimata")) or (not h[1].get("stimata"))
                return (car_inside(h[0], h[1]), rf_h >= ROAD_MIN_FRAC and has_paint, rf_h)
            l, r, tag_h = max(fallback_hyps, key=_fb_key)
            best_choice = (l, r, dict(left=None, right=None), f"fallback:{tag_h}", lane_road_frac(l, r, road, valid_rf))

    ransac_sx = ransac_dx = None
    sel = dict(left=None, right=None)
    alt_name = None
    road_frac = None
    stimata = False
    if best_choice is not None:
        ransac_sx, ransac_dx, sel, alt_name, road_frac = best_choice
        stimata = bool(ransac_sx.get("stimata") or ransac_dx.get("stimata"))

    out = dict(points=pts_dict, pts=pts, candidates=cands, ransac_sx=ransac_sx, ransac_dx=ransac_dx,
               stimata=stimata, sel=sel, guide=guide, slope_ref=a_ref, road_frac=road_frac, alt=alt_name,
               ego_too_wide=ego_wide, supports=sorted((c["w_inl"] for c in cands), reverse=True))
    if ransac_sx and ransac_dx:
        curved = curved_pair(ransac_sx, ransac_dx, pts)
        out["overlay"] = draw_line(img, M_inv, *curved)
        pred = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(pred, [lane_polygon(*curved, M_inv)], 1)
        out["pred_mask"] = pred > 0
        out["curved"] = curved
        center = ego_centerline(curved)
        kappa, radius = curvature_at(center, Z_RANGE[0])
        target = lookahead_point(center)
        steering = pure_pursuit_steering(target, center=center)
        out.update(center=center, curvature=kappa, radius=radius, target=target, steering=steering)
        draw_prediction(out["overlay"], M_inv, center, target, steering=steering)
    return out


# ---------------- funzioni di debug visivo BEV ----------------
def plot_bev_debug(img_tresh, fitting_out, out_path=None):
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow(
        img_tresh,
        cmap="gray",
        origin="upper",
        extent=(X_RANGE[0], X_RANGE[1], Z_RANGE[0], Z_RANGE[1]),
        aspect="auto",
    )
    ax.axvline(0, color="yellow", linestyle="--", linewidth=1, label="Centro veicolo")

    pts = fitting_out["pts"]
    for label, line_key, color in (("Sinistra", "ransac_sx", "red"), ("Destra", "ransac_dx", "cyan")):
        line = fitting_out[line_key]
        if line is None:
            ax.plot([], [], color=color, label=f"{label}: retta non trovata")
            continue

        if line.get("inliers") is not None:
            inl = pts[line["inliers"]]
            ax.scatter(inl[:, 0], inl[:, 1], s=5, color=color, label=f"Inlier {label.lower()} ({len(inl)})")
            z_values = np.linspace(inl[:, 1].min(), inl[:, 1].max(), 100) if len(inl) > 0 else np.linspace(Z_RANGE[0], Z_RANGE[1], 100)
            style = "-"
            name = f"Retta {label.lower()}"
        else:
            z_values = np.linspace(Z_RANGE[0], Z_RANGE[1], 100)
            style = "--"
            name = f"Retta {label.lower()} (STIMATA)"
        ax.plot(line["a"] * z_values + line["b"], z_values,
                color=color, linewidth=2, linestyle=style, label=name)
    for l in fitting_out.get("curved", []):
        z = np.linspace(*l["zr"], 100)
        ax.plot(l["c"] * z ** 2 + l["a"] * z + l["b"], z, "w--", linewidth=1)

    ax.set(
        xlabel="x laterale (m)",
        ylabel="z in avanti (m)",
        title="Bird-Eye View: pixel candidati e inlier RANSAC",
        xlim=X_RANGE,
        ylim=Z_RANGE,
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
    else:
        plt.show()


def plot_candidates_thresh(img_tresh, out, out_path=None):
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow(img_tresh, cmap="gray", origin="upper", extent=(X_RANGE[0], X_RANGE[1], Z_RANGE[0], Z_RANGE[1]), aspect="auto")
    ax.axvline(0, color="yellow", linestyle="--", linewidth=1, label="Vehicle center")

    guide = out.get("guide")
    if guide is not None and guide.get("mask") is not None:
        ax.contour((guide["mask"] > 0).astype(float), levels=[0.5], colors="white", linewidths=1.5, extent=(X_RANGE[0], X_RANGE[1], Z_RANGE[0], Z_RANGE[1]), origin="upper")
        ax.plot([], [], color="white", label=f"guide mask ({guide['source']})")
    if guide is not None and guide.get("obs_ground") is not None and guide["obs_ground"].any():
        ax.contour((guide["obs_ground"] > 0).astype(float), levels=[0.5], colors="orange", linewidths=1.5, extent=(X_RANGE[0], X_RANGE[1], Z_RANGE[0], Z_RANGE[1]), origin="upper")
        ax.plot([], [], color="orange", label="obstacle footprint")

    a_ref = out.get("slope_ref")
    if a_ref is not None:
        zz = np.linspace(Z_RANGE[0], Z_RANGE[1], 100)
        ax.plot(a_ref * (zz - Z_REF), zz, ":", color="magenta", linewidth=1.5, label=f"mask direction a={a_ref:+.2f}")

    pts = out["pts"]
    role = {v: k for k, v in out["sel"].items() if v is not None}
    for k, c in enumerate(out["candidates"]):
        col = cmap(k % 10)
        inl = pts[c["inliers"]]
        ax.scatter(inl[:, 0], inl[:, 1], s=5, color=col)
        z = np.linspace(inl[:, 1].min(), inl[:, 1].max(), 100)
        tag = f" -> {role[k].upper()}" if k in role else ""
        ax.plot(c["a"] * z + c["b"], z, color=col, linewidth=2,
                linestyle="-" if k in role else ":",
                label=f"#{k} x@mid={x_at(c):+.2f} a={c['a']:+.2f} n={len(inl)}{tag}")

    z = np.linspace(Z_RANGE[0], Z_RANGE[1], 100)
    for key in ("ransac_sx", "ransac_dx"):
        l = out[key]
        if l is not None and l.get("inliers") is None:
            ax.plot(l["a"] * z + l["b"], z, "--", color="white", linewidth=2,
                    label=f"estimated ({l.get('source', 'default')})")

    ax.set(xlabel="x lateral (m)", ylabel="z forward (m)", title="Bird-Eye View: all candidates", xlim=X_RANGE, ylim=Z_RANGE)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
    else:
        plt.show()


def project_bev_xz(x, z, M_inv):
    col = (np.asarray(x) - X_RANGE[0]) * PX_PER_M
    row = (Z_RANGE[1] - np.asarray(z)) * PX_PER_M
    pts = np.column_stack((col, row)).astype(np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, M_inv).reshape(-1, 2)


def plot_candidates_image(img, out, M_inv, out_path=None):
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(img)
    ax.axis("off")

    pts = out["pts"]
    role = {v: k for k, v in out["sel"].items() if v is not None}
    for k, c in enumerate(out["candidates"]):
        col = cmap(k % 10)
        inl = pts[c["inliers"]]
        p = project_bev_xz(inl[:, 0], inl[:, 1], M_inv)
        ax.scatter(p[:, 0], p[:, 1], s=4, color=col)
        z = np.linspace(inl[:, 1].min(), inl[:, 1].max(), 100)
        q = project_bev_xz(c["a"] * z + c["b"], z, M_inv)
        tag = f" -> {role[k].upper()}" if k in role else ""
        ax.plot(q[:, 0], q[:, 1], color=col, linewidth=2,
                linestyle="-" if k in role else ":",
                label=f"#{k} x@mid={x_at(c):+.2f} a={c['a']:+.2f} n={len(inl)}{tag}")

    z = np.linspace(Z_RANGE[0], Z_RANGE[1], 100)
    for key in ("ransac_sx", "ransac_dx"):
        l = out[key]
        if l is not None and l.get("inliers") is None:
            q = project_bev_xz(l["a"] * z + l["b"], z, M_inv)
            ax.plot(q[:, 0], q[:, 1], color="black", linewidth=4)
            ax.plot(q[:, 0], q[:, 1], "--", color="white", linewidth=2,
                    label=f"estimated ({l.get('source', 'default')})")

    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_title("All candidates on the original image")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
    else:
        plt.show()
