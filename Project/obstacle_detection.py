import cv2
import numpy as np
import torch
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
import lane_fitting as lf
from lane_pipeline import X_RANGE, Z_RANGE, PX_PER_M

# ID ufficiali delle classi COCO (1-indexed in torchvision)
COCO_ROAD_CLASSES = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
}

# Gruppi di classi mutuamente esclusive per NMS inter-classe (evita doppioni es. truck+bus/car)
_CLASS_GROUP = {
    1: "person",
    2: "two_wheel",
    4: "two_wheel",
    3: "vehicle",
    6: "vehicle",
    8: "vehicle",
}

# Dimensioni fisiche effettive (m) per costruire l'impronta a terra in BEV senza sovrastime
CLASS_LENGTH_M = {
    1: 0.6,   # person
    2: 1.7,   # bicycle
    3: 4.0,   # car
    4: 1.9,   # motorcycle
    6: 8.5,   # bus
    8: 7.5,   # truck
}

CLASS_WIDTH_M = {
    1: 0.6,   # person
    2: 0.7,   # bicycle
    3: 1.85,  # car
    4: 0.8,   # motorcycle
    6: 2.5,   # bus
    8: 2.5,   # truck
}

LANE_MARGIN_M = 0.05        # tolleranza laterale minima (m) sui bordi corsia
MAX_OBS_Z_M = 42.0          # distanza massima (m) oltre la quale ignorare gli ostacoli
MAX_OBS_X_M = 12.0          # semi-ampiezza laterale massima (m) del corridoio stradale
BODY_LOWER_FRAC = 0.45      # frazione inferiore del bbox 2D (zona ruote/paraurti a contatto col suolo)


def _box_iou_cont(b1, b2):
    """Restituisce (IoU, contenimento=inter/min_area, area1, area2) tra due bbox 2D."""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-6), inter / min(a1, a2), a1, a2


def filter_detections(detections, img_shape, base_conf=0.5):
    """
    Post-processing delle detection grezze:
      1) Filtri geometrici 2D (dimensione minima, cielo sopra orizzonte, aspect ratio pedoni).
      2) NMS per gruppo di classi ({car,truck,bus}, {bicycle,motorcycle}, {person}) con
         fusione della probabilita' softmax per doppioni inter-classe (es. furgone=truck+bus).
      3) Soppressione di sub-box annidati (es. lunotto/cofano rilevato dentro l'auto intera).
      4) Soglia di confidenza per classe post-fusione.
    """
    if not detections:
        return []

    h_img = img_shape[0]
    cleaned = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        bw, bh = x2 - x1, y2 - y1
        if bw < 12.0 or bh < 16.0:
            continue
        if y2 < 0.35 * h_img:
            continue
        if d["cls_id"] == 1 and bw > 1.3 * bh:
            continue
        cleaned.append(dict(d))

    by_group = {}
    for d in cleaned:
        by_group.setdefault(_CLASS_GROUP.get(d["cls_id"], "other"), []).append(d)

    kept_all = []
    for items in by_group.values():
        items.sort(key=lambda d: -d["conf"])
        kept = []
        for cand in items:
            suppressed = False
            for k in kept:
                iou, _, _, _ = _box_iou_cont(k["box"], cand["box"])
                if iou >= 0.45:
                    if k["cls_id"] != cand["cls_id"] and iou >= 0.60:
                        k["conf"] = min(0.99, 1.0 - (1.0 - k["conf"]) * (1.0 - cand["conf"]))
                    suppressed = True
                    break
            if not suppressed:
                kept.append(cand)

        # Soppressione di sotto-riquadri annidati nello stesso gruppo (contenimento >= 80%)
        n = len(kept)
        drop = [False] * n
        for i in range(n):
            if drop[i]:
                continue
            for j in range(i + 1, n):
                if drop[j]:
                    continue
                iou, cont, ai, aj = _box_iou_cont(kept[i]["box"], kept[j]["box"])
                if cont >= 0.74:
                    outer, inner = (i, j) if ai >= aj else (j, i)
                    if (cont >= 0.80 and kept[outer]["conf"] >= kept[inner]["conf"]) or (
                        cont >= 0.74 and kept[outer]["conf"] >= kept[inner]["conf"] + 0.15
                    ) or (
                        cont >= 0.80
                        and iou >= 0.28
                        and kept[outer]["conf"] >= kept[inner]["conf"] - 0.08
                        and kept[outer]["conf"] >= 0.60
                    ):
                        drop[inner] = True
                        if inner == i:
                            break
                    elif cont >= 0.80:
                        drop[outer] = True
                        if outer == i:
                            break
        kept_all.extend(d for idx, d in enumerate(kept) if not drop[idx])

    final = []
    for d in kept_all:
        min_c = max(base_conf, 0.60 if d["cls_id"] == 1 else 0.56)
        if d["conf"] >= min_c:
            final.append(d)
    return final


class ObstacleDetector:
    def __init__(self, conf=0.5, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf = conf
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        self.transforms = weights.transforms()
        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(self.device)
        self.model.eval()
        self.target_ids = set(COCO_ROAD_CLASSES.keys())

    @torch.inference_mode()
    def detect(self, img_rgb):
        """Esegue inference COCO (torchvision) sull'immagine RGB con NMS inter-classe e filtri."""
        # img_rgb: uint8 (H, W, 3) -> tensor float [0, 1] (3, H, W)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).to(self.device)
        inp = self.transforms(tensor)
        out = self.model([inp])[0]

        boxes = out["boxes"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        scores = out["scores"].cpu().numpy()

        raw_thresh = min(self.conf, 0.5)
        detections = []
        for (x1, y1, x2, y2), cls_id, score in zip(boxes, labels, scores):
            cls_id = int(cls_id)
            if score < raw_thresh or cls_id not in self.target_ids:
                continue
            detections.append({
                "box": (float(x1), float(y1), float(x2), float(y2)),
                "cls_id": cls_id,
                "cls": COCO_ROAD_CLASSES[cls_id],
                "conf": float(score),
            })
        return filter_detections(detections, img_rgb.shape, base_conf=self.conf)


def image_to_bev_xz(uv_points, M):
    """Converte punti pixel (N, 2) dell'immagine originale in coordinate strada (x, z) in metri."""
    pts = np.asarray(uv_points, dtype=np.float32).reshape(-1, 1, 2)
    bev_px = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
    x = X_RANGE[0] + bev_px[:, 0] / PX_PER_M
    z = Z_RANGE[1] - bev_px[:, 1] / PX_PER_M
    return x, z


def _tight_ground_footprint(det, M, lat_margin_m=0.0, ref_x=0.0, img_w=None):
    """
    Calcola i limiti reali a terra (x_min, x_max, z_front, z_back) riducendo il box
    all'effettiva larghezza e lunghezza del veicolo (senza sovrastime prospettiche).
    """
    x1, y1, x2, y2 = det["box"]
    xs, zs = image_to_bev_xz([(x1, y2), (x2, y2)], M)
    z_front = float(np.mean(zs))
    length_m = CLASS_LENGTH_M.get(det["cls_id"], 4.0)
    max_width_m = CLASS_WIDTH_M.get(det["cls_id"], 1.85)
    z_back = z_front + length_m

    x_lo = float(min(xs))
    x_hi = float(max(xs))
    raw_w = x_hi - x_lo
    x_c = 0.5 * (x_lo + x_hi)

    # Se il bbox 2D visto di scorcio proietta una larghezza maggiore dell'auto reale,
    # riduce l'impronta alla larghezza fisica effettiva ancorandola al lato esterno rispetto a ref_x
    # (oppure al lato interno visibile se il lato esterno e' tagliato dal bordo immagine).
    if raw_w > max_width_m:
        crop_r = img_w is not None and x2 >= img_w - 15
        crop_l = img_w is not None and x1 <= 15
        if x_c > ref_x + 0.5:
            if crop_r:
                x_hi = x_lo + max_width_m
            else:
                x_lo = x_hi - max_width_m
        elif x_c < ref_x - 0.5:
            if crop_l:
                x_lo = x_hi - max_width_m
            else:
                x_hi = x_lo + max_width_m
        else:
            x_lo = x_c - 0.5 * max_width_m
            x_hi = x_c + 0.5 * max_width_m

    return x_lo - lat_margin_m, x_hi + lat_margin_m, z_front, z_back


def build_obstacle_bev_masks(detections, M, bev_shape, img_shape, pad_px=0, lat_margin_m=0.0):
    """
    Costruisce le rappresentazioni BEV ridotte all'effettiva area a terra degli ostacoli:
      - obs_body_bev   : uint8 (H_bev, W_bev), solo la fascia inferiore a contatto col suolo
                         warpata in BEV (evita di proiettare il tetto dell'auto sull'asfalto
                         cancellando le strisce della corsia e generando falsi negativi).
      - obs_ground_bev : uint8 (H_bev, W_bev), impronta fisica effettiva a terra.
      - obs_boxes      : lista di dict con limiti reali a terra (x_min, x_max, z_min, z_max, cls).
    """
    h_bev, w_bev = bev_shape
    h_img, w_img = img_shape[:2]
    obs_body_img = np.zeros((h_img, w_img), dtype=np.uint8)
    obs_ground_bev = np.zeros((h_bev, w_bev), dtype=np.uint8)
    obs_boxes = []

    if not detections:
        return np.zeros((h_bev, w_bev), dtype=np.uint8), obs_ground_bev, obs_boxes

    for det in detections:
        x1, y1, x2, y2 = det["box"]

        # 1) Maschera 2D ristretta alla sola fascia inferiore (ruote/paraurti), senza padding
        y_contact_top = y2 - BODY_LOWER_FRAC * (y2 - y1)
        ix1 = max(0, int(round(x1)) - pad_px)
        iy1 = max(0, int(round(y_contact_top)) - pad_px)
        ix2 = min(w_img, int(round(x2)) + pad_px)
        iy2 = min(h_img, int(round(y2)) + pad_px)
        if ix2 > ix1 and iy2 > iy1:
            obs_body_img[iy1:iy2, ix1:ix2] = 255

        # 2) Impronta fisica effettiva a terra (larghezza e lunghezza reali del veicolo)
        x_min, x_max, z_front, z_back = _tight_ground_footprint(det, M, lat_margin_m=lat_margin_m, img_w=w_img)

        if z_back < Z_RANGE[0] or z_front > Z_RANGE[1]:
            continue
        if x_max < X_RANGE[0] or x_min > X_RANGE[1]:
            continue

        z_min = max(Z_RANGE[0], z_front)
        z_max = min(Z_RANGE[1], z_back)
        if z_min >= z_max:
            continue

        obs_boxes.append(dict(
            x_min=x_min,
            x_max=x_max,
            z_min=z_min,
            z_max=z_max,
            cls=det["cls"],
        ))

        c1 = int(np.clip((x_min - X_RANGE[0]) * PX_PER_M, 0, w_bev - 1))
        c2 = int(np.clip((x_max - X_RANGE[0]) * PX_PER_M, 0, w_bev - 1))
        r1 = int(np.clip((Z_RANGE[1] - z_max) * PX_PER_M, 0, h_bev - 1))
        r2 = int(np.clip((Z_RANGE[1] - z_min) * PX_PER_M, 0, h_bev - 1))
        if c2 > c1 and r2 > r1:
            obs_ground_bev[r1:r2 + 1, c1:c2 + 1] = 255

    obs_body_bev = cv2.warpPerspective(obs_body_img, M, (w_bev, h_bev), flags=cv2.INTER_NEAREST)
    return obs_body_bev, obs_ground_bev, obs_boxes


def evaluate_obstacles(detections, M, curved=None, margin_m=LANE_MARGIN_M):
    """
    Calcola posizione (x, z), distanza dall'ego vehicle, applica controlli fisici 3D /
    di corridoio e verifica se l'ostacolo ricade nella corsia ego predetta (`curved`).
    """
    if not detections:
        return []

    feet_uv = [((d["box"][0] + d["box"][2]) * 0.5, d["box"][3]) for d in detections]
    xs, zs = image_to_bev_xz(feet_uv, M)

    # Orizzonte affidabile di estrapolazione IN LANE (su curve strette oltre 22m la tangente diverge)
    z_inlane_max = MAX_OBS_Z_M
    lane_div = False
    if curved is not None:
        c_max = max(abs(curved[0].get("c", 0.0)), abs(curved[1].get("c", 0.0)))
        if c_max >= 0.008:
            z_inlane_max = float(Z_RANGE[1]) + 2.0
        if c_max < 1e-4 and (curved[1]["a"] - curved[0]["a"]) > 0.04:
            lane_div = True

    prelim = []
    for det, x, z in zip(detections, xs, zs):
        x, z = float(x), float(z)
        if not (lf.EGO_Z_M < z <= MAX_OBS_Z_M) or abs(x) > MAX_OBS_X_M:
            continue

        x1, y1, x2, y2 = det["box"]
        xs_raw, _ = image_to_bev_xz([(x1, y2), (x2, y2)], M)
        raw_w = abs(float(xs_raw[1] - xs_raw[0]))
        raw_h = raw_w * (y2 - y1) / max(x2 - x1, 1.0)

        # Controllo dimensioni fisiche 3D (scarta paletti/scatoloni/parti piccole mal classificate)
        if det["cls_id"] == 1 and raw_h < 1.10:
            continue
        if det["cls_id"] in (3, 6, 8) and x1 > 8.0 and raw_w < 0.90 and raw_h < 0.90:
            continue

        in_ego = False
        if curved is not None and z <= z_inlane_max:
            z_arr = np.array([z])
            x_left = float(lf.boundary_x(curved[0], z_arr)[0])
            x_right = float(lf.boundary_x(curved[1], z_arr)[0])
            if lane_div and z > Z_RANGE[1]:
                z20 = np.array([float(Z_RANGE[1])])
                w20 = float(lf.boundary_x(curved[1], z20)[0] - lf.boundary_x(curved[0], z20)[0])
                xc_z = 0.5 * (x_left + x_right)
                x_left, x_right = xc_z - 0.5 * w20, xc_z + 0.5 * w20
            x_lane_c = 0.5 * (x_left + x_right)
            x_lo, x_hi, _, _ = _tight_ground_footprint(det, M, ref_x=x_lane_c)
            fp_c = 0.5 * (x_lo + x_hi)
            in_ego = (x_left - margin_m) <= fp_c <= (x_right + margin_m)

        # Filtro confidenza dipendente dalla distanza prima della selezione lead vehicle
        conf = det["conf"]
        if in_ego:
            if z > 28.0 and conf < 0.62:
                continue
        else:
            if z > 35.0:
                continue
            if z > 28.0 and (abs(x) > 6.5 or conf < 0.72):
                continue
            if z > 22.0 and conf < 0.62:
                continue

        dist_m = float(np.hypot(x, z - lf.EGO_Z_M))
        prelim.append({
            **det,
            "x": x,
            "z": z,
            "distance_m": dist_m,
            "in_ego_lane": in_ego,
        })

    prelim.sort(key=lambda o: o["distance_m"])

    # Regola lead-vehicle: un veicolo in corsia ego occlude quelli dietro (>2.5m) nella stessa corsia
    lead_vehicle_z = None
    enriched = []
    for obs in prelim:
        if obs["in_ego_lane"]:
            if lead_vehicle_z is not None and obs["z"] > lead_vehicle_z + 2.5:
                obs["in_ego_lane"] = False
                if obs["z"] > 35.0 or (obs["z"] > 28.0 and (abs(obs["x"]) > 6.5 or obs["conf"] < 0.72)):
                    continue
            elif obs["cls_id"] in (3, 6, 8):
                lead_vehicle_z = obs["z"]
        enriched.append(obs)

    return enriched


def _rect_overlap(r1, r2):
    ix1, iy1 = max(r1[0], r2[0]), max(r1[1], r2[1])
    ix2, iy2 = min(r1[2], r2[2]), min(r1[3], r2[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def _place_label(x1, y1, x2, y2, lw, lh, w_img, h_img, placed):
    """Trova una posizione leggibile per l'etichetta evitando sovrapposizioni e tagli ai bordi."""
    def clamp(lx, ly):
        lx = int(np.clip(lx, 0, max(0, w_img - lw)))
        ly = int(np.clip(ly, 0, max(0, h_img - lh)))
        return (lx, ly, lx + lw, ly + lh)

    candidates = [
        clamp(x1, y1 - lh),
        clamp(x2 - lw, y1 - lh),
        clamp(x1, y2 + 2),
        clamp(x2 - lw, y2 + 2),
        clamp(x1, y1 - 2 * lh - 2),
        clamp(x2 - lw, y1 - 2 * lh - 2),
        clamp(x1, y1 + 2),
        clamp(x1, y2 + lh + 4),
    ]
    best = candidates[0]
    best_ov = None
    for cand in candidates:
        ov = sum(_rect_overlap(cand, p) for p in placed)
        if ov == 0:
            return cand
        if best_ov is None or ov < best_ov:
            best_ov = ov
            best = cand
    return best


def draw_obstacles(img_rgb, obstacles):
    """
    Disegna i bounding box sull'immagine RGB:
      - Rosso spesso (sempre in primo piano): ostacolo nella corsia ego
      - Giallo sottile: ostacolo fuori corsia
    Le etichette vengono posizionate con gestione delle collisioni (priorita' agli IN LANE vicini).
    """
    out = img_rgb.copy()
    if not obstacles:
        return out

    h_img, w_img = out.shape[:2]

    # 1) Disegna prima i box fuori corsia (dal piu' lontano al piu' vicino), poi gli IN LANE sopra
    box_order = (
        sorted([o for o in obstacles if not o["in_ego_lane"]], key=lambda o: -o["distance_m"])
        + sorted([o for o in obstacles if o["in_ego_lane"]], key=lambda o: -o["distance_m"])
    )
    for obs in box_order:
        x1, y1, x2, y2 = map(int, obs["box"])
        in_lane = obs["in_ego_lane"]
        color = (255, 40, 40) if in_lane else (255, 200, 0)
        thickness = 3 if in_lane else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

    # 2) Disegna le etichette dando priorita' di spazio agli IN LANE e agli ostacoli piu' vicini
    label_order = (
        sorted([o for o in obstacles if o["in_ego_lane"]], key=lambda o: o["distance_m"])
        + sorted([o for o in obstacles if not o["in_ego_lane"]], key=lambda o: o["distance_m"])
    )
    placed = []
    for obs in label_order:
        x1, y1, x2, y2 = map(int, obs["box"])
        in_lane = obs["in_ego_lane"]
        color = (255, 40, 40) if in_lane else (255, 200, 0)
        txt_color = (255, 255, 255) if in_lane else (0, 0, 0)
        font_scale = 0.55 if in_lane else 0.46
        txt_thick = 2 if in_lane else 1

        tag = "IN LANE " if in_lane else ""
        label = f"{tag}{obs['cls']} {obs['distance_m']:.1f}m"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_thick)
        pad_x, pad_y = 4, 3
        lw = tw + 2 * pad_x
        lh = th + baseline + 2 * pad_y

        lx1, ly1, lx2, ly2 = _place_label(x1, y1, x2, y2, lw, lh, w_img, h_img, placed)
        placed.append((lx1, ly1, lx2, ly2))

        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(out, label, (lx1 + pad_x, ly1 + pad_y + th),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, txt_thick, cv2.LINE_AA)

    return out
