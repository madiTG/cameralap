"""Wykrywanie kolorowych naklejek i śledzenie autek na obrazie z kamery."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .models import ColorSample, DetectionSettings, TrackedObject, clamp

# Minimalne nasycenie i jasność piksela, który może być próbką koloru.
MIN_SAMPLE_SATURATION = 45
MIN_SAMPLE_VALUE = 35
MIN_SAMPLE_PIXELS = 8
MIN_COLOR_RATIO = 0.05

_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass(frozen=True)
class Detection:
    """Wykryte autko w jednej klatce obrazu."""

    object_id: str
    name: str
    center: tuple[float, float]  # środek plamki w pikselach klatki
    bbox: tuple[int, int, int, int]  # x, y, szerokość, wysokość w pikselach
    area: int
    rgb: tuple[int, int, int]


@dataclass
class _Candidate:
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area: float


@dataclass
class _Track:
    center: tuple[float, float]
    velocity: tuple[float, float]
    last_seen: float


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Zaznaczony obszar jest pusty.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3:
        raise ValueError("Nieobsługiwany format obrazu.")
    channels = image.shape[2]
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if channels == 3:
        return image
    raise ValueError("Nieobsługiwany format obrazu.")


def build_color_sample(roi_bgr: np.ndarray, name: str = "kolor") -> ColorSample:
    """Tworzy próbkę koloru na podstawie prostokątnego wycinka obrazu.

    Z wycinka odrzucane są piksele szare, czarne i białe (np. fragment
    karoserii), a następnie wyznaczany jest średni odcień (z obsługą
    zawijania czerwieni przez 0/179) oraz zakresy nasycenia i jasności.
    """
    bgr = _as_bgr(roi_bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    flat_hsv = hsv.reshape(-1, 3)
    flat_bgr = bgr.reshape(-1, 3)

    hues = flat_hsv[:, 0]
    sats = flat_hsv[:, 1]
    vals = flat_hsv[:, 2]

    valid = (sats >= MIN_SAMPLE_SATURATION) & (vals >= MIN_SAMPLE_VALUE)
    valid_count = int(np.count_nonzero(valid))
    total_count = int(flat_hsv.shape[0])

    if valid_count < MIN_SAMPLE_PIXELS:
        raise ValueError(
            "W zaznaczonym obszarze jest za mało wyraźnego koloru. "
            "Zaznacz samą kolorową naklejkę (nie białą lub czarną karoserię)."
        )
    if valid_count / max(1, total_count) < MIN_COLOR_RATIO:
        raise ValueError(
            "Zaznaczony obszar zawiera zbyt mało koloru. "
            "Spróbuj zaznaczyć ciaśniej samą naklejkę."
        )

    hue_values = hues[valid].astype(np.float64)
    # H w OpenCV ma zakres 0..179 (pełny okrąg 360 stopni).
    angles = hue_values * (math.pi / 90.0)
    mean_sin = float(np.sin(angles).mean())
    mean_cos = float(np.cos(angles).mean())
    center_deg = (math.degrees(math.atan2(mean_sin, mean_cos)) % 360.0) / 2.0
    center_hue = 0.0 if center_deg >= 180.0 else center_deg

    valid_sats = sats[valid].astype(np.float64)
    valid_vals = vals[valid].astype(np.float64)
    valid_bgr = flat_bgr[valid].astype(np.float64)

    s_low, s_high = np.percentile(valid_sats, [5, 95])
    v_low, v_high = np.percentile(valid_vals, [5, 95])
    median_bgr = np.median(valid_bgr, axis=0)

    rgb = (
        int(clamp(round(float(median_bgr[2])), 0, 255)),
        int(clamp(round(float(median_bgr[1])), 0, 255)),
        int(clamp(round(float(median_bgr[0])), 0, 255)),
    )

    return ColorSample(
        name=name or "kolor",
        hue_center=round(center_hue, 2),
        s_low=int(clamp(round(float(s_low)), 0, 255)),
        s_high=int(clamp(round(float(s_high)), 0, 255)),
        v_low=int(clamp(round(float(v_low)), 0, 255)),
        v_high=int(clamp(round(float(v_high)), 0, 255)),
        rgb=rgb,
    )


def suggest_color_name(hue_center: float) -> str:
    """Proponuje polską nazwę koloru na podstawie odcienia HSV (0..179)."""
    h = float(hue_center) % 180.0
    if h < 7.0 or h >= 170.0:
        return "czerwony"
    if h < 17.0:
        return "pomarańczowy"
    if h < 32.0:
        return "żółty"
    if h < 78.0:
        return "zielony"
    if h < 95.0:
        return "turkusowy"
    if h < 128.0:
        return "niebieski"
    if h < 155.0:
        return "fioletowy"
    return "różowy"


def mask_for_sample(hsv: np.ndarray, sample: ColorSample, settings: DetectionSettings) -> np.ndarray:
    """Tworzy maskę binarną dla pojedynczej próbki koloru."""
    st = settings.normalized()
    hue_tol = int(st.hue_tolerance)
    sv_margin = int(st.sv_margin)

    s_low = int(clamp(sample.s_low - sv_margin, 0, 255))
    s_high = int(clamp(sample.s_high + sv_margin, 0, 255))
    v_low = int(clamp(sample.v_low - sv_margin, 0, 255))
    v_high = int(clamp(sample.v_high + sv_margin, 0, 255))

    lower_sv = (s_low, v_low)
    upper_sv = (s_high, v_high)

    if hue_tol >= 90:
        return cv2.inRange(hsv, (0, lower_sv[0], lower_sv[1]), (179, upper_sv[0], upper_sv[1]))

    center = int(round(sample.hue_center)) % 180
    lo = center - hue_tol
    hi = center + hue_tol

    def _range(h_lo: int, h_hi: int) -> np.ndarray:
        return cv2.inRange(
            hsv,
            (int(h_lo), lower_sv[0], lower_sv[1]),
            (int(h_hi), upper_sv[0], upper_sv[1]),
        )

    if lo < 0:
        # Odcień czerwony "zawija się" przez granicę 0/179.
        return cv2.bitwise_or(_range(0, hi), _range(180 + lo, 179))
    if hi > 179:
        return cv2.bitwise_or(_range(lo, 179), _range(0, hi - 180))
    return _range(lo, hi)


def mask_for_object(
    hsv: np.ndarray,
    obj: TrackedObject,
    settings: DetectionSettings,
) -> np.ndarray | None:
    """Łączy maski wszystkich próbek kolorów danego autka i oczyszcza obraz."""
    if not obj.colors:
        return None

    combined: np.ndarray | None = None
    for sample in obj.colors:
        sample_mask = mask_for_sample(hsv, sample, settings)
        if combined is None:
            combined = sample_mask
        else:
            combined = cv2.bitwise_or(combined, sample_mask)

    if combined is None:
        return None

    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, _OPEN_KERNEL)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
    return combined


def _extract_candidates(
    mask: np.ndarray | None,
    frame_area: float,
    settings: DetectionSettings,
) -> list[_Candidate]:
    if mask is None:
        return []

    st = settings.normalized()
    min_area = frame_area * st.min_area_pct / 100.0
    max_area = frame_area * st.max_area_pct / 100.0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[_Candidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx = x + w / 2.0
            cy = y + h / 2.0
        candidates.append(_Candidate(center=(cx, cy), bbox=(x, y, w, h), area=area))
    return candidates


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh) - intersection
    return intersection / union if union > 0 else 0.0


class ColorTracker:
    """Wykrywa autka w klatce i stabilizuje wybór plamki między klatkami.

    Stan trackera jest ulotny (nie trafia do profilu). Po zmianie profili
    można wywołać reset().
    """

    PREDICTION_MAX_GAP = 1.0
    TRACK_PRUNE_AFTER = 3.0

    def __init__(self) -> None:
        self._tracks: dict[str, _Track] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def forget(self, object_id: str) -> None:
        self._tracks.pop(object_id, None)

    def detect(
        self,
        frame_bgr: np.ndarray | None,
        objects: list[TrackedObject],
        settings: DetectionSettings,
        now: float | None = None,
    ) -> list[Detection]:
        """Zwraca wykryte autka w kolejności zgodnej z listą objects."""
        now = time.monotonic() if now is None else float(now)
        if frame_bgr is None or frame_bgr.size == 0:
            self._prune(now)
            return []

        active_objects = [obj for obj in objects if obj.colors]
        if not active_objects:
            self._prune(now)
            return []

        height, width = frame_bgr.shape[:2]
        frame_area = float(height * width)
        diagonal = math.hypot(width, height)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        st = settings.normalized()

        # Zbierz wszystkie kandydatury i ocenić je, biorąc pod uwagę
        # przewidywane położenie autka z poprzednich klatek.
        scored: list[tuple[float, int, _Candidate]] = []
        for obj_index, obj in enumerate(active_objects):
            mask = mask_for_object(hsv, obj, st)
            candidates = _extract_candidates(mask, frame_area, st)
            if not candidates:
                continue

            track = self._tracks.get(obj.id)
            predicted: tuple[float, float] | None = None
            if track is not None and 0.0 <= now - track.last_seen <= self.PREDICTION_MAX_GAP:
                dt = min(max(0.0, now - track.last_seen), 0.5)
                predicted = (
                    track.center[0] + track.velocity[0] * dt,
                    track.center[1] + track.velocity[1] * dt,
                )

            distance_scale = max(30.0, 0.12 * diagonal)
            for candidate in candidates:
                score = candidate.area
                if predicted is not None:
                    dist = math.hypot(
                        candidate.center[0] - predicted[0],
                        candidate.center[1] - predicted[1],
                    )
                    score *= 1.0 + 1.2 * math.exp(-dist / distance_scale)
                scored.append((score, obj_index, candidate))

        # Od najwyższego wyniku przypisujemy najwyżej jedną plamkę na autko.
        # Zapobiega to dwukrotnemu policzeniu tego samego obiektu, gdy dwa
        # autka mają podobne kolory.
        scored.sort(key=lambda item: item[0], reverse=True)
        claimed_boxes: list[tuple[int, int, int, int]] = []
        chosen: dict[int, _Candidate] = {}
        for _, obj_index, candidate in scored:
            if obj_index in chosen:
                continue
            if any(_iou(candidate.bbox, box) > 0.3 for box in claimed_boxes):
                continue
            chosen[obj_index] = candidate
            claimed_boxes.append(candidate.bbox)

        detections: list[Detection] = []
        for obj_index, obj in enumerate(active_objects):
            candidate = chosen.get(obj_index)
            if candidate is None:
                continue

            track = self._tracks.get(obj.id)
            vx, vy = 0.0, 0.0
            if track is not None:
                dt = now - track.last_seen
                if 1e-3 <= dt <= self.PREDICTION_MAX_GAP:
                    inst_vx = (candidate.center[0] - track.center[0]) / dt
                    inst_vy = (candidate.center[1] - track.center[1]) / dt
                    vx = 0.55 * track.velocity[0] + 0.45 * inst_vx
                    vy = 0.55 * track.velocity[1] + 0.45 * inst_vy
                elif dt < 1e-3:
                    vx, vy = track.velocity

            self._tracks[obj.id] = _Track(
                center=candidate.center,
                velocity=(vx, vy),
                last_seen=now,
            )
            detections.append(
                Detection(
                    object_id=obj.id,
                    name=obj.name,
                    center=candidate.center,
                    bbox=candidate.bbox,
                    area=int(round(candidate.area)),
                    rgb=obj.colors[0].rgb,
                )
            )

        self._prune(now, valid_ids={obj.id for obj in active_objects})
        order = {obj.id: index for index, obj in enumerate(objects)}
        detections.sort(key=lambda det: order.get(det.object_id, 0))
        return detections

    def _prune(self, now: float, valid_ids: set[str] | None = None) -> None:
        for object_id, track in list(self._tracks.items()):
            if valid_ids is not None and object_id not in valid_ids:
                del self._tracks[object_id]
            elif now - track.last_seen > self.TRACK_PRUNE_AFTER:
                del self._tracks[object_id]
