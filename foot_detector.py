"""
foot_detector.py - 발 위치 감지 모듈 (기준 프레임 차분 + 자세 템플릿 분류)

── 동작 원리 ────────────────────────────────────────────────────────────────
  1. 기준 프레임: 캘리브레이션 때 **대기 자세**(두 페달에서 발을 뗀, 평소 자세)를
     여러 장 찍어 평균(기준)과 픽셀별 노이즈를 저장합니다. 다리/바지/의자/반대쪽
     발이 이미 기준에 들어 있으므로, 이후 "새로 움직인 것"만 전경이 됩니다.
  2. 전경 분리: 매 프레임 YUV(YCrCb) 색 차이가 (노이즈 적응) 임계값을 넘는 픽셀을
     전경으로 봅니다. 발이 멈춰 있어도 사라지지 않고, 바닥/신발 색에 무관합니다.
  3. 특징: 두 ROI를 포함하는 "관심 윈도우"를 16x16 격자로 나눈 전경 비율.
     ROI가 작아도 발/다리의 모양과 위치 전체를 보므로 자세 구분이 쉽습니다.
  4. 분류: 사용자가 직접 샘플링한 3가지 자세(브레이크 / 엑셀 / 대기)의 평균
     격자와 가장 가까운 자세로 분류합니다. (ROI와 겹치는 칸은 가중치 ↑)
  5. 안정화: 최근 N프레임 다수결로 상태를 확정합니다.
  6. 치유: 대기 상태가 길게 이어지면 기준 화면을 천천히 갱신해
     의자 이동, 조명 변화, 기준 촬영 때의 잔상을 스스로 지웁니다.

판별 상태:
  "none"    - 기준 프레임이 아직 없음
  "neutral" - 두 페달 어디에도 발이 없음 (대기 자세)
  "brake"   - 브레이크 위에 발이 있음
  "accel"   - 엑셀 위에 발이 있음

참고: 단안 2D 카메라로는 "발을 올려둠"과 "눌러 밟음"을 깊이로 구분할 수 없어
      "페달 위에 발을 놓고 안정적으로 유지"하는 것을 밟음으로 정의합니다.
"""

from collections import Counter, deque

import cv2
import numpy as np

from config import (
    CAMERA_WIDTH, CAMERA_HEIGHT,
    DEFAULT_BRAKE_ROI, DEFAULT_ACCEL_ROI,
    DIFF_BASE_THR, DIFF_NOISE_K, DIFF_L_WEIGHT, COLOR_SPACE,
    REF_UPDATE_ALPHA, MIN_BLOB_AREA,
    VOTE_FRAMES, VOTE_MIN, ENHANCE_GAMMA,
    GRID_W, GRID_H, WINDOW_PAD_RATIO, ROI_WEIGHT, HEAL_FRAMES, HEAL_ALPHA,
    NEUTRAL_MARGIN, OCC_GATE_FRAC, MIN_PEDAL_OCC, STAY_RELAX,
)

POSES = ("brake", "accel", "neutral")

# 색 차이를 구할 색공간 (config.COLOR_SPACE). 세 채널 모두 '채널 0 = 밝기' 구조라 같은 계산식을 쓴다.
_COLOR_CODES = {"ycrcb": cv2.COLOR_BGR2YCrCb, "lab": cv2.COLOR_BGR2LAB}
if COLOR_SPACE not in _COLOR_CODES:
    raise ValueError(f"config.COLOR_SPACE 는 {list(_COLOR_CODES)} 중 하나여야 합니다: {COLOR_SPACE!r}")
_COLOR_CODE = _COLOR_CODES[COLOR_SPACE]


class FootDetector:
    def __init__(self):
        self.brake_roi = DEFAULT_BRAKE_ROI
        self.accel_roi = DEFAULT_ACCEL_ROI

        # 기준 프레임 (COLOR_SPACE 로 변환한 float32) / 픽셀별 임계값 맵
        self.ref: np.ndarray | None = None
        self.thr: np.ndarray | None = None

        # 자세 템플릿 {"brake": 격자벡터, "accel": ..., "neutral": ...}
        self.templates: dict | None = None
        self.window = (0, 0, CAMERA_WIDTH, CAMERA_HEIGHT)   # 관심 윈도우 (x,y,w,h)
        self._w = np.ones(GRID_W * GRID_H, np.float32)       # 격자 가중치
        self._cells = {"brake": None, "accel": None}         # 영역별 격자 칸 비율 (점유율 계산용)
        self._tocc = None                                    # 템플릿별 영역 점유율 {자세: {영역: 값}}
        self.last_vec = np.zeros(GRID_W * GRID_H, np.float32)
        self._neutral_run = 0

        # 기준 프레임 누적용
        self._acc_n = 0
        self._acc_s: np.ndarray | None = None
        self._acc_s2: np.ndarray | None = None

        # 상태 안정화
        self._votes: deque = deque(maxlen=VOTE_FRAMES)
        self._stable = "neutral"
        self._raw = "neutral"

        self.last_fg: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._gamma_lut = self._build_gamma_lut(ENHANCE_GAMMA)

    # ── 설정 / 저장 / 불러오기 ──
    def set_rois(self, brake_roi: tuple, accel_roi: tuple):
        self.brake_roi, self.accel_roi = resolve_overlap(brake_roi, accel_roi)
        self._compute_window()
        self.templates = None
        self.reset_state()
        print(f"[FootDetector] brake_roi={self.brake_roi}  accel_roi={self.accel_roi}")

    def set_templates(self, templates: dict | None) -> bool:
        """자세 템플릿을 등록합니다. 격자 크기가 맞지 않으면 False."""
        self.reset_state()
        if not templates:
            self.templates = None
            return True
        n = GRID_W * GRID_H
        try:
            t = {k: np.asarray(templates[k], np.float32).ravel() for k in POSES}
        except KeyError:
            self.templates = None
            return False
        if any(v.size != n for v in t.values()):
            self.templates = None
            return False
        self.templates = t
        self._tocc = {n: {r: self._grid_occ(t[n], r) for r in ("brake", "accel")} for n in POSES}
        return True

    def reset_state(self):
        self._votes.clear()
        self._stable = "neutral"
        self._raw = "neutral"
        self._neutral_run = 0

    def has_reference(self) -> bool:
        return self.ref is not None and self.thr is not None

    def save_reference(self, path: str):
        np.savez_compressed(path, ref=self.ref, thr=self.thr.astype(np.float32),
                            space=np.array(COLOR_SPACE))

    def load_reference(self, path: str) -> bool:
        try:
            data = np.load(path)
            ref, thr = data["ref"], data["thr"]
            # 색공간 표시가 없는 구형 파일은 Lab 으로 저장된 것 → 지금 설정과 다르면 다시 촬영
            space = str(data["space"]) if "space" in data.files else "lab"
        except (FileNotFoundError, OSError, KeyError, ValueError):
            return False
        if space != COLOR_SPACE:
            return False
        if ref.shape != (CAMERA_HEIGHT, CAMERA_WIDTH, 3):
            return False
        self.ref, self.thr = ref.astype(np.float32), thr.astype(np.float32)
        return True

    # ── 기준 프레임 촬영 ──
    def start_reference(self):
        self._acc_n = 0
        self._acc_s = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), np.float64)
        self._acc_s2 = np.zeros_like(self._acc_s)

    def add_reference(self, frame: np.ndarray) -> int:
        img = self._color(self._prep(frame)).astype(np.float64)
        self._acc_s += img
        self._acc_s2 += img * img
        self._acc_n += 1
        return self._acc_n

    def finish_reference(self) -> bool:
        n = self._acc_n
        if n < 5:
            return False
        mean = self._acc_s / n
        var = np.maximum(self._acc_s2 / n - mean * mean, 0.0)
        noise = np.sqrt(DIFF_L_WEIGHT * var[..., 0] + var[..., 1] + var[..., 2])
        noise = cv2.GaussianBlur(noise.astype(np.float32), (9, 9), 0)
        self.thr = np.maximum(DIFF_BASE_THR, DIFF_NOISE_K * noise).astype(np.float32)
        self.ref = mean.astype(np.float32)
        self._acc_s = self._acc_s2 = None
        self.reset_state()
        return True

    # ── 특징 추출 (캘리브레이션 샘플링 / 판별 공용) ──
    def features(self, frame: np.ndarray,
                 update_ref: bool = False) -> tuple[float, float, np.ndarray]:
        """(브레이크 점유율, 엑셀 점유율, 전경 마스크). 기준 프레임이 있어야 함."""
        frame = self._prep(frame)
        img = self._color(frame)

        d = img - self.ref
        dl = d[..., 0]                         # 밝기 성분(Y)
        dl = dl - np.median(dl[::4, ::4])      # 전체 밝기(노출) 변화 보정
        diff = np.sqrt(DIFF_L_WEIGHT * dl * dl + d[..., 1] ** 2 + d[..., 2] ** 2)

        fg = (diff > self.thr).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  self._kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel)
        fg = self._remove_small(fg)

        if update_ref and REF_UPDATE_ALPHA > 0 and self._stable == "neutral":
            if self._neutral_run >= HEAL_FRAMES:
                # 대기 상태가 길게 이어짐 → 잔상/의자 이동 등을 전체적으로 치유
                self.ref += HEAL_ALPHA * (img - self.ref)
            else:
                m = fg == 0
                self.ref[m] += REF_UPDATE_ALPHA * (img[m] - self.ref[m])

        # 관심 윈도우 → 격자 특징
        wx, wy, ww, wh = self.window
        self.last_vec = (cv2.resize(fg[wy:wy + wh, wx:wx + ww], (GRID_W, GRID_H),
                                    interpolation=cv2.INTER_AREA)
                         .astype(np.float32).ravel() / 255.0)

        self.last_fg = fg
        return self._occ(fg, self.brake_roi), self._occ(fg, self.accel_roi), fg

    # ── 템플릿 분리도 (캘리브레이션 검증용) ──
    def template_gap(self) -> float:
        """브레이크 자세와 엑셀 자세 사이의 가중 RMS 거리 (클수록 구분 쉬움)."""
        if not self.templates:
            return 0.0
        d = self.templates["brake"] - self.templates["accel"]
        return float(np.sqrt(np.sum(self._w * d * d) / np.sum(self._w)))

    # ── 메인 처리 ──
    def process(self, frame: np.ndarray) -> tuple[str, np.ndarray, dict]:
        frame = self._prep(frame)
        annotated = frame.copy()
        debug = {"zone": "none", "method": "RefDiff", "raw": "none",
                 "brake_coverage": 0.0, "accel_coverage": 0.0}

        if not self.has_reference():
            self._draw_rois(annotated)
            cv2.putText(annotated, "no reference frame", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return "none", annotated, debug

        ob, oa, fg = self.features(frame, update_ref=True)

        raw = self._classify(ob, oa)
        self._raw = raw
        self._votes.append(raw)
        top, cnt = Counter(self._votes).most_common(1)[0]
        if cnt >= VOTE_MIN:
            self._stable = top
        self._neutral_run = self._neutral_run + 1 if self._stable == "neutral" else 0

        debug.update(zone=self._stable, raw=raw,
                     brake_coverage=round(ob, 3), accel_coverage=round(oa, 3))

        # 시각화: 전경을 초록으로 살짝 칠함
        tint = annotated.copy()
        tint[fg > 0] = (0, 220, 100)
        cv2.addWeighted(tint, 0.35, annotated, 0.65, 0, annotated)
        self._draw_rois(annotated)

        h = annotated.shape[0]
        cv2.putText(annotated, f"B:{ob:.0%}  A:{oa:.0%}  raw:{raw}  state:{self._stable}",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)
        return self._stable, annotated, debug

    def _grid_occ(self, vec: np.ndarray, roi: str) -> float:
        """격자 특징에서 본 해당 영역의 점유율 (영역과 겹치는 칸의 평균 전경 비율)."""
        c = self._cells.get(roi)
        if c is None or c.sum() <= 1e-6:
            return 0.0
        return float(np.sum(c * vec) / np.sum(c))

    def _classify(self, ob: float = 0.0, oa: float = 0.0) -> str:
        """직전 features() 의 격자 특징을 자세 템플릿과 비교해 분류.

        대기 자세가 페달 영역과 비슷해도 대기가 페달로 오인식되지 않도록,
        페달로 판정하려면 (1) 그 페달 템플릿이 대기 템플릿보다 NEUTRAL_MARGIN 만큼
        더 가깝고 (2) 해당 영역 점유율이 대기~페달 학습값의 중간(OCC_GATE_FRAC) 이상이어야 한다.
        이미 그 페달로 판정 중이면 기준을 완화(STAY_RELAX)해 깜빡임을 줄인다.
        """
        t = self.templates
        if t:
            v = self.last_vec
            d = {n: float(np.sum(self._w * (v - t[n]) ** 2)) for n in POSES}
            best = min(POSES, key=lambda n: d[n])
            if best == "neutral":
                return "neutral"
            stay = (self._stable == best)
            margin = NEUTRAL_MARGIN * (STAY_RELAX if stay else 1.0)
            if d[best] > d["neutral"] * (1.0 - margin):
                return "neutral"
            occ = self._grid_occ(v, best)
            o_n = self._tocc["neutral"][best]
            o_p = self._tocc[best][best]
            gate = max(MIN_PEDAL_OCC, o_n + OCC_GATE_FRAC * max(o_p - o_n, 0.0))
            if stay:
                gate *= STAY_RELAX
            return best if occ >= gate else "neutral"
        # 템플릿이 없을 때의 단순 대체 규칙 (ROI 점유율)
        if max(ob, oa) < 0.25:
            return "neutral"
        if ob >= 1.5 * oa:
            return "brake"
        if oa >= 1.5 * ob:
            return "accel"
        return "neutral"

    def pose_gaps(self) -> dict:
        """자세 쌍 사이의 가중 RMS 거리 {"brake-accel", "neutral-accel", "neutral-brake"}."""
        if not self.templates:
            return {}
        wsum = float(np.sum(self._w))
        def g(a, b):
            d = self.templates[a] - self.templates[b]
            return float(np.sqrt(np.sum(self._w * d * d) / wsum))
        return {"brake-accel": g("brake", "accel"),
                "neutral-accel": g("neutral", "accel"),
                "neutral-brake": g("neutral", "brake")}

    # ── 내부 유틸 ──
    def _compute_window(self):
        rois = (self.brake_roi, self.accel_roi)
        x1 = min(r[0] for r in rois);         y1 = min(r[1] for r in rois)
        x2 = max(r[0] + r[2] for r in rois);  y2 = max(r[1] + r[3] for r in rois)
        pad = max(30, int(WINDOW_PAD_RATIO * max(x2 - x1, y2 - y1)))
        wx1, wy1 = max(0, x1 - pad), max(0, y1 - pad)
        wx2, wy2 = min(CAMERA_WIDTH, x2 + pad), min(CAMERA_HEIGHT, y2 + pad)
        self.window = (wx1, wy1, max(8, wx2 - wx1), max(8, wy2 - wy1))

        # ROI와 겹치는 격자 칸에 가중치
        _, _, ww, wh = self.window
        m = np.zeros((wh, ww), np.float32)
        for rx, ry, rw, rh in rois:
            ax1, ay1 = max(rx - wx1, 0), max(ry - wy1, 0)
            ax2, ay2 = min(rx + rw - wx1, ww), min(ry + rh - wy1, wh)
            if ax2 > ax1 and ay2 > ay1:
                m[ay1:ay2, ax1:ax2] = 1.0
        g = cv2.resize(m, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)
        self._w = (1.0 + (ROI_WEIGHT - 1.0) * g).ravel().astype(np.float32)
        for name, (rx, ry, rw, rh) in ("brake", self.brake_roi), ("accel", self.accel_roi):
            mm = np.zeros((wh, ww), np.float32)
            ax1, ay1 = max(rx - wx1, 0), max(ry - wy1, 0)
            ax2, ay2 = min(rx + rw - wx1, ww), min(ry + rh - wy1, wh)
            if ax2 > ax1 and ay2 > ay1:
                mm[ay1:ay2, ax1:ax2] = 1.0
            self._cells[name] = cv2.resize(mm, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA).ravel()

    @staticmethod
    def _prep(frame: np.ndarray) -> np.ndarray:
        if frame.shape[:2] != (CAMERA_HEIGHT, CAMERA_WIDTH):
            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
        return frame

    def _color(self, frame: np.ndarray) -> np.ndarray:
        """BGR → COLOR_SPACE (기본 YCrCb: 채널 0 = 밝기 Y, 채널 1·2 = 색 Cr·Cb)."""
        if self._gamma_lut is not None:
            frame = cv2.LUT(frame, self._gamma_lut)
        frame = cv2.GaussianBlur(frame, (5, 5), 0)
        return cv2.cvtColor(frame, _COLOR_CODE).astype(np.float32)

    @staticmethod
    def _remove_small(fg: np.ndarray) -> np.ndarray:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n <= 1:
            return fg
        keep = stats[:, cv2.CC_STAT_AREA] >= MIN_BLOB_AREA
        keep[0] = False
        return (keep[labels].astype(np.uint8)) * 255

    @staticmethod
    def _occ(mask: np.ndarray, roi: tuple) -> float:
        h, w = mask.shape[:2]
        rx, ry, rw, rh = roi
        x2, y2 = min(rx + rw, w), min(ry + rh, h)
        if x2 <= rx or y2 <= ry:
            return 0.0
        region = mask[ry:y2, rx:x2]
        return float(np.count_nonzero(region)) / region.size

    def _draw_rois(self, frame: np.ndarray):
        wx, wy, ww, wh = self.window
        cv2.rectangle(frame, (wx, wy), (wx + ww, wy + wh), (0, 200, 255), 1)
        for roi, name, col in ((self.brake_roi, "BRAKE", (100, 100, 255)),
                               (self.accel_roi, "ACCEL", (255, 120, 100))):
            x, y, w, h = roi
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
            cv2.putText(frame, name, (x + 4, y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    @staticmethod
    def _build_gamma_lut(gamma: float):
        if gamma == 1.0:
            return None
        inv = 1.0 / gamma
        return np.array([((i / 255.0) ** inv) * 255 for i in range(256)],
                        dtype=np.uint8)

    def release(self):
        pass


# ── 겹침 해소 (모듈 레벨) ──
def resolve_overlap(roi_a: tuple, roi_b: tuple) -> tuple[tuple, tuple]:
    """
    두 ROI가 겹치면 겹치는 부분을 경계에서 제거합니다.
    겹치지 않으면 그대로 반환합니다.
    """
    ax, ay, aw, ah = roi_a
    bx, by, bw, bh = roi_b

    ox1 = max(ax, bx);  ox2 = min(ax + aw, bx + bw)
    oy1 = max(ay, by);  oy2 = min(ay + ah, by + bh)

    if ox2 <= ox1 or oy2 <= oy1:
        return roi_a, roi_b   # 겹치지 않음

    overlap_w = ox2 - ox1
    overlap_h = oy2 - oy1
    ca_x = ax + aw / 2;  cb_x = bx + bw / 2
    ca_y = ay + ah / 2;  cb_y = by + bh / 2

    if overlap_w <= overlap_h:
        mid = (ox1 + ox2) // 2
        if ca_x < cb_x:
            roi_a = (ax, ay, mid - ax, ah)
            roi_b = (mid, by, bx + bw - mid, bh)
        else:
            roi_b = (bx, by, mid - bx, bh)
            roi_a = (mid, ay, ax + aw - mid, ah)
    else:
        mid = (oy1 + oy2) // 2
        if ca_y < cb_y:
            roi_a = (ax, ay, aw, mid - ay)
            roi_b = (bx, mid, bw, by + bh - mid)
        else:
            roi_b = (bx, by, bw, mid - by)
            roi_a = (ax, mid, aw, ay + ah - mid)

    if roi_a[2] <= 0 or roi_a[3] <= 0:
        roi_a = (ax, ay, aw, ah)
    if roi_b[2] <= 0 or roi_b[3] <= 0:
        roi_b = (bx, by, bw, bh)

    print(f"[겹침 해소] a={roi_a}  b={roi_b}")
    return roi_a, roi_b
