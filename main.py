"""
main.py - Pedal Trainer 메인 진입점

실행:
  py main.py

흐름:
  1. 타이틀 화면
  2. 인게임 캘리브레이션 (브레이크/엑셀 영역 마우스로 지정)
  3. 게임 (상황 → 2초 준비 → 즉시 판별 → 결과)
  4. 최종 점수 화면
"""

import os
import sys
import cv2
import pygame
import numpy as np
import json
import time


def _enable_dpi_awareness():
    """Windows 배율(125~200%)에서 화면 녹화 시 게임이 구석에 작게 찍히는 문제 방지.
    DPI 인식 앱으로 등록해 두면 녹화 도구가 창 전체 크기로 정상 캡처한다."""
    if os.name != "nt":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


_enable_dpi_awareness()

from config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_BACKEND,
    SCREEN_WIDTH, SCREEN_HEIGHT, FPS,
    CAM_PANEL_W, CAM_PANEL_H,
    COLOR_BG, COLOR_WHITE, COLOR_GRAY, COLOR_GREEN,
    COLOR_RED, COLOR_YELLOW, COLOR_BLUE,
    CALIBRATION_FILE, SAMPLE_SECONDS, REF_FRAMES, MIN_TEMPLATE_GAP,
    MIN_NEUTRAL_GAP,
)
from foot_detector import FootDetector
from scenario_ui   import ScenarioUI


MALGUN      = "C:/Windows/Fonts/malgun.ttf"
MALGUN_BOLD = "C:/Windows/Fonts/malgunbd.ttf"


# ── 유틸: 카메라 열기 ──
def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("[오류] 카메라를 열 수 없습니다.")
        print("  config.py 의 CAMERA_INDEX / CAMERA_BACKEND 를 확인하세요.")
        sys.exit(1)
    return cap


# ── 화면 1: 타이틀 ──
def screen_title(pygame_screen, clock) -> bool:
    """
    스페이스바 또는 엔터: 게임 시작
    ESC: 종료
    반환값: True=계속, False=종료
    """
    font_big   = pygame.font.Font(MALGUN_BOLD, 52)
    font_mid   = pygame.font.Font(MALGUN_BOLD, 28)
    font_small = pygame.font.Font(MALGUN,      20)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    return True

        pygame_screen.fill(COLOR_BG)
        w, h = pygame_screen.get_size()

        title = font_big.render("페달 트레이너", True, COLOR_WHITE)
        pygame_screen.blit(title, ((w - title.get_width()) // 2, h // 2 - 140))

        sub = font_mid.render("브레이크 / 엑셀 혼동 방지 훈련", True, COLOR_GRAY)
        pygame_screen.blit(sub, ((w - sub.get_width()) // 2, h // 2 - 70))

        pygame.draw.line(pygame_screen, (50, 70, 100),
                         (w // 2 - 300, h // 2 - 20),
                         (w // 2 + 300, h // 2 - 20), 1)

        lines = [
            "카메라로 발 위치를 감지하여 운전 상황에 맞는",
            "페달을 선택하는 연습을 합니다.",
            "",
            "스페이스바 또는 엔터: 시작      ESC: 종료",
        ]
        for i, line in enumerate(lines):
            surf = font_small.render(line, True,
                                     COLOR_YELLOW if i == 3 else COLOR_GRAY)
            pygame_screen.blit(surf, ((w - surf.get_width()) // 2,
                                      h // 2 + 20 + i * 32))

        pygame.display.flip()
        clock.tick(FPS)


# ── 화면 2: 인게임 캘리브레이션 (ROI 박스 2개, 겹침 방지) ──
def screen_calibration(pygame_screen, clock, cap) -> tuple | None:
    """
    카메라 피드 위에서 마우스 드래그로 브레이크 / 엑셀 ROI 를 지정합니다.
    두 박스가 겹치면 빨간 경고를 표시하고 엔터를 막습니다.
    저장 시 겹침 영역은 자동으로 해소됩니다.

    반환: (brake_roi, accel_roi) 카메라 원본 픽셀 좌표, 또는 None(ESC)
    """
    from foot_detector import resolve_overlap

    font_title = pygame.font.Font(MALGUN_BOLD, 28)
    font_body  = pygame.font.Font(MALGUN,      20)
    font_small = pygame.font.Font(MALGUN,      16)

    sw, sh = pygame_screen.get_size()
    cam_x  = sw // 2
    cam_w  = CAM_PANEL_W
    cam_h  = CAM_PANEL_H

    rois         = []       # (x, y, w, h) 최대 2개 — 카메라 프레임 기준
    drawing      = False
    start_pt     = (0, 0)
    current_rect = None

    def screen_to_cam(sx, sy):
        px = int((sx - cam_x) * CAMERA_WIDTH  / cam_w)
        py = int(sy            * CAMERA_HEIGHT / cam_h)
        px = max(0, min(CAMERA_WIDTH  - 1, px))
        py = max(0, min(CAMERA_HEIGHT - 1, py))
        return px, py

    def cam_to_screen(px, py):
        sx = cam_x + int(px * cam_w / CAMERA_WIDTH)
        sy =         int(py * cam_h / CAMERA_HEIGHT)
        return sx, sy

    def rois_overlap(r1, r2) -> bool:
        x1, y1, w1, h1 = r1
        x2, y2, w2, h2 = r2
        return not (x1+w1 <= x2 or x2+w2 <= x1 or
                    y1+h1 <= y2 or y2+h2 <= y1)

    COLORS = [(60, 60, 220), (220, 60, 60)]
    LABELS = ["브레이크", "엑셀"]

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        overlapping = (len(rois) == 2 and rois_overlap(rois[0], rois[1]))
        can_confirm = (len(rois) == 2)   # 겹쳐도 엔터 허용 (저장 시 자동 해소)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_r:
                    rois.clear()
                if event.key == pygame.K_RETURN and can_confirm:
                    # 1번째 드래그 = 브레이크, 2번째 = 엑셀 (카메라 각도와 무관)
                    b, a = resolve_overlap(rois[0], rois[1])
                    return b, a

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if mx >= cam_x and len(rois) < 2:
                    drawing  = True
                    start_pt = screen_to_cam(mx, my)

            if event.type == pygame.MOUSEMOTION and drawing:
                mx, my = event.pos
                ex, ey = screen_to_cam(mx, my)
                current_rect = (start_pt[0], start_pt[1], ex, ey)

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and drawing:
                drawing = False
                mx, my  = event.pos
                ex, ey  = screen_to_cam(mx, my)
                rx = min(start_pt[0], ex)
                ry = min(start_pt[1], ey)
                rw = abs(ex - start_pt[0])
                rh = abs(ey - start_pt[1])
                if rw > 10 and rh > 10:
                    rois.append((rx, ry, rw, rh))
                current_rect = None

        # ── 그리기 ──
        pygame_screen.fill(COLOR_BG)
        _draw_calib_guide(pygame_screen, font_title, font_body, font_small,
                          sw, sh, len(rois), overlapping)

        rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_scaled = cv2.resize(rgb, (cam_w, cam_h))
        cam_surf   = pygame.surfarray.make_surface(
            np.transpose(rgb_scaled, (1, 0, 2)))
        pygame_screen.blit(cam_surf, (cam_x, 0))

        if overlapping:
            warn_surf = pygame.Surface((cam_w, cam_h), pygame.SRCALPHA)
            warn_surf.fill((255, 60, 60, 30))
            pygame_screen.blit(warn_surf, (cam_x, 0))

        # 완료된 ROI — 그린 순서대로 브레이크 / 엑셀
        role, role_col = LABELS, COLORS

        for i, (rx, ry, rw, rh) in enumerate(rois):
            sx1, sy1 = cam_to_screen(rx, ry)
            sx2, sy2 = cam_to_screen(rx+rw, ry+rh)
            col = role_col[i]
            pygame.draw.rect(pygame_screen, col,
                             (sx1, sy1, sx2-sx1, sy2-sy1), 3)
            lbl = font_body.render(role[i], True, col)
            pygame_screen.blit(lbl, (sx1+5, sy1+5))

        if current_rect and drawing:
            x0, y0, x1_, y1_ = current_rect
            sx0, sy0 = cam_to_screen(x0, y0)
            sx1s, sy1s = cam_to_screen(x1_, y1_)
            idx = len(rois)
            if idx < 2:
                col = COLORS[idx]
                rx_ = min(sx0, sx1s); ry_ = min(sy0, sy1s)
                rw_ = abs(sx1s-sx0);  rh_ = abs(sy1s-sy0)
                pygame.draw.rect(pygame_screen, col, (rx_, ry_, rw_, rh_), 2)

        hint_y = sh - 50
        pygame.draw.rect(pygame_screen, (20,20,20), (0, hint_y-10, sw, 60))
        overlap_msg = "  (겹침은 자동 해소)" if overlapping else ""
        hints = [
            ("R: 초기화",  COLOR_YELLOW),
            ("ESC: 종료",  COLOR_RED),
            (f"엔터: 완료{overlap_msg}",
             COLOR_GREEN if can_confirm else COLOR_GRAY),
        ]
        hx = 20
        for txt, col in hints:
            s = font_small.render(txt, True, col)
            pygame_screen.blit(s, (hx, hint_y+5))
            hx += s.get_width() + 30

        pygame.display.flip()
        clock.tick(FPS)


def _draw_calib_guide(screen, font_title, font_body, font_small,
                      sw, sh, step, overlapping=False):
    pw = sw // 2
    screen.blit(font_title.render("영역 설정", True, COLOR_WHITE), (20, 30))
    pygame.draw.line(screen, (50,70,100), (20,70), (pw-20,70), 1)

    steps_def = [
        ("1단계", "브레이크를 밟을 영역을 드래그하세요", (60, 60, 220)),
        ("2단계", "엑셀을 밟을 영역을 드래그하세요",       (220, 60, 60)),
    ]
    for i, (label, desc, col) in enumerate(steps_def):
        done = i < step
        y = 100 + i * 110
        pygame.draw.circle(screen, col if not done else COLOR_GREEN, (40, y+20), 20)
        num = font_body.render(str(i+1), True, COLOR_WHITE)
        screen.blit(num, (40-num.get_width()//2, y+20-num.get_height()//2))
        lbl = font_body.render(label, True, COLOR_WHITE if not done else COLOR_GREEN)
        screen.blit(lbl, (70, y+5))
        dsc = font_small.render(desc, True, COLOR_GRAY)
        screen.blit(dsc, (70, y+32))

    if overlapping:
        warn = font_body.render("! 두 영역이 겹칩니다!", True, COLOR_RED)
        screen.blit(warn, (20, 340))
        sub  = font_small.render("엔터를 누르면 자동으로 겹침이 해소됩니다.", True, COLOR_YELLOW)
        screen.blit(sub,  (20, 370))

    tip_y = sh - 190
    pygame.draw.line(screen, (50,70,100), (20, tip_y), (pw-20, tip_y), 1)
    tips = [
        "• 먼저 브레이크, 다음에 엑셀 순서로",
        "   발을 올릴 바닥 영역을 드래그하세요.",
        "",
        "• 실물 페달이 없어도 됩니다.",
        "   두 영역은 겹치지 않게 지정하세요.",
    ]
    for i, tip in enumerate(tips):
        s = font_small.render(tip, True, (90,110,130))
        screen.blit(s, (20, tip_y+15+i*24))


def _save_calibration(brake_roi, accel_roi, templates):
    data = {
        "brake_roi": list(brake_roi),
        "accel_roi": list(accel_roi),
        "templates": {k: [round(float(x), 4) for x in v]
                      for k, v in templates.items()},
    }
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[캘리브레이션] 저장: brake={brake_roi}, accel={accel_roi}")


def _load_calibration():
    """저장된 {brake_roi, accel_roi, templates} 반환. 구형식/불완전하면 None."""
    try:
        with open(CALIBRATION_FILE) as f:
            data = json.load(f)
        tpl = data.get("templates", {})
        if ("brake_roi" in data and "accel_roi" in data
                and all(k in tpl for k in ("brake", "accel", "neutral"))):
            return {
                "brake_roi": tuple(data["brake_roi"]),
                "accel_roi": tuple(data["accel_roi"]),
                "templates": {k: list(v) for k, v in tpl.items()},
            }
        return None
    except (FileNotFoundError, KeyError, ValueError):
        return None


REF_FILE = os.path.splitext(CALIBRATION_FILE)[0] + "_ref.npz"

POSE_KO = {"brake": "브레이크", "accel": "엑셀", "neutral": "대기"}


# ── 화면 2-2: 기준 화면 촬영 + 자세 샘플링 ──
def screen_sampling(pygame_screen, clock, cap, detector) -> dict | None:
    """
    ROI 지정 직후 호출됩니다.
      1) 발이 없는 기준 화면을 촬영하고
      2) 브레이크 / 엑셀 / 대기 자세를 직접 한 번씩 취해 특징을 학습합니다.
    실물 페달이 없어도, 신발·바지·카메라 각도가 달라도 사용자에게 맞춰집니다.

    반환: {"brake": 격자벡터, "accel": ..., "neutral": ...} 또는 None(ESC)
    """
    font_title = pygame.font.Font(MALGUN_BOLD, 28)
    font_body  = pygame.font.Font(MALGUN,      20)
    font_small = pygame.font.Font(MALGUN,      16)
    font_big   = pygame.font.Font(MALGUN_BOLD, 44)

    sw, sh = pygame_screen.get_size()
    cam_x, cam_w, cam_h = sw // 2, CAM_PANEL_W, CAM_PANEL_H
    pw = sw // 2

    steps = [
        ("ref", "기준 촬영 (대기 자세)",
         ["평소 운전할 때 발을 두는 대기 자세(두 페달에서 뗀 상태)로",
          "가만히 계세요. 의자/다리/반대쪽 발은 그대로 두세요.",
          "촬영 중에는 카메라를 건드리지 마세요."]),
        ("brake", "브레이크 자세",
         ["브레이크 영역 위에 발을 올리고,",
          "그 자세를 유지한 채 스페이스를 누르세요."]),
        ("accel", "엑셀 자세",
         ["엑셀 영역 위에 발을 올리고,",
          "그 자세를 유지한 채 스페이스를 누르세요."]),
        ("neutral", "대기 자세 확인",
         ["1단계와 같은 대기 자세를 다시 취하고",
          "스페이스를 누르세요."]),
    ]
    COUNTDOWN = 1.0

    idx, phase, t0 = 0, "wait", 0.0
    samples, templates = [], {}
    progress, ref_n = 0.0, 0
    review_ready = False

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        if frame.shape[:2] != (CAMERA_HEIGHT, CAMERA_WIDTH):
            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))
        now = time.time()

        key_space = key_enter = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_r:
                    idx, phase, templates, review_ready = 0, "wait", {}, False
                    detector.set_templates(None)
                if event.key == pygame.K_SPACE:
                    key_space = True
                if event.key == pygame.K_RETURN:
                    key_enter = True

        in_review = idx >= len(steps)
        step_id = "review" if in_review else steps[idx][0]

        # 현재 프레임의 특징 (기준 촬영 전/중에는 계산하지 않음)
        ob = oa = 0.0
        fg = None
        if step_id != "ref" and detector.has_reference():
            ob, oa, fg = detector.features(frame, update_ref=False)

        # ── 단계 진행 ──
        if in_review:
            if not review_ready:
                detector.set_templates(templates)
                review_ready = True
            if key_enter:
                return templates
        else:
            if phase == "wait":
                if key_space:
                    phase, t0 = "count", now
            elif phase == "count":
                if now - t0 >= COUNTDOWN:
                    phase, t0, samples = "capture", now, []
                    if step_id == "ref":
                        detector.start_reference()
                        ref_n = 0
            elif phase == "capture":
                if step_id == "ref":
                    ref_n = detector.add_reference(frame)
                    progress = ref_n / REF_FRAMES
                    if ref_n >= REF_FRAMES:
                        detector.finish_reference()
                        idx, phase = idx + 1, "wait"
                else:
                    samples.append(detector.last_vec.copy())
                    progress = (now - t0) / SAMPLE_SECONDS
                    if now - t0 >= SAMPLE_SECONDS:
                        templates[step_id] = np.mean(np.array(samples), axis=0)
                        idx, phase = idx + 1, "wait"

        # 이번 프레임에 마지막 단계가 끝났다면 바로 검토 화면으로 전환
        in_review = idx >= len(steps)
        if in_review and not review_ready:
            detector.set_templates(templates)
            review_ready = True

        # ── 그리기: 왼쪽 안내 패널 ──
        pygame_screen.fill(COLOR_BG)
        pygame_screen.blit(font_title.render("자세 학습", True, COLOR_WHITE), (20, 30))
        pygame.draw.line(pygame_screen, (50, 70, 100), (20, 70), (pw - 20, 70), 1)

        for i, (_, label, _) in enumerate(steps):
            y = 90 + i * 58
            done, cur = i < idx, i == idx
            col = COLOR_GREEN if done else (COLOR_YELLOW if cur else (70, 80, 95))
            pygame.draw.circle(pygame_screen, col, (40, y + 18), 16)
            n = font_small.render(str(i + 1), True, (10, 10, 10))
            pygame_screen.blit(n, (40 - n.get_width() // 2,
                                   y + 18 - n.get_height() // 2))
            pygame_screen.blit(
                font_body.render(label, True,
                                 COLOR_WHITE if (done or cur) else COLOR_GRAY),
                (70, y + 6))

        pygame.draw.line(pygame_screen, (50, 70, 100), (20, 330), (pw - 20, 330), 1)

        if not in_review:
            for i, line in enumerate(steps[idx][2]):
                pygame_screen.blit(font_body.render(line, True, COLOR_WHITE),
                                   (20, 345 + i * 28))
            sy = 345 + 3 * 28 + 15
            if phase == "wait":
                pygame_screen.blit(
                    font_body.render("스페이스: 시작", True, COLOR_YELLOW), (20, sy))
            elif phase == "count":
                remain = max(0.0, COUNTDOWN - (now - t0))
                pygame_screen.blit(
                    font_big.render(f"{remain:.1f}", True, COLOR_YELLOW), (20, sy - 5))
            else:
                pygame_screen.blit(
                    font_body.render("측정 중... 자세를 유지하세요", True, COLOR_GREEN),
                    (20, sy))
                bw = pw - 40
                pygame.draw.rect(pygame_screen, (60, 60, 60), (20, sy + 34, bw, 14))
                pygame.draw.rect(pygame_screen, COLOR_GREEN,
                                 (20, sy + 34, int(bw * min(1.0, progress)), 14))
        else:
            gap = detector.template_gap()
            good = gap >= MIN_TEMPLATE_GAP
            raw = detector._classify(ob, oa)
            lines = [
                ("학습 완료! 각 자세를 취해 보며 인식을 확인하세요.", COLOR_WHITE),
                (f"현재 인식:  {POSE_KO[raw]}", COLOR_YELLOW),
                (f"브레이크/엑셀 구분도 {gap:.2f}  "
                 f"({'양호' if good else '구분이 어렵습니다'})",
                 COLOR_GREEN if good else COLOR_RED),
            ]
            if not good:
                lines.append(("영역을 서로 더 떨어뜨리거나 R로 다시 학습하세요.", COLOR_RED))
            gaps = detector.pose_gaps()
            gn = min(gaps.get("neutral-accel", 9.0), gaps.get("neutral-brake", 9.0))
            near = "엑셀" if gaps.get("neutral-accel", 9.0) <= gaps.get("neutral-brake", 9.0) else "브레이크"
            ng = gn >= MIN_NEUTRAL_GAP
            lines.append((f"대기/페달 구분도 {gn:.2f}  ({'양호' if ng else '대기와 ' + near + '가 비슷합니다'})",
                          COLOR_GREEN if ng else COLOR_RED))
            if not ng:
                lines.append((f"대기 때 발을 {near} 영역에서 더 떼거나 R로 다시 학습하세요.", COLOR_RED))
            for i, (txt, col) in enumerate(lines):
                pygame_screen.blit(font_body.render(txt, True, col),
                                   (20, 345 + i * 32))

        hint_y = sh - 50
        pygame.draw.rect(pygame_screen, (20, 20, 20), (0, hint_y - 10, pw, 60))
        hx = 20
        for txt, col in (("R: 처음부터", COLOR_YELLOW), ("ESC: 종료", COLOR_RED),
                         ("엔터: 완료" if in_review else "스페이스: 진행",
                          COLOR_GREEN if in_review else COLOR_GRAY)):
            s = font_small.render(txt, True, col)
            pygame_screen.blit(s, (hx, hint_y + 5))
            hx += s.get_width() + 30

        # ── 그리기: 카메라 패널 ──
        disp = frame.copy()
        if fg is not None:
            tint = disp.copy()
            tint[fg > 0] = (0, 220, 100)
            cv2.addWeighted(tint, 0.35, disp, 0.65, 0, disp)
        detector._draw_rois(disp)
        rgb = cv2.resize(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), (cam_w, cam_h))
        pygame_screen.blit(
            pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2))),
            (cam_x, 0))
        if fg is not None:
            pygame_screen.blit(
                font_small.render(f"브레이크 {ob:.0%}   엑셀 {oa:.0%}", True,
                                  COLOR_WHITE), (cam_x + 10, cam_h + 8))

        pygame.display.flip()
        clock.tick(FPS)


# ── 화면 4: 최종 점수 ──
def screen_final_score(pygame_screen, clock, score: dict):
    """
    스페이스바: 다시 시작
    ESC: 종료
    반환: True=다시시작, False=종료
    """
    font_big   = pygame.font.Font(MALGUN_BOLD, 48)
    font_mid   = pygame.font.Font(MALGUN_BOLD, 32)
    font_small = pygame.font.Font(MALGUN,      22)

    total   = score["correct"] + score["wrong"] + score["timeout"]
    acc     = (score["correct"] / total * 100) if total > 0 else 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    return True

        sw, sh = pygame_screen.get_size()
        pygame_screen.fill(COLOR_BG)

        title = font_big.render("최종 결과", True, COLOR_WHITE)
        pygame_screen.blit(title, ((sw - title.get_width()) // 2, sh // 2 - 180))

        pygame.draw.line(pygame_screen, (50, 70, 100),
                         (sw // 2 - 250, sh // 2 - 110),
                         (sw // 2 + 250, sh // 2 - 110), 1)

        acc_color = COLOR_GREEN if acc >= 70 else COLOR_YELLOW if acc >= 40 else COLOR_RED
        acc_surf  = font_big.render(f"{acc:.0f}%", True, acc_color)
        pygame_screen.blit(acc_surf, ((sw - acc_surf.get_width()) // 2, sh // 2 - 80))

        rows = [
            (f"정답   {score['correct']} 회", COLOR_GREEN),
            (f"오답   {score['wrong']} 회",   COLOR_RED),
            (f"무반응 {score['timeout']} 회", COLOR_YELLOW),
            (f"총     {total} 회",             COLOR_WHITE),
        ]
        if score.get("rt"):
            avg_rt = sum(score["rt"]) / len(score["rt"])
            rows.append((f"평균 반응 {avg_rt:.2f} 초", COLOR_BLUE))
        for i, (txt, col) in enumerate(rows):
            s = font_small.render(txt, True, col)
            pygame_screen.blit(s, ((sw - s.get_width()) // 2,
                                   sh // 2 + 30 + i * 38))

        pygame.draw.line(pygame_screen, (50, 70, 100),
                         (sw // 2 - 250, sh // 2 + 235),
                         (sw // 2 + 250, sh // 2 + 235), 1)

        hint = font_small.render(
            "스페이스바: 다시 시작     ESC: 종료", True, COLOR_GRAY)
        pygame_screen.blit(hint, ((sw - hint.get_width()) // 2, sh // 2 + 250))

        pygame.display.flip()
        clock.tick(FPS)


# ── 메인 ──
def main():
    pygame.init()
    pygame.font.init()
    # SCALED: DPI 인식 상태에서도 창을 화면 배율에 맞게 크게 보여 준다 (마우스 좌표도 자동 변환)
    try:
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT),
                                         getattr(pygame, "SCALED", 0))
    except pygame.error:
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("페달 트레이너")
    clock = pygame.time.Clock()

    cap = open_camera()

    while True:
        # ── 1. 타이틀 ──
        if not screen_title(screen, clock):
            break

        # ── 2. 캘리브레이션 (영역 지정 → 기준 화면 → 자세 학습) ──
        detector = FootDetector()
        saved    = _load_calibration()
        ready    = False

        if saved is not None and os.path.isfile(REF_FILE):
            rois = _ask_reuse_calibration(
                screen, clock, (saved["brake_roi"], saved["accel_roi"]))
            if rois is not None and detector.load_reference(REF_FILE):
                detector.set_rois(*rois)
                # 격자 크기가 다른 구형식이면 False → 다시 캘리브레이션
                ready = detector.set_templates(saved["templates"])

        if not ready:
            rois = screen_calibration(screen, clock, cap)
            if rois is None:
                break
            detector.set_rois(*rois)
            templates = screen_sampling(screen, clock, cap, detector)
            if templates is None:
                break
            detector.set_templates(templates)
            detector.save_reference(REF_FILE)
            _save_calibration(detector.brake_roi, detector.accel_roi, templates)

        # ── 3. 게임 ──
        ui = ScenarioUI(screen, clock)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue

                state, annotated, debug_info = detector.process(frame)
                ui.render_camera(annotated)
                running = ui.update(state, debug_info)
                if not running:
                    break
        finally:
            detector.release()

        score = ui.score
        ui.quit()

        # ── 4. 최종 점수 ──
        again = screen_final_score(screen, clock, score)
        if not again:
            break
        # again=True 면 while True 처음(타이틀)으로 돌아감

    cap.release()
    pygame.quit()
    print("\n── 프로그램 종료 ─────────────────────────────")


def _ask_reuse_calibration(screen, clock, saved) -> tuple | None:
    """
    이전 캘리브레이션 데이터가 있을 때:
      Y / 엔터 → 재사용 (rois 반환)
      N         → 새로 설정 (None 반환)
      ESC       → 종료 (None 반환)
    """
    font_title = pygame.font.Font(MALGUN_BOLD, 30)
    font_body  = pygame.font.Font(MALGUN,      22)
    font_small = pygame.font.Font(MALGUN,      18)

    sw, sh   = screen.get_size()
    brake_roi, accel_roi = saved

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key in (pygame.K_y, pygame.K_RETURN):
                    return saved
                if event.key == pygame.K_n:
                    return None

        screen.fill(COLOR_BG)

        title = font_title.render("이전 영역 설정을 재사용할까요?", True, COLOR_WHITE)
        screen.blit(title, ((sw - title.get_width()) // 2, sh // 2 - 110))

        info_lines = [
            f"브레이크: x={brake_roi[0]}, y={brake_roi[1]}, "
            f"w={brake_roi[2]}, h={brake_roi[3]}",
            f"엑셀:     x={accel_roi[0]}, y={accel_roi[1]}, "
            f"w={accel_roi[2]}, h={accel_roi[3]}",
        ]
        for i, line in enumerate(info_lines):
            s = font_body.render(line, True, COLOR_GRAY)
            screen.blit(s, ((sw - s.get_width()) // 2, sh // 2 - 40 + i * 36))

        hints = [
            ("Y / 엔터: 재사용",   COLOR_GREEN),
            ("N:        새로 설정", COLOR_YELLOW),
            ("ESC:      종료",     COLOR_RED),
        ]
        for i, (txt, col) in enumerate(hints):
            s = font_small.render(txt, True, col)
            screen.blit(s, ((sw - s.get_width()) // 2, sh // 2 + 60 + i * 32))

        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
