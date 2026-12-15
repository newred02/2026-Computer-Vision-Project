"""
scenario_ui.py - Pygame UI module for driving scenario display and pedal judgment
"""

import math
import random
import pygame
import numpy as np
import cv2
import time
from config import (
    FPS,
    CAM_PANEL_W, CAM_PANEL_H,
    COLOR_BG, COLOR_WHITE, COLOR_GRAY, COLOR_GREEN,
    COLOR_RED, COLOR_YELLOW, COLOR_BLUE, COLOR_ORANGE,
    SCENARIOS,
)
from scene import DrivingScene
from sfx import Sfx

MALGUN      = "C:/Windows/Fonts/malgun.ttf"
MALGUN_BOLD = "C:/Windows/Fonts/malgunbd.ttf"

# ── 준비 시간 (상황 표시 후 판별 시작까지 대기) ──
READY_SECONDS  = 2.0   # 대기 자세로 이 시간 머물면 상황이 제시됨
READY_MAX_WAIT = 5.0   # 대기 자세를 못 찾아도 이 시간 후에는 강제로 시작


# ── 메인 UI 클래스 ──
class ScenarioUI:
    """
    Left panel : driving scenario
    Right panel: camera feed + detection info
    """

    # 시나리오 제목/설명 (한국어)
    SCENARIO_TEXT = {
        "red_light":      ("신호가 빨간불로 바뀝니다!",   "정지선 앞에서 차를 세워야 합니다."),
        "green_light":    ("신호가 초록불입니다!",         "앞길이 막힘 없이 열려 있습니다."),
        "pedestrian":     ("갑자기 보행자가 뛰어듭니다!", "즉시 속도를 줄여야 합니다."),
        "highway":        ("고속도로 진입로입니다.",       "본선 속도에 맞춰 가속해야 합니다."),
        "school_zone":    ("어린이 보호구역입니다!",       "속도를 줄이고 주의해야 합니다."),
        "clear_road":     ("한적한 직선 도로입니다.",      "전방에 장애물이 없습니다."),
        "car_ahead_brake":("앞 차의 브레이크등이 켜집니다!", "앞 차가 갑자기 감속합니다."),
        "tunnel_exit":    ("터널을 빠져나옵니다.",         "제한속도 범위 내에서 주행합니다."),
    }

    def __init__(self, screen: pygame.Surface, clock: pygame.time.Clock):
        self.screen  = screen
        self.clock   = clock

        self.panel_w = screen.get_width()  // 2
        self.panel_h = screen.get_height()

        self._load_fonts()

        # 시나리오 상태
        self.scenarios          = SCENARIOS[:]
        random.shuffle(self.scenarios)   # 순서를 외우지 못하도록 매번 섞음
        self.scenario_idx       = 0
        self.scenario_start_time = time.time()
        self.current_scenario   = self.scenarios[self.scenario_idx]

        # 판별 단계
        # phase: "ready"   → 대기 자세 확인 + 카운트다운 (상황은 숨김)
        #        "go"      → 상황 제시, time_limit 안에 첫 안정 감지로 판별
        #        "result"  → 결과 표시 중
        self.phase       = "ready"
        self.phase_time  = time.time()

        self.last_state  = "none"
        self.result      = None   # None / "correct" / "wrong" / "timeout"
        self.result_detail = ""   # 결과 화면에 표시할 부가 설명

        self.result_display_sec = 2.5

        # 점수
        self.score = {"correct": 0, "wrong": 0, "timeout": 0, "rt": []}
        self.ready_enter_time = time.time()
        self.need_neutral     = False   # 발이 페달 위에 있어 카운트다운이 멈춘 상태
        self.go_initial       = None    # go 시작 시점에 이미 발이 있던 페달


        # 1인칭 운전 장면 + 효과음
        self.scene = DrivingScene(self.panel_w, self.panel_h - 140, MALGUN, MALGUN_BOLD)
        self.scene.reset(self.current_scenario)
        self.sfx = Sfx()
        self._last_frame = time.time()
        self._last_tick = 0

        self.running = True

    # ── 폰트 로드 (맑은 고딕 절대 경로 → 한글 정상 출력) ──
    def _load_fonts(self):
        MALGUN      = "C:/Windows/Fonts/malgun.ttf"
        MALGUN_BOLD = "C:/Windows/Fonts/malgunbd.ttf"
        self.font_title  = pygame.font.Font(MALGUN_BOLD, 26)
        self.font_body   = pygame.font.Font(MALGUN,      20)
        self.font_result = pygame.font.Font(MALGUN_BOLD, 50)
        self.font_small  = pygame.font.Font(MALGUN,      15)
        self.font_timer  = pygame.font.Font(MALGUN_BOLD, 34)
        self.font_ready  = pygame.font.Font(MALGUN_BOLD, 62)

    # ── 외부 호출: 카메라 프레임 전달 ──
    def render_camera(self, bgr_frame: np.ndarray):
        self._pending_camera_frame = bgr_frame

    # ── 메인 루프 호출 ──
    def update(self, foot_state: str, debug_info: dict) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_n:
                    self._next_scenario()

        if not self.running:
            return False

        self.last_state = foot_state
        self._update_phase(foot_state)

        now = time.time()
        dt, self._last_frame = now - self._last_frame, now
        pedal = foot_state if foot_state in ("brake", "accel") else "neutral"
        self.scene.update(dt, pedal, self.phase, self.result)
        for ev in self.scene.events:
            self.sfx.play(ev)

        self._draw(debug_info)
        self.clock.tick(FPS)
        return self.running

    # ── 단계 전환 로직 ──
    def _update_phase(self, foot_state: str):
        sc  = self.current_scenario
        now = time.time()
        on_pedal = foot_state in ("brake", "accel")

        if self.phase == "ready":
            # 발이 페달 위에 있으면 대기 자세로 돌아올 때까지 카운트다운을 멈춤
            # (이전 문제의 자세가 다음 문제의 정답으로 잘못 인정되는 것을 방지)
            self.need_neutral = (on_pedal
                                 and now - self.ready_enter_time < READY_MAX_WAIT)
            if self.need_neutral:
                self.phase_time = now
            elif now - self.phase_time >= READY_SECONDS:
                self._start_go(foot_state)
            else:
                sec = int(math.ceil(READY_SECONDS - (now - self.phase_time)))
                if sec != self._last_tick:
                    self._last_tick = sec
                    self.sfx.play("tick")

        elif self.phase == "go":
            elapsed = now - self.phase_time
            # 상황 제시 후 time_limit 안에 처음으로 안정 감지된 페달이 답
            if on_pedal and foot_state != self.go_initial:
                self._finish(foot_state, sc, elapsed)
            elif elapsed >= sc["time_limit"]:
                self._finish(None, sc, elapsed)

        elif self.phase == "result":
            elapsed = now - self.phase_time
            # 정지/충돌/위반 등 결과 연출이 끝나면 다음 상황으로 (최대 6.5초)
            if elapsed >= self.result_display_sec and (self.scene.result_ready()
                                                       or elapsed >= 6.5):
                self._next_scenario()

    def _start_go(self, foot_state: str):
        self.phase        = "go"
        self.phase_time   = time.time()
        self.need_neutral = False
        # 강제 시작된 경우 이미 올려져 있던 페달은 반응으로 치지 않음
        self.go_initial = foot_state if foot_state in ("brake", "accel") else None

    def _finish(self, pressed, sc: dict, elapsed: float):
        names   = {"brake": "브레이크", "accel": "엑셀"}
        correct = sc["action"]

        if pressed is None:
            self.result        = "timeout"
            self.result_detail = f"정답: {names[correct]}"
            self.score["timeout"] += 1
        elif pressed == correct:
            self.result        = "correct"
            self.result_detail = f"반응 시간 {elapsed:.2f}초"
            self.score["correct"] += 1
            self.score["rt"].append(elapsed)
        else:
            self.result        = "wrong"
            self.result_detail = (f"정답: {names[correct]}   "
                                  f"(감지: {names[pressed]})")
            self.score["wrong"] += 1

        self.phase      = "result"
        self.phase_time = time.time()
        self.sfx.play("ok" if self.result == "correct" else "buzz")

    def _next_scenario(self):
        self.scenario_idx += 1
        if self.scenario_idx >= len(self.scenarios):
            last = self.scenarios[-1]
            random.shuffle(self.scenarios)
            if len(self.scenarios) > 1 and self.scenarios[0] is last:
                self.scenarios[0], self.scenarios[1] = self.scenarios[1], self.scenarios[0]
            self.scenario_idx = 0
        self.current_scenario = self.scenarios[self.scenario_idx]
        now = time.time()
        self.phase            = "ready"
        self.phase_time       = now
        self.ready_enter_time = now
        self.need_neutral     = False
        self.result           = None
        self.result_detail    = ""
        self._last_tick       = 0
        self.scene.reset(self.current_scenario)

    # ── 그리기 ──
    def _draw(self, debug_info: dict):
        self.screen.fill(COLOR_BG)
        self._draw_scenario_panel()
        self._draw_camera_panel(debug_info)
        pygame.display.flip()

    def _banner(self, surfs, border, y=18):
        """장면 위에 얹는 둥근 안내 배너."""
        pad_x, pad_y, gap = 30, 12, 4
        w = max(sf.get_width() for sf in surfs) + pad_x * 2
        h = sum(sf.get_height() for sf in surfs) + pad_y * 2 + gap * (len(surfs) - 1)
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (8, 10, 14, 205), panel.get_rect(), border_radius=16)
        pygame.draw.rect(panel, (*border, 255), panel.get_rect(), 3, border_radius=16)
        yy = pad_y
        for sf in surfs:
            panel.blit(sf, ((w - sf.get_width()) // 2, yy))
            yy += sf.get_height() + gap
        self.screen.blit(panel, ((self.panel_w - w) // 2, y))

    def _draw_scenario_panel(self):
        sc  = self.current_scenario
        pw  = self.panel_w
        ph  = self.panel_h
        bar_h  = 140
        area_h = ph - bar_h
        now = time.time()

        self.scene.draw(self.screen, (0, 0))

        pygame.draw.rect(self.screen, (13, 14, 18), (0, area_h, pw, bar_h))
        pygame.draw.line(self.screen, (44, 48, 58), (0, area_h), (pw, area_h), 2)

        img_key = sc.get("image", "")
        title, desc = self.SCENARIO_TEXT.get(img_key, (img_key, ""))

        if self.phase == "ready":
            self.screen.blit(
                self.font_title.render("다음 상황을 기다리는 중...", True, COLOR_GRAY),
                (15, area_h + 10))
            self.screen.blit(
                self.font_body.render("발을 대기 자세에 두고 앞을 보세요.", True, (90, 96, 110)),
                (15, area_h + 46))

            if self.need_neutral:
                self._banner([self.font_title.render(
                    "발을 페달에서 떼고 대기 자세로 돌아오세요", True, COLOR_ORANGE)],
                    COLOR_ORANGE)
                self._draw_timer_bar(pw, ph, bar_h, ratio=0.0, color=COLOR_ORANGE)
            else:
                remaining = max(0.0, READY_SECONDS - (now - self.phase_time))
                self._banner([self.font_title.render("준비하세요!", True, COLOR_WHITE),
                              self.font_ready.render(f"{remaining:.1f}", True, COLOR_YELLOW)],
                             COLOR_YELLOW)
                self._draw_timer_bar(pw, ph, bar_h,
                                     ratio=1.0 - remaining / READY_SECONDS,
                                     color=COLOR_YELLOW)
        else:
            self.screen.blit(self.font_title.render(title, True, COLOR_WHITE),
                             (15, area_h + 10))
            self.screen.blit(self.font_body.render(desc, True, COLOR_GRAY),
                             (15, area_h + 46))

            if self.phase == "go":
                elapsed = now - self.phase_time
                left = max(0.0, 1.0 - elapsed / sc["time_limit"])
                go_surf = self.font_result.render("지금!", True, COLOR_RED)
                self.screen.blit(go_surf, (pw - go_surf.get_width() - 20, area_h + 20))
                self._draw_timer_bar(pw, ph, bar_h, ratio=left, color=COLOR_ORANGE)

            elif self.phase == "result":
                self._draw_timer_bar(pw, ph, bar_h, ratio=1.0, color=COLOR_GRAY)
                text, color = {
                    "correct": ("정답!",     COLOR_GREEN),
                    "wrong":   ("오답!",     COLOR_RED),
                    "timeout": ("시간 초과!", COLOR_YELLOW),
                }.get(self.result, ("", COLOR_WHITE))
                if text:
                    self._draw_result_overlay(0, 0, pw, area_h, text, color,
                                              sub=self.result_detail)

        score_surf = self.font_small.render(
            f"정답 {self.score['correct']}   오답 {self.score['wrong']}   "
            f"초과 {self.score['timeout']}",
            True, (190, 196, 210))
        self.screen.blit(score_surf, (14, 8))

    def _draw_timer_bar(self, pw, ph, bar_h, ratio, color):
        bar_x    = 15
        bar_y    = ph - bar_h + 115
        bar_full = pw - 30
        pygame.draw.rect(self.screen, (60, 60, 60),
                         (bar_x, bar_y, bar_full, 14))
        pygame.draw.rect(self.screen, color,
                         (bar_x, bar_y, int(bar_full * ratio), 14))

    def _draw_camera_panel(self, debug_info: dict):
        px = self.panel_w
        pw = self.panel_w
        ph = self.panel_h

        pygame.draw.rect(self.screen, (15, 15, 15), (px, 0, pw, ph))

        frame = getattr(self, "_pending_camera_frame", None)
        if frame is not None:
            rgb         = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_resized = cv2.resize(rgb, (CAM_PANEL_W, CAM_PANEL_H))
            cam_surf    = pygame.surfarray.make_surface(
                np.transpose(rgb_resized, (1, 0, 2)))
            self.screen.blit(cam_surf, (px, 0))

        info_y = ph - 100
        pygame.draw.rect(self.screen, (20, 20, 20), (px, info_y, pw, 100))

        state = self.last_state
        state_color = {
            "none":    COLOR_GRAY,
            "neutral": COLOR_GRAY,
            "brake":   COLOR_BLUE,
            "accel":   COLOR_ORANGE,
        }.get(state, COLOR_GRAY)
        state_ko = {"none": "기준 없음", "neutral": "대기",
                    "brake": "브레이크", "accel": "엑셀"}.get(state, state)
        phase_label = {"ready": "[준비]", "go": "[판별]",
                       "result": "[결과]"}.get(self.phase, "")

        self.screen.blit(
            self.font_title.render(f"{phase_label}  {state_ko}", True, state_color),
            (px + 10, info_y + 8))

        bc  = debug_info.get("brake_coverage", 0)
        ac  = debug_info.get("accel_coverage", 0)
        raw = debug_info.get("raw", "-")
        info = f"brake:{bc:.0%}  accel:{ac:.0%}  raw:{raw}"
        self.screen.blit(
            self.font_small.render(info, True, COLOR_GRAY),
            (px + 10, info_y + 48))

        self.screen.blit(
            self.font_small.render(
                "ESC: 종료   N: 다음 상황", True, (70, 70, 70)),
            (px + 10, info_y + 76))

    def _draw_result_overlay(self, x, y, w, h, text, color, sub=""):
        surfs = [self.font_result.render(text, True, color)]
        if sub:
            surfs.append(self.font_body.render(sub, True, COLOR_WHITE))
        self._banner(surfs, color, y=y + 52)

    def quit(self):
        pass   # Pygame 생명주기는 main.py가 관리
