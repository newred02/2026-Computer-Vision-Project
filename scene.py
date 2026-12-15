"""
scene.py - 1인칭 운전 장면 렌더러 (pygame 도형만 사용, 이미지 파일 불필요)

  - 원근 도로 / 차선 / 도로변 건물·가로수·가로등 / 하늘·원경·안개
  - 앞유리 프레임, 룸미러, 계기판(속도계·브레이크등), 핸들
  - 상황별 위험 요소 애니메이션 (신호등, 보행자, 앞차 브레이크등, 스쿨존, 합류, 터널 출구)
  - 사용자의 실제 페달 입력에 따라 속도가 변하고, 판정 결과에 따라
    정지 / 충돌 / 신호 위반 / 과속 단속 / 뒤차 경적 같은 결과가 장면에 나타남

사용:
    scene = DrivingScene(w, h, font_path, bold_font_path)
    scene.reset(scenario)                       # 새 상황 시작 (준비 단계)
    scene.update(dt, pedal, phase, outcome)     # 매 프레임
    scene.draw(surface)                         # 그리기
    scene.events                                # 이번 프레임에 발생한 효과음 이름들
"""

import math
import random
import zlib

import numpy as np
import pygame

# ── 카메라 / 투영 ──
FOCAL = 420.0      # 초점거리(px)
CAM_H = 1.25       # 눈높이(m)
NEAR  = 3.0        # 근거리 클립(m) - 대시보드에 가려지는 거리
BOOST = 1.5        # 위험 요소(신호등/표지판/보행자) 크기 강조 배율
KMH = 1 / 3.6

# ── 하늘 팔레트: (천정색, 지평선색, 안개색, 지면색, 밤여부) ──
SKY = {
    "day":     ((70, 140, 215), (195, 222, 242), (200, 220, 236), (96, 132, 82),  False),
    "morning": ((92, 152, 222), (214, 232, 246), (214, 230, 242), (104, 138, 90), False),
    "bright":  ((100, 172, 232), (226, 238, 248), (222, 236, 246), (110, 146, 92), False),
    "dusk":    ((40, 64, 124), (250, 170, 108), (236, 170, 130), (70, 84, 70),    False),
    "golden":  ((70, 128, 198), (255, 222, 162), (246, 214, 170), (112, 128, 80), False),
    "night":   ((10, 16, 40), (112, 84, 104), (70, 60, 84), (30, 38, 40),         True),
}

CFG = {
    #  kind           sky        cruise  target
    "red_light":       ("signal_red",   "dusk",    45, 0),
    "green_light":     ("signal_green", "morning",  0, 50),
    "pedestrian":      ("pedestrian",   "day",     40, 0),
    "highway":         ("highway",      "day",     60, 100),
    "school_zone":     ("school",       "bright",  45, 30),
    "clear_road":      ("clear",        "golden",  40, 80),
    "car_ahead_brake": ("car_ahead",    "night",   45, 0),
    "tunnel_exit":     ("tunnel",       "day",     60, 80),
}


def _font(path, size):
    try:
        if path:
            return pygame.font.Font(path, size)
    except Exception:
        pass
    return pygame.font.Font(None, size + 6)


def clamp(x, a, b):
    return a if x < a else b if x > b else x


def mix(c1, c2, t):
    t = clamp(t, 0.0, 1.0)
    return (int(c1[0] + (c2[0] - c1[0]) * t),
            int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t))


def shade(c, k):
    return (int(clamp(c[0] * k, 0, 255)), int(clamp(c[1] * k, 0, 255)),
            int(clamp(c[2] * k, 0, 255)))


class DrivingScene:
    def __init__(self, w, h, font_path=None, bold_path=None):
        self.w, self.h = w, h
        self.cx = w / 2
        self.hy = int(h * 0.40)                       # 지평선
        self.canvas = pygame.Surface((w, h))
        self.f_sm = _font(font_path, 13)
        self.f_md = _font(bold_path or font_path, 16)
        self.f_lg = _font(bold_path or font_path, 30)
        self.f_sign = _font(bold_path or font_path, 14)
        self._glow_cache = {}
        self._sky_cache = {}
        self._build_overlays()
        self.events = []
        self.speed_kmh = 0.0
        self.reset({"image": "clear_road", "action": "accel", "time_limit": 3.0})

    # ── 투영 ──
    def P(self, x, d, y=0.0):
        k = FOCAL / max(d, 0.25)
        return (self.cx + x * k, self.hy + (CAM_H - y) * k)

    # ── 상황 시작 ──
    def reset(self, sc: dict):
        key = sc.get("image", "clear_road")
        kind, sky, cruise, target = CFG.get(key, CFG["clear_road"])
        self.key, self.kind, self.sky_name = key, kind, sky
        self.action = sc.get("action", "brake")
        self.limit = float(sc.get("time_limit", 3.0))
        self.sky = SKY[sky]
        self.night = self.sky[4]
        self.haze = self.sky[2]

        self.cruise = cruise * KMH
        self.target_v = target * KMH
        self.s = 0.0
        self.v = self.cruise
        self.phase, self.pt, self.t = "ready", 0.0, 0.0
        self.outcome = None
        self.events = []

        self.crashed = self.violated = self.flashed = False
        self.crash_t = self.viol_t = self.flash_t = 0.0
        self.screeched = False
        self.shake = 0.0
        self.flash = (0, 0, 0, 0.0)
        self.rear = 0.0                 # 뒤차 접근 (0~1)
        self.honk_t = 0.0
        self.brake_lamp = False
        self.go_t = 0.0
        self.ped_x = 3.6
        self.cross_t = -1.0
        self.cross_x = 0.0
        self.passing = []               # 합류 장면에서 추월하는 차들
        self.light = "green"            # 신호등 상태
        self.light_t = 0.0

        # 도로변 물체 (주기 L 로 반복)
        rng = random.Random(zlib.crc32(key.encode()))
        self.L = 220.0
        self._make_roadside(rng)

        # 위험 요소 위치: go 시점에 D_go 만큼 앞에 오도록 준비 단계 동안 접근
        v = max(self.cruise, 8.0)
        if kind == "car_ahead":
            self.D_go = 34.0
        elif kind in ("signal_green",):
            self.D_go = 14.0
        elif kind in ("highway", "clear", "tunnel"):
            self.D_go = 70.0
        else:
            self.D_go = v * self.limit + v * v / 16.0 + 8.0
        lead = self.cruise * 2.0 + 6.0
        self.zh = self.s + self.D_go + lead
        if kind == "signal_green":
            # 정지선에서 대기 중: 카메라는 정지선 3m 앞에 정지
            self.zh = 17.0
            self.v = 0.0
        # 앞차
        self.car_z = self.s + self.D_go + lead
        self.car_v = self.cruise
        self.car_brake = False
        if kind == "tunnel":
            self.exit_z = self.zh + 30.0
        self._refresh_haze()

    def _make_roadside(self, rng):
        L = self.L
        city = self.kind in ("signal_red", "signal_green", "pedestrian", "car_ahead", "school")
        self.bldgs, self.trees, self.lamps = [], [], []
        for side in (-1, 1):
            z = rng.uniform(0, 12)
            while z < L and (city or self.kind == "clear"):
                depth = rng.uniform(10, 20)
                if city:
                    self.bldgs.append(dict(
                        side=side, z=z, depth=depth, h=rng.uniform(7, 26),
                        off=(4.9 if side > 0 else -8.4) + side * rng.uniform(0, 2.2),
                        w=rng.uniform(8, 14), tone=rng.uniform(0.78, 1.12),
                        hue=rng.choice([(196, 188, 176), (178, 186, 196), (206, 196, 180),
                                        (170, 172, 180), (200, 176, 160)])))
                z += depth + rng.uniform(2, 7)
        n = 26
        for i in range(n):
            side = rng.choice((-1, 1))
            self.trees.append(dict(
                z=(i + rng.random()) * L / n, side=side,
                off=(3.4 if side > 0 else -6.6) + side * rng.uniform(0, 1.6),
                h=rng.uniform(4.0, 7.5), g=rng.uniform(0.8, 1.15)))
        step = 26.0
        for i in range(int(L / step)):
            for side in (-1, 1):
                self.lamps.append(dict(z=i * step + (0 if side > 0 else step / 2),
                                       side=side))

    # ── 상태 갱신 ──
    def update(self, dt, pedal, phase, outcome):
        dt = min(max(dt, 0.0), 0.05)
        self.events = []
        self.t += dt
        if phase != self.phase:
            self.phase, self.pt = phase, 0.0
            if phase == "go":
                self._on_go()
            elif phase == "result":
                self.outcome = outcome
                self._on_result()
        self.pt += dt

        self._control_speed(dt, pedal)
        self.set_pedal(pedal)
        self.s += self.v * dt
        self.speed_kmh = self.v / KMH

        self._update_hazard(dt)
        self.shake = max(0.0, self.shake - dt * 1.6)
        fa = self.flash[3]
        self.flash = (*self.flash[:3], max(0.0, fa - dt * 1.4))
        self.honk_t = max(0.0, self.honk_t - dt)

    # ── 사건 시작 ──
    def _on_go(self):
        self.go_t = self.t
        self.events.append("go")
        k = self.kind
        if k == "signal_red":
            self.light, self.light_t = "yellow", 0.0
        elif k == "signal_green":
            self.light, self.light_t = "green", 0.0
        elif k == "car_ahead":
            self.car_brake = True
            self.events.append("beep")
        elif k == "highway":
            for i, (dx, sp) in enumerate(((-1.75 - 3.5, 105), (-1.75 - 3.5, 118))):
                self.passing.append(dict(z=self.s - 30 - i * 40, x=-3.5, v=sp * KMH,
                                         color=((236, 236, 240), (40, 60, 110))[i % 2]))

    def _on_result(self):
        if self.action == "accel" and self.outcome in ("wrong", "timeout"):
            self.honk_t = 0.0
        if self.kind == "signal_red":
            pass

    # ── 속도 제어 ──
    def _control_speed(self, dt, pedal):
        v = self.v
        k = self.kind
        if self.crashed:
            self.v = max(0.0, v - 40 * dt)
            return

        if self.phase == "ready":
            tgt = self.cruise
            self.v = v + clamp(tgt - v, -3 * dt, 2.5 * dt)
            return

        if self.phase == "go" or self.outcome is None:
            # 아직 판정 전: 사용자의 실제 페달이 곧바로 차에 반영됨
            if pedal == "accel":
                v += (3.2 if v > 1 else 2.6) * dt
            elif pedal == "brake":
                v -= 7.0 * dt
                self._maybe_screech(v)
            else:
                v -= 0.35 * dt
            self.v = max(0.0, v)
            return

        # 판정 후: 결과에 맞는 연출
        out = self.outcome
        if self.action == "brake":
            if out == "correct":
                self._auto_brake(dt)
            elif out == "wrong":
                self.v = min(v + 5.0 * dt, 24.0)
            else:
                self.v = min(v + 1.2 * dt, 18.0)
        else:   # accel
            if out == "correct":
                tgt = self.target_v
                self.v = v + clamp(tgt - v, -2 * dt, 3.0 * dt)
            elif out == "wrong":
                self.v = max(0.0, v - 6.0 * dt)
                self._maybe_screech(self.v)
            else:
                self.v = max(0.0, v - 1.4 * dt)

    def _maybe_screech(self, v):
        if not self.screeched and v > 6.0:
            self.screeched = True
            self.events.append("screech")

    def _auto_brake(self, dt):
        v = self.v
        if self.kind == "school":
            tgt = self.target_v
            self.v = v + clamp(tgt - v, -3.2 * dt, 1.0 * dt)
            return
        stop = self._stop_cam()
        dist = max(stop - self.s, 0.4)
        a = clamp(v * v / (2 * dist) * 1.15, 3.0, 9.0)
        if v < 0.4:
            self.v = 0.0
        else:
            self.v = max(0.0, v - a * dt)
        if v > 6.0:
            self._maybe_screech(v)

    def _stop_cam(self):
        if self.kind == "signal_red":
            return self.zh - 9.0 - 3.2
        if self.kind == "pedestrian":
            return self.zh - 4.0 - 3.6
        if self.kind == "car_ahead":
            return self.car_z - 2.4 - 7.5
        return self.s + 20

    # ── 위험 요소 ──
    def _update_hazard(self, dt):
        k = self.kind
        nose = self.s + 2.3
        if k in ("signal_red", "signal_green"):
            if self.phase != "ready":
                self.light_t += dt
            if k == "signal_red" and self.phase != "ready":
                if self.light == "yellow" and self.light_t > 0.5:
                    self.light = "red"
            # 준비 중 hazard 가 너무 가까워지면 앞으로 밀어 일정 거리 유지
            if self.phase == "ready" and k == "signal_red":
                self.zh = max(self.zh, self.s + self.D_go)
            if k == "signal_red":
                z_line = self.zh - 9.0
                if nose > z_line + 0.4 and not self.violated and self.phase != "ready":
                    self.violated = True
                    self.viol_t = self.t
                    self.cross_t, self.cross_x = 0.0, 12.0
                    self.events += ["horn"]
                    self.flash = (255, 70, 60, 0.5)
                    self.shake = 0.5
            if k == "signal_green":
                # 대기 중인 교차로: 준비 단계에는 가로 방향 차량이 지나감
                self.cross_t = self.t
                if self.phase == "ready":
                    self.light = "red"
                if self.phase == "go" and self.light == "red":
                    self.light = "green"
                if self.phase == "result" and self.outcome in ("wrong", "timeout") and self.v < 2:
                    self._tailgate(dt)
        elif k == "pedestrian":
            if self.phase == "ready":
                self.zh = max(self.zh, self.s + self.D_go)
            else:
                t = self.t - self.go_t
                stopped = self.v < 0.8 and self.outcome == "correct"
                if stopped or (self.outcome == "correct" and nose > self.zh - 9):
                    self.ped_x = max(-4.2, self.ped_x - 1.5 * dt)
                else:
                    self.ped_x = max(0.0, self.ped_x - 2.0 * dt) if not self.crashed else self.ped_x
                if (not self.crashed and nose > self.zh - 4.2 and self.v > 0.5
                        and abs(self.ped_x) < 1.6):
                    self._crash()
        elif k == "car_ahead":
            if self.phase == "ready":
                self.car_z = max(self.car_z, self.s + self.D_go)
                self.car_z += (self.car_v - self.v) * dt * 0.0
                self.car_z += self.car_v * dt
                self.car_z = max(self.car_z, self.s + self.D_go)
            else:
                if self.car_brake:
                    self.car_v = max(0.0, self.car_v - 6.0 * dt)
                self.car_z += self.car_v * dt
            if not self.crashed and (self.car_z - 2.4) - nose <= 0.2 and self.phase != "ready":
                self._crash()
        elif k == "school":
            if self.phase == "ready":
                self.zh = max(self.zh, self.s + self.D_go)
            if (not self.flashed and self.phase != "ready" and self.s > self.zh + 6
                    and self.v > 33 * KMH):
                self.flashed = True
                self.flash_t = self.t
                self.events.append("shutter")
                self.flash = (255, 255, 255, 0.9)
        elif k == "highway":
            for c in self.passing:
                c["z"] += c["v"] * dt
            if self.phase == "result" and self.outcome in ("wrong", "timeout"):
                self._tailgate(dt)
        elif k == "clear":
            if self.phase == "ready":
                self.zh = max(self.zh, self.s + self.D_go)
            if self.phase == "result" and self.outcome in ("wrong", "timeout") and self.v < 6:
                self._tailgate(dt)
        elif k == "tunnel":
            if self.phase == "ready":
                self.zh = max(self.zh, self.s + self.D_go)
                self.exit_z = self.zh + 30.0
            if self.phase == "result" and self.outcome in ("wrong", "timeout") and self.v < 6:
                self._tailgate(dt)

        if self.cross_t >= 0 and k == "signal_red" and self.violated:
            self.cross_t += dt
            self.cross_x -= 17.0 * dt

    def _tailgate(self, dt):
        """뒤에서 차가 바짝 붙어 경적을 울림 (엑셀을 밟아야 했는데 못 밟은 경우)."""
        self.rear = min(1.0, self.rear + dt * 0.8)
        if self.rear > 0.35 and self.honk_t <= 0.0:
            self.honk_t = 1.3
            self.events.append("horn")

    def _crash(self):
        self.crashed = True
        self.crash_t = self.t
        self.v = min(self.v, 2.5)       # 충돌: 거의 즉시 정지
        self.shake = 1.0
        self.flash = (255, 60, 50, 0.85)
        self.events.append("crash")

    def result_ready(self) -> bool:
        """결과 연출(정지/충돌/위반/가속 등)이 끝났는지. UI 가 결과 화면 종료 시점에 사용."""
        if self.phase != "result":
            return False
        p = self.pt
        if p < 1.8:
            return False
        if p > 5.5:
            return True
        if self.crashed:
            return self.v < 0.1 and (self.t - self.crash_t) > 1.3
        out = self.outcome
        if self.action == "brake":
            if out == "correct":
                if self.kind == "school":
                    return abs(self.v - self.target_v) < 1.0 and p > 2.5
                return self.v < 0.3 and p > 2.3
            if self.kind == "signal_red":
                return self.violated and (self.t - self.viol_t) > 1.3
            if self.kind == "school":
                return self.flashed and (self.t - self.flash_t) > 1.0
            return False
        if out == "correct":
            return (self.v > 0.85 * self.target_v and p > 2.2) or p > 3.5
        return p > 3.2

    # ── 그리기 ──
    def draw(self, surface, pos=(0, 0)):
        c = self.canvas
        self._draw_world(c)
        self._draw_frame(c)
        # 화면 효과
        if self.flash[3] > 0.01:
            ov = pygame.Surface((self.w, self.h))
            ov.fill(self.flash[:3])
            ov.set_alpha(int(255 * clamp(self.flash[3], 0, 1) * 0.6))
            c.blit(ov, (0, 0))
        self._draw_attention(c)
        c.blit(self.vignette, (0, 0))
        if self.shake > 0.01:
            m = self.shake * 7
            dx, dy = random.uniform(-m, m), random.uniform(-m, m)
            surface.fill((10, 10, 12), (pos[0], pos[1], self.w, self.h))
            surface.blit(c, (pos[0] + int(dx), pos[1] + int(dy)))
        else:
            surface.blit(c, pos)

    def _hazard_anchor(self):
        k, s = self.kind, self.s
        if k in ("signal_red", "signal_green"):
            return self.P(-0.2, self.zh - s, 5.0)
        if k == "pedestrian":
            return self.P(self.ped_x, self.zh - s - 1, 0.9)
        if k == "car_ahead":
            return self.P(0, self.car_z - s, 0.7)
        if k == "school":
            return self.P(2.6, self.zh - s, 3.4)
        if k == "highway":
            return self.P(-1.5, self.zh - s, 5.5)
        if k == "clear":
            return self.P(2.6, self.zh - s, 2.4)
        if k == "tunnel":
            return self.P(0, self.exit_z - s, 3.4)
        return None

    def _draw_attention(self, c):
        """상황이 시작되는 순간 위험 요소 주변에 펄스 링을 잠깐 표시."""
        if self.phase != "go" or self.pt > 1.4:
            return
        a = self._hazard_anchor()
        if a is None or not (0 < a[0] < self.w and 0 < a[1] < self.h):
            return
        for i in range(2):
            t = (self.pt * 1.6 + i * 0.5) % 1.0
            r = int(14 + 46 * t)
            alpha = int(200 * (1 - t) * (1 - self.pt / 1.4))
            ring = pygame.Surface((2 * r + 6, 2 * r + 6), pygame.SRCALPHA)
            pygame.draw.circle(ring, (255, 255, 255, alpha), (r + 3, r + 3), r, 3)
            c.blit(ring, (a[0] - r - 3, a[1] - r - 3))

    # ── 월드 ──
    def _draw_world(self, c):
        w, h, hy = self.w, self.h, self.hy
        top, hor, haze, ground, night = self.sky
        in_tunnel = (self.kind == "tunnel" and self.s < self.exit_z - 3)

        sky = self._sky_surface(self.sky_name)
        c.blit(sky, (0, 0))
        self._draw_skyline(c)

        # 지면 / 도로
        c.fill(ground, (0, hy, w, h - hy))
        if in_tunnel:
            self._draw_tunnel(c)
            return

        far = 260.0
        self._quad(c, (-9.5, far, 0), (-9.5, NEAR, 0), (4.6, NEAR, 0), (4.6, far, 0),
                   mix((150, 150, 152), haze, 0.35))                   # 인도
        asphalt = (58, 60, 66) if not self.night else (36, 38, 46)
        if self.kind == "highway":
            asphalt = (66, 68, 72)
        # 도로면(줄무늬로 속도감)
        road_l, road_r = -5.25, 1.75
        self._quad(c, (road_l, far, 0), (road_l, NEAR, 0), (road_r, NEAR, 0), (road_r, far, 0),
                   mix(asphalt, haze, 0.25))
        seg = 7.0
        off = self.s % (2 * seg)
        z = -off
        while z < 90:
            za, zb = max(z, NEAR), z + seg
            if zb > NEAR:
                self._quad(c, (road_l, zb, 0), (road_l, za, 0), (road_r, za, 0), (road_r, zb, 0),
                           shade(asphalt, 1.07 if not self.night else 1.15))
            z += 2 * seg
        # 도로 위 표시
        self._draw_paint(c)

        white = (236, 236, 232)
        yellow = (240, 200, 60)
        self._strip(c, road_r - 0.15, 0.12, white, 0, 200)
        self._strip(c, road_l + 0.15, 0.12, white, 0, 200)
        self._dashes(c, -1.75, 0.13, white)

        c.blit(self.haze_surf, (0, hy - 6))

        # 물체 정렬 후 먼 것부터
        items = []
        L = self.L
        for b in self.bldgs:
            d = (b["z"] - self.s) % L
            if d + b["depth"] > NEAR and d < 190:
                items.append((d + b["depth"] * 0.5, lambda c=c, b=b, d=d: self._bldg(c, b, d)))
        for t in self.trees:
            d = (t["z"] - self.s) % L
            if NEAR < d < 150:
                items.append((d, lambda c=c, t=t, d=d: self._tree(c, t, d)))
        for lp in self.lamps:
            d = (lp["z"] - self.s) % L
            if NEAR < d < 150:
                items.append((d, lambda c=c, lp=lp, d=d: self._lamp(c, lp, d)))
        self._hazard_items(c, items)
        items.sort(key=lambda it: -it[0])
        for _, fn in items:
            fn()

        if self.kind == "signal_red" and self.violated and self.cross_t >= 0:
            self._cross_car(c)

    def _sky_surface(self, name):
        s = self._sky_cache.get(name)
        if s is None:
            top, hor = SKY[name][0], SKY[name][1]
            s = pygame.Surface((self.w, self.hy + 4))
            for y in range(self.hy + 4):
                t = (y / max(1, self.hy)) ** 1.3
                pygame.draw.line(s, mix(top, hor, t), (0, y), (self.w, y))
            # 태양 / 달
            rng = random.Random(7)
            if not SKY[name][4]:
                glow = self._glow((255, 235, 190), 70)
                gx, gy = int(self.w * 0.74), int(self.hy * 0.42)
                s.blit(glow, (gx - 70, gy - 70), special_flags=pygame.BLEND_RGB_ADD)
                pygame.draw.circle(s, (255, 248, 225), (gx, gy), 13)
                for _ in range(5):                      # 구름
                    cx, cy = rng.randint(0, self.w), rng.randint(14, self.hy - 40)
                    for k in range(5):
                        pygame.draw.ellipse(
                            s, mix(hor, (255, 255, 255), 0.7),
                            (cx + k * 18, cy + rng.randint(-4, 4), rng.randint(40, 70), rng.randint(12, 20)))
            else:
                for _ in range(60):
                    pygame.draw.circle(s, (230, 230, 255),
                                       (rng.randint(0, self.w), rng.randint(0, self.hy - 30)), 1)
                pygame.draw.circle(s, (238, 238, 220), (int(self.w * 0.8), 40), 14)
            self._sky_cache[name] = s
        return s

    def _draw_skyline(self, c):
        key = ("sk", self.sky_name)
        s = self._sky_cache.get(key)
        if s is None:
            s = pygame.Surface((self.w, 80), pygame.SRCALPHA)
            rng = random.Random(zlib.crc32(self.sky_name.encode()))
            hor = self.sky[1]
            for layer, (col_k, hmax) in enumerate(((0.80, 56), (0.62, 40))):
                col = mix(self.sky[0], hor, 0.35 + layer * 0.15)
                col = shade(col, col_k if not self.night else 0.6)
                x = -10
                while x < self.w:
                    bw = rng.randint(18, 44)
                    bh = rng.randint(12, hmax)
                    pygame.draw.rect(s, col, (x, 80 - bh, bw, bh))
                    x += bw + rng.randint(0, 6)
            self._sky_cache[key] = s
        if self.kind in ("signal_red", "signal_green", "pedestrian", "car_ahead", "school", "highway"):
            c.blit(s, (0, self.hy - 76))
        else:   # 한적한 도로: 먼 산
            hill = self._sky_cache.get(("hill", self.sky_name))
            if hill is None:
                hill = pygame.Surface((self.w, 60), pygame.SRCALPHA)
                col = mix(self.sky[3], self.sky[1], 0.5)
                pts = [(0, 60)] + [(x, 60 - 22 - 16 * math.sin(x / 70.0) - 8 * math.sin(x / 23.0))
                                   for x in range(0, self.w + 10, 10)] + [(self.w, 60)]
                pygame.draw.polygon(hill, col, pts)
                self._sky_cache[("hill", self.sky_name)] = hill
            c.blit(hill, (0, self.hy - 56))

    # ── 기본 도형 ──
    def _quad(self, c, a, b, d_, e, color):
        """월드 좌표 (x, d, y) 4점 사각형."""
        pts = [self.P(p[0], p[1], p[2]) for p in (a, b, d_, e)]
        pygame.draw.polygon(c, color, pts)

    def _strip(self, c, x, wd, color, z0, z1):
        z0 = max(z0, NEAR)
        self._quad(c, (x - wd / 2, z1, 0), (x - wd / 2, z0, 0),
                   (x + wd / 2, z0, 0), (x + wd / 2, z1, 0), color)

    def _dashes(self, c, x, wd, color):
        period, ln = 9.0, 4.0
        off = self.s % period
        z = -off
        while z < 120:
            za, zb = max(z, NEAR), z + ln
            if zb > NEAR:
                self._quad(c, (x - wd / 2, zb, 0), (x - wd / 2, za, 0),
                           (x + wd / 2, za, 0), (x + wd / 2, zb, 0), color)
            z += period

    def _paint(self, c, x0, x1, z0, z1, color):
        d0, d1 = z0 - self.s, z1 - self.s
        if d1 <= NEAR or d0 > 200:
            return
        d0 = max(d0, NEAR)
        self._quad(c, (x0, d1, 0), (x0, d0, 0), (x1, d0, 0), (x1, d1, 0), color)

    def _glow(self, color, r):
        key = (color, r)
        g = self._glow_cache.get(key)
        if g is None:
            g = pygame.Surface((2 * r, 2 * r))
            g.fill((0, 0, 0))
            for i in range(r, 0, -1):
                t = (1 - i / r) ** 2.2
                pygame.draw.circle(g, (int(color[0] * t), int(color[1] * t), int(color[2] * t)),
                                   (r, r), i)
            self._glow_cache[key] = g
        return g

    def _bloom(self, c, x, y, color, radius):
        r = int(clamp(radius, 3, 90))
        g = self._glow(color, 48)
        if r != 48:
            g = pygame.transform.smoothscale(g, (2 * r, 2 * r))
        c.blit(g, (x - r, y - r), special_flags=pygame.BLEND_RGB_ADD)

    def _fog(self, color, d):
        d = max(d, 0.0)
        return mix(color, self.haze, clamp((d / 190.0) ** 0.85, 0, 0.9))

    # ── 도로변 물체 ──
    def _bldg(self, c, b, d):
        z0, z1 = max(d, NEAR), d + b["depth"]
        xa = b["off"]
        xb = xa + b["side"] * b["w"]
        H = b["h"]
        base = shade(b["hue"], b["tone"] * (0.55 if self.night else 1.0))
        base = self._fog(base, d)
        side = shade(base, 0.82)
        self._quad(c, (xa, d, 0), (xb, d, 0), (xb, d, H), (xa, d, H), shade(base, 0.92)) if d > NEAR else None
        self._quad(c, (xa, z1, 0), (xa, z0, 0), (xa, z0, H), (xa, z1, H), side)
        floors = int(H // 3.2)
        for f in range(floors):
            y0, y1 = 1.0 + f * 3.2, 2.5 + f * 3.2
            lit = self.night and ((f * 7 + int(b["z"])) % 3 != 0)
            col = (250, 214, 130) if lit else mix((70, 90, 112), self.haze, clamp(d / 190, 0, 0.8))
            if d < 90:
                for wi in range(3):
                    za = z0 + (z1 - z0) * (0.06 + wi * 0.32)
                    zb = z0 + (z1 - z0) * (0.06 + wi * 0.32 + 0.24)
                    if zb > za:
                        self._quad(c, (xa, zb, y0), (xa, za, y0), (xa, za, y1), (xa, zb, y1), col)
            else:
                self._quad(c, (xa, z1, y0), (xa, z0, y0), (xa, z0, y1), (xa, z1, y1), col)
        self._quad(c, (xa, z1, H), (xa, z0, H), (xa, z0, H + 0.4), (xa, z1, H + 0.4), shade(side, 0.8))

    def _tree(self, c, t, d):
        x = t["off"]
        x0, y0 = self.P(x, d, 0)
        k = FOCAL / d
        trunk = self._fog((86, 62, 44), d)
        crown = self._fog(shade((52, 112, 58), t["g"] * (0.55 if self.night else 1.0)), d)
        hi = self._fog(shade((82, 150, 76), t["g"] * (0.5 if self.night else 1.0)), d)
        th = t["h"]
        pygame.draw.line(c, trunk, (x0, y0), (x0, y0 - th * 0.55 * k), max(1, int(0.22 * k)))
        r = th * 0.34 * k
        cy = y0 - th * 0.72 * k
        pygame.draw.circle(c, crown, (x0, cy), r)
        pygame.draw.circle(c, crown, (x0 - r * 0.7, cy + r * 0.3), r * 0.75)
        pygame.draw.circle(c, crown, (x0 + r * 0.7, cy + r * 0.3), r * 0.75)
        pygame.draw.circle(c, hi, (x0 - r * 0.25, cy - r * 0.3), r * 0.55)

    def _lamp(self, c, lp, d):
        side = lp["side"]
        x = 2.4 if side > 0 else -5.8
        px, py = self.P(x, d, 0)
        tx, ty = self.P(x, d, 7.0)
        k = FOCAL / d
        col = self._fog((70, 74, 82), d)
        pygame.draw.line(c, col, (px, py), (tx, ty), max(1, int(0.14 * k)))
        ax, ay = self.P(x - side * 1.8, d, 7.0)
        pygame.draw.line(c, col, (tx, ty), (ax, ay), max(1, int(0.1 * k)))
        if self.night or self.sky_name == "dusk":
            self._bloom(c, int(ax), int(ay), (255, 214, 140), 6 * k * 0.9 + 6)
            pygame.draw.circle(c, (255, 244, 210), (int(ax), int(ay)), max(2, int(0.2 * k)))
        else:
            pygame.draw.circle(c, (220, 220, 214), (int(ax), int(ay)), max(2, int(0.18 * k)))

    # ── 도로 위 표시 ──
    def _draw_paint(self, c):
        k = self.kind
        white = (236, 236, 232)
        if k == "signal_red" or k == "signal_green":
            z_line = self.zh - 9.0
            self._paint(c, -1.65, 1.65, z_line - 0.25, z_line + 0.25, white)       # 정지선
            for xx in [x * 0.9 - 4.8 for x in range(0, 8)]:                         # 횡단보도
                self._paint(c, xx, xx + 0.5, self.zh - 8.0, self.zh - 3.5, white)
        elif k == "pedestrian":
            for xx in [x * 0.9 - 4.8 for x in range(0, 8)]:
                self._paint(c, xx, xx + 0.5, self.zh - 4.0, self.zh, white)
            self._paint(c, -1.65, 1.65, self.zh - 5.6, self.zh - 5.1, white)
        elif k == "school":
            red = (150, 66, 58) if not self.night else (100, 46, 44)
            self._paint(c, -5.25, 1.75, self.zh, self.zh + 140, red)
            self._paint(c, -1.65, 1.65, self.zh + 6, self.zh + 7.2, (240, 210, 70))   # 과속방지턱 느낌
            self._paint(c, -1.65, 1.65, self.zh + 9, self.zh + 10.2, (240, 210, 70))
        elif k == "clear":
            pass

    # ── 위험 요소 ──
    def _hazard_items(self, c, items):
        k = self.kind
        if k in ("signal_red", "signal_green"):
            d = self.zh - self.s
            if d > 5.0:
                items.append((d, lambda: self._signal(c, d)))
            if k == "signal_green" and self.phase in ("ready",):
                # 교차로를 가로지르는 차량
                for i in range(2):
                    xx = ((self.t * 9.0 + i * 15.0) % 30.0) - 15.0
                    dd = self.zh - 5.5 - self.s
                    items.append((dd, lambda xx=xx, dd=dd, i=i: self._side_car(c, xx, dd, (190, 60, 56) if i else (230, 230, 235))))
        elif k == "pedestrian":
            d = self.zh - self.s
            if d - 1 > 0.8:
                items.append((d - 1, lambda: self._pedestrian(c, d - 1)))
            if d > 0.8:
                items.append((d, lambda: self._ped_sign(c, d)))
        elif k == "car_ahead":
            d = self.car_z - self.s
            if d > 0.8:
                items.append((d, lambda: self._car_rear(c, 0.0, d, (180, 188, 198), self.car_brake)))
            items.append((d + 30, lambda: self._car_rear(c, -3.5, d + 30, (200, 60, 54), False)))
        elif k == "school":
            d = self.zh - self.s
            if d > 4.0:
                items.append((d, lambda: self._school_sign(c, d)))
                items.append((d + 3, lambda: self._kids(c, d + 3)))
        elif k == "highway":
            d = self.zh - self.s
            if d > 6:
                items.append((d, lambda: self._highway_sign(c, d)))
            for car in self.passing:
                dd = car["z"] - self.s
                if dd > 1.2:
                    items.append((dd, lambda car=car, dd=dd: self._car_rear(c, car["x"], dd, car["color"], False)))
        elif k == "clear":
            d = self.zh - self.s
            if d > 4.0:
                items.append((d, lambda: self._speed_sign(c, d, 80)))

    def _signal(self, c, d):
        k = FOCAL / d * BOOST
        pole_x = 2.6
        px, py = self.P(pole_x, d, 0)
        tx, ty = self.P(pole_x, d, 6.2)
        gray = self._fog((84, 88, 96), d)
        pygame.draw.line(c, gray, (px, py), (tx, ty), max(2, int(0.26 * k)))
        hx, hy_ = self.P(-0.2, d, 6.2)
        pygame.draw.line(c, gray, (tx, ty), (hx, hy_), max(2, int(0.2 * k)))
        # 신호등 하우징 (세로형, 가시성을 위해 다소 크게)
        wdt, hgt = 1.5 * k, 4.4 * k
        rect = pygame.Rect(0, 0, wdt, hgt)
        rect.midtop = (hx, hy_ - 0.2 * k)
        pygame.draw.rect(c, (24, 26, 30), rect, border_radius=max(2, int(wdt * 0.18)))
        pygame.draw.rect(c, (60, 64, 72), rect, 1, border_radius=max(2, int(wdt * 0.18)))
        r = 0.48 * k
        lamps = (("red", (240, 56, 48), 0.75), ("yellow", (250, 190, 40), 2.2), ("green", (60, 220, 110), 3.65))
        for name, col, yy in lamps:
            on = (self.light == name)
            cy = rect.top + yy * k
            pygame.draw.circle(c, col if on else shade(col, 0.16), (rect.centerx, cy), max(2, r))
            if on:
                self._bloom(c, int(rect.centerx), int(cy), col, r * 5.5)

    def _side_car(self, c, x, d, color):
        """교차로를 가로지르는 옆모습 차량 (x: 도로 가로 위치)."""
        k = FOCAL / d
        gx, gy = self.P(x, d, 0)
        w, h = 4.4 * k, 1.35 * k
        body = pygame.Rect(0, 0, w, h * 0.62)
        body.midbottom = (gx, gy - 0.18 * k)
        pygame.draw.ellipse(c, (20, 20, 24), (gx - w / 2, gy - 0.25 * k, w, 0.4 * k))
        pygame.draw.rect(c, color, body, border_radius=int(0.2 * k))
        cab = [(gx - w * 0.28, body.top), (gx - w * 0.18, body.top - h * 0.34),
               (gx + w * 0.2, body.top - h * 0.34), (gx + w * 0.3, body.top)]
        pygame.draw.polygon(c, color, cab)
        pygame.draw.polygon(c, (40, 56, 72), [(a, b + 0.04 * k) for a, b in
                                              [(gx - w * 0.25, body.top), (gx - w * 0.16, body.top - h * 0.3),
                                               (gx + w * 0.17, body.top - h * 0.3), (gx + w * 0.26, body.top)]])
        for wx in (-0.3, 0.3):
            pygame.draw.circle(c, (18, 18, 20), (gx + wx * w, gy - 0.22 * k), 0.26 * k)

    def _car_rear(self, c, x, d, color, brake_on):
        """뒤에서 본 승용차."""
        if d < 0.8:
            return
        k = FOCAL / d
        gx, gy = self.P(x, d, 0)
        W, H = 1.85 * k, 1.5 * k
        fog = lambda col: self._fog(col, d)
        pygame.draw.ellipse(c, (14, 14, 18), (gx - W * 0.58, gy - 0.12 * k, W * 1.16, 0.3 * k))
        for sx in (-0.78, 0.78):
            pygame.draw.rect(c, (16, 16, 18), (gx + sx * W / 2 - 0.12 * k, gy - 0.4 * k, 0.24 * k, 0.4 * k))
        body = pygame.Rect(0, 0, W, H * 0.46)
        body.midbottom = (gx, gy - 0.3 * k)
        col = fog(color)
        pygame.draw.rect(c, col, body, border_radius=max(2, int(0.12 * k)))
        cabin = [(body.left + W * 0.08, body.top + 1), (body.left + W * 0.2, body.top - H * 0.38),
                 (body.right - W * 0.2, body.top - H * 0.38), (body.right - W * 0.08, body.top + 1)]
        pygame.draw.polygon(c, shade(col, 0.92), cabin)
        glass = [(a, b + 0.03 * k) for a, b in
                 [(body.left + W * 0.14, body.top), (body.left + W * 0.23, body.top - H * 0.32),
                  (body.right - W * 0.23, body.top - H * 0.32), (body.right - W * 0.14, body.top)]]
        pygame.draw.polygon(c, fog((36, 48, 62)), glass)
        pygame.draw.rect(c, shade(col, 0.6), (body.left, body.bottom - H * 0.12, W, H * 0.12), border_radius=2)
        pygame.draw.rect(c, fog((236, 236, 226)), (gx - 0.28 * k, body.centery - 0.04 * k, 0.56 * k, 0.17 * k))
        lw, lh = 0.42 * k, 0.17 * k
        for sx in (-1, 1):
            rect = pygame.Rect(0, 0, lw, lh)
            rect.center = (gx + sx * (W / 2 - lw / 2 - 0.06 * k), body.top + H * 0.1)
            pygame.draw.rect(c, (255, 40, 30) if brake_on else (120, 24, 24), rect, border_radius=2)
            if brake_on:
                self._bloom(c, rect.centerx, rect.centery, (255, 40, 30), 0.95 * k + 6)
        if brake_on:     # 3번째 제동등
            pygame.draw.rect(c, (255, 60, 40), (gx - 0.28 * k, body.top - H * 0.34, 0.56 * k, 0.07 * k))

    def _pedestrian(self, c, d):
        if d < 0.8:
            return
        k = FOCAL / d * BOOST
        x = self.ped_x
        gx, gy = self.P(x, d, 0)
        t = self.t * 9.0
        moving = abs(self.ped_x) > 0.05 and not self.crashed
        sw = math.sin(t) * 0.35 if moving else 0.0
        jacket = (230, 120, 40)
        pygame.draw.ellipse(c, (0, 0, 0, 80) if False else (22, 22, 26), (gx - 0.4 * k, gy - 0.06 * k, 0.8 * k, 0.16 * k))
        pygame.draw.line(c, (40, 52, 90), (gx, gy - 0.9 * k), (gx + sw * k, gy), max(2, int(0.14 * k)))
        pygame.draw.line(c, (40, 52, 90), (gx, gy - 0.9 * k), (gx - sw * k, gy), max(2, int(0.14 * k)))
        pygame.draw.rect(c, jacket, (gx - 0.22 * k, gy - 1.5 * k, 0.44 * k, 0.65 * k), border_radius=int(0.08 * k))
        pygame.draw.line(c, jacket, (gx - 0.2 * k, gy - 1.4 * k), (gx - 0.2 * k - sw * 0.8 * k, gy - 0.95 * k), max(2, int(0.1 * k)))
        pygame.draw.line(c, jacket, (gx + 0.2 * k, gy - 1.4 * k), (gx + 0.2 * k + sw * 0.8 * k, gy - 0.95 * k), max(2, int(0.1 * k)))
        pygame.draw.circle(c, (240, 200, 160), (gx, gy - 1.68 * k), 0.14 * k)
        pygame.draw.circle(c, (40, 30, 24), (gx, gy - 1.73 * k), 0.14 * k, 0, True, True)

    def _ped_sign(self, c, d):
        k = FOCAL / d * BOOST
        px, py = self.P(2.6, d, 0)
        tx, ty = self.P(2.6, d, 2.6)
        pygame.draw.line(c, self._fog((90, 94, 100), d), (px, py), (tx, ty), max(2, int(0.1 * k)))
        pts = [(tx, ty - 0.9 * k), (tx - 0.8 * k, ty), (tx, ty + 0.8 * k), (tx + 0.8 * k, ty)]
        pygame.draw.polygon(c, (40, 110, 200), pts)
        pygame.draw.polygon(c, (255, 255, 255), pts, max(1, int(0.06 * k)))
        pygame.draw.circle(c, (255, 255, 255), (tx, ty - 0.28 * k), 0.1 * k)
        pygame.draw.line(c, (255, 255, 255), (tx, ty - 0.18 * k), (tx, ty + 0.2 * k), max(1, int(0.1 * k)))
        # 깜빡이는 황색 경고등
        if self.phase != "ready" and int(self.t * 3) % 2 == 0:
            self._bloom(c, int(tx), int(ty - 1.2 * k), (255, 200, 60), 0.9 * k + 6)
        pygame.draw.circle(c, (255, 200, 60), (tx, ty - 1.2 * k), max(2, 0.14 * k))

    def _school_sign(self, c, d):
        k = FOCAL / d * BOOST
        x = 2.6
        px, py = self.P(x, d, 0)
        tx, ty = self.P(x, d, 3.6)
        pygame.draw.line(c, self._fog((96, 100, 106), d), (px, py), (tx, ty), max(2, int(0.12 * k)))
        board = pygame.Rect(0, 0, 2.4 * k, 1.7 * k)
        board.center = (tx, ty - 0.2 * k)
        pygame.draw.rect(c, (250, 210, 40), board, border_radius=int(0.1 * k))
        pygame.draw.rect(c, (40, 40, 44), board, max(1, int(0.06 * k)), border_radius=int(0.1 * k))
        pygame.draw.circle(c, (30, 30, 34), (board.centerx - 0.45 * k, board.centery - 0.2 * k), 0.17 * k)
        pygame.draw.rect(c, (30, 30, 34), (board.centerx - 0.6 * k, board.centery - 0.02 * k, 0.3 * k, 0.55 * k))
        pygame.draw.circle(c, (30, 30, 34), (board.centerx + 0.1 * k, board.centery - 0.1 * k), 0.14 * k)
        pygame.draw.rect(c, (30, 30, 34), (board.centerx, board.centery + 0.05 * k, 0.24 * k, 0.45 * k))
        cy = ty + 1.35 * k
        pygame.draw.circle(c, (255, 255, 255), (tx, cy), 0.75 * k)
        pygame.draw.circle(c, (216, 40, 40), (tx, cy), 0.75 * k, max(2, int(0.14 * k)))
        if k > 12:
            txt = self.f_sign.render("30", True, (20, 20, 20))
            sc = clamp(0.8 * k / 30.0, 0.3, 4)
            txt = pygame.transform.smoothscale(txt, (int(txt.get_width() * sc), int(txt.get_height() * sc)))
            c.blit(txt, txt.get_rect(center=(tx, cy)))

    def _kids(self, c, d):
        k = FOCAL / d * BOOST
        cols = ((70, 160, 230), (240, 90, 100), (250, 200, 60))
        for i, col in enumerate(cols):
            x = 3.2 + i * 0.55
            gx, gy = self.P(x, d + i * 0.4, 0)
            bob = abs(math.sin(self.t * 4 + i)) * 0.06
            pygame.draw.rect(c, (36, 46, 84), (gx - 0.1 * k, gy - 0.5 * k, 0.2 * k, 0.5 * k))
            pygame.draw.rect(c, col, (gx - 0.2 * k, gy - (1.0 + bob) * k, 0.4 * k, 0.55 * k), border_radius=int(0.06 * k))
            pygame.draw.circle(c, (240, 200, 160), (gx, gy - (1.15 + bob) * k), 0.14 * k)
            pygame.draw.rect(c, (60, 60, 150), (gx + 0.12 * k, gy - (0.95 + bob) * k, 0.18 * k, 0.4 * k))

    def _highway_sign(self, c, d):
        k = FOCAL / d * BOOST
        for x in (-5.6, 2.6):
            px, py = self.P(x, d, 0)
            tx, ty = self.P(x, d, 6.4)
            pygame.draw.line(c, self._fog((96, 100, 106), d), (px, py), (tx, ty), max(2, int(0.2 * k)))
        l, t_ = self.P(-5.9, d, 6.5)
        r_, b = self.P(3.0, d, 4.7)
        rect = pygame.Rect(l, t_, r_ - l, b - t_)
        pygame.draw.rect(c, (24, 96, 52), rect, border_radius=int(0.1 * k))
        pygame.draw.rect(c, (240, 240, 240), rect, max(1, int(0.08 * k)), border_radius=int(0.1 * k))
        if k > 8:
            txt = self.f_md.render("고속도로 본선 합류", True, (255, 255, 255))
            sc = clamp(rect.w / (txt.get_width() * 1.25), 0.2, 3)
            txt = pygame.transform.smoothscale(txt, (max(1, int(txt.get_width() * sc)), max(1, int(txt.get_height() * sc))))
            c.blit(txt, txt.get_rect(center=rect.center))

    def _speed_sign(self, c, d, limit):
        k = FOCAL / d * BOOST
        px, py = self.P(2.6, d, 0)
        tx, ty = self.P(2.6, d, 3.0)
        pygame.draw.line(c, self._fog((96, 100, 106), d), (px, py), (tx, ty), max(2, int(0.1 * k)))
        pygame.draw.circle(c, (255, 255, 255), (tx, ty - 0.6 * k), 0.8 * k)
        pygame.draw.circle(c, (216, 40, 40), (tx, ty - 0.6 * k), 0.8 * k, max(2, int(0.15 * k)))
        if k > 10:
            txt = self.f_sign.render(str(limit), True, (20, 20, 20))
            sc = clamp(0.9 * k / 30.0, 0.3, 4)
            txt = pygame.transform.smoothscale(txt, (max(1, int(txt.get_width() * sc)), max(1, int(txt.get_height() * sc))))
            c.blit(txt, txt.get_rect(center=(tx, ty - 0.6 * k)))

    def _cross_car(self, c):
        d = self.zh - 5.5 - self.s
        if d > 1:
            self._side_car(c, self.cross_x, d, (238, 238, 242))

    # ── 터널 ──
    def _draw_tunnel(self, c):
        w, h, hy = self.w, self.h, self.hy
        c.fill((16, 16, 20))
        d_exit = self.exit_z - self.s
        # 벽 / 천장 / 바닥
        wall = (44, 46, 50)
        far = 160.0
        self._quad(c, (-7.0, far, 0), (-7.0, NEAR, 0), (7.0, NEAR, 0), (7.0, far, 0), (52, 52, 56))
        self._quad(c, (-7.0, far, 0), (-7.0, NEAR, 0), (-7.0, NEAR, 7.5), (-7.0, far, 7.5), wall)
        self._quad(c, (7.0, far, 0), (7.0, NEAR, 0), (7.0, NEAR, 7.5), (7.0, far, 7.5), wall)
        self._quad(c, (-7.0, far, 7.5), (-7.0, NEAR, 7.5), (7.0, NEAR, 7.5), (7.0, far, 7.5), (30, 30, 34))
        self._strip(c, 1.6, 0.12, (236, 236, 232), 0, 160)
        self._strip(c, -5.1, 0.12, (236, 236, 232), 0, 160)
        self._dashes(c, -1.75, 0.13, (236, 236, 232))
        # 벽 조명 (스크롤)
        off = self.s % 10.0
        z = -off
        while z < 140:
            d = max(z + 10, NEAR)
            if z + 10 > NEAR:
                for x, col in ((-6.9, (255, 190, 90)), (6.9, (255, 190, 90))):
                    a = self.P(x, d, 4.4); b = self.P(x, d, 4.9)
                    pygame.draw.line(c, col, a, b, max(2, int(0.5 * FOCAL / d)))
                    self._bloom(c, int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2), (255, 160, 60), 0.9 * FOCAL / d + 5)
                ca = self.P(-0.6, d, 7.45); cb = self.P(0.6, d, 7.45)
                pygame.draw.line(c, (255, 240, 200), ca, cb, max(2, int(0.4 * FOCAL / d)))
            z += 10
        # 출구 (점점 커지고 밝아짐)
        ex, ey = self.P(0.0, d_exit, 3.4)
        rx = 8.0 * FOCAL / max(d_exit, 1.0)
        ry = 5.6 * FOCAL / max(d_exit, 1.0)
        r = int(clamp(max(rx, ry), 6, 900))
        spr = pygame.Surface((int(2 * clamp(rx, 4, 700)), int(2 * clamp(ry, 4, 500))))
        spr.fill((235, 245, 255))
        mask = pygame.Surface(spr.get_size(), pygame.SRCALPHA)
        pygame.draw.ellipse(mask, (255, 255, 255, 255), mask.get_rect())
        spr = spr.convert_alpha()
        spr.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        c.blit(spr, spr.get_rect(center=(ex, ey)))
        self._bloom(c, int(ex), int(ey), (180, 200, 230), r * 1.6 + 20)
        # 앞차 실루엣
        if d_exit > 6:
            self._car_rear(c, -3.5, d_exit * 0.55, (70, 80, 110), False)

    # ── 앞유리 프레임 / 계기판 / 룸미러 ──
    def _build_overlays(self):
        w, h = self.w, self.h
        cx = w / 2
        # 비네팅
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - cx) / (w * 0.62)) ** 2 + ((yy - h * 0.48) / (h * 0.7)) ** 2)
        alpha = np.clip((r - 0.62) / 0.55, 0, 1) ** 1.4 * 150
        v = pygame.Surface((w, h), pygame.SRCALPHA)
        v.fill((0, 0, 0, 0))
        pygame.surfarray.pixels_alpha(v)[:] = alpha.T.astype(np.uint8)
        self.vignette = v

        # 안개(지평선) 그라데이션
        hz = pygame.Surface((w, 90), pygame.SRCALPHA)
        self.haze_surf = hz     # reset 에서 색을 채움 (아래 _refresh_haze)

        # 앞유리 프레임 (A필러 + 지붕 + 대시보드 + 핸들)
        f = pygame.Surface((w, h), pygame.SRCALPHA)
        # 지붕/선바이저
        for y in range(0, 30):
            pygame.draw.line(f, (14, 15, 18, int(255 - y * 8)), (0, y), (w, y))
        # A 필러
        pygame.draw.polygon(f, (18, 19, 22, 255), [(0, 0), (66, 0), (24, h * 0.48), (0, h * 0.66)])
        pygame.draw.polygon(f, (18, 19, 22, 255), [(w, 0), (w - 66, 0), (w - 24, h * 0.48), (w, h * 0.66)])
        pygame.draw.line(f, (52, 54, 60, 255), (66, 0), (24, h * 0.48), 2)
        pygame.draw.line(f, (52, 54, 60, 255), (w - 66, 0), (w - 24, h * 0.48), 2)
        # 대시보드
        top_c, top_e = h - 112, h - 66
        pts = [(0, h), (0, top_e)]
        for x in range(0, w + 1, 8):
            t = (x - cx) / cx
            pts.append((x, top_c + (top_e - top_c) * (t * t)))
        pts += [(w, top_e), (w, h)]
        pygame.draw.polygon(f, (20, 22, 26, 255), pts)
        for i in range(0, 14):
            pygame.draw.lines(f, (34 - i, 36 - i, 42 - i, 255), False,
                              [(p[0], p[1] + i * 2) for p in pts[2:-2]], 2)
        pygame.draw.lines(f, (78, 82, 92, 255), False, pts[2:-2], 2)
        # 핸들
        wheel_c = (int(cx), h + 98)
        pygame.draw.circle(f, (14, 14, 17, 255), wheel_c, 170, 26)
        pygame.draw.circle(f, (54, 56, 62, 255), wheel_c, 168, 3)
        pygame.draw.circle(f, (6, 6, 8, 255), wheel_c, 144, 2)
        # 계기판 후드
        cl = pygame.Rect(0, 0, 300, 50)
        cl.center = (int(cx), h - 74)
        pygame.draw.rect(f, (10, 11, 14, 255), cl, border_radius=14)
        pygame.draw.rect(f, (44, 46, 54, 255), cl, 2, border_radius=14)
        self.cluster_rect = cl
        # 핸들 위쪽 호는 계기판 앞에 오도록 다시 그림
        arc = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.circle(arc, (14, 14, 17, 255), wheel_c, 170, 26)
        pygame.draw.circle(arc, (54, 56, 62, 255), wheel_c, 168, 3)
        f.blit(arc, (0, 0))
        self.frame = f

    def _refresh_haze(self):
        hz = self.haze_surf
        hz.fill((0, 0, 0, 0))
        for y in range(90):
            t = 1 - abs(y - 6) / 84.0 if y > 6 else y / 6.0
            a = int(clamp(t, 0, 1) ** 1.6 * 210)
            pygame.draw.line(hz, (*self.haze, a), (0, y), (self.w, y))

    def _draw_frame(self, c):
        w, h = self.w, self.h
        c.blit(self.frame, (0, 0))
        self._draw_cluster(c)
        self._draw_mirror(c)

    def _draw_cluster(self, c):
        cl = self.cluster_rect
        v = self.speed_kmh
        # 속도계 (왼쪽 게이지)
        gx, gy, R = cl.left + 52, cl.centery + 2, 20
        pygame.draw.circle(c, (22, 24, 30), (gx, gy), R)
        pygame.draw.circle(c, (70, 74, 86), (gx, gy), R, 1)
        for i in range(0, 11):
            a = math.radians(210 - i * 24)
            p1 = (gx + math.cos(a) * (R - 3), gy - math.sin(a) * (R - 3))
            p2 = (gx + math.cos(a) * (R - 1), gy - math.sin(a) * (R - 1))
            pygame.draw.line(c, (170, 176, 190), p1, p2, 1)
        ang = math.radians(210 - clamp(v / 140.0, 0, 1) * 240)
        pygame.draw.line(c, (255, 90, 70), (gx, gy),
                         (gx + math.cos(ang) * (R - 4), gy - math.sin(ang) * (R - 4)), 2)
        pygame.draw.circle(c, (200, 200, 210), (gx, gy), 2)
        # 디지털 속도
        txt = self.f_lg.render(f"{int(round(v)):d}", True, (150, 240, 255))
        c.blit(txt, txt.get_rect(center=(cl.centerx, cl.centery - 4)))
        unit = self.f_sm.render("km/h", True, (110, 160, 175))
        c.blit(unit, unit.get_rect(center=(cl.centerx, cl.centery + 15)))
        # 오른쪽: 기어 / 브레이크등 표시
        d = self.f_md.render("D", True, (255, 255, 255))
        c.blit(d, d.get_rect(center=(cl.right - 70, cl.centery - 6)))
        braking = (self.phase != "ready" and self.v > 0.2 and self._is_braking())
        pygame.draw.circle(c, (255, 60, 50) if braking else (60, 26, 26), (cl.right - 40, cl.centery - 6), 6)
        pygame.draw.circle(c, (120, 220, 140), (cl.right - 40, cl.centery + 12), 5)

    def _is_braking(self):
        return self._brake_flag

    _brake_flag = False

    def _draw_mirror(self, c):
        w = self.w
        r = pygame.Rect(0, 0, 150, 34)
        r.midtop = (w // 2, 6)
        pygame.draw.rect(c, (12, 12, 14), r.inflate(8, 8), border_radius=10)
        inner = pygame.Surface(r.size)
        top, hor = self.sky[0], self.sky[1]
        for y in range(r.h):
            pygame.draw.line(inner, mix(top, hor, y / r.h), (0, y), (r.w, y))
        pygame.draw.polygon(inner, (60, 62, 68), [(r.w * 0.42, r.h * 0.45), (r.w * 0.58, r.h * 0.45), (r.w, r.h), (0, r.h)])
        pygame.draw.rect(inner, shade(self.sky[3], 0.8), (0, r.h * 0.45, r.w * 0.2, r.h))
        pygame.draw.rect(inner, shade(self.sky[3], 0.8), (r.w * 0.8, r.h * 0.45, r.w * 0.2, r.h))
        if self.rear > 0.02:
            k = 10 + 62 * self.rear
            cx_, cy_ = r.w / 2, r.h * 0.55 + 6 * self.rear
            body = pygame.Rect(0, 0, k, k * 0.5)
            body.center = (cx_, cy_ + 4)
            pygame.draw.rect(inner, (210, 214, 224), body, border_radius=3)
            on = int(self.t * 8) % 2 == 0
            for sx in (-1, 1):
                col = (255, 255, 230) if on else (200, 200, 170)
                pygame.draw.circle(inner, col, (body.centerx + sx * k * 0.34, body.centery), max(2, k * 0.09))
                if on:
                    g = self._glow((255, 255, 220), 24)
                    inner.blit(g, (body.centerx + sx * k * 0.34 - 24, body.centery - 24),
                               special_flags=pygame.BLEND_RGB_ADD)
        c.blit(inner, r)
        pygame.draw.rect(c, (60, 62, 70), r, 1, border_radius=3)

    # 외부에서 페달 입력을 알려줌 (브레이크등 표시용)
    def set_pedal(self, pedal):
        self._brake_flag = (pedal == "brake") or (
            self.outcome == "correct" and self.action == "brake" and self.v > 0.2)

