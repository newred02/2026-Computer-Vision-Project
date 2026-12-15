"""
sfx.py - 효과음 (파일 없이 numpy 로 합성)

  ok / buzz / go / tick / beep / horn / crash / screech / shutter
  오디오 장치가 없거나 초기화에 실패하면 조용히 비활성화됩니다.
"""

import numpy as np
import pygame


class Sfx:
    def __init__(self, enabled: bool = True, volume: float = 0.6):
        self.ok = False
        self.sounds = {}
        self.volume = volume
        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(22050, -16, 1, 512)
            self.sr, _, self.ch = pygame.mixer.get_init()
            self._build()
            self.ok = True
        except Exception as e:          # 오디오 장치 없음 등
            print(f"[Sfx] 소리를 사용할 수 없습니다: {e}")

    # ── 합성 도구 ──
    def _t(self, dur):
        return np.linspace(0, dur, int(self.sr * dur), endpoint=False)

    @staticmethod
    def _env(n, attack=0.01, release=0.2, sr=22050):
        e = np.ones(n)
        a = max(1, int(attack * sr)); r = max(1, int(release * sr))
        e[:a] = np.linspace(0, 1, a)
        e[-r:] = np.minimum(e[-r:], np.linspace(1, 0, r))
        return e

    def _tone(self, f, dur, vol=0.5, wave="sin", decay=None):
        t = self._t(dur)
        if wave == "sin":
            y = np.sin(2 * np.pi * f * t)
        elif wave == "square":
            y = np.sign(np.sin(2 * np.pi * f * t))
        else:                                        # saw
            y = 2 * ((f * t) % 1.0) - 1
        y = y * self._env(len(t), 0.005, min(0.15, dur / 2), self.sr)
        if decay:
            y = y * np.exp(-t * decay)
        return y * vol

    def _noise(self, dur, vol=0.5, lp=0.15):
        n = np.random.default_rng(1).normal(0, 1, int(self.sr * dur))
        k = max(1, int(1 / lp))
        n = np.convolve(n, np.ones(k) / k, mode="same")
        return n / (np.max(np.abs(n)) + 1e-9) * vol

    def _make(self, y):
        y = np.clip(y, -1, 1)
        a = (y * 32767 * self.volume).astype(np.int16)
        if self.ch == 2:
            a = np.stack([a, a], axis=1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(a))

    def _build(self):
        sr = self.sr
        S = self.sounds
        S["ok"] = self._make(np.concatenate([self._tone(660, 0.12, 0.5, decay=8),
                                             self._tone(990, 0.28, 0.5, decay=6)]))
        S["buzz"] = self._make(self._tone(150, 0.38, 0.5, "square")
                               + self._tone(158, 0.38, 0.4, "square"))
        S["go"] = self._make(self._tone(1320, 0.14, 0.45, decay=5))
        S["beep"] = self._make(np.concatenate([self._tone(1000, 0.08, 0.4),
                                               np.zeros(int(sr * 0.05)),
                                               self._tone(1000, 0.08, 0.4)]))
        S["tick"] = self._make(self._tone(820, 0.05, 0.35, decay=20))
        horn = (self._tone(420, 0.7, 0.35, "saw") + self._tone(520, 0.7, 0.35, "saw")
                + self._tone(840, 0.7, 0.1, "sin"))
        S["horn"] = self._make(horn)
        n = int(sr * 0.9)
        t = np.arange(n) / sr
        crash = (self._noise(0.9, 0.9, 0.35) * np.exp(-t * 5)
                 + np.sin(2 * np.pi * 55 * t) * np.exp(-t * 7) * 0.9
                 + self._noise(0.9, 0.5, 0.05) * np.exp(-t * 12))
        S["crash"] = self._make(crash)
        t = self._t(0.8)
        f = 1500 + 900 * t
        screech = (np.sin(2 * np.pi * np.cumsum(f) / sr) * 0.25
                   + self._noise(0.8, 0.5, 0.5)) * self._env(len(t), 0.03, 0.4, sr)
        S["screech"] = self._make(screech * (0.5 + 0.5 * np.sin(2 * np.pi * 14 * t)))
        click = np.concatenate([self._noise(0.03, 0.8, 0.5), np.zeros(int(sr * 0.05)),
                                self._noise(0.04, 0.6, 0.4)])
        S["shutter"] = self._make(click)

    # ── 재생 ──
    def play(self, name: str):
        if self.ok and name in self.sounds:
            self.sounds[name].play()
