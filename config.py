"""
config.py - 전체 프로그램 설정값 모음
카메라 인덱스, 화면 크기, 임계값 등을 여기서 조정합니다.
"""

import cv2

# ── 카메라 설정 ──
# Windows 모바일 장치 연결(Phone Link)로 등록된 핸드폰 카메라는
# 가상 웹캠으로 잡히므로 camera_detector.py 로 번호를 확인하세요.
# 내장 웹캠이 0번이면 핸드폰 카메라는 보통 1번 또는 2번입니다.
CAMERA_INDEX = 1

# Windows Phone Link 가상 웹캠은 DirectShow 백엔드가 필요한 경우가 많습니다.
# 인식이 안 될 경우 cv2.CAP_DSHOW 로 변경하세요.
# 정상 인식되면 cv2.CAP_ANY 그대로 두어도 됩니다.
CAMERA_BACKEND = cv2.CAP_DSHOW   # Windows Phone Link 권장값

CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480

# ── 화면 설정 ──
SCREEN_WIDTH  = 1280
SCREEN_HEIGHT = 600
FPS           = 30

# 카메라 패널 렌더링 크기 (캘리브레이션 / 게임 화면 모두 이 값으로 통일)
# 카메라 원본(640×480)과 가로세로 비율을 반드시 맞춰야 ROI 위치가 정확함
# CAM_PANEL_W : CAM_PANEL_H = CAMERA_WIDTH : CAMERA_HEIGHT
CAM_PANEL_W = SCREEN_WIDTH  // 2                              # 640
CAM_PANEL_H = CAM_PANEL_W * CAMERA_HEIGHT // CAMERA_WIDTH    # 640*480//640 = 480

# ── 색상 (R, G, B) ──
COLOR_BG          = (20,  20,  20)
COLOR_WHITE       = (255, 255, 255)
COLOR_GRAY        = (120, 120, 120)
COLOR_GREEN       = (50,  200, 80)
COLOR_RED         = (220, 60,  60)
COLOR_YELLOW      = (240, 200, 40)
COLOR_BLUE        = (60,  140, 240)
COLOR_ORANGE      = (240, 140, 40)

# ── 발 감지 설정 (기준 프레임 차분 + 자세 템플릿 분류) ──
# 발이 없는 "기준 프레임"을 캘리브레이션 때 촬영하고, 매 프레임 그 기준과의
# 색(YUV 계열 YCrCb) 차이로 전경(발/다리)을 분리합니다. 페달 실물이 없어도 동작합니다.

# 색 차이를 구할 색공간: "ycrcb"(YUV 계열, 기본) 또는 "lab". 바꾸면 기준 화면과 자세를 다시 캘리브레이션해야 합니다.
# (HSV·YCrCb·Lab 비교 실험: README.md 의 "색공간 선택" 참고)
COLOR_SPACE = "ycrcb"

# 전경 판정 임계값 (색 차이). 너무 민감하면 올리고, 발이 안 잡히면 내리세요.
DIFF_BASE_THR = 18.0
# 픽셀별 노이즈(표준편차) × K 를 임계값 하한으로 사용 (어두운/노이즈 많은 환경 자동 대응)
DIFF_NOISE_K = 4.0
# 밝기(Y) 차이 가중치 0~1 (그림자의 영향을 줄이려면 낮추세요)
DIFF_L_WEIGHT = 0.5
# 기준 프레임 촬영 장수
REF_FRAMES = 45
# 조명 변화 대응: 발이 없는 배경을 천천히 갱신 (0 = 끔)
REF_UPDATE_ALPHA = 0.005
# 이 크기(px) 미만의 전경 덩어리는 노이즈로 무시
MIN_BLOB_AREA = 400
# 최근 N프레임 다수결 / 상태가 바뀌려면 필요한 최소 득표 수
VOTE_FRAMES = 7
VOTE_MIN    = 5
# 캘리브레이션 자세 샘플링 시간(초)
SAMPLE_SECONDS = 1.5
# 브레이크/엑셀 자세 특징 사이의 최소 거리 (이보다 작으면 구분 어려움 경고)
MIN_TEMPLATE_GAP = 0.10
# 자세 특징: 두 ROI를 포함하는 "관심 윈도우"를 격자(GRID_W x GRID_H)로 나눈 전경 비율
# (ROI 크기가 작아도 발/다리 모양 전체로 브레이크·엑셀·대기를 구분)
GRID_W = 16
GRID_H = 16
WINDOW_PAD_RATIO = 0.6   # 두 ROI의 합집합 둘레에 더하는 여백 (합집합 큰 변 대비 비율)
ROI_WEIGHT       = 3.0   # ROI와 겹치는 격자 칸의 가중치 (나머지는 1.0)
# 대기 상태가 이만큼(프레임) 이어지면 기준 화면을 전체적으로 천천히 갱신 (잔상/의자 이동 치유)
HEAL_FRAMES = 90
HEAL_ALPHA  = 0.02
# 대기 자세가 페달 영역과 비슷해 대기가 페달로 오인식되는 것을 막는 장치
#  - NEUTRAL_MARGIN : 페달 템플릿이 대기 템플릿보다 이 비율만큼 더 가까워야 페달로 인정 (0.15 = 15%)
#  - OCC_GATE_FRAC  : 해당 페달 영역 점유율이 "대기~페달 학습값" 사이 이 비율(0.45 = 중간보다 약간 아래) 이상이어야 인정
#  - MIN_PEDAL_OCC  : 점유율 하한 (너무 작은 변화는 무시)
#  - STAY_RELAX     : 이미 그 페달로 판정 중이면 기준을 이 비율만큼 낮춰 깜빡임 방지
NEUTRAL_MARGIN = 0.15
OCC_GATE_FRAC  = 0.45
MIN_PEDAL_OCC  = 0.08
STAY_RELAX     = 0.7
# 대기 자세와 페달 자세 사이 거리가 이보다 작으면 캘리브레이션 화면에서 경고
MIN_NEUTRAL_GAP = 0.25
# 감마 보정: 1.0 = 끔, 1.0보다 크면 밝게 (어두운 환경에서만 1.5~2.0 사용)
ENHANCE_GAMMA = 1.0

# ── ROI (페달 영역) 기본값 ──
# 캘리브레이션을 거치면 자동으로 덮어씌워집니다.
# 형식: (x, y, width, height) — 카메라 프레임 기준 픽셀 좌표
DEFAULT_BRAKE_ROI = (20,  200, 260, 220)   # 왼쪽 영역
DEFAULT_ACCEL_ROI = (360, 200, 260, 220)   # 오른쪽 영역

CALIBRATION_FILE = "calibration.json"

# ── 주행 상황 시나리오 ──
# action: "brake" 또는 "accel"
SCENARIOS = [
    {
        "id": 1,
        "image": "red_light",
        "title": "🚦 신호가 빨간불로 바뀝니다!",
        "description": "정지선 앞에서 차를 세워야 합니다.",
        "action": "brake",
        "time_limit": 3.0,
    },
    {
        "id": 2,
        "image": "green_light",
        "title": "🟢 신호가 초록불입니다!",
        "description": "앞길이 막힘 없이 열려 있습니다.",
        "action": "accel",
        "time_limit": 3.0,
    },
    {
        "id": 3,
        "image": "pedestrian",
        "title": "🚶 갑자기 보행자가 뛰어듭니다!",
        "description": "즉시 속도를 줄여야 합니다.",
        "action": "brake",
        "time_limit": 2.5,
    },
    {
        "id": 4,
        "image": "highway",
        "title": "🛣️ 고속도로 진입로입니다.",
        "description": "본선 속도에 맞춰 가속해야 합니다.",
        "action": "accel",
        "time_limit": 3.0,
    },
    {
        "id": 5,
        "image": "school_zone",
        "title": "🏫 어린이 보호구역입니다!",
        "description": "속도를 줄이고 주의해야 합니다.",
        "action": "brake",
        "time_limit": 2.5,
    },
    {
        "id": 6,
        "image": "clear_road",
        "title": "🌄 한적한 직선 도로입니다.",
        "description": "전방에 장애물이 없습니다.",
        "action": "accel",
        "time_limit": 3.0,
    },
    {
        "id": 7,
        "image": "car_ahead_brake",
        "title": "🚗 앞 차의 브레이크등이 켜집니다!",
        "description": "앞 차가 갑자기 감속합니다.",
        "action": "brake",
        "time_limit": 2.0,
    },
    {
        "id": 8,
        "image": "tunnel_exit",
        "title": "🚇 터널을 빠져나옵니다.",
        "description": "제한속도 범위 내에서 주행 속도를 유지합니다.",
        "action": "accel",
        "time_limit": 3.0,
    },
]
