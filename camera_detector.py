"""
camera_detector.py - 연결된 카메라 목록 확인 유틸리티

Windows 모바일 장치 연결(Phone Link)로 등록된 핸드폰 카메라를 포함해
사용 가능한 모든 카메라를 스캔합니다.

  python camera_detector.py

Windows에서 가상 웹캠은 DirectShow 백엔드(CAP_DSHOW)로 열어야
안정적으로 인식되는 경우가 많으므로, 두 가지 방식을 모두 시도합니다.
"""

import cv2


# Windows Phone Link / 가상 웹캠은 DirectShow 백엔드가 필요한 경우가 있음
_BACKENDS = [
    ("DirectShow (DSHOW)", cv2.CAP_DSHOW),
    ("기본 (AUTO)",        cv2.CAP_ANY),
]


def find_cameras(max_index: int = 8) -> list[dict]:
    """
    0 ~ max_index-1 인덱스를 두 가지 백엔드로 순서대로 시도해
    실제 프레임을 읽을 수 있는 카메라 목록을 반환합니다.

    반환 형식:
      [{"index": 1, "backend": "DirectShow (DSHOW)", "backend_id": CAP_DSHOW,
        "width": 1280, "height": 720}, ...]
    """
    found: list[dict] = []
    seen: set[tuple] = set()   # (index, backend_id) 중복 방지

    print("카메라 스캔 중 (Windows Phone Link 포함)...\n")

    for label, backend_id in _BACKENDS:
        for i in range(max_index):
            key = (i, backend_id)
            if key in seen:
                continue
            seen.add(key)

            cap = cv2.VideoCapture(i, backend_id)
            if not cap.isOpened():
                cap.release()
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                continue

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            info = {
                "index":      i,
                "backend":    label,
                "backend_id": backend_id,
                "width":      w,
                "height":     h,
            }
            found.append(info)
            print(f"  [발견] 인덱스 {i}  백엔드: {label:<24}  해상도: {w}×{h}")

    return found


def preview_camera(index: int, backend_id: int):
    """지정한 인덱스와 백엔드로 카메라 프리뷰를 엽니다."""
    cap = cv2.VideoCapture(index, backend_id)
    if not cap.isOpened():
        print(f"카메라 {index}번(백엔드 {backend_id})을 열 수 없습니다.")
        return

    label = next((b for b, bid in _BACKENDS if bid == backend_id), str(backend_id))
    win_title = f"Camera {index} [{label}] — Q: 닫기"
    print(f"\n{win_title}")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("프레임 읽기 실패.")
            break

        cv2.putText(frame, f"index={index}  backend={label}  Q:close",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(win_title, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cameras = find_cameras()

    if not cameras:
        print("\n사용 가능한 카메라를 찾지 못했습니다.")
        print("확인 사항:")
        print("  1. Windows 설정 → 모바일 장치 연결이 활성화되어 있는지")
        print("  2. 핸드폰에서 카메라 공유를 허용했는지")
        print("  3. Phone Link 앱이 실행 중인지")
    else:
        print(f"\n총 {len(cameras)}개 카메라 발견.\n")
        for cam in cameras:
            ans = input(
                f"  인덱스 {cam['index']} [{cam['backend']}] 미리보기를 열까요? (y/n): "
            ).strip().lower()
            if ans == "y":
                preview_camera(cam["index"], cam["backend_id"])

        print("\n── config.py 수정 방법 ─────────────────────────────────────────")
        print("  1. 위에서 핸드폰 카메라로 확인된 인덱스를 CAMERA_INDEX에 입력")
        print("  2. DirectShow 백엔드가 필요하면 아래 줄을 config.py에 추가:\n")
        print("     import cv2")
        print("     CAMERA_BACKEND = cv2.CAP_DSHOW   # DirectShow 사용")
        print("     # 기본값은 cv2.CAP_ANY (자동 선택)")
        print("────────────────────────────────────────────────────────────────")
