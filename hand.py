import cv2                  # OpenCV: 영상 수신 및 표시
import mediapipe as mp      # MediaPipe: 손 검출 ML 모델
import socket               # UDP 통신용 소켓

# 네트워크 설정
ESP32_IP = "192.168.219.xxx"                          # ESP32-CAM의 IP 주소 (시리얼 모니터에서 확인)
ESP32_PORT = 4210                                     # ESP32-CAM의 UDP 수신 포트
URL = "http://192.168.219.xxx:81/stream"              # 영상 스트림 URL (포트 81)

# UDP 소켓 생성
# AF_INET = IPv4, SOCK_DGRAM = UDP
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# MediaPipe 손 검출 초기화
mp_hands = mp.solutions.hands                # 손 검출 모듈
mp_draw = mp.solutions.drawing_utils         # 키포인트 시각화 모듈

# Hands 모델 설정
#   max_num_hands=1: 한 손만 검출 (속도 우선)
#   model_complexity=0: 가장 가벼운 모델 (속도 우선)
#   detection/tracking_confidence=0.3: 낮을수록 더 잘 검출 (오검출 위험은 증가)
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# ============================================================
# 영상 스트림 연결
cap = cv2.VideoCapture(URL)
print("Open:", cap.isOpened())               # True 출력되면 정상 연결

# 추적 상태 변수
last_x = -1                  # 마지막으로 검출된 X 좌표 (-1: 아직 없음)
last_y = -1                  # 마지막으로 검출된 Y 좌표
miss_count = 0               # 연속 검출 실패 카운터
MAX_MISS = 20                # 이 값 이상 검출 실패 시 "N" 송신 (약 3~4초)

# 좌표 평균화 (떨림 감소)
x_history = []               # 최근 프레임의 X 좌표 기록
y_history = []               # 최근 프레임의 Y 좌표 기록
SMOOTH_N = 8                 # 평균낼 프레임 수 (클수록 부드럽지만 응답 느림)

# 메인 루프
while True:
    # 영상 한 프레임 받기
    ret, frame = cap.read()
    if not ret:
        # 프레임 수신 실패 시 다음 루프로 (네트워크 일시적 문제 무시)
        continue
    
    # OpenCV는 BGR이지만 MediaPipe는 RGB 사용 → 색공간 변환 필수
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # MediaPipe로 손 검출 수행
    results = hands.process(rgb)
    
    # 영상 크기 (정규화 좌표를 픽셀 좌표로 변환할 때 사용)
    h, w, _ = frame.shape
    
    # 손이 검출된 경우
    if results.multi_hand_landmarks:
        for hl in results.multi_hand_landmarks:
            # 화면에 21개 키포인트와 연결선 그리기 (시각적 확인용)
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            
            # landmark[9] = 중지 첫 마디 = 손바닥 중심에 가까운 점
            # 이 한 점으로 손의 위치를 대표
            palm = hl.landmark[9]
            
            # 정규화 좌표(0~1) → 픽셀 좌표 변환
            px = int(palm.x * w)
            py = int(palm.y * h)
            
            # 최근 좌표를 히스토리에 추가
            x_history.append(px)
            y_history.append(py)
            
            # 히스토리는 최대 SMOOTH_N개만 유지 (오래된 것 제거)
            if len(x_history) > SMOOTH_N:
                x_history.pop(0)
                y_history.pop(0)
            
            # 최근 N개의 평균 → 부드러운 좌표
            avg_x = int(sum(x_history) / len(x_history))
            avg_y = int(sum(y_history) / len(y_history))
            
            # 화면에 빨간 원 그리기 (추적 중인 위치 시각화)
            cv2.circle(frame, (avg_x, avg_y), 15, (0, 0, 255), -1)
            
            # 마지막 위치 저장 (다음에 검출 실패 시 유지용)
            last_x = avg_x
            last_y = avg_y
            miss_count = 0       # 검출 성공이므로 카운터 리셋
            
            # UDP로 좌표 송신 ("P,x,y" 형식)
            # P = Position의 약자
            msg = "P," + str(avg_x) + "," + str(avg_y)
            sock.sendto(msg.encode(), (ESP32_IP, ESP32_PORT))
    
    # 손이 검출되지 않은 경우
    else:
        miss_count += 1
        
        # 검출 실패가 짧으면 마지막 좌표를 그대로 다시 송신
        # (일시적 검출 실패에도 카메라가 부드럽게 동작하도록)
        if miss_count < MAX_MISS and last_x >= 0:
            msg = "P," + str(last_x) + "," + str(last_y)
            sock.sendto(msg.encode(), (ESP32_IP, ESP32_PORT))
        else:
            # MAX_MISS 이상 실패 = 손이 정말 없는 것으로 판단
            # "N" 송신 → ESP32/Pico에서는 서보를 멈춤
            sock.sendto(b"N", (ESP32_IP, ESP32_PORT))
    
    # 화면 표시
    cv2.imshow("ESP32-CAM", frame)
    
    # 'q' 키 누르면 종료
    # waitKey(1)은 1ms 대기하면서 화면도 갱신함 (필수)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 정리
cap.release()                # 영상 스트림 닫기
cv2.destroyAllWindows()      # 모든 OpenCV 창 닫기
sock.close()                 # UDP 소켓 닫기
