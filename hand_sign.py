import cv2
import mediapipe as mp
from gtts import gTTS
import os
import time
import threading 

from playsound import playsound

# Variabel Global untuk Timer (Non-Blocking Delay)
last_trigger_time = time.time()
DELAY_SECONDS = 1.2 # Waktu tunda default antar gesture

# --- Fungsi Audio (Running in a Thread) ---
def play_audio_and_cleanup(text):
    """Fungsi ini dijalankan di thread terpisah untuk mencegah lag."""
    filename = "suara.mp3"
    try:
        # Lakukan semua proses di dalam thread
        tts = gTTS(text=text, lang='id', slow=False)
        tts.save(filename)
        playsound(filename)
    except Exception as e:
        print(f"Error memainkan suara: {e}")
    finally:
        if os.path.exists(filename):
            os.remove(filename)

def play_sound(text):
    """Memulai pemutaran suara di latar belakang (non-blocking)."""
    # Cegah double thread jika masih ada yang aktif
    if threading.active_count() > 1 and "Thread" in str(threading.enumerate()[1]):
        return
        
    # Buat dan mulai thread baru
    audio_thread = threading.Thread(target=play_audio_and_cleanup, args=(text,))
    audio_thread.start()


# Setup webcam dan MediaPipe Hands
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# State urutan gesture
current_index = 0  # 0: Jempol, 1: Dua Jari, 2: Kepalan Tangan, 3: OK/Lingkaran

# --- Fungsi Utility untuk Deteksi Gesture ---
def is_finger_extended(lm_list, tip_id, pip_id, threshold=0.04):
    """Mengecek apakah jari lurus."""
    return lm_list[tip_id].y < lm_list[pip_id].y - threshold

# --- Main Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Cek Timer: Hanya proses gesture jika waktu tunda sudah terlewati
    current_time = time.time()
    can_trigger = current_time > (last_trigger_time + DELAY_SECONDS)

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lm_list = hand_landmarks.landmark
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Deteksi Gesture
        thumb_up_gesture = lm_list[4].y < lm_list[2].y - 0.05
        index_up = is_finger_extended(lm_list, 8, 6)
        middle_up = is_finger_extended(lm_list, 12, 10)
        ring_up = is_finger_extended(lm_list, 16, 14)
        pinky_up = is_finger_extended(lm_list, 20, 18)
        two_fingers_gesture = index_up and middle_up and not ring_up and not pinky_up
        fist_gesture = not index_up and not middle_up and not ring_up and not pinky_up
        
        # OK Gesture
        dist_thumb_index = ((lm_list[4].x - lm_list[8].x)**2 + (lm_list[4].y - lm_list[8].y)**2)**0.5
        is_ok_close = dist_thumb_index < 0.06 
        three_fingers_up = middle_up and ring_up and pinky_up
        ok_gesture = is_ok_close and three_fingers_up

        
        # --- Feedback Visual (DIHAPUS) ---
        # Baris-baris cv2.putText yang sebelumnya ada di sini telah dihilangkan.


        # ===== Cek urutan gesture dan Trigger Sound (NON-BLOCKING) =====
        if can_trigger:
            triggered = False
            
            if current_index == 0 and thumb_up_gesture:
                play_sound("Perkenalkan")
                current_index = 1
                triggered = True
                
            elif current_index == 1 and two_fingers_gesture:
                play_sound("Nama saya")
                current_index = 2
                triggered = True
                
            elif current_index == 2 and fist_gesture:
                play_sound("Kaka")
                current_index = 3
                triggered = True
                
            elif current_index == 3 and ok_gesture:
                play_sound("Terima kasih")
                current_index = 0
                DELAY_SECONDS = 3.0 # Tambah delay setelah urutan selesai
                triggered = True
                
            if triggered:
                last_trigger_time = current_time # Catat waktu pemicuan
                DELAY_SECONDS = 1.2 # Reset delay untuk gesture normal (kecuali yang terakhir)


    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()