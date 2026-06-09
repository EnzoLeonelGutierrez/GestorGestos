import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import pywinctl as pwc

# Define landmark indices for clarity
THUMB_TIP = 4
THUMB_CMC = 2
INDEX_FINGER_TIP = 8
INDEX_FINGER_PIP = 6
MIDDLE_FINGER_TIP = 12
MIDDLE_FINGER_PIP = 10
RING_FINGER_TIP = 16
RING_FINGER_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18

# Define hand connections manually
HAND_CONNECTIONS = frozenset([
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),    # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky finger
    (5, 9), (9, 13), (13, 17)               # Palm connections
])

# Global variables for drawing and hand detection results
canvas = None
prev_x, prev_y = 0, 0
drawing = False
brush_color = (0, 255, 0)  # Green by default
brush_thickness = 5
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)] # BGR: Blue, Green, Red, Yellow, Magenta
color_index = 0
color_change_cooldown = 0
COOLDOWN_FRAMES = 10
latest_hand_landmarks = None
latest_handedness = None
frame_timestamp_ms = 0
hand_open_detected = False # New global variable for close window gesture

def get_finger_status(hand_landmarks):
    finger_status = []
    # Thumb: Compare tip with the base of the thumb (CMC joint)
    if hand_landmarks[THUMB_TIP].y < hand_landmarks[THUMB_CMC].y:
        finger_status.append(True) # Thumb is up
    else:
        finger_status.append(False)

    # Index, Middle, Ring, Pinky: Compare tip with PIP (proximal interphalangeal) joint
    for tip_id, pip_id in zip([INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP],
                              [INDEX_FINGER_PIP, MIDDLE_FINGER_PIP, RING_FINGER_PIP, PINKY_PIP]):
        if hand_landmarks[tip_id].y < hand_landmarks[pip_id].y:
            finger_status.append(True) # Finger is up
        else:
            finger_status.append(False)
    return finger_status # [thumb_up, index_up, middle_up, ring_up, pinky_up]

def result_callback(result, output_image, timestamp_ms):
    global latest_hand_landmarks, latest_handedness, frame_timestamp_ms
    latest_hand_landmarks = result.hand_landmarks
    latest_handedness = result.handedness
    frame_timestamp_ms = timestamp_ms

def main():
    global canvas, prev_x, prev_y, drawing, brush_color, color_index, color_change_cooldown, latest_hand_landmarks, latest_handedness, frame_timestamp_ms, hand_open_detected

    # Inicializar MediaPipe HandLandmarker
    model_path = 'hand_landmarker.task'
    BaseOptions = python.BaseOptions
    HandLandmarker = vision.HandLandmarker
    HandLandmarkerOptions = vision.HandLandmarkerOptions
    VisionRunningMode = vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.5,
        result_callback=result_callback
    )
    detector = HandLandmarker.create_from_options(options)

    # No drawing utilities from MediaPipe needed, drawing is manual

    # Inicializar la cámara
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    # Obtener las dimensiones del frame
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame inicial de la cámara.")
        return
    h, w, c = frame.shape

    # Crear un lienzo negro para dibujar
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Crear la ventana de OpenCV
    cv2.namedWindow('Hand Gesture Drawing', cv2.WINDOW_NORMAL)

    # Cooldown para evitar acciones repetidas de maximizar/minimizar
    window_action_cooldown = 0
    WINDOW_COOLDOWN_FRAMES = 30 # Number of frames to wait before allowing another window action

    print("Cámara inicializada. Presiona 'q' para salir.")

    # Mostrar el primer frame para que la ventana se cree
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame de la cámara al inicio.")
        return
    frame = cv2.flip(frame, 1)
    cv2.imshow('Hand Gesture Drawing', frame)
    cv2.waitKey(1) # Pequeño delay para que la ventana se renderice

    # Minimizar la ventana de OpenCV al inicio usando pywinctl
    try:
        my_window = pwc.getWindowsWithTitle('Hand Gesture Drawing')
        if my_window:
            my_window[0].minimize()
            print("Ventana 'Hand Gesture Drawing' minimizada al inicio.")
        else:
            print("Advertencia: No se encontró la ventana 'Hand Gesture Drawing' para minimizar.")
    except Exception as e:
        print(f"Error al intentar minimizar la ventana con pywinctl: {e}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: No se pudo leer el frame de la cámara.")
            break

        # Voltear la imagen horizontalmente para una vista de espejo
        frame = cv2.flip(frame, 1)

        # Convertir el frame de BGR a RGB para MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Procesar el frame con MediaPipe HandLandmarker
        current_timestamp_ms = int(time.time() * 1000)
        detector.detect_async(mp_image, current_timestamp_ms)

        # Decrementar cooldowns
        if color_change_cooldown > 0:
            color_change_cooldown -= 1
        if window_action_cooldown > 0:
            window_action_cooldown -= 1

        # Dibujar los puntos de referencia de la mano si se detectan
        if latest_hand_landmarks and len(latest_hand_landmarks) > 0:
            for hand_landmarks in latest_hand_landmarks:
                # Draw landmarks on the frame
                for landmark in hand_landmarks:
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1) # Blue circles for landmarks

                # Draw connections
                for connection in HAND_CONNECTIONS:
                    start_node = hand_landmarks[connection[0]]
                    end_node = hand_landmarks[connection[1]]
                    start_point = (int(start_node.x * w), int(start_node.y * h))
                    end_point = (int(end_node.x * w), int(end_node.y * h))
                    cv2.line(frame, start_point, end_point, (0, 255, 255), 2) # Yellow lines for connections

                finger_status = get_finger_status(hand_landmarks)
                thumb_up, index_up, middle_up, ring_up, pinky_up = finger_status

                # Contar dedos levantados (excluyendo el pulgar para gestos de maximizar/minimizar)
                fingers_up_count = sum(finger_status[1:]) # Count index, middle, ring, pinky

                # Debug prints
                print(f"Finger Status: {finger_status}")
                print(f"Fingers Up Count (excluding thumb): {fingers_up_count}")
                print(f"Hand Open Detected State: {hand_open_detected}")

                # Obtener la posición de la punta del dedo índice (landmark 8)
                index_finger_tip = hand_landmarks[INDEX_FINGER_TIP]
                x, y = int(index_finger_tip.x * w), int(index_finger_tip.y * h)

                # Obtener la posición de la punta del pulgar (landmark 4)
                thumb_tip = hand_landmarks[THUMB_TIP]
                tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

                # Calcular la distancia entre el pulgar y el índice
                distance = ((x - tx)**2 + (y - ty)**2)**0.5

                # --- Lógica de Gestos ---
                # 0. Detectar mano abierta (todos los dedos levantados)
                if all(finger_status): # All 5 fingers are up
                    hand_open_detected = True
                    print("Gesture: Hand Open Detected - All fingers up")

                # 1. Borrar todo (fist gesture - all fingers down) O Cerrar ventana (si mano abierta fue detectada)
                if not any(finger_status): # If all fingers are down
                    print(f"Condition: All fingers down - {not any(finger_status)}")
                    if hand_open_detected and window_action_cooldown == 0:
                        active_window = pwc.getActiveWindow()
                        if active_window:
                            active_window.close()
                            window_action_cooldown = WINDOW_COOLDOWN_FRAMES
                            print(f"Gesture: Close Window - {active_window.title}")
                        else:
                            print("Gesture: Close Window - No active window")
                        hand_open_detected = False # Reset after action
                    else:
                        canvas = np.zeros((h, w, 3), dtype=np.uint8) # Clear canvas
                        drawing = False
                        cv2.putText(frame, "Canvas Borrado", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        print("Gesture: Clear Canvas")
                
                # 2. Cambiar color (index and middle finger up, thumb down, not drawing)
                elif index_up and middle_up and not thumb_up and not ring_up and not pinky_up and color_change_cooldown == 0:
                    color_index = (color_index + 1) % len(colors)
                    brush_color = colors[color_index]
                    color_change_cooldown = COOLDOWN_FRAMES # Reset cooldown
                    cv2.putText(frame, f"Color: {brush_color}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, brush_color, 2)
                    print(f"Gesture: Change Color to {brush_color}")
                    hand_open_detected = False # Reset if other gesture detected

                # 3. Maximizar ventana (un dedo levantado - índice)
                elif fingers_up_count == 1 and index_up and window_action_cooldown == 0:
                    active_window = pwc.getActiveWindow()
                    if active_window and not active_window.isMaximized:
                        active_window.maximize()
                        window_action_cooldown = WINDOW_COOLDOWN_FRAMES
                        cv2.putText(frame, "Maximizar Ventana", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                        print(f"Gesture: Maximize Window - {active_window.title}")
                    else:
                        print("Gesture: Maximize Window - No active window or already maximized")
                    hand_open_detected = False # Reset if other gesture detected

                # 4. Minimizar ventana (dos dedos levantados - índice y medio)
                elif fingers_up_count == 2 and index_up and middle_up and window_action_cooldown == 0:
                    active_window = pwc.getActiveWindow()
                    if active_window and not active_window.isMinimized:
                        active_window.minimize()
                        window_action_cooldown = WINDOW_COOLDOWN_FRAMES
                        cv2.putText(frame, "Minimizar Ventana", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        print(f"Gesture: Minimize Window - {active_window.title}")
                    else:
                        print("Gesture: Minimize Window - No active window or already minimized")
                    hand_open_detected = False # Reset if other gesture detected

                # 5. Dibujar (index finger and thumb close)
                elif distance < 50:  # Umbral de distancia para dibujar
                    if not drawing:
                        drawing = True
                        prev_x, prev_y = x, y
                    cv2.line(canvas, (prev_x, prev_y), (x, y), brush_color, brush_thickness)
                    prev_x, prev_y = x, y
                    # print("Gesture: Drawing")
                    hand_open_detected = False # Reset if other gesture detected
                else:
                    drawing = False
                    if not any(finger_status): # If all fingers are down, but not closing window
                        hand_open_detected = False # Reset if hand is closed without prior open gesture

        # Combinar el frame de la cámara con el lienzo de dibujo
        # Crear una máscara para el lienzo
        img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, img_inv)
        frame = cv2.bitwise_or(frame, canvas)

        # Mostrar el frame
        cv2.imshow('Hand Gesture Drawing', frame)

        # Salir si se presiona 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Liberar la cámara y destruir todas las ventanas de OpenCV
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()