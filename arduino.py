import cv2
import numpy as np
from collections import deque
from collections import Counter
import joblib
import keras
import Lib_ann_ern
import serial
import time

# =========================
# CONFIG
# =========================
# Agregar junto a los otros imports

# Agregar junto a las otras variables de CONFIG
PRED_BUFFER_SIZE = 7
pred_history = deque(maxlen=PRED_BUFFER_SIZE)  # deque ya está importado

MODEL_PATH  = "modelo_manos.keras"
SCALER_PATH = "scaler_manos.joblib"

TIMESTEPS = 10
NUM_FEATURES = 32

# ROI (ajusta)
ROI_X, ROI_Y, ROI_W, ROI_H = 5, 100, 250, 250

# Cámara
CAMERA_INDEX = 0 #MODIFICAR CAMARA

# Configuración Arduino
ARDUINO_PORT = 'COM3'  # MODIFICAR PUERTO
ARDUINO_BAUD = 9600

# Mapeo de predicciones a movimientos de servo
DEDOS_A_MOVIMIENTOS = {
    1: 1,  # 1 dedo = 1 movimiento
    2: 2,  # 2 dedos = 2 movimientos
    3: 3,  # 3 dedos = 3 movimientos
    4: 4,  # 4 dedos = 4 movimientos
    5: 5   # 5 dedos = 5 movimientos
}


ADD_ONE_TO_PRED = True  # pon False si tus labels en entrenamiento fueron 0..4

model = keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Inicializar comunicación con Arduino
try:
    arduino = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
    time.sleep(2)  # Esperar a que Arduino se reinicie
    print(f"Conectado a Arduino en {ARDUINO_PORT}")
except serial.SerialException as e:
    print(f"Error conectando a Arduino: {e}")
    print("Continuando sin control de servo...")
    arduino = None

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"No se pudo abrir la cámara index={CAMERA_INDEX}")

buffer = deque(maxlen=TIMESTEPS)

# Variables para control de servo

def enviar_orden_servo(movimientos):
    """Enviar comando de movimiento al Arduino"""
    if arduino is not None:
        try:
            comando = f"MOVE:{movimientos}\n"
            arduino.write(comando.encode())
            print(f"Enviado a Arduino: {movimientos} movimientos")
        except Exception as e:
            print(f"Error enviando a Arduino: {e}")

print("PREDICCIÓN EN TIEMPO REAL")
print("Teclas: r = reset buffer | ESC = salir")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Quitar modo espejo (flip horizontal)
    frame = cv2.flip(frame, 1)

    # Dibujar ROI
    cv2.rectangle(frame, (ROI_X, ROI_Y), (ROI_X+ROI_W, ROI_Y+ROI_H), (0, 255, 0), 2)

    feats = Lib_ann_ern.extraer_features(frame, ROI_X, ROI_Y, ROI_W, ROI_H)
    if feats is not None:
        buffer.append(feats)

    pred_text = "Pred: --"
    conf_text = ""

    # Si ya tenemos una secuencia completa, predecimos
    if len(buffer) == TIMESTEPS:
        seq = np.stack(buffer, axis=0)          # (TIMESTEPS, NUM_FEATURES)
        x = seq.reshape(1, -1).astype("float32")  # (1, 320) para MLP

        # Normalizar EXACTAMENTE igual que en entrenamiento
        x = scaler.transform(x).astype("float32")

        probs = model.predict(x, verbose=0)[0]   # vector de probabilidades
        pred_idx = int(np.argmax(probs))
        conf = float(np.max(probs))

        pred_label = pred_idx + 1 if ADD_ONE_TO_PRED else pred_idx
        pred_history.append(pred_label)
        
        if len(pred_history) == PRED_BUFFER_SIZE:
            conteo = Counter(pred_history)
            pred_estable, votos = conteo.most_common(1)[0]
            if votos / PRED_BUFFER_SIZE >= 0.70:
                pred_text = f"Pred: {pred_estable}  ({votos}/{PRED_BUFFER_SIZE})"
                conf_text = f"Conf: {conf:.2f}"
            else:
                pred_text = "Pred: ?"
                conf_text = ""
        else:
            pred_text = f"Pred: --"
            conf_text = ""

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key == ord('r'):
            buffer.clear()
            print("Buffer reiniciado.")
        
        # ✅ NUEVO: Solo envía al Arduino cuando se presiona ESPACIO
        if key == ord(' '):
            if len(buffer) == TIMESTEPS and conf > 0.75:
                if pred_label in DEDOS_A_MOVIMIENTOS:
                    movimientos = DEDOS_A_MOVIMIENTOS[pred_label]
                    enviar_orden_servo(movimientos)
                    ultima_prediccion = pred_label
                    print(f"[ESPACIO] Enviado: {pred_label} dedo(s) → {movimientos} movimientos")
            else:
                print("[ESPACIO] Sin predicción válida para enviar.")

    # Mostrar estado
    cv2.putText(frame, f"Buffer: {len(buffer)}/{TIMESTEPS}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, pred_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    if conf_text:
        cv2.putText(frame, conf_text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Estado de conexión Arduino
    arduino_status = "Arduino: OK" if arduino else "Arduino: NO"
    color = (0, 255, 0) if arduino else (0, 0, 255)
    cv2.putText(frame, arduino_status, (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Predict Manos", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    if key == ord('r'):
        buffer.clear()
        print("Buffer reiniciado.")

cap.release()
cv2.destroyAllWindows()

# Cerrar conexión serial
if arduino is not None:
    arduino.close()
    print("Conexión Arduino cerrada.")

print("Listo.")