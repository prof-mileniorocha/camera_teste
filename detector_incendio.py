from __future__ import annotations

import cv2
import numpy as np
import requests
import datetime
import time

# ─── CONFIGURAÇÕES ────────────────────────────────────────────────
CAMERA_INDEX  = 0                              # /dev/video0 (câmera USB)
ROTA_ALERTA   = "http://localhost:5000/alerta-fogo"
CAMERA_ID     = "cam-usb-01"
INTERVALO_ALERTA = 30                          # segundos entre alertas repetidos
THRESHOLD_PIXELS = 2.0                         # % mínima da imagem com cor de fogo
FRAMES_CONFIRMACAO = 8                         # frames consecutivos para confirmar fogo
# ──────────────────────────────────────────────────────────────────


def enviar_alerta(porcentagem: float, frame_shape: tuple) -> None:
    h, w = frame_shape[:2]
    payload = {
        "timestamp":    datetime.datetime.now().isoformat(),
        "tipo":         "foco_incendio",
        "camera_id":    CAMERA_ID,
        "confianca":    round(porcentagem, 2),
        "resolucao":    f"{w}x{h}",
        "mensagem":     "Possível foco de incêndio detectado pela câmera USB"
    }
    try:
        r = requests.post(ROTA_ALERTA, json=payload, timeout=5)
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ALERTA ENVIADO "
              f"— status {r.status_code} | cobertura {porcentagem:.1f}%")
    except requests.exceptions.ConnectionError:
        print("[AVISO] Servidor de alertas inacessível. Alerta salvo localmente.")
        with open("alertas_offline.log", "a", encoding="utf-8") as f:
            import json
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except requests.exceptions.Timeout:
        print("[AVISO] Timeout ao enviar alerta.")


def detectar_fogo(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Retorna a máscara de detecção e a porcentagem de pixels com cor de fogo."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Vermelho baixo (0–20°)
    mask1 = cv2.inRange(hsv, np.array([0,  120, 100]), np.array([20, 255, 255]))
    # Laranja / amarelo (20–35°)
    mask2 = cv2.inRange(hsv, np.array([20, 100,  80]), np.array([35, 255, 255]))
    # Vermelho alto (160–180°)
    mask3 = cv2.inRange(hsv, np.array([160, 120, 100]), np.array([180, 255, 255]))

    mask = cv2.bitwise_or(mask1, cv2.bitwise_or(mask2, mask3))

    # Reduzir ruído
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

    total   = frame.shape[0] * frame.shape[1]
    pixels  = cv2.countNonZero(mask)
    pct     = (pixels / total) * 100

    return mask, pct


def desenhar_contornos(frame: np.ndarray, mask: np.ndarray) -> None:
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contornos:
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 60, 255), 2)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

    if not cap.isOpened():
        print(f"[ERRO] Não foi possível acessar /dev/video{CAMERA_INDEX}.")
        print("       Verifique com:  ls /dev/video*")
        return

    # Resolução preferencial (se a câmera suportar)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("=== Detector de Incêndio — Câmera USB ===")
    print(f"  Câmera : /dev/video{CAMERA_INDEX}")
    print(f"  Alerta : {ROTA_ALERTA}")
    print("  Tecle [Q] para sair\n")

    frames_positivos = 0
    ultimo_alerta    = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[AVISO] Frame perdido. Reconectando...")
            time.sleep(1)
            continue

        mask, pct = detectar_fogo(frame)

        # ── Lógica de confirmação ──────────────────────────────────
        if pct >= THRESHOLD_PIXELS:
            frames_positivos += 1
            desenhar_contornos(frame, mask)
        else:
            frames_positivos = max(0, frames_positivos - 1)

        fogo_confirmado = frames_positivos >= FRAMES_CONFIRMACAO
        agora = time.time()

        if fogo_confirmado and (agora - ultimo_alerta) > INTERVALO_ALERTA:
            enviar_alerta(pct, frame.shape)
            ultimo_alerta = agora

        # ── HUD na imagem ──────────────────────────────────────────
        cor_texto = (0, 60, 255) if fogo_confirmado else (0, 200, 0)
        status    = "FOGO DETECTADO!" if fogo_confirmado else "Monitorando..."

        cv2.rectangle(frame, (0, 0), (280, 65), (0, 0, 0), -1)
        cv2.putText(frame, status,         (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_texto, 2)
        cv2.putText(frame, f"Cobertura: {pct:.1f}%", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Detector de Incendio [Q = sair]", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Encerrado.")


if __name__ == "__main__":
    main()
