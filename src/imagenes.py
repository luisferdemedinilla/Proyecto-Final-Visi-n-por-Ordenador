import cv2
from pathlib import Path

carpeta = Path("data_calibracion_iphone")
carpeta.mkdir(exist_ok=True)

cap = cv2.VideoCapture(1, cv2.CAP_MSMF)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

contador = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Captura de calibracion", frame)

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord("s"):
        contador += 1

        ruta = carpeta / f"imagen_{contador:02d}.png"
        cv2.imwrite(str(ruta), frame)

        print(f"Guardada imagen {contador}")

    elif tecla == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()