
import cv2
import numpy as np

# Calibración de la cámara del ordenador (1920x1080)
camera_matrix = np.array([
    [1247.29094,    0.0,       984.681991],
    [   0.0,     1249.38030,   509.436333],
    [   0.0,        0.0,         1.0]
], dtype=np.float64)

# Coeficientes de distorsión: k1, k2, p1, p2, k3
dist_coeffs = np.array([0.1406422,-0.31838885,-0.00252122,0.00116247,0.16987251], dtype=np.float64)

def main(camera_index=0):

    cap = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)

    if not cap.isOpened():
        print("No se pudo abrir la cámara")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    ret, frame = cap.read()

    if not ret:
        cap.release()
        return

    h, w = frame.shape[:2]
    print("Resolución real:", w, h)

    # Adaptar la matriz a la resolución real
    K = camera_matrix.copy()

    K[0, 0] *= w / 1920
    K[0, 2] *= w / 1920

    K[1, 1] *= h / 1080
    K[1, 2] *= h / 1080

    new_K, _ = cv2.getOptimalNewCameraMatrix(K,dist_coeffs,(w, h),0,(w, h))

    while True:

        ret, frame = cap.read()

        if not ret:
            break
        if ret:
            print("Resolución:", frame.shape)
        corrected = cv2.undistort(frame,K,dist_coeffs,None,new_K)

        # Efecto espejo
        original = cv2.flip(frame, 1)
        corrected = cv2.flip(corrected, 1)

        # Reducir visualización
        original = cv2.resize(original, (960, 540))
        corrected = cv2.resize(corrected, (960, 540))

        cv2.imshow("Camara original", original)
        cv2.imshow("Camara corregida", corrected)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(camera_index=0)
