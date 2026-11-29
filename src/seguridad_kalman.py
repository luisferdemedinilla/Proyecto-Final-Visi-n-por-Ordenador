"""Secuencia de teclas mediante MeanShift y filtro de Kalman (apartado D).

Coloca el teclado impreso con al menos tres marcadores ArUco visibles.
Coloca una marca de color vivo en la punta del dedo. Pulsa S y selecciona
la marca con el raton; confirma la seleccion con Espacio o Enter.
"""
import argparse
import cv2
import numpy as np

# Usamos las funciones de camara_superior, para detectar el teclado y las teclas 
from camara_superior import (ABAJO, ARRIBA, DERECHA, IZQUIERDA, NOTAS,diccionario, localizar_teclado, tecla_en,)
from piano import Piano

# Calibración de la cámara del móvil
CAMERA_MATRIX = np.array([
    [1298.46865, 0.0, 639.526280],
    [0.0, 1300.87102, 403.905814],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

DIST_COEFFS = np.array([
    0.258591486,
    -1.45966923,
    0.0181630658,
    -0.000856364791,
    3.07275081
], dtype=np.float64)

# Resolución de la cámara móvil 
CALIB_WIDTH = 1280
CALIB_HEIGHT = 720

# Secuencia que se tiene que tocar 
SECUENCIA = ["Do4", "Mi4", "Sol4", "Do5"]


VENTANA = "Seguridad - MeanShift y Kalman"
CRITERIO = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1)

# Función que crea el filtro de Kalman 
def crear_filtro(x, y):
    filtro = cv2.KalmanFilter(4, 2)
    
    # Inicializamos el estado del filtro de Kalman 
    filtro.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    filtro.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],[0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    filtro.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

    filtro.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2
    filtro.errorCovPost = np.eye(4, dtype=np.float32)
    filtro.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return filtro


def solicitar_acceso(piano, indice=1):
    
    # Usamos el detector para detectar el piano 
    detector = cv2.aruco.ArucoDetector(diccionario()) 
    camara = cv2.VideoCapture(indice, cv2.CAP_MSMF) # Abrimos la cámara superior 
 
    # Estas variables nos sirven para controlar el acceso y controlar si el usuario puede acceder al piano o no. 
    histograma = ventana = filtro = None
    progreso = 0 # Número de notas correctas introducidas
    preparada = True # Indica si podemos aceptar una nueva nota 
    completada = False # Indica si se ha completado la secuencia 
    error = False  # Nota incorrecta
    candidato = None
    consecutivos = 0 # Queremos que el dedo esté sobre la nota durante al menos 3 fotogramas
    ventana_abierta = False
    try:
        # Comprobamos que la cámara se ha abierto correctamente y solicitamos la resolución con la que fue calibrada
        if not camara.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {indice}")
        camara.set(cv2.CAP_PROP_FRAME_WIDTH, CALIB_WIDTH)
        camara.set(cv2.CAP_PROP_FRAME_HEIGHT, CALIB_HEIGHT)
        
        # Calculamos la nuca matriz intrínseca que utilizaremos para calibrar 
        new_K, _ = cv2.getOptimalNewCameraMatrix(CAMERA_MATRIX,DIST_COEFFS,(CALIB_WIDTH, CALIB_HEIGHT),0,(CALIB_WIDTH, CALIB_HEIGHT))
        cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        ventana_abierta = True
        cv2.resizeWindow(VENTANA, 1100, 660)
        
        # Bucle donde se hace la captura continúa de imágenes 
        while True:
            ok, imagen = camara.read()
            if not ok:
                raise RuntimeError(f"La cámara {indice} ha dejado de entregar imágenes")
            
            # Corregimos la imagen 
            imagen = cv2.undistort(imagen,CAMERA_MATRIX,DIST_COEFFS,None,new_K)
            # Localizamos el teclado 
            matriz = localizar_teclado(detector, imagen)
            vista = imagen.copy()
            punto = None
            estado = "Pulsa S y selecciona la marca de color"
            if histograma is not None: # Solo empezamos a seguir si se ha seleccionado la marca 
                
                # Convertimos el frame a HSV 
                hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
                
                proyeccion = cv2.calcBackProject([hsv], [0], histograma, [0, 180], 1)
                # Usamos estas máscaras para que el sistema distinga la marca mejor
                saturados = cv2.inRange(hsv, (0, 70, 50), (180, 255, 255))
                proyeccion = cv2.bitwise_and(proyeccion, saturados)
                
                # Aplicamos el algoritmo MeanShift 
                _, ventana = cv2.meanShift(proyeccion, ventana, CRITERIO)
                x, y, w, h = ventana
                # No aceptar una prediccion si no hay suficientes pixeles observados.
                region = proyeccion[y:y + h, x:x + w]
                
                # Comprobamos que la marca sigue siendo viable
                if region.size and np.mean(region) >= 30:
                    cx, cy = x + w / 2, y + h / 2
                    filtro.predict() # Predecimos la posición del dedo usando Kalman 
                    
                    corregido = filtro.correct(np.array([[cx], [cy]], np.float32)) # Corregimos la predicción
                    punto = (int(corregido[0, 0]), int(corregido[1, 0]))
                    
                    # Dibujamos los resultados 
                    cv2.rectangle(vista, (x, y), (x + w, y + h), (255, 180, 0), 2)
                    cv2.circle(vista, punto, 7, (0, 0, 255), -1)
                    estado = "Marca detectada"
                else: # Si la marca no es suficientemente fiable, se necesita localizar la marca de nuevo
                    histograma = ventana = filtro = None
                    preparada = False
                    progreso = 0
                    error = False
                    consecutivos = 0
                    candidato = None
                    estado = "Marca perdida: pulsa S para seleccionarla de nuevo"


            nota = None
            if matriz is None:
                preparada = False
                candidato, consecutivos = None, 0
                
            # Calculamos en que tecla está el dedo 
            elif punto is not None:
                punto_papel = cv2.perspectiveTransform(np.float32([[punto]]), matriz)
                nota = tecla_en(*punto_papel[0, 0])

            # Tres imagenes consecutivas reducen los cambios por ruido en los bordes.
            if matriz is not None and punto is not None:
                if nota == candidato:
                    consecutivos += 1
                else:
                    candidato, consecutivos = nota, 1
                if consecutivos >= 3:
                    if nota is None:
                        preparada = True
                    elif preparada and not completada:
                        preparada = False
                        piano.reproducir(nota)
                        if nota == SECUENCIA[progreso]:
                            progreso += 1
                            error = False
                            completada = progreso == len(SECUENCIA)
                        else:
                            progreso = 0
                            error = True
            if completada:
                estado = "Acceso autorizado"
            elif matriz is None:
                estado = "Muestra al menos 3 marcadores del teclado"
            elif error:
                estado = "Tecla incorrecta: vuelve a empezar"
            
            # Mostramos la tecla que se está tocando por pantalla 
            if nota is not None:
                ancho_tecla = (DERECHA - IZQUIERDA) / len(NOTAS)
                x0 = IZQUIERDA + NOTAS.index(nota) * ancho_tecla
                x1 = x0 + ancho_tecla
                borde_papel = np.float32([[(x0, ARRIBA), (x1, ARRIBA), (x1, ABAJO), (x0, ABAJO),]])
                borde = cv2.perspectiveTransform(borde_papel, np.linalg.inv(matriz))
                cv2.polylines(vista, [borde.astype(np.int32)], True, (0, 220, 0), 2)
            for linea, texto in enumerate((estado,
                    f"Secuencia: {progreso}/{len(SECUENCIA)}  |  S: seleccionar  R: reiniciar  Q: salir",
                    "Orden: " + " -> ".join(SECUENCIA))):
                cv2.putText(vista, texto, (10, 30 + linea * 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(VENTANA, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (27, ord("q")) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                return False
            
            # Si se completa correctamente la secuencia 
            if completada:
                return True
            if tecla == ord("r"):
                progreso, preparada, completada, error = 0, False, False, False
                candidato, consecutivos = None, 0
            if tecla == ord("s"):
                # Seleccion sobre el fotograma original, sin las teclas dibujadas.
                x, y, w, h = cv2.selectROI(VENTANA, imagen, False, False)
                if w and h:
                    hsv = cv2.cvtColor(imagen[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
                    mascara = cv2.inRange(hsv, (0, 70, 50), (180, 255, 255))
                    if cv2.countNonZero(mascara) < w * h * 0.15:
                        print("Selecciona una marca de color vivo, con poca piel o fondo")
                        continue
                    histograma = cv2.calcHist([hsv], [0], mascara, [180], [0, 180])
                    cv2.normalize(histograma, histograma, 0, 255, cv2.NORM_MINMAX)
                    ventana = (x, y, w, h)
                    filtro = crear_filtro(x + w / 2, y + h / 2)
                    progreso, preparada, completada, error = 0, False, False, False
                    candidato, consecutivos = None, 0
    finally:
        camara.release()
        if ventana_abierta:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camara", type=int, default=1)
    args = parser.parse_args()
    piano = Piano()
    try:
        solicitar_acceso(piano, args.camara)
    finally:
        piano.cerrar()


if __name__ == "__main__":
    main()
