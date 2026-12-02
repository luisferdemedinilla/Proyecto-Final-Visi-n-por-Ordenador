Proyecto final de la asignatura de **Visión por Ordenador I** de la Escuela Técnica Superior de Ingeniería ICAI, Universidad Pontificia Comillas.

El archivo que hay que ejecutar es src/main.py

## Descripción del proyecto

Virtual Piano es un sistema interactivo que permite tocar un piano virtual sobre una plantilla impresa en papel mediante técnicas de visión por ordenador, sin necesidad de utilizar sensores físicos de contacto ni componentes electrónicos en el teclado.

El sistema utiliza dos cámaras que trabajan conjuntamente para identificar la tecla sobre la que se encuentra cada dedo y determinar si se está produciendo una pulsación. Esta información permite reproducir las notas musicales correspondientes en tiempo real.

Además, se ha desarrollado un sistema de control de acceso basado en una secuencia musical y una interfaz gráfica que permite visualizar el funcionamiento completo del piano.

##  Funcionalidades

- Localización automática del teclado mediante marcadores ArUco.
- Calibración y corrección de la distorsión de ambas cámaras.
- Detección y seguimiento de los dedos de ambas manos.
- Identificación de las teclas mediante transformaciones de perspectiva.
- Detección de pulsaciones mediante una cámara frontal.
- Reproducción simultánea de varias notas musicales.
- Sistema de control de acceso mediante MeanShift y filtro de Kalman.
- Interfaz gráfica con visualización de ambas cámaras, notas activas y FPS.
- Posibilidad de reiniciar la sesión desde la interfaz.

## Funcionamiento del sistema

El proyecto se divide en cinco módulos principales.

### 1. Calibración de las cámaras

Se realiza una calibración individual de cada cámara mediante imágenes de un patrón de tablero de ajedrez.

A partir de estas imágenes se obtienen:

- La matriz de parámetros intrínsecos de cada cámara.
- Los coeficientes de distorsión radial y tangencial.

Estos parámetros se utilizan para corregir las imágenes capturadas antes de realizar su procesamiento, mejorando la precisión geométrica del sistema.

### 2. Cámara superior: identificación de teclas

La cámara superior se encarga de determinar sobre qué tecla se encuentra cada dedo.

Para ello:

1. Se detectan los marcadores ArUco situados alrededor del teclado.
2. Se calcula una homografía entre la imagen capturada y la plantilla original.
3. Se detectan las manos y las posiciones de los dedos mediante MediaPipe Hand Landmarker.
4. Se transforman las coordenadas de los dedos al sistema de referencia del teclado.
5. Se identifica la nota musical correspondiente a cada posición.

El uso de marcadores ArUco permite localizar el teclado aunque cambie su posición u orientación dentro del campo de visión de la cámara.

### 3. Cámara frontal: detección de pulsaciones

La cámara frontal permite distinguir entre un dedo situado sobre una tecla y un dedo que se encuentra en la zona de contacto con el teclado.

Al comenzar la sesión, el usuario selecciona dos puntos de referencia que delimitan verticalmente dicha zona.

Mediante MediaPipe se obtiene la posición de las puntas de los dedos y se comprueba si estas se encuentran dentro de la región de contacto establecida.

La combinación de ambas cámaras permite determinar qué nota debe reproducirse y en qué momento.

### 4. Sistema de seguridad

Antes de acceder al piano, el usuario debe introducir correctamente una secuencia de notas musicales.

El sistema de seguimiento de la marca de color utiliza:

- Conversión de las imágenes al espacio de color HSV.
- Cálculo del histograma de color.
- Retroproyección del histograma.
- Algoritmo MeanShift para localizar la marca.
- Filtro de Kalman para estimar y estabilizar su posición.
- Homografía para identificar la tecla seleccionada.

Una vez introducida correctamente la secuencia, se autoriza el acceso al piano.

Este módulo constituye una demostración de control de acceso mediante técnicas clásicas de visión por ordenador.

### 5. Interfaz gráfica y reproducción de sonido

La interfaz gráfica, desarrollada mediante Pygame, integra los distintos módulos del proyecto en una única aplicación.

Permite visualizar:

- La imagen procesada de la cámara superior.
- La imagen procesada de la cámara frontal.
- El teclado virtual.
- Las notas musicales activas.
- La tasa de fotogramas por segundo (FPS).
- El estado de acceso al sistema.

La reproducción de sonido se realiza mediante archivos WAV y permite mantener varias notas activas simultáneamente.



## Estructura del repositorio

```text
.
├── src/
│   ├── main.py
│   ├── camara_superior.py
│   ├── camara_frontal.py
│   ├── detectar_dedos_superior.py
│   ├── seguridad_kalman.py
│   ├── interfaz.py
│   ├── piano.py
│   ├── hand_landmarker.task
│   ├── calibracion_movil.ipynb
│   └── calibracion_ordenador.ipynb
│
├── sounds/
├── data_calibracion_iphone/
├── data_calibracion_ordenador/
├── assets/
├── template/
├── Lab_Project.pdf
└── README.md
```

| Archivo o directorio | Descripción |
|---|---|
| `main.py` | Programa principal e integración de todos los módulos. |
| `camara_superior.py` | Localización del teclado e identificación de las notas. |
| `camara_frontal.py` | Detección de las pulsaciones. |
| `detectar_dedos_superior.py` | Script auxiliar para la detección de dedos. |
| `seguridad_kalman.py` | Sistema de control de acceso mediante MeanShift y Kalman. |
| `interfaz.py` | Interfaz gráfica del usuario. |
| `piano.py` | Gestión y reproducción de sonidos musicales. |
| `hand_landmarker.task` | Modelo de MediaPipe para la detección de manos. |
| `calibracion_*.ipynb` | Notebooks utilizados para la calibración de las cámaras. |
| `sounds/` | Archivos de audio correspondientes a las notas musicales. |
| `data_calibracion_*/` | Imágenes utilizadas para la calibración. |
| `Lab_Project.pdf` | Guion original del proyecto. |

## Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal de programación. |
| OpenCV | Procesamiento de imágenes y visión por ordenador. |
| MediaPipe | Detección de manos y puntos anatómicos. |
| NumPy | Operaciones matriciales y transformaciones geométricas. |
| ArUco | Localización automática del teclado. |
| MeanShift | Seguimiento de objetos mediante información de color. |
| Filtro de Kalman | Estimación y estabilización de la posición. |
| Pygame | Interfaz gráfica y reproducción de audio. |
| Jupyter Notebook | Calibración y análisis de las cámaras. |



## Librerías utilizadas

Para el desarrollo del proyecto se han utilizado las siguientes librerías de Python:

- **OpenCV (`cv2`):** procesamiento de imágenes, calibración y corrección de la distorsión de las cámaras, detección de marcadores ArUco, cálculo de homografías e implementación de los algoritmos MeanShift y filtro de Kalman.

- **MediaPipe:** detección de las manos y localización de los puntos anatómicos de los dedos para identificar las teclas y detectar las pulsaciones.

- **NumPy:** operaciones matriciales, tratamiento de coordenadas y cálculos matemáticos asociados al procesamiento de imágenes.

- **Pygame:** reproducción simultánea de notas musicales y desarrollo de la interfaz gráfica del piano.

- **Time:** gestión de las marcas temporales durante el procesamiento de los fotogramas.

- **Pathlib:** gestión de las rutas de los archivos y recursos del proyecto.

- **Argparse:** configuración de parámetros y opciones de ejecución desde la línea de comandos.

El modelo `hand_landmarker.task` y los archivos de sonido ya están incluidos en el repositorio.

### 4. Preparar el hardware

Para utilizar el sistema se necesita:

- Un ordenador.
- Dos cámaras conectadas al ordenador.
- Una plantilla impresa del teclado con marcadores ArUco.

La configuración de cámaras utilizada en el proyecto es la siguiente:

| Cámara | Índice | Resolución |
|---|---:|---:|
| Frontal | 0 | 1920 × 1080 |
| Superior | 1 | 1280 × 720 |

Los índices pueden variar dependiendo del dispositivo utilizado. En ese caso, será necesario modificarlos en `main.py`.

La implementación actual está configurada para Windows mediante el backend Microsoft Media Foundation (`cv2.CAP_MSMF`).

Si se utilizan cámaras diferentes a las originales, será recomendable realizar una nueva calibración y actualizar sus parámetros.


### Instrucciones de uso

1. Colocar las cámaras en sus respectivas posiciones.
2. Ejecutar el programa principal.
3. Pulsar `S` y seleccionar la marca de color para inicializar el seguimiento.
4. Introducir la secuencia musical indicada por el sistema, retirando la marca de las teclas entre cada nota.
5. Una vez autorizado el acceso, seleccionar los dos puntos de referencia de la cámara frontal y pulsar `Enter`.
6. Comenzar a tocar el piano.
7. Utilizar el botón **Reiniciar sesión** para volver al sistema de acceso.

##  Notas disponibles

El teclado implementado permite reproducir ocho notas naturales, abarcando una octava completa:

| Do4 | Re4 | Mi4 | Fa4 | Sol4 | La4 | Si4 | Do5 |
|---|---|---|---|---|---|---|---|

El sistema permite detectar varios dedos y reproducir distintas notas simultáneamente, haciendo posible la interpretación de acordes y melodías.

##  Resultados

El proyecto integra diferentes técnicas de visión por ordenador en una aplicación interactiva, combinando algoritmos clásicos de procesamiento de imágenes con modelos de detección de manos.

Se ha conseguido implementar un piano funcional capaz de identificar las teclas, detectar las pulsaciones y reproducir las notas correspondientes en tiempo real.

La incorporación de una interfaz gráfica facilita la interacción con el sistema y permite visualizar el procesamiento realizado por ambas cámaras.

El rendimiento depende principalmente de las condiciones de iluminación, la posición de las cámaras, la visibilidad de los marcadores y la capacidad de procesamiento del ordenador.
