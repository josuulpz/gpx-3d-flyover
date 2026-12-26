# gpx-3d-flyover

[English](README.md)

Convierte el archivo de un reloj deportivo (GPX, FIT o TCX) en un vídeo 3D de una salida de monte, con datos en vivo,
nombres de los sitios y perfil de altitud. Antes de dibujar nada decide **qué partes del GPS son reales** y reconstruye el
resto por senderos que existen.

![Vuelo sobre la ruta de la demo](img/demo.gif)

*Ocho segundos del vídeo de la demo. En naranja, lo medido por el reloj; en amarillo, lo reconstruido por senderos.*

![Demo: GPS en color y ruta reconstruida en blanco](img/map-demo.jpg)

*Caminata inventada en Peñalara (Madrid). En color, lo que grabó el reloj, con el minuto. Tras quedarse sin señal, el GPS
reaparece a 638 m y dibuja una ruta que nadie anduvo (naranja y rojo). En blanco, la ruta que elige el programa. En cian,
los senderos de OpenStreetMap.*

En esta demo se conoce la ruta verdadera: la reconstruida va siempre a menos de 25 m de ella; el GPS original, en el 61 %
de su longitud.

> **Alcance:** solo España (usa el relieve y la ortofoto del IGN). Las órdenes, los mensajes y los rótulos del vídeo están
> en español.

![Portada, subida, punto más alto y ficha final](img/frames.jpg)

## Cómo decide qué es real

Un reloj que pierde la señal en un túnel o bajo una pared puede reaparecer a cientos de metros y tardar una hora en volver,
sin que nada en el archivo lo delate. Llevar esa traza al sendero más cercano da una línea limpia en el sitio equivocado.

`r3d/reconstruir.py` hace una búsqueda de Viterbi sobre la red de senderos. En cada momento la persona está en un punto de
la red y el GPS, en uno de tres estados:

| Estado | Qué significa | Qué cuenta |
|---|---|---|
| bien | va por el sendero y el GPS lo dice | la distancia entre los dos |
| desplazado | va por el sendero, pero el GPS está en otro sitio | la forma de la traza y los metros según el reloj, no la posición |
| libre | va de verdad fuera de sendero | el GPS, salvo que salte o cruce una pared |

Gana la secuencia más barata de toda la ruta. Una segunda pasada en sentido contrario da el **margen**: cuánto más cara es
la mejor ruta alternativa. Con poco margen, el programa marca el tramo como `DUDOSO` en vez de callárselo. Es cálculo puro:
sin aprendizaje automático ni azar.

### Banco de pruebas

Caminatas simuladas por senderos reales de cinco zonas de montaña, con averías de GPS añadidas. Un caso está bien si al
menos el 95 % del resultado queda a menos de 25 m de la ruta verdadera, y al revés. «Encaje simple» es el método anterior
de este mismo proyecto.

| Avería | Casos | Bien con encaje simple | Bien ahora |
|---|---|---|---|
| ninguna | 15 | 15 | 15 |
| salto y vuelta lenta | 15 | 0 | 15 |
| traza desplazada | 15 | 1 | 15 |
| sin señal | 15 | 14 | 14 |
| atajo real fuera de sendero | 15 | 15 | 13 |
| **total** | **75** | **45** | **72** |

De los tres fallos, uno avisa y dos no. De los 72 aciertos, 18 salen además como dudosos. Las averías son simuladas: con
grabaciones reales el resultado puede ser distinto. Para repetir la tabla (≈ 1 min con 6 núcleos, más la primera descarga):

```sh
python tests/banco/banco.py datos-banco --n 3 --semilla 7 --antes
```

## Requisitos

Desarrollado y usado en Linux (Ubuntu); sin probar en otros sistemas.

- Python (probado solo con 3.14) y `pip install -r requirements.txt`
- [Blender](https://www.blender.org/) 5.0 en el `PATH`, con una gráfica capaz de usar EEVEE (basta una integrada)
- `ffmpeg` (con `ffprobe`), `curl` y la fuente Lato: `sudo apt install ffmpeg curl fonts-lato`
- Unos 7 GiB de memoria libre durante el render y 1-2 GB de disco por ruta

## Uso

```sh
python ruta3d.py nuevo salida.gpx mi-ruta --titulo "Peñalara" --subtitulo "Desde Cotos"
python ruta3d.py preparar mi-ruta   # descargas, ruta, cifras, mapa y gráfica (2-4 min)
python ruta3d.py prueba mi-ruta     # hoja con 10 fotogramas de muestra
python ruta3d.py terminar mi-ruta   # render completo y MP4 (1-2 s por fotograma con una gráfica integrada)
python ruta3d.py limpiar mi-ruta    # borra fotogramas y teselas, conserva el resultado
```

Todo queda en `rutas/mi-ruta/` (otra carpeta base con `RUTA3D_BASE`): el vídeo, `ruta.gpx` (traza corregida),
`rendimiento.png` (gráfica del esfuerzo), `cifras.json` y `mapa.png`. **Mira `mapa.png` después de `preparar`**: si la línea
blanca no va por donde anduviste, corrígelo en `ruta.json` y repite `preparar`. Un render cortado sigue donde se quedó.

Si puedes elegir, mejor FIT que GPX: trae la velocidad del reloj, que ayuda cuando el GPS está desplazado.

### Probarlo sin una ruta propia

```sh
python ejemplos/inventar.py datos-banco demo.gpx --zona penalara --averia salto --semilla 1
python ruta3d.py nuevo demo.gpx demo --titulo "Demo"
python ruta3d.py preparar demo
```

`demo-real.gpx` trae la ruta verdadera, para comparar.

### `ruta.json`

| Clave | Qué es |
|---|---|
| `titulo`, `subtitulo`, `fecha`, `alto` | textos; `alto` es el nombre del punto más alto |
| `nieve` | `null` o `{"manchas": m, "continua": m}`: altitudes (m) donde empieza la nieve simulada y donde ya es continua |
| `sitios`, `ocultar` | sitios que añadir (`{"Nombre": [lat, lon]}`) y nombres de OpenStreetMap que quitar |
| `segundos` | duración de `inicio`, `subida`, `alto`, `bajada` y `final`, en segundos |
| `vmax` | velocidad máxima creíble, en m/s |
| `fc_max`, `fc_reposo`, `tmb_kcal_dia` | pulso máximo y en reposo (lpm) y metabolismo basal (kcal/día) |
| `encaje` | `false` deja el GPS suavizado, sin llevarlo a senderos (ciudad, rutas llanas) |
| `tramos` | correcciones a mano por tiempo: `{"t": [desde_s, hasta_s], "modo": "sendero", "por": [[lat, lon], …]}` o `"modo": "quieto"` |

## Límites

- Un atajo real paralelo a un sendero, a 60-160 m, puede acabar en el sendero sin avisar.
- Si el GPS termina desplazado, supone que la ruta acaba cerca de la salida.
- La escena puede medir como mucho 26 km de lado y el archivo necesita horas.
- La cámara está pensada para subir y bajar un monte. Las travesías y las rutas llanas funcionan, pero están menos probadas.

## Privacidad

La traza no sale de tu ordenador. Los servidores de mapas (IGN e instancias públicas de Overpass) solo reciben el recuadro
de la zona, con un margen.

## Pruebas

```sh
python -m unittest discover -s tests   # sin red ni Blender
```

## Datos y licencia

El código tiene [licencia MIT](LICENSE). Los datos de los mapas no forman parte de él y hay que citarlos en lo que publiques:

- Relieve (MDT) y ortofoto (PNOA): © Instituto Geográfico Nacional de España, CC BY 4.0, [scne.es](https://www.scne.es/).
- Senderos y nombres: © [colaboradores de OpenStreetMap](https://www.openstreetmap.org/copyright), ODbL.

La ficha final del vídeo ya lleva una cita breve.
