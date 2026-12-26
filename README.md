# gpx-3d-flyover

[Español](README.es.md)

Turns the file recorded by a sports watch (GPX, FIT or TCX) into a 3D flyover video of a mountain hike, with live data,
place names and an elevation profile. Before drawing anything it works out **which parts of the GPS track are real** and
rebuilds the rest along actual trails.

![Flyover of the demo hike](img/demo.gif)

*Eight seconds of the demo video. Orange: measured by the watch. Yellow: rebuilt along trails.*

![Demo: GPS track in colour, rebuilt route in white](img/map-demo.jpg)

*Invented demo hike in Peñalara (Madrid). Colour: what the watch recorded, labelled in minutes. After losing signal, the
GPS comes back 638 m away and draws a route nobody walked (orange and red). White: the route the program chose. Cyan:
OpenStreetMap trails.*

In this demo the true route is known: the rebuilt one stays within 25 m of it all the way; the raw GPS does so for 61 % of
its length.

> **Scope:** Spain only (it uses the terrain and aerial imagery of the Spanish mapping agency, IGN). The command line, the
> messages and the text in the video are in Spanish.

![Title, climb, highest point and closing card](img/frames.jpg)

## How it decides what is real

A watch that loses signal in a tunnel or under a cliff can come back hundreds of metres off and drift for an hour while
looking perfectly healthy. Snapping that track to the nearest trail gives a clean line in the wrong place.

`r3d/reconstruir.py` runs a Viterbi search over the trail network. At each moment the hiker is at some point of the network
and the GPS is in one of three states:

| State | Meaning | What counts |
|---|---|---|
| good | on the trail, and the GPS says so | distance between both |
| displaced | on the trail, but the GPS is elsewhere | shape of the track and metres walked according to the watch, not the position |
| free | really off trail | the GPS, unless it jumps or crosses a cliff |

The cheapest sequence for the whole hike wins. A second pass in reverse gives the **margin**: how much more expensive the
best alternative route is. With a small margin the program flags that stretch as doubtful (`DUDOSO`) instead of guessing
silently. It is plain computation: no machine learning, no randomness.

### Test bench

Simulated hikes along real trails in five mountain areas, with injected GPS faults. A case is right when at least 95 % of
the result is within 25 m of the true route, and vice versa. "Snapping" is this project's previous method.

| Fault | Cases | Right with snapping | Right now |
|---|---|---|---|
| none | 15 | 15 | 15 |
| jump, then slow drift | 15 | 0 | 15 |
| displaced track | 15 | 1 | 15 |
| signal lost | 15 | 14 | 14 |
| real off-trail shortcut | 15 | 15 | 13 |
| **total** | **75** | **45** | **72** |

Of the three failures, one is flagged and two are silent. Of the 72 right ones, 18 are flagged as doubtful anyway. The
faults are simulated, so real recordings may behave differently. To reproduce the table (≈ 1 min on 6 cores, plus the first
download):

```sh
python tests/banco/banco.py datos-banco --n 3 --semilla 7 --antes
```

## Requirements

Developed and used on Linux (Ubuntu); not tested on other systems.

- Python (tested with 3.14 only), and `pip install -r requirements.txt`
- [Blender](https://www.blender.org/) 5.0 on the `PATH`, with a GPU that can run EEVEE (an integrated one is enough)
- `ffmpeg` (with `ffprobe`), `curl` and the Lato font: `sudo apt install ffmpeg curl fonts-lato`
- About 7 GiB of free memory while rendering, and 1-2 GB of disk per route

## Usage

```sh
python ruta3d.py nuevo hike.gpx my-hike --titulo "Peñalara" --subtitulo "From Cotos"
python ruta3d.py preparar my-hike   # downloads, route, figures, map and chart (2-4 min)
python ruta3d.py prueba my-hike     # sheet with 10 sample frames
python ruta3d.py terminar my-hike   # full render and MP4 (1-2 s per frame on an integrated GPU)
python ruta3d.py limpiar my-hike    # delete frames and tiles, keep the results
```

Everything goes to `rutas/my-hike/` (another base folder with `RUTA3D_BASE`): the video, `ruta.gpx` (corrected track),
`rendimiento.png` (effort chart), `cifras.json` and `mapa.png`. **Look at `mapa.png` after `preparar`**: if the white line
is not where you walked, fix it in `ruta.json` and run `preparar` again. An interrupted render continues where it stopped.

FIT is better than GPX when you can choose: it carries the watch speed, which helps when the GPS is displaced.

### Try it without a hike of your own

```sh
python ejemplos/inventar.py datos-banco demo.gpx --zona penalara --averia salto --semilla 1
python ruta3d.py nuevo demo.gpx demo --titulo "Demo"
python ruta3d.py preparar demo
```

`demo-real.gpx` holds the true route, to compare.

### `ruta.json`

| Key | What it is |
|---|---|
| `titulo`, `subtitulo`, `fecha`, `alto` | texts; `alto` names the highest point |
| `nieve` | `null`, or `{"manchas": m, "continua": m}`: altitudes (m) where simulated snow starts and becomes continuous |
| `sitios`, `ocultar` | places to add (`{"Name": [lat, lon]}`) and OpenStreetMap names to hide |
| `segundos` | length of `inicio`, `subida`, `alto`, `bajada`, `final`, in seconds |
| `vmax` | highest believable speed, m/s |
| `fc_max`, `fc_reposo`, `tmb_kcal_dia` | maximum and resting heart rate (bpm) and basal metabolic rate (kcal/day) |
| `encaje` | `false` keeps the smoothed GPS instead of using trails (towns, flat routes) |
| `tramos` | manual corrections by time: `{"t": [from_s, to_s], "modo": "sendero", "por": [[lat, lon], …]}` or `"modo": "quieto"` |

## Limitations

- A real shortcut running parallel to a trail, 60-160 m away, may be moved onto the trail without warning.
- If the GPS ends up displaced, it assumes that the hike finishes near its start.
- The scene can be at most 26 km wide, and the file needs timestamps.
- The camera is designed for going up and down a mountain. Traverses and flat routes work, but have been tested less.

## Privacy

Your track stays on your computer. The map servers (IGN and public Overpass instances) only receive the bounding box of the
area, with a margin.

## Tests

```sh
python -m unittest discover -s tests   # no network, no Blender
```

## Data and licence

The code is under the [MIT licence](LICENSE). The map data is not part of it, and what you publish must credit it:

- Terrain (MDT) and aerial imagery (PNOA): © Instituto Geográfico Nacional de España, CC BY 4.0,
  [scne.es](https://www.scne.es/).
- Trails and place names: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.

The video's closing card already includes a short credit.
