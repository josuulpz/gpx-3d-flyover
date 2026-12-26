"""Inventa el GPX de una caminata con el GPS averiado, para probar la herramienta sin usar una ruta de nadie.

  python ejemplos/inventar.py DATOS salida.gpx [--zona penalara] [--averia salto] [--semilla 0]

Anda por senderos reales de OpenStreetMap, pero nadie ha hecho esa ruta. Escribe también salida-real.gpx con la verdad."""
import argparse
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests', 'banco'))
import banco
from r3d import encajar, geo


def gpx(f, la, lo, t):
    h = lambda s: (dt.datetime(2026, 6, 1, 7, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=float(s))).strftime('%Y-%m-%dT%H:%M:%SZ')
    open(f, 'w').write('<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="inventar" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>\n' + '\n'.join(f'<trkpt lat="{a:.7f}" lon="{b:.7f}"><time>{h(s)}</time></trkpt>' for a, b, s in zip(la, lo, t)) + '\n</trkseg></trk></gpx>\n')


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('datos'); p.add_argument('salida'); p.add_argument('--zona', default='penalara', choices=banco.ZONAS); p.add_argument('--averia', default='salto', choices=banco.AVERIAS); p.add_argument('--semilla', type=int, default=0); a = p.parse_args()
red, alt, dentro = banco.zona(a.datos, a.zona); az = np.random.default_rng(a.semilla); V, d = banco.simular(banco.paseo(red, dentro, az), alt, az, a.averia, False); k = np.isfinite(d['lat'])
gpx(a.salida, d['lat'][k], d['lon'][k], d['t'][k]); la, lo = geo.inversa(V[:, 0], V[:, 1], float(d['lat'][k][0]), float(d['lon'][k][0])); gpx(os.path.splitext(a.salida)[0] + '-real.gpx', la, lo, np.linspace(0, d['t'][-1], len(la)))
z = alt(V[:, 0], V[:, 1]); print(f'{encajar.largo(V) / 1000:.1f} km, de {z.min():.0f} a {z.max():.0f} m')
