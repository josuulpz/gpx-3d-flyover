"""Lee un FIT, TCX o GPX y deja un diccionario de vectores por muestra. No escribe nada."""
import datetime as dt
import re

import numpy as np

from .fit import decodificar

EPOCH_FIT = 631065600


def _iso(t):
    return dt.datetime.fromisoformat(t.replace('Z', '+00:00')).timestamp()


def _fit(ruta):
    m = decodificar(ruta); k = 180 / 2**31
    f = lambda r, c, g: np.nan if r.get(c) is None else g(r[c])
    filas = [(r[253] + EPOCH_FIT, f(r, 0, lambda v: v * k), f(r, 1, lambda v: v * k), f(r, 2, lambda v: v / 5 - 500),
              f(r, 3, float), f(r, 6, lambda v: v / 1000)) for r in m[20]]
    ses = m[18][0] if m.get(18) else {}; act = m[34][0] if m.get(34) else {}
    tz = act[5] - act[253] if act.get(5) and act.get(253) else None
    pausas = sum(1 for e in m.get(21, []) if e.get(0) == 0 and e.get(1) == 4)
    return filas, dict(tz=tz, kcal=ses.get(11), dist_reloj=(ses.get(9) or 0) / 100, sube_reloj=ses.get(22),
                       baja_reloj=ses.get(23), crono=(ses.get(8) or 0) / 1000, pausas=max(0, pausas - 1))


def _xml(ruta):
    filas = []
    with open(ruta, encoding='utf-8') as g: t = g.read()
    if '<TrainingCenterDatabase' in t:
        for b in re.findall(r'<Trackpoint>(.*?)</Trackpoint>', t, re.S):
            g = lambda p: (lambda q: float(q[1]) if q else np.nan)(re.search(p, b))
            filas.append((_iso(re.search(r'<Time>([^<]+)', b)[1]), g(r'<LatitudeDegrees>([^<]+)'), g(r'<LongitudeDegrees>([^<]+)'),
                          g(r'<AltitudeMeters>([^<]+)'), g(r'<HeartRateBpm[^>]*>\s*<Value>([^<]+)'), g(r'Speed>([^<]+)')))
        k = re.findall(r'<Calories>(\d+)', t)
        return filas, dict(kcal=sum(map(int, k)) or None)
    for lat, lon, b in re.findall(r'<trkpt\s+lat="([^"]+)"\s+lon="([^"]+)"[^>]*>(.*?)</trkpt>', t, re.S):
        g = lambda p: (lambda q: float(q[1]) if q else np.nan)(re.search(p, b)); h = re.search(r'<time>([^<]+)', b)
        if h: filas.append((_iso(h[1]), float(lat), float(lon), g(r'<ele>([^<]+)'), g(r'hr>([^<]+)'), np.nan))
    return filas, {}


def leer(ruta):
    with open(ruta, 'rb') as g: es_fit = g.read(12)[8:12] == b'.FIT'
    filas, extra = _fit(ruta) if es_fit else _xml(ruta)
    if not filas: raise SystemExit('El archivo no trae puntos con hora: no se puede hacer el vídeo.')
    a = np.array(sorted(filas, key=lambda r: r[0]), float); a = a[np.r_[True, np.diff(a[:, 0]) > 0]]
    if np.isfinite(a[:, 1]).sum() < 50: raise SystemExit('El archivo no trae GPS (¿actividad de interior?).')
    t0 = a[0, 0]
    if extra.get('tz') is None:
        from zoneinfo import ZoneInfo
        extra['tz'] = dt.datetime.fromtimestamp(t0, ZoneInfo('Europe/Madrid')).utcoffset().total_seconds()
    extra.setdefault('crono', a[-1, 0] - t0)
    return dict(t=a[:, 0] - t0, lat=a[:, 1], lon=a[:, 2], alt=a[:, 3], fc=a[:, 4], v=a[:, 5], t0=t0), extra
