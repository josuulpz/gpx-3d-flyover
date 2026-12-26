"""Banco de pruebas de la reconstrucción: caminatas inventadas por senderos reales con averías de GPS inyectadas.

  python tests/banco/banco.py DATOS [--n 6] [--zonas a,b] [--sin-velocidad] [--detalle]

La primera vez descarga el relieve y los senderos de cada zona a DATOS. Como la ruta verdadera se conoce, mide si el
resultado la sigue (≥ 95 % de cada una a menos de 25 m de la otra) y si avisa cuando no: lo grave es fallar en silencio."""
import argparse
import multiprocessing
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from r3d import descargar, encajar, geo, reconstruir

ZONAS = dict(anboto=(43.090, -2.600), penalara=(40.840, -3.955), ordesa=(42.650, -0.030), aitana=(38.650, -0.270), covadonga=(43.260, -4.980))
AVERIAS = 'limpia salto desplazada hueco fuera'.split()


def zona(D, n):
    la, lo = ZONAS[n]; d = f'{D}/{n}'; os.makedirs(d, exist_ok=True); x, y = map(float, geo.utm(la, lo)); m = 4000
    osm = descargar.senderos(d, la - .034, lo - .046, la + .034, lo + .046); Z, zx, zy = descargar.relieve(d, 'mdt5', 5, x - m, y - m, x + m, y + m); red = encajar.Red(osm)
    dentro = [i for i in red.ids if np.abs(red.xy[i] - [x, y]).max() < 2600]; return red, encajar.alturas(Z, zx, zy, 5.), dentro


def paseo(red, dentro, az):
    """Bucle por senderos de 4 a 14 km: sale de un punto, pasa por otros dos y vuelve, a ser posible por otro camino."""
    while True:
        a = dentro[az.integers(len(dentro))]; o = [i for i in (dentro[az.integers(len(dentro))] for _ in range(60)) if 1200 < np.hypot(*(red.xy[i] - red.xy[a])) < 3500]
        if len(o) < 2: continue
        T = [red.camino(u, v, tope=9000) for u, v in ((a, o[0]), (o[0], o[1]), (o[1], a))]
        if any(t is None or len(t) < 2 for t in T): continue
        R = np.vstack([T[0]] + [t[1:] for t in T[1:]]); R = R[np.r_[True, np.hypot(*np.diff(R, axis=0).T) > 1e-6]]
        if 4000 < encajar.largo(R) < 14000: return R


def simular(R, alt, az, averia, velocidad=True):
    """Datos de reloj (1 Hz) andando por R, con ruido de GPS correlado y una avería. Devuelve la ruta verdadera y los datos."""
    s, xy = encajar.densa(R)
    if averia == 'fuera':  # se sale de verdad: atajo suave de 300 a 700 m a campo través
        i = int(az.uniform(.25, .6) * len(s)); L = int(az.uniform(300, 700) / 2); i1 = min(len(s) - 5, i + L); A, B = xy[i], xy[i1]; n = max(3, int(np.hypot(*(B - A)) / 2)); w = np.linspace(0, 1, n); per = np.array([-(B - A)[1], (B - A)[0]]) / max(np.hypot(*(B - A)), 1)
        xy = np.vstack([xy[:i], A + (B - A) * w[:, None] + per * (az.choice([-1, 1]) * az.uniform(60, 160) * np.sin(np.pi * w))[:, None], xy[i1:]]); s, xy = encajar.densa(xy[np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-6]])
    p = np.gradient(gaussian_filter1d(alt(xy[:, 0], xy[:, 1]), 10), 2.); v = 1.25 * np.exp(-3.0 * np.abs(p + .05)) + .15; t = np.r_[0, np.cumsum(2. / ((v[1:] + v[:-1]) / 2))]
    for _ in range(az.integers(1, 4)): i = az.integers(len(t)); t[i:] += az.uniform(60, 900)  # paradas
    T = np.arange(0, t[-1]); q = np.interp(T, t, s); g = np.c_[np.interp(q, s, xy[:, 0]), np.interp(q, s, xy[:, 1])]; N = len(T)
    r = np.c_[[gaussian_filter1d(az.normal(size=N), 25, mode='wrap') for _ in range(2)]].T; g = g + r / r.std() * az.uniform(3, 6) + az.normal(size=(N, 2)) * .4
    vel = np.maximum(np.gradient(q) * az.uniform(.9, 1.05) + az.normal(size=N) * .1, 0); ok = np.ones(N, bool); a = int(az.uniform(.3, .7) * N); an = az.uniform(0, 2 * np.pi); u = np.array([np.cos(an), np.sin(an)])
    if averia == 'salto':  # como a la salida de un túnel: reaparece lejos y vuelve poco a poco, sin llegar del todo
        ok[a:a + az.integers(60, 200)] = False; k = np.arange(N) >= a; w = np.exp(-(np.arange(N) - a) / az.uniform(1500, 6000)); g[k] += (u * az.uniform(300, 1000))[None] * w[k, None]
        if az.random() < .5: ok[min(N - 60, a + az.integers(1200, 3000)):] = False  # y a veces se acaba la batería
    if averia == 'desplazada': L = az.integers(1200, 3000); w = np.zeros(N); w[a:a + L] = 1; g += (u * az.uniform(50, 110))[None] * gaussian_filter1d(w, 120)[:, None]
    if averia == 'hueco': ok[a:a + az.integers(300, 1200)] = False
    fin = np.where(ok)[0][-1] + 1; q_ = q[:fin]; m = s <= q_[-1] + 1
    x = np.where(ok, g[:, 0], np.nan)[:fin]; y = np.where(ok, g[:, 1], np.nan)[:fin]; c = xy.mean(0); la0, lo0 = descargar_ll(c); la, lo = np.full(fin, np.nan), np.full(fin, np.nan); k = np.isfinite(x); la[k], lo[k] = geo.inversa(x[k], y[k], la0, lo0)
    z = np.full(fin, np.nan); return xy[m], dict(t=T[:fin], lat=la, lon=lo, alt=z, fc=z, v=vel[:fin] if velocidad else z, t0=0.)


def descargar_ll(c):
    la, lo = geo.inversa(np.array([c[0]]), np.array([c[1]]), 42., -3. + (c[0] - 5e5) / 82000); return float(la[0]), float(lo[0])


def nota(X, V):
    X = encajar.densa(X[np.r_[True, np.hypot(*np.diff(X, axis=0).T) > 1e-6]])[1]; a, b = cKDTree(V).query(X)[0], cKDTree(X).query(V)[0]; return 100 * float((a < 25).mean()), 100 * float((b < 25).mean()), 100 * (encajar.largo(X) / encajar.largo(V) - 1)


def caso(a):
    """Un paseo de principio a fin; se ejecuta en un proceso aparte."""
    D, z, av, i, semilla, velocidad, antes = a; global _Z
    if _Z[0] != z: _Z = (z, zona(D, z))
    red, alt, dentro = _Z[1]; az = np.random.default_rng([semilla, list(ZONAS).index(z), AVERIAS.index(av), i]); V, d = simular(paseo(red, dentro, az), alt, az, av, velocidad); ok = np.isfinite(d['lat']); P = np.c_[d['t'][ok], np.c_[geo.utm(d['lat'][ok], d['lon'][ok])]]
    vmax = encajar.velocidad_maxima(P); R = reconstruir.reconstruir(red, P, d, vmax, alt); n0 = nota(encajar.automatico(red, P, vmax), V) if antes else (0, 0, 0)
    return z, av, i, n0, nota(R['X'], V), [(round(q['m']), q['margen']) for q in R['tramos'] if not q['fiable']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('datos'); p.add_argument('--n', type=int, default=4); p.add_argument('--zonas', default=','.join(ZONAS)); p.add_argument('--averias', default=','.join(AVERIAS)); p.add_argument('--semilla', type=int, default=0); p.add_argument('--procesos', type=int, default=6)
    for o in ('--sin-velocidad', '--detalle', '--antes'): p.add_argument(o, action='store_true')
    a = p.parse_args(); Z = a.zonas.split(','); [zona(a.datos, z) for z in Z]  # las descargas, de una en una
    J = [(a.datos, z, av, i, a.semilla, not a.sin_velocidad, a.antes) for z in Z for i in range(a.n) for av in a.averias.split(',')]; F = []
    with multiprocessing.get_context('fork').Pool(a.procesos) as P:
        for f in P.imap(caso, J, chunksize=2):
            F.append(f); z, av, i, n0, n1, mal = f
            if a.detalle: print(f"{z:10} {av:10} {i}  " + (f"antes {n0[0]:3.0f}/{n0[1]:3.0f} {n0[2]:+4.0f} %   " if a.antes else '') + f"{n1[0]:3.0f}/{n1[1]:3.0f} {n1[2]:+4.0f} %  {'DUDOSA ' + str(mal) if mal else 'fiable'}", flush=True)
    bien = lambda n: min(n[:2]) >= 95; print(f"\n{'avería':11}{'casos':>6}{'bien antes':>12}{'bien ahora':>12}{'mal y avisa':>13}{'MAL SIN AVISO':>15}{'bien y avisa':>14}")
    for av in [*a.averias.split(','), 'total']:
        G = [f for f in F if av in (f[1], 'total')]; print(f"{av:11}{len(G):6}{sum(bien(f[3]) for f in G) if a.antes else '–':>12}{sum(bien(f[4]) for f in G):12}{sum(not bien(f[4]) and bool(f[5]) for f in G):13}{sum(not bien(f[4]) and not f[5] for f in G):15}{sum(bien(f[4]) and bool(f[5]) for f in G):14}")


_Z = (None, None)
if __name__ == '__main__': main()
