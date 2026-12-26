"""Encaja la traza en los senderos, detecta dónde falla el GPS y reparte el tiempo sobre la ruta."""
import heapq

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from . import reconstruir
from .geo import utm

PASO = 2.  # m entre puntos de la ruta


def largo(R): return float(np.hypot(*np.diff(R, axis=0).T).sum())


def densa(R, paso=PASO):
    s0 = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]; s = np.arange(0, s0[-1], paso); s = np.r_[s, s0[-1]]
    return s, np.c_[np.interp(s, s0, R[:, 0]), np.interp(s, s0, R[:, 1])]


def velocidad_maxima(P):
    """Tope creíble en m/s, sacado de la propia traza."""
    dv = np.hypot(*np.diff(P[:, 1:], axis=0).T) / np.diff(P[:, 0]); return float(np.clip(1.6 * np.percentile(dv, 98), 2.2, 20))


class Red:
    def __init__(self, osm):
        self.xy, self.ady, self.tun = {}, {}, []
        for w in osm:
            if w['type'] != 'way' or 'highway' not in w.get('tags', {}): continue
            P = np.c_[utm(np.array([g['lat'] for g in w['geometry']]), np.array([g['lon'] for g in w['geometry']]))]
            for n, p in zip(w['nodes'], P): self.xy[n] = p
            for a, b in zip(w['nodes'], w['nodes'][1:]):
                self.ady.setdefault(a, []).append(b); self.ady.setdefault(b, []).append(a)
            if w['tags'].get('tunnel') in ('yes', 'building_passage'): self.tun.append(P)
        self.ids = list(self.ady); self.kd = cKDTree([self.xy[i] for i in self.ids]) if self.ids else None

    def cerca(self, p):
        d, i = self.kd.query(p); return self.ids[int(i)], float(d)

    def camino(self, a, b, gps=None, holgura=25., tope=np.inf):
        """Dijkstra; con `gps`, cada tramo cuesta más cuanto más se aleja de la traza."""
        k = cKDTree(gps) if gps is not None and len(gps) else None; D = {a: 0.}; pr = {}; Q = [(0., a)]
        while Q:
            d, u = heapq.heappop(Q)
            if u == b: break
            if d > D[u]: continue
            if d > tope: return None
            for v in self.ady[u]:
                A, B = self.xy[u], self.xy[v]; L = float(np.hypot(*(B - A)))
                c = d + L * (1 + (k.query((A + B) / 2)[0] / holgura)**2 if k else 1) + 1e-6
                if c < D.get(v, 1e18): D[v] = c; pr[v] = u; heapq.heappush(Q, (c, v))
        if b not in D: return None
        n = [b]
        while n[-1] != a: n.append(pr[n[-1]])
        return np.array([self.xy[i] for i in n[::-1]])


def automatico(red, P, vmax, encaje=True):
    """Método anterior, sin comprobar si el GPS es creíble; queda para rutas sin encaje y para comparar. Cada trozo con señal se encaja en los senderos y los huecos se cierran por el sendero más corto."""
    c = np.where((np.diff(P[:, 0]) > 30) & (np.hypot(*np.diff(P[:, 1:], axis=0).T) > 40))[0] + 1; T = []; ant = None
    for q in np.split(P, c):
        r = q[:, 1:3] if len(q) <= 8 else con_senal(red, q) if encaje else np.c_[gaussian_filter1d(q[:, 1], 4), gaussian_filter1d(q[:, 2], 4)]
        if ant is not None:
            (na, da), (nb, db) = red.cerca(T[-1][-1]), red.cerca(r[0]); D = float(np.hypot(*(r[0] - T[-1][-1])))
            R = red.camino(na, nb, tope=min(3 * D + 200, 1.2 * vmax * (q[0, 0] - ant))) if max(da, db) < 60 and na != nb else None
            if R is not None: T.append(R)
        T.append(r); ant = q[-1, 0]
    return np.vstack(T)


def con_senal(red, P):
    """Anclas cada ~250 m donde el GPS cae en un sendero y Dijkstra entre ellas; si no hay sendero, el propio GPS suavizado."""
    g = np.c_[gaussian_filter1d(P[:, 1], 4), gaussian_filter1d(P[:, 2], 4)]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(g, axis=0).T))]; an = [0]
    for i in range(len(g)):
        if s[i] - s[an[-1]] >= 250 and red.cerca(g[i])[1] < 18: an.append(i)
    if s[-1] - s[an[-1]] < 120 and len(an) > 1: an.pop()
    an.append(len(g) - 1); T = []
    for a, b in zip(an, an[1:]):
        G = g[a:b + 1]; q = G[np.r_[True, np.hypot(*np.diff(G, axis=0).T) > .3]] if len(G) > 2 else G
        (na, da), (nb, db) = red.cerca(G[0]), red.cerca(G[-1]); L = largo(q) if len(q) > 1 else 0.
        R = red.camino(na, nb, G, 25., tope=12 * L + 2000) if max(da, db) < 60 and na != nb else None
        if R is not None and (largo(R) > 1.5 * L + 80 or np.median(cKDTree(densa(R)[1]).query(G)[0]) > 30 or np.median(cKDTree(G).query(densa(R)[1])[0]) > 30): R = None
        T.append(R if R is not None else q)
    return np.vstack(T)


def monotono(P, s, xy, a, b, vmax, paso=5, lam=.02):
    """Programación dinámica: posición sobre la ruta que mejor explica el GPS sin ir hacia atrás."""
    g = P[::paso]; g = np.vstack([g, P[-1:]]) if g[-1, 0] != P[-1, 0] else g
    i0, i1 = np.searchsorted(s, a - 1e-6), np.searchsorted(s, b + 1e-6); X = xy[i0:i1]; n = len(X); ix = np.arange(n)
    coste = lambda p: np.minimum((X[:, 0] - p[1])**2 + (X[:, 1] - p[2])**2, 1e4)
    J = coste(g[0]) + 1e-3 * ix; atras = []
    for q in range(1, len(g)):
        lim = min(max(3, int(vmax * (g[q, 0] - g[q - 1, 0]) / PASO) + 1), 400, n - 1); mejor = J.copy(); arg = ix.astype('i4')
        for d in range(1, lim + 1):
            v = J[:-d] + lam * d; m = v < mejor[d:]; mejor[d:][m] = v[m]; arg[d:][m] = ix[:-d][m]
        atras.append(arg); J = mejor + coste(g[q])
    e = int(np.argmin(J)); o = [e]
    for arg in atras[::-1]: e = int(arg[e]); o.append(e)
    return g[:, 0], s[i0:i1][np.array(o[::-1])]


def encajar(datos, osm, alt, tramos=(), vmax=None, encaje=True):
    """`alt(x, y)` da la altitud del relieve. `tramos`: ver la documentación. Devuelve la línea y la lista de avisos."""
    red = Red(osm); ok = np.isfinite(datos['lat']); P = np.c_[datos['t'][ok], np.c_[utm(datos['lat'][ok], datos['lon'][ok])]]; fin = float(datos['t'][-1])
    if red.kd is None: raise SystemExit('OpenStreetMap no tiene caminos en la zona.')
    if vmax is None: vmax = velocidad_maxima(P)
    # tramos indicados y, en los huecos, automático
    Q = []; t = 0.
    for m in sorted(tramos, key=lambda m: m['t'][0]):
        if m['t'][0] - t > 60: Q.append(dict(t=[t, m['t'][0]], modo='auto' if not Q or m['t'][0] - t > 300 else 'quieto'))  # un hueco corto entre tramos indicados es una parada
        Q.append(m); t = m['t'][1]
    if fin - t > 300 or not Q: Q.append(dict(t=[t, fin], modo='auto'))
    ll = lambda p: np.array([float(v) for v in utm(p[0], p[1])]); R = []; L = 0.; marcas = []; ult = None; TT, SS = [], []; rec = []
    for m in Q:
        a, b = m['t']; p = P[(P[:, 0] >= a) & (P[:, 0] <= b)]
        if m['modo'] == 'quieto': marcas.append(('quieto', a, b, L, L, m)); continue
        if m['modo'] == 'auto':
            if len(p) < 3: marcas.append(('quieto', a, b, L, L, m)); continue
            x = reconstruir.reconstruir(red, p, datos, vmax, alt) if encaje else None
            if x and len(x['X']) > 1: r = x['X']; m = m | dict(tiempo='hecho', ts=(x['t'], x['s'])); rec += x['tramos']
            else: r = automatico(red, p, vmax, encaje)
        else:
            pts = [ll(q) for q in m['por']]; n = [red.cerca(q)[0] for q in pts]; r = [red.xy[n[0]][None]]
            for u, v in zip(n, n[1:]):
                c = red.camino(u, v, None if m.get('corto') else p[:, 1:], m.get('holgura', 25.))
                if c is None: raise SystemExit(f'No hay sendero en OSM entre los puntos del tramo {m["t"]}.')
                r.append(c[1:])
            r = np.vstack(r)
        r = r[np.r_[True, np.hypot(*np.diff(r, axis=0).T) > 1e-6]]
        if ult is not None and np.hypot(*(r[0] - ult)) > 1e-6: L += float(np.hypot(*(r[0] - ult)))
        L0 = L; L += largo(r); ult = r[-1]; R.append(r); marcas.append((m.get('tiempo', 'gps'), a, b, L0, L, m))
    R = np.vstack(R); R = R[np.r_[True, np.hypot(*np.diff(R, axis=0).T) > 1e-6]]; s, xy = densa(R)
    for modo, a, b, s0, s1, m in marcas:
        p = P[(P[:, 0] >= a) & (P[:, 0] <= b)]
        if modo == 'quieto': t_, q = [a, b], [s0, s0]
        elif modo == 'hecho': t_, q = m['ts'][0], s0 + np.maximum.accumulate(m['ts'][1])
        elif modo == 'gps': t_, q = monotono(p, s, xy, s0, min(s1, s[-1]), vmax)
        else:  # 'velocidad' (integra la del reloj) o 'lineal'
            t_ = np.arange(a, b + 1.); v = datos['v']; k = np.isfinite(v) & (datos['t'] >= a) & (datos['t'] <= b) & (v < vmax)
            c = np.cumsum(np.interp(t_, datos['t'][k], v[k])) if modo == 'velocidad' and k.sum() > 20 else t_ - a + 1.
            q = s0 + (s1 - s0) * (c - c[0]) / (c[-1] - c[0])
        TT.append(np.asarray(t_, float)); SS.append(np.asarray(q, float))
    T = np.arange(0, np.floor(fin) + 1); t_ = np.concatenate(TT); q = np.concatenate(SS); o = np.argsort(t_, kind='stable')
    sT = np.maximum.accumulate(np.interp(T, t_[o], q[o]))
    # altitud del relieve; los túneles van rectos entre bocas
    z = alt(xy[:, 0], xy[:, 1]); tun = np.zeros(len(s), bool)
    for t in red.tun:
        d, _ = cKDTree(densa(t)[1]).query(xy); k = np.where(d < 4)[0]
        for g in np.split(k, np.where(np.diff(k) > 3)[0] + 1) if len(k) else []:
            if len(g) * PASO < .6 * largo(t): continue
            i, j = max(0, g[0] - 3), min(len(s) - 1, g[-1] + 3); z[i:j + 1] = np.interp(s[i:j + 1], [s[i], s[j]], [z[i], z[j]]); tun[i:j + 1] = True
    zs = gaussian_filter1d(z, 12, mode='nearest')
    # estado: 0 medido (GPS a <= 35 m), 1 GPS desplazado, 2 sin GPS
    pi = np.clip(P[:, 0].astype(int), 0, len(T) - 1); sp = sT[pi]
    e = np.hypot(P[:, 1] - np.interp(sp, s, xy[:, 0]), P[:, 2] - np.interp(sp, s, xy[:, 1])); est = np.full(len(s), 2)
    o = np.argsort(sp, kind='stable'); so, eo = sp[o], e[o]
    for i in range(len(s)):
        a, b = np.searchsorted(so, [s[i] - 12, s[i] + 12])
        if b > a: est[i] = 0 if np.median(eo[a:b]) <= 35 else 1
    for _ in range(3):
        for i, j, v in rachas(est):
            if (j - i) * PASO < 40 and i > 0: est[i:j] = est[i - 1]
    return dict(s=s, x=xy[:, 0], y=xy[:, 1], z=zs, zc=z, T=T, sT=sT, est=est, tun=tun, P=P), avisos(P, s, est, sT, datos, z, vmax) + imposibles(red, s, xy, z, sT, vmax) + dudosos(rec)


def rachas(E):
    c = np.r_[0, np.where(np.diff(E) != 0)[0] + 1, len(E)]; return [(int(a), int(b), int(E[a])) for a, b in zip(c, c[1:])]


def imposibles(red, s, xy, z, sT, vmax):
    """Comprobación final sobre la línea ya hecha: fuera de los senderos no se cruza una pared ni en ningún sitio se vuela."""
    A = []; n = max(1, round(20 / PASO)); fuera = red.kd.query(xy)[0] > 25 if len(xy) > n else np.zeros(len(xy), bool)
    if fuera.any():  # la distancia al nodo más cercano engaña en tramos rectos: se mide a la vía
        vias = np.vstack([densa(np.array([red.xy[a], red.xy[b]]), 10.)[1] for a in red.ady for b in red.ady[a] if a < b]); fuera = cKDTree(vias).query(xy)[0] > 25
        p = np.abs(z[n:] - z[:-n]) / (s[n:] - s[:-n]); m = fuera[n:] & fuera[:-n] & (p > 1.3)
        if m.sum() * PASO >= 20: A.append(f'IMPOSIBLE: {m.sum() * PASO:.0f} m fuera de senderos con más de un 130 % de pendiente, hacia el km {s[int(np.argmax(m))] / 1000:.2f}')
    if len(sT) > 90:
        v = (sT[60:] - sT[:-60]) / 60
        if v.max() > 1.25 * vmax + .3: A.append(f'IMPOSIBLE: {v.max():.1f} m/s durante un minuto, en {int(np.argmax(v))} s (min {int(np.argmax(v)) // 60})')
    return A


def dudosos(T):
    """Avisos de lo reconstruido. Solo cuentan los tramos de más de 60 m."""
    return [f"{'RECONSTRUIDO' if q['fiable'] else 'DUDOSO'}: {q['m']:.0f} m por senderos ({'GPS desplazado' if q['desplazado'] else 'sin GPS'}), {q['t'][0]:.0f} s (min {q['t'][0] / 60:.0f}) a {q['t'][1]:.0f} s (min {q['t'][1] / 60:.0f}); margen {q['margen']}" for q in T if q['m'] > 60]


def avisos(P, s, est, sT, datos, z, vmax):
    A = []; hm = lambda t: f'{t:.0f} s (min {t / 60:.0f})'
    d = np.hypot(*np.diff(P[:, 1:], axis=0).T); dt = np.diff(P[:, 0])
    for i in np.where(dt > 60)[0]: A.append(f'HUECO sin GPS: {hm(P[i, 0])} a {hm(P[i + 1, 0])}, {d[i]:.0f} m en línea recta')
    for i in np.where((d > 60) & (d / dt > vmax))[0]: A.append(f'SALTO del GPS: {d[i]:.0f} m en {dt[i]:.0f} s, en {hm(P[i, 0])}')
    for i, j, v in rachas(est):
        if v == 1: A.append(f'DESPLAZADO: el GPS va a más de 35 m de la ruta entre {s[i] / 1000:.2f} y {s[j - 1] / 1000:.2f} km, {hm(np.searchsorted(sT, s[i]))} a {hm(np.searchsorted(sT, s[j - 1]))}')
    v = datos['v']; k = np.isfinite(v) & (v < vmax)
    if k.sum() > 500:
        i = float(np.interp(np.arange(0, datos['t'][-1]), datos['t'][k], v[k]).sum()); r = s[-1] / i if i else 0
        if not .75 < r < 1.3: A.append(f'DISTANCIA: la ruta mide {s[-1]:.0f} m y la velocidad del reloj integrada da {i:.0f} m')
    k = np.isfinite(datos['alt'])
    if k.sum() > 100:
        e = datos['alt'][k] - np.interp(np.interp(datos['t'][k], np.arange(len(sT)), sT), s, z); e -= np.median(e)
        if np.percentile(abs(e), 95) > 60: A.append(f'ALTÍMETRO: se separa del relieve hasta {np.abs(e).max():.0f} m; se usa siempre el relieve del IGN')
    return A


def alturas(Z, x0, y0, paso):
    return lambda x, y: map_coordinates(Z, [(y0 - np.asarray(y, float)) / paso, (np.asarray(x, float) - x0) / paso], order=1, mode='nearest')
