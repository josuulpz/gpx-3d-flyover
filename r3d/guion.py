"""Guion del vídeo: por fotograma, posición en la ruta, cámara y marcador. Unidad de Blender = 10 m."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as G, maximum_filter1d
from scipy.spatial import cKDTree

FPS = 30


def _tramo(n, a=.06):  # arranque y frenada suaves, velocidad constante en medio
    u = np.linspace(0, 1, n); v = np.clip(np.minimum(u / a, (1 - u) / a), 0, 1); c = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2)]; return c / c[-1]


def guion(L, h, ic, ts, cfg, origen):
    s, x, y, z = L['s'], L['x'], L['y'], L['z']; S = s[-1]; sC = s[ic]; vuelta = S - sC > 150; sube = sC > 150
    dur = cfg.get('segundos') or {}; d1 = dur.get('subida', float(np.clip(sC / 57, 25, 75))) if sube else 0; d3 = dur.get('bajada', float(np.clip((S - sC) / 118, 15, 50))) if vuelta else 0
    q, fase, uu = [], [], []
    for i, (d, a, b) in enumerate(((dur.get('inicio', 7), 0, 0), (d1, 0, sC), (dur.get('alto', 9) if sube else 0, sC, sC), (d3, sC, S), (dur.get('final', 10), S, S))):
        n = int(d * FPS)
        if n: q.append(a + (b - a) * _tramo(n)); fase += [i] * n; uu.append(np.linspace(0, 1, n))
    q, fase, uu = np.concatenate(q), np.array(fase), np.concatenate(uu); N = len(q); vel = max(sC / max(d1, 1), (S - sC) / max(d3, 1) / 2)
    lento = float(np.clip(vel / 60, 1, 5))  # a más velocidad, giros más suaves
    D0 = 600 * float(np.clip((vel / 57)**.5, 1, 1.7)); H0 = D0 * .342; ss = np.arange(0, S, 2.)
    sx, sy, sz = [G(np.interp(ss, s, v), 60 * min(lento, 2), mode='nearest') for v in (x, y, z)]; C = np.c_[np.interp(q, ss, sx), np.interp(q, ss, sy), np.interp(q, ss, sz)]
    # rumbo por separado antes y después de la cima: suavizarlo junto da un latigazo si se vuelve por el mismo camino
    rumbo = lambda t: np.unwrap(np.arctan2(*[G(np.gradient(G(np.interp(t, s, v), 60, mode='nearest')), 110 * lento, mode='nearest') for v in (y, x)]))
    corte = sube and vuelta and dur.get('alto', 9) > 0; ida, vta = (ss[ss < sC], ss[ss >= sC]) if corte else (ss, ss); az1 = rumbo(ida); az3 = rumbo(vta) if corte else az1
    A = np.where(fase <= 1, np.interp(q, ida, az1), np.interp(q, vta, az3))
    dist, alt, off, el, tgt = np.full(N, D0), np.full(N, H0), np.zeros(N), np.full(N, 75.), C.copy(); k = [fase == i for i in range(5)]; u = uu * uu * (3 - 2 * uu)
    ext = float(np.hypot(np.ptp(x), np.ptp(y))); cen = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, z.mean()]); lejos = max(1500., 1.32 * ext)
    off[k[1]] = .35 * np.sin(uu[k[1]] * 3 * np.pi); off[k[3]] = -.3 * np.sin(uu[k[3]] * 2 * np.pi); giro = 0.
    w = u[k[0]]; tgt[k[0]] = cen * (1 - w[:, None]) + C[~k[0]][0] * w[:, None]; dist[k[0]] = lejos * (1 - w) + D0 * w; alt[k[0]] = .53 * lejos * (1 - w) + H0 * w; off[k[0]] = -1.5 * (1 - w); el[k[0]] *= w
    if k[2].any():
        a0, a1 = az1[-1] if corte else np.interp(sC, ss, az1), np.interp(min(sC + 150, S), vta, az3); giro = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        if dur.get('alto', 9) >= 7: giro = giro + 2 * np.pi if giro < 0 else giro - 2 * np.pi if giro < .5 else giro
        b = np.sin(np.pi * uu[k[2]])**2; A[k[2]] = a0 + giro * u[k[2]]; dist[k[2]] += 120 * b; alt[k[2]] += 40 * b
        if k[3].any(): A[k[3]] += a0 + giro - A[k[3]][0]
    A[k[4]] = A[~k[4]][-1]; A = G(A, 20, mode='nearest')  # tope práctico al giro cuando la ruta da la vuelta en seco
    if not k[2].any(): m = k[1] | k[3]; A[m] = G(A[m], 45, mode='nearest')  # sin parada arriba, la media vuelta se reparte en ≈ 4 s
    fin = np.where(~k[4])[0][-1]; w = u[k[4]]; A[k[4]] = A[fin]; tgt[k[4]] = C[fin] * (1 - w[:, None]) + cen * w[:, None]; dist[k[4]] = D0 * (1 - w) + 1.4 * lejos / 1.32 * w; alt[k[4]] = H0 * (1 - w) + .68 * lejos / 1.32 * w; el[k[4]] *= 1 - w
    aF = np.arctan2(y[ic] - y[0], x[ic] - x[0]) + .26; off[k[4]] = ((aF - A[fin] + np.pi) % (2 * np.pi) - np.pi) * w
    th = A + off; cam = tgt + np.c_[-np.cos(th) * dist, -np.sin(th) * dist, alt]
    lado = (np.c_[-np.sin(th), np.cos(th), 0 * th] * (.2 * dist * u)[:, None]) * k[4][:, None]; cam += lado; tgt = tgt + lado  # al final la ruta se aparta de la ficha
    for a in range(3): cam[:, a] = G(cam[:, a], 12, mode='nearest'); tgt[:, a] = G(tgt[:, a], 10, mode='nearest')
    req = np.zeros(N)  # ni la cámara ni la línea de visión atraviesan el terreno
    for f in np.linspace(0, .75, 16):
        X = cam * (1 - f) + (tgt + [0, 0, 10]) * f; req = np.maximum(req, (h(X[:, 0], X[:, 1]) + 80 * (1 - f) + 8 - X[:, 2]) / (1 - f))
    cam[:, 2] += G(maximum_filter1d(np.maximum(req, 0), 61), 25); tgt = tgt + np.c_[0 * el, 0 * el, el]
    # la línea nunca queda por debajo de la malla en 6 m a la redonda, salvo en túneles
    zr = np.max([h(x + a, y + b) for a in (-6, 0, 6) for b in (-6, 0, 6)], axis=0); zr = np.where(L['tun'], z, np.maximum(z, zr)); zl = np.maximum(G(zr, 3), zr - .5)
    dup = np.zeros(len(s)); d_ = cKDTree(np.c_[x, y][:ic + 1]).query(np.c_[x, y][ic + 1:])[0] if ic + 1 < len(s) else []; dup[ic + 1:] = np.asarray(d_) < 6
    o = np.array([*origen, 0.]); m = np.c_[np.interp(q, s, x), np.interp(q, s, y), np.interp(q, s, G(zl, 8))]
    return dict(cam=(cam - o) / 10, tgt=(tgt - o) / 10, marca=(m - o) / 10, ruta=(np.c_[x, y, zl] - o) / 10, q=q, fase=fase, uu=uu, s=s, dup=dup, est=L['est'], gordo=np.clip(1.15 * ext / 2550, .8, 4.))


def pantalla(G):
    """Posición del marcador en la imagen, de 0 a 1 desde la esquina inferior izquierda (objetivo de 28 mm, sensor de 36 mm, 16:9)."""
    f = G['tgt'] - G['cam']; f = f / np.linalg.norm(f, axis=1)[:, None]; r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r, axis=1)[:, None]; u = np.cross(r, f)
    m = G['marca'] - G['cam']; z = (m * f).sum(1); return .5 + (m * r).sum(1) / z * 28 / 36, .5 + (m * u).sum(1) / z * 28 / 36 * 16 / 9
