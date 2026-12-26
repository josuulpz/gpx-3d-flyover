"""Decide qué parte del GPS es real y reconstruye el resto. Cálculo puro: ni modelos ni azar.

Viterbi sobre la red de senderos. En cada momento la persona está en un punto de la red y el GPS en uno de tres estados:

  BIEN        está en el sendero y el GPS lo dice: cuesta la distancia entre los dos
  DESPLAZADO  está en el sendero y el GPS en otro sitio: la posición no cuenta, pero sí la forma (el GPS se mueve
              parecido aunque esté corrido) y los metros andados según el reloj
  LIBRE       anda de verdad fuera de senderos: vale el GPS, siempre que no salte ni cruce una pared

Gana la secuencia más barata de principio a fin, así que un salto imposible no se dibuja: o hay un camino real que lo
explica o el tramo queda como GPS desplazado. Una segunda pasada en sentido contrario da el margen: cuánto más cara es
la mejor ruta alternativa. Con poco margen, la reconstrucción no es fiable y lo dice.
"""
import heapq

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

BIEN, DESPLAZADO, LIBRE = 0, 1, 2
NODO = 8.        # m entre puntos de la red
EPOCA = 25.      # m andados (o 60 s) entre observaciones
ALCANCE = 64.    # m de red que se pueden recorrer en un paso
ENTORNO = 1300.  # m alrededor del GPS en los que se buscan senderos
SIGMA = 12.      # m, error normal del GPS bajo árboles
C_DESPL, C_LIBRE = 1.6, 2.6  # coste por época de cada estado; BIEN no paga
C_CAMBIO = 2.    # coste de entrar o salir de DESPLAZADO o LIBRE
TOPE_FORMA = 4.  # un error de forma no pesa más que esto
C_SALTO = 40.    # seguir creyendo al GPS a través de un salto imposible
C_VUELTA = 4.    # si el GPS acaba desplazado, terminar lejos de la salida cuesta esto: casi todas las rutas vuelven
C_METRO = .008  # por metro cuando no hay señal: a igualdad, el camino corto
MARGEN = 3.5     # mínimo para dar por buena una reconstrucción; en el banco, de 3,5 en adelante solo fallan atajos reales
MARGEN_HUECO = .7 # si solo faltó la señal: basta con que el camino corto gane por unos 90 m
PODA = 45.       # se abandonan los puntos que cuestan esto más que el mejor
OTRA = 60.       # m: a partir de aquí es otra ruta


class Malla:
    """La red de senderos cortada en puntos cada `NODO` metros, con todas las parejas a menos de `ALCANCE`."""
    def __init__(self, red, cerca):
        self.xy = []; ix = {}; ar = []; kd = cKDTree(cerca); hechas = set()
        def nodo(i):
            if i not in ix: ix[i] = len(self.xy); self.xy.append(red.xy[i])
            return ix[i]
        for a in red.ady:
            for b in red.ady[a]:
                if (b, a) in hechas or (a, b) in hechas or a == b: continue
                hechas.add((a, b)); A, B = red.xy[a], red.xy[b]
                if kd.query((A + B) / 2)[0] > ENTORNO: continue
                L = float(np.hypot(*(B - A))); n = max(1, round(L / NODO)); u = nodo(a)
                for k in range(1, n):
                    self.xy.append(A + (B - A) * k / n); v = len(self.xy) - 1; ar.append((u, v, L / n)); u = v
                ar.append((u, nodo(b), L / n))
        self.xy = np.array(self.xy).reshape(-1, 2); n = self.n = len(self.xy)
        if not n: return
        i, j, d = np.array(ar).T; self.ady = [[] for _ in range(n)]
        for u, v, w in ar: self.ady[u].append((v, w)); self.ady[v].append((u, w))
        g = coo_matrix((np.maximum(d, 1e-3), (i.astype(int), j.astype(int))), (n, n)).tocsr(); I, J, D = [], [], []
        for a in range(0, n, 1500):  # por bloques: la matriz completa no cabe en memoria
            m = dijkstra(g, False, np.arange(a, min(n, a + 1500)), limit=ALCANCE); u, v = np.nonzero(np.isfinite(m)); I.append(u + a); J.append(v); D.append(m[u, v])
        i, j, d = np.concatenate(I), np.concatenate(J), np.concatenate(D); o = np.argsort(j, kind='stable')
        self.de, self.a, self.d = i[o], j[o], d[o].astype('f4'); self.ini = np.searchsorted(self.a, np.arange(n))
        self.v = (self.xy[self.a] - self.xy[self.de]).astype('f4'); self.kd = cKDTree(self.xy)

    def camino(self, a, b):
        """Puntos de la red entre dos nodos que están a menos de `ALCANCE`."""
        D, pr, Q = {a: 0.}, {}, [(0., a)]
        while Q:
            d, u = heapq.heappop(Q)
            if u == b: break
            if d > D[u]: continue
            for v, w in self.ady[u]:
                if d + w < D.get(v, 1e18): D[v] = d + w; pr[v] = u; heapq.heappush(Q, (d + w, v))
        n = [b]
        while n[-1] != a: n.append(pr[n[-1]])
        return n[::-1]


def epocas(P, datos, vmax, alt):
    """Resume el GPS en observaciones cada ~25 m andados. Las de `obs` falso son relleno: tiempo sin señal."""
    t = P[:, 0]; g = P[:, 1:3].copy(); paso = np.hypot(*np.diff(g, axis=0).T); dt = np.diff(t)
    roto = (paso > 60) & (paso / dt > vmax) | (dt > 30)  # aquí el GPS se corta o salta: a cada lado se suaviza por separado
    for q in np.split(np.arange(len(t)), np.where(roto)[0] + 1):
        if len(q) > 8: g[q] = gaussian_filter1d(median_filter(g[q], (5, 1), mode='nearest'), 3, axis=0, mode='nearest')
    v = datos['v']; k = np.isfinite(v) & (v < vmax); reloj = k.sum() > .3 * len(t)
    pasog = np.r_[0, np.where(roto, 0, np.hypot(*np.diff(g, axis=0).T))]
    # metros andados según el reloj (podómetro o Doppler), que sigue bien aunque la posición esté mal; en los cortes no se sabe
    vr = np.interp(t, datos['t'][k], v[k]) if reloj else None; odo = np.cumsum(np.r_[0, np.where(roto, 0, (vr[1:] + vr[:-1]) / 2 * dt)] if reloj else pasog)
    cum = np.cumsum(pasog); E = [0]
    for i in range(1, len(t)):
        if roto[i - 1]:
            if E[-1] != i - 1: E.append(i - 1)
            E.append(i)
        elif max(cum[i] - cum[E[-1]], odo[i] - odo[E[-1]]) >= EPOCA or t[i] - t[E[-1]] >= 60: E.append(i)
    if E[-1] != len(t) - 1: E.append(len(t) - 1)
    O = [dict(t=t[0], g=g[0], obs=True, corte=False, forma=False, salto=False, l=0., dg=np.zeros(2), libre=0., peso=1.)]
    for a, b in zip(E, E[1:]):
        c = bool(roto[a:b].any()); d = float(np.hypot(*(g[b] - g[a]))); T = float(t[b] - t[a]); l = float(odo[b] - odo[a]); salto = c and d > 60 and d / T > vmax
        n = int(np.ceil(min(vmax * T, 2.5 * d + 200, 2500) / ALCANCE)) if c else int(np.ceil(max(l, d) * 1.3 / ALCANCE))
        for i in range(1, n): O.append(dict(t=t[a] + T * i / n, g=None, obs=False, corte=c, l=l / n))
        # ¿se puede andar por ahí? desnivel del relieve a lo largo del GPS, en pasos de ~10 m
        m = max(2, int(d / 10) + 1); w = np.linspace(0, 1, m); z = alt(g[a, 0] + (g[b, 0] - g[a, 0]) * w, g[a, 1] + (g[b, 1] - g[a, 1]) * w)
        pared = float(np.max(np.abs(np.diff(z)))) / max(d / (m - 1), 5.) if d > 8 else 0.
        O.append(dict(t=t[b], g=g[b], obs=True, corte=c, forma=n <= 1 and not c, salto=salto, l=l / max(n, 1), dg=g[b] - g[a], T=T,
                      libre=(C_SALTO if salto else max(0., d - 40) / 10 if c else 0.) + 4 * float(np.clip(pared - .9, 0, 1.5)), peso=float(np.clip(l / EPOCA, .25, 1.))))
    return O, reloj


def _pasada(M, O, reloj, guarda=None, cierre=None, inverso=False):
    """Programación dinámica hacia delante. Devuelve costes finales, punteros y los costes de las épocas de `guarda`."""
    n = M.n; INF = np.float32(1e9); F = {}; pt = []
    def obs(o):
        if not o['obs']: return np.zeros(n, 'f4'), 0., 0.
        d = M.kd_d(o['g']); return (d * d / (2 * SIGMA**2)).astype('f4'), C_DESPL * o['peso'], C_LIBRE * o['peso']
    def mejor(J, c, q, de, a, ini):
        v = J[de] + c; m = np.minimum.reduceat(v, ini); w = np.flatnonzero(v == np.repeat(m, np.diff(np.r_[ini, len(v)]))); arg = np.zeros(n, 'i4'); arg[a[w]] = de[w]; r = np.full(n, INF, 'f4'); r[a[ini]] = m; return r, arg
    a, b, c = obs(O[0]); JB, JD, JL = a.copy(), np.full(n, b + C_CAMBIO, 'f4') + (cierre if inverso else 0), c + C_CAMBIO; ult = O[0]['g']
    if guarda is not None and 0 in guarda: F[0] = (JB, JD, JL)
    for k, o in enumerate(O[1:], 1):
        ant = O[k - 1]['obs']; pasa = np.float32(0. if o.get('salto') else C_CAMBIO)  # tras un salto, dar el GPS por desplazado no cuesta nada
        cerca = lambda g: (C_CAMBIO + (M.kd_d(g) / 15)**2 / 2).astype('f4')  # entrar y salir de LIBRE, solo junto al GPS de ese momento
        if ant: dl = cerca(ult); sal = np.float32(JL) + dl; ent = JB + dl; ie = int(np.argmin(ent)); lB, lD = sal < JB, sal + pasa < JD; JB_, JD_ = np.where(lB, sal, JB), np.where(lD, sal + pasa, JD)
        else: lB = lD = None; JB_, JD_ = JB, JD
        vivos = np.minimum(JB_, JD_); q = np.flatnonzero((vivos < min(float(vivos.min()), JL) + PODA)[M.de]); q = q if len(q) else np.arange(len(M.de))
        de, a_, d, V = M.de[q], M.a[q], M.d[q], M.v[q]; ini = np.flatnonzero(np.r_[True, a_[1:] != a_[:-1]]); G = (q, de, a_, ini)
        if o['corte'] or not o['obs']: tr = C_METRO * d + (np.maximum(d - 1.6 * o['l'] - 15, 0) / 10 if not o['corte'] else 0)
        else: tr = np.abs(d - o['l']) / ((8 + .2 * o['l']) if reloj else (12 + .5 * o['l']))
        if o['obs'] and not o['corte'] and o['forma']:
            e = V - o['dg'].astype('f4'); s = 9 + .45 * float(np.hypot(*o['dg'])); trD = tr + np.minimum((e * e).sum(1) / (2 * s * s), TOPE_FORMA)
        else: trD = tr
        (mB, aB), (mD, aD) = mejor(JB_, tr, *G), mejor(JD_, trD, *G)
        if not o['obs']: JB, JD = mB, mD; pt.append((aB, aD, lB, lD, None, None, -1, False))
        else:
            a, b, c = obs(o); dB, bD = mD + pasa < mB, mB + pasa < mD
            directo = JL + o['libre']  # seguir en LIBRE, o entrar: junto al GPS anterior o, si vuelve la señal, junto al nuevo
            if ant: entra = float(ent[ie]) + o['libre']
            else: ent = mB + cerca(o['g']); ie = int(np.argmin(ent)); entra = float(ent[ie])
            pt.append((aB, aD, lB, lD, dB, bD, ie if entra < directo else -1, not ant)); JL = min(directo, entra) + c; ult = o['g']
            JB, JD = np.minimum(np.where(dB, mD + pasa, mB) + a, INF).astype('f4'), np.minimum(np.where(bD, mB + pasa, mD) + b, INF).astype('f4')
        if guarda is not None and k in guarda: F[k] = (JB, JD, JL)
    return (JB, JD if inverso else JD + cierre, JL), pt, F


def viterbi(M, O, reloj, cierre):
    """Secuencia óptima: estado y nodo de la red (−1 en LIBRE) en cada época."""
    (JB, JD, JL), pt, F = _pasada(M, O, reloj, {k for k in range(len(O)) if k % 4 == 0}, cierre); f = [float(JB.min()), float(JD.min()), JL]; e = int(np.argmin(f)); n = int(np.argmin((JB, JD)[e])) if e < 2 else -1; S = [(e, n)]
    for q in pt[::-1]:
        if e == LIBRE and q[6] >= 0: e, n = BIEN, q[6]
        if e != LIBRE and (len(S) == 0 or S[-1][0] != LIBRE or q[7]):
            if q[4] is not None and S[-1][0] != LIBRE and q[4 + e][n]: e = 1 - e  # venía del otro estado
            p = int(q[e][n]); e, n = (LIBRE, -1) if q[2] is not None and q[2 + e][p] else (e, p)
        S.append((e, n))
    return S[::-1], F, min(f)


def reconstruir(red, P, datos, vmax, alt):
    """Devuelve la línea (m), los tiempos y metros sobre ella, y los tramos reconstruidos con su margen."""
    M = Malla(red, P[::20, 1:3])
    if M.n < 2: return None
    M.kd_d = lambda g: np.hypot(M.xy[:, 0] - g[0], M.xy[:, 1] - g[1])
    O, reloj = epocas(P, datos, vmax, alt); cierre = (C_VUELTA * np.clip(M.kd_d(O[0]['g']) / 60 - .1, 0, 1)).astype('f4'); S, F, total = viterbi(M, O, reloj, cierre)
    X, K = [], []  # puntos de la línea y época a la que corresponde cada uno
    for k, (e, n) in enumerate(S):
        if e == LIBRE:
            if O[k]['obs']: X.append(O[k]['g']); K.append(k)
            continue
        if k and S[k - 1][0] != LIBRE: q = M.camino(S[k - 1][1], n)[1:] or [n]
        else: q = [n]
        X += [M.xy[i] for i in q]; K += [k] * len(q)
    X, K = np.array(X), np.array(K); X, K = sin_rizos(X, K); s = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]
    t = np.array([o['t'] for o in O]); u = np.unique(K); sk = np.array([s[np.where(K == k)[0][-1]] for k in u])
    return dict(X=X, t=t[u], s=sk, tramos=tramos(M, O, S, F, reloj, X, K, s, total, cierre), malla=M)


def sin_rizos(X, K, tope=40.):
    """Quita los vaivenes de menos de `tope` metros entre dos pasos por el mismo punto: el baile del GPS en las paradas.

    Se mide sobre la línea original: si se midiera sobre la ya recortada, un ida y vuelta de verdad se desharía entero."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; q = []; ult = {}; K = K.copy()
    for i, p in enumerate(X):
        c = (round(float(p[0]), 1), round(float(p[1]), 1)); j = ult.get(c)  # j: puesto en `q` y metro del último paso
        if j and j[0] < len(q) and q[j[0]][0] == c and s[i] - j[1] <= tope: del q[j[0] + 1:]; K[q[j[0]][1]] = K[i]; ult[c] = (j[0], s[i])
        else: ult[c] = (len(q), s[i]); q.append((c, i))
    q = [i for _, i in q]; return X[q], K[q]


def tramos(M, O, S, F, reloj, X, K, s, total, cierre):
    """Tramos que no siguen al GPS, con el margen frente a la mejor alternativa que pase por otro sitio."""
    e = np.array([v[0] for v in S]); mal = (e == DESPLAZADO) | np.array([not o['obs'] and o['corte'] for o in O]); T = []
    lejos = cKDTree(X).query(M.xy)[0] > OTRA; R = [dict(o) for o in O[::-1]]  # la misma pasada, desde el final
    for k in range(len(R) - 1, 0, -1):
        a = R[k - 1]; R[k].update({c: a[c] for c in ('corte', 'l', 'salto', 'libre', 'forma') if c in a})
        if 'dg' in a: R[k]['dg'] = -a['dg']
        elif R[k]['obs']: R[k].setdefault('dg', np.zeros(2))
        for c, v in (('salto', False), ('libre', 0.), ('forma', False)): R[k].setdefault(c, v)
    B = _pasada(M, R, reloj, {len(O) - 1 - k for k in F}, cierre, True)[2]; i = 0
    while i < len(O):
        if not mal[i]: i += 1; continue
        j = i
        while j < len(O) - 1 and mal[j + 1]: j += 1
        k0, k1 = max(0, i - 1), min(len(O) - 1, j + 1); a = np.where(K >= k0)[0]; b = np.where(K <= k1)[0]; largo = float(s[b[-1]] - s[a[0]]) if len(a) and len(b) else 0.; m = np.inf
        for k in range(k0, k1 + 1):
            if k not in F: continue
            q = len(O) - 1 - k; o = O[k]; ob = (M.kd_d(o['g'])**2 / (2 * SIGMA**2), C_DESPL * o['peso'], C_LIBRE * o['peso']) if o['obs'] else (0., 0., 0.)
            c = np.minimum(F[k][0] + B[q][0] - ob[0], F[k][1] + B[q][1] - ob[1])
            if lejos.any(): m = min(m, float(c[lejos].min()) - total)
            if o['obs']: m = min(m, F[k][2] + B[q][2] - ob[2] - total)  # ¿y si de verdad iba por donde dice el GPS?
        d = bool((e[i:j + 1] == DESPLAZADO).any()); T.append(dict(t=[float(O[k0]['t']), float(O[k1]['t'])], m=largo, desplazado=d, margen=round(max(m, 0.), 1), fiable=bool(m >= (MARGEN if d else MARGEN_HUECO)))); i = j + 1
    return T
