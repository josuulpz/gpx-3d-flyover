"""Cifras de la salida. Todas en SI; el pulso en lpm y la energía en kcal."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def desnivel(z, u=5.):
    up = dn = 0.; ref = z[0]
    for v in z:
        if v - ref >= u: up += v - ref; ref = v
        elif ref - v >= u: dn += ref - v; ref = v
    return float(up), float(dn)


def pulso(datos, T):
    k = np.isfinite(datos['fc'])
    if k.sum() < 60: return np.full(len(T), np.nan), np.zeros(len(T), bool)
    t, h = datos['t'][k], datos['fc'][k]; i = np.searchsorted(t, T)
    cerca = np.minimum(np.abs(T - t[np.clip(i - 1, 0, len(t) - 1)]), np.abs(T - t[np.clip(i, 0, len(t) - 1)]))
    return np.interp(T, t, h), cerca <= 5


def fases(L):
    """Segundo de llegada al punto más alto y de salida de él."""
    i = int(np.argmax(L['z'])); s0 = L['s'][i]
    return i, int(np.argmax(L['sT'] >= s0 - 2)), int(min(len(L['sT']) - 1, np.argmax(L['sT'] > s0 + 8) if (L['sT'] > s0 + 8).any() else len(L['sT']) - 1))


def analizar(L, datos, extra, cfg):
    s, z, T, sT = L['s'], L['z'], L['T'], L['sT']; h, med = pulso(datos, T); zT = np.interp(sT, s, z); ic, tc, ts = fases(L)
    v = np.gradient(np.convolve(np.pad(sT, 30, mode='edge'), np.ones(61) / 61, 'valid')); mov = v > .12
    s3 = np.r_[0, np.cumsum(np.hypot(np.diff(s), np.diff(z)))]; up, dn = desnivel(z); FM, FR = cfg['fc_max'], cfg['fc_reposo']; n = len(T)

    def tramo(a, b):
        b = max(b, a + 1); k = med[a:b]; q = h[a:b][k]; r = dict(min=(b - a) / 60, min_mov=mov[a:b].sum() / 60, km=(np.interp(sT[b - 1], s, s3) - np.interp(sT[a], s, s3)) / 1000, dz=float(zT[b - 1] - zT[a]))
        if len(q) > 30: r.update(fc_media=q.mean(), fc_max=q.max(), pct_fcmax=100 * q.mean() / FM, pct_reserva=100 * (q.mean() - FR) / (FM - FR), min_sobre_80=(q >= .8 * FM).sum() / 60, min_sobre_90=(q >= .9 * FM).sum() / 60)
        return {k: round(float(x), 2) for k, x in r.items()}
    r = dict(distancia_km=round(s3[-1] / 1000, 2), planta_km=round(s[-1] / 1000, 2), sube_m=round(up), baja_m=round(dn), alt_min=round(z.min()), alt_max=round(float(L['zc'].max())),
             total=tramo(0, n), subida=tramo(0, tc), arriba_min=round((ts - tc) / 60, 1), bajada=tramo(ts, n))
    su = desnivel(z[:ic + 1])[0]; r['subida'].update(desnivel_m=round(su), m_h=round(su / max(tc, 1) * 3600), m_h_mov=round(su / max(mov[:tc].sum(), 1) * 3600))
    # franjas de altitud en la subida
    dz = z[ic] - z[0]; paso = 100 if dz < 900 else 200; F = []; lo = float(np.floor(z[0]))
    while dz > 60 and lo < z[ic] - 15:
        hi = min(lo + paso, z[ic]); a = int(np.argmax(zT >= lo)); b = min(int(np.argmax(zT >= hi - .5)), tc)
        if b > a + 30: k = med[a:b]; F.append(dict(de=round(lo), a=round(hi), m_h=round(float((zT[b] - zT[a]) / max(mov[a:b].sum(), 1) * 3600)), pendiente=round(float(100 * (zT[b] - zT[a]) / max(sT[b] - sT[a], 1))), fc=round(float(h[a:b][k].mean())) if k.sum() > 30 else None))
        lo += paso
    r['franjas'] = F
    c = [(h[p] - h[p + 60], p) for p in range(0, n - 60) if med[p] and med[p + 60] and h[p] >= .85 * FM and sT[p + 60] - sT[p] < 6]
    r['recuperacion_60s_lpm'] = round(float(max(c)[0])) if c else None
    cr = extra['crono'] / 60; kc = extra.get('kcal'); r['reloj'] = {k: extra.get(k) for k in ('dist_reloj', 'sube_reloj', 'baja_reloj', 'pausas')} | dict(crono_min=round(cr, 1), kcal_brutas=kc, kcal_netas=round(kc - cfg['tmb_kcal_dia'] / 1440 * cr) if kc else None)
    e = L['est']; r['trazado_pct'] = {k: round(100 * float((e == i).mean())) for i, k in enumerate(('medido', 'desplazado', 'sin_gps'))}
    return r, dict(h=h, med=med, mov=mov, s3=s3, ic=ic, tc=tc, ts=ts)
