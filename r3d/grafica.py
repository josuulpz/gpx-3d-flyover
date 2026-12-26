"""Gráfica de rendimiento: altitud, pulso y ritmo de subida por franja."""
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.ndimage import uniform_filter1d as U

from .rotulos import hm, num

AZ, T1, T2 = '#257de0', '#191919', '#666666'


def grafica(fn, cfg, L, A, R):
    for w in ('Regular', 'Bold', 'Medium'): fm.fontManager.addfont(f'/usr/share/fonts/truetype/lato/Lato-{w}.ttf')
    plt.rcParams.update({'font.family': 'Lato', 'font.size': 12, 'axes.edgecolor': '#d0d0d0', 'xtick.color': T2, 'ytick.color': T2, 'text.color': T1})
    T, z, h, med, tc, ts = L['T'], np.interp(L['sT'], L['s'], L['z']), A['h'], A['med'], A['tc'], A['ts']; m = T / 60; Fr = R['franjas']; pan = ['alt'] + ['fc'] * bool(med.any()) + ['fr'] * bool(Fr); al = dict(alt=1.15, fc=1.5, fr=.35 + .145 * len(Fr))
    alto = sum(al[p] for p in pan) * 2.65 + 1.7; f, ax = plt.subplots(len(pan), 1, figsize=(11, alto), dpi=160, squeeze=False, gridspec_kw=dict(height_ratios=[al[p] for p in pan], hspace=.45)); ax = dict(zip(pan, ax[:, 0]))
    f.text(.045, 1 - .42 / alto, f"{cfg['titulo']}, {cfg['fecha']}: esfuerzo de la salida", fontsize=19, weight='bold'); f.text(.045, 1 - .72 / alto, f"{num(R['distancia_km'], 1)} km · +{R['sube_m']} m · {hm(R['total']['min'])}. Altitud del MDT del IGN; pulso del reloj, media de 15 s, con huecos donde no hay dato", color=T2)
    for x in ax.values():
        for k in ('top', 'right', 'left'): x.spines[k].set_visible(False)
        x.tick_params(length=0); x.set_axisbelow(True)
    paso = 30 if m[-1] <= 330 else 60
    for k in ('alt', 'fc'):
        if k in ax: ax[k].set_xlim(0, m[-1]); ax[k].set_xticks(np.arange(0, m[-1], paso)); ax[k].grid(axis='y', color='#ececec', lw=1); [ax[k].axvline(q / 60, color='#d0d0d0', lw=1) for q in (tc, ts)]
    a = ax['alt']; r = np.ptp(z); a.set_title('Altitud (m)', loc='left', weight='bold', fontsize=13); a.plot(m, z, color=AZ, lw=2); a.set_ylim(z.min() - .1 * r, z.max() + .25 * r); a.fill_between(m, z.min() - .1 * r, z, color=AZ, alpha=.12, lw=0)
    for x0, x1, t in ((0, tc, 'Subida'), (tc, ts, 'Arriba'), (ts, len(T), 'Bajada')):
        if (x1 - x0) / len(T) > .13: a.text((x0 + x1) / 120, z.max() + .14 * r, f'{t} · {hm((x1 - x0) / 60)}', ha='center', weight='medium')
    if 'fc' in ax:
        b = ax['fc']; q = np.where(med, U(np.nan_to_num(h), 15), np.nan); b.set_title('Pulso (lpm)', loc='left', weight='bold', fontsize=13); b.plot(m, q, color=AZ, lw=1.6); i = int(np.argmax(np.where(med, h, 0))); b.set_ylim(np.nanmin(q) - 8, max(h[i], cfg['fc_max']) + 10); b.set_xlabel('Minutos desde la salida', color=T2)
        for v, t in ((.8, '80 % de tu máxima'), (.9, '90 %')): v *= cfg['fc_max']; b.axhline(v, color='#9c9c9c', lw=1, ls=(0, (4, 3))); b.text(m[-1] * .997, v + 1.5, f'{t} ({v:.0f})', ha='right', color=T2, fontsize=10.5)
        b.plot(i / 60, h[i], 'o', ms=8, color=AZ, mec='white', mew=2); dr = i / 60 < m[-1] * .8; b.text(i / 60 + (1 if dr else -1) * m[-1] * .012, h[i] + 4, f'Máximo {h[i]:.0f}', ha='left' if dr else 'right', weight='medium')
    if 'fr' in ax:
        c = ax['fr']; y = np.arange(len(Fr)); v = [q['m_h'] for q in Fr]; mx = max(v); c.barh(y, v, height=.62, color=AZ); c.set_yticks(y, [f"{q['de']}–{q['a']} m" for q in Fr]); c.set_xticks([]); c.spines['bottom'].set_visible(False); c.set_xlim(0, mx * 1.46)
        for k, q in enumerate(Fr): c.text(v[k] + mx * .012, k, f'{v[k]} m/h', va='center', weight='bold'); c.text(v[k] + mx * .14, k, f"pendiente {q['pendiente']} %" + (f" · {q['fc']} lpm" if q['fc'] else ''), va='center', color=T2)
        c.set_title('Ritmo de subida por franja de altitud (m de desnivel por hora, sin contar paradas)', loc='left', weight='bold', fontsize=13)
    f.subplots_adjust(left=.135, right=.97, top=1 - 1.25 / alto, bottom=.35 / alto); f.savefig(fn); plt.close(f)
