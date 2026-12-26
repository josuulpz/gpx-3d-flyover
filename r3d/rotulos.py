"""Rótulos sobre los fotogramas de Blender: datos en vivo, perfil, nombres de sitios, portada y ficha final."""
import json
import multiprocessing
import os
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter1d as GF, uniform_filter1d

W, H = 1920, 1080
NAR, AMB, BL, GR, OSC = (255, 100, 26), (255, 205, 60), (255, 255, 255), (205, 212, 220), (8, 14, 22)
X0, X1, Y0, Y1 = 70, 1850, 905, 1035


@lru_cache(None)
def F(n, w='Bold'): return ImageFont.truetype(f'/usr/share/fonts/truetype/lato/Lato-{w}.ttf', n)


def num(v, d=0): return f'{v:.{d}f}'.replace('.', ',').replace('-', '−')
def hm(m): m = int(round(m)); return f'{m // 60} h {m % 60} min' if m >= 60 else f'{m} min'
def tx(d, p, t, f, c=BL, a='la'): d.text(p, t, font=f, fill=c, anchor=a)


def ajusta(d, t, ancho, n, w):
    while n > 18 and d.textlength(t, font=F(n, w)) > ancho: n -= 2
    return F(n, w)


class Rotulos:
    def __init__(self, dir_, cfg, L, G, A, R, local):
        self.d, self.cfg, self.R = dir_, cfg, R; s, z, sT = L['s'], L['z'], L['sT']; self.s, self.z, self.G = s, z, G; self.s3 = A['s3']; q, fase, uu = G['q'], G['fase'], G['uu']
        self.ic, tc, ts = A['ic'], A['tc'], A['ts']; self.zpico = float(L['zc'].max()) - float(z.max())
        self.gan = np.r_[0, np.cumsum(np.maximum(np.diff(z), 0))]; self.gan *= R['sube_m'] / max(self.gan[-1], 1); self.pen = GF(np.gradient(z, s), 15) * 100
        self.hay_fc = bool(A['med'].any()); self.fc = uniform_filter1d(np.nan_to_num(A['h']), 21); self.med = A['med']; self.local = local
        t = np.searchsorted(sT, q); t[fase == 0] = 0; k = fase == 2; t[k] = (tc + (ts - tc) * uu[k]).astype(int); k = fase == 3; t[k] = np.maximum(t[k], ts); t[fase == 4] = len(sT) - 1; self.t = np.minimum(t, len(sT) - 1)
        self.zl, self.zh = z.min() - .07 * np.ptp(z) - 5, z.max() + .06 * np.ptp(z) + 5; self.recon = bool((G['est'] > 0).mean() > .01)
        g = np.zeros((H, W, 4), 'u1'); yy = np.arange(H); a = np.clip((yy - 725) / 75, 0, 1)**.8 * 175 + np.clip((yy - 800) / 140, 0, 1) * 45 + np.clip((150 - yy) / 150, 0, 1) * 70
        g[..., 3] = np.clip(a, 0, 255)[:, None]; g[..., :3] = OSC; self.base = Image.fromarray(g); self.pg, self.pc = self.perfil(False), self.perfil(True); self.JS = self.OC = None; self.med_ = ImageDraw.Draw(Image.new('L', (1, 1)))

    def X(self, v): return X0 + (X1 - X0) * np.interp(v, self.s, self.s3) / self.s3[-1]
    def Y(self, v): return Y1 - (Y1 - Y0) * (v - self.zl) / (self.zh - self.zl)

    def perfil(self, color):
        S = 2; I = Image.new('RGBA', (W * S, (H - 880) * S)); d = ImageDraw.Draw(I); u = np.unique(np.linspace(0, len(self.s) - 1, 900).astype(int)); yb = (Y1 - 880) * S
        for a, b in zip(u[:-1], u[1:]):
            c = (AMB if self.G['est'][a] else NAR) if color else BL; x0, x1 = self.X(self.s[a]) * S, self.X(self.s[b]) * S + 1; y0, y1 = [(self.Y(self.z[i]) - 880) * S for i in (a, b)]
            d.polygon([(x0, y0), (x1, y1), (x1, yb), (x0, yb)], fill=c + (110 if color else 45,)); d.line([(x0, y0), (x1, y1)], fill=c + (255 if color else 150,), width=3 * S)
        return I.resize((W, H - 880), Image.LANCZOS)

    def cargar(self, n, suave=True):
        """Proyección de los sitios en cada fotograma; elige los 4 más cercanos y suaviza apariciones."""
        J = [json.load(open(f)) if os.path.exists(f := f'{self.d}/f/{i:05d}.json') else {} for i in range(n)]; N = [k for k in next(j for j in J if j) if k != '_marca']; V = {k: np.zeros(n) for k in N}
        for i, j in enumerate(J):
            if not j or self.G['fase'][i] == 0: continue
            c = [(j[k][2] * (.35 if k in self.cfg['_fijos'] else 1), k) for k in N if not j[k][3] and 0 < j[k][2] < (1e9 if k in self.cfg['_fijos'] else 2600) and .05 < j[k][0] < .95 and .26 < j[k][1] < .84]
            if self.G['fase'][i] == 4 and self.G['uu'][i] > .2: c = [e for e in c if e[1] in self.cfg['_fijos']]
            caj = self.zonas(self.G['fase'][i])
            for _, k in sorted(c):
                if sum(V[k_][i] for k_ in N) < 4 and self.coloca(j[k], k, caj)[2]: V[k][i] = 1
        self.JS, self.OC = J, {k: np.clip(GF(V[k], 9) * 1.15 - .1, 0, 1) if suave else V[k] for k in N}

    def zonas(self, ph):
        """Rectángulos que no puede pisar una etiqueta: título, leyenda, cartel de la cumbre y ficha final."""
        z = [(40, 20, 420, 146)] + [(1420, 20, 1880, 130)] * bool(self.recon) if ph != 4 else [(30, 80, 700, 970)]; return z + [(480, 160, 1440, 380)] * int(ph == 2)

    def coloca(self, j, n, caj):
        """Sitúa la etiqueta sobre su punto y la sube si choca; añade su caja a `caj`. Devuelve x, y y si cabe."""
        x, y = j[0] * W, (1 - j[1]) * H; w = self.med_.textlength(n, font=F(28)) / 2 + 18; x = min(max(x, w + 22), W - w - 22); b = lambda v: (x - w - 8, v - 108, x + w + 8, v - 54)
        ch = lambda c: any(c[0] < z[2] and c[2] > z[0] and c[1] < z[3] and c[3] > z[1] for z in caj); v = y
        while ch(b(v)) and v > 170 and y - v < 230: v -= 58
        ok = not ch(b(v))
        if ok: caj.append(b(v))
        return x, v, ok

    def cuadro(self, f):
        I = Image.open(f'{self.d}/f/{f:05d}.jpg').convert('RGBA').resize((W, H)); j = self.JS[f]; ph, u, q, ti = int(self.G['fase'][f]), float(self.G['uu'][f]), float(self.G['q'][f]), int(self.t[f]); O = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(O); R = self.R; C = self.cfg; caj, zon = [], self.zonas(ph)
        for n, v in self.OC.items():
            al = float(v[f])
            if al < .05: continue
            x, y = j[n][0] * W, (1 - j[n][1]) * H; w = d.textlength(n, font=F(28)); x_, yy, _ = self.coloca(j[n], n, zon)
            caj.append((x_, yy, w)); d.line([(x, y), (x, yy - 58)], fill=BL + (int(215 * al),), width=3); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=BL + (int(255 * al),))
        for (x_, yy, w), n in zip(caj, [n for n, v in self.OC.items() if v[f] >= .05]):  # cajas encima de las guías
            al = float(self.OC[n][f]); d.rounded_rectangle([x_ - w / 2 - 18, yy - 104, x_ + w / 2 + 18, yy - 58], 12, fill=(12, 20, 30, int(215 * al))); d.text((x_, yy - 81), n, font=F(28), fill=BL + (int(255 * al),), anchor='mm')
        m = j.get('_marca')
        if m and m[2] > 0 and -.05 < m[0] < 1.05 and -.05 < m[1] < 1.05:
            x, y, r = m[0] * W, (1 - m[1]) * H, 19; sh = Image.new('RGBA', (W, H)); ImageDraw.Draw(sh).ellipse([x - r - 3, y - r + 3, x + r + 3, y + r + 9], fill=(0, 0, 0, 130)); O = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(5)), O)
            l = 4 * (2 * r + 8); c = Image.new('RGBA', (l, l)); e = ImageDraw.Draw(c); e.ellipse([8, 8, l - 8, l - 8], fill=BL); e.ellipse([28, 28, l - 28, l - 28], fill=NAR); O.alpha_composite(c.resize((l // 4,) * 2, Image.LANCZOS), (int(np.clip(x - r - 4, 0, W - 60)), int(np.clip(y - r - 4, 0, H - 60))))
        ap = min(1, max(0, (u - .72) / .2)) if ph == 0 else 1 - min(1, max(0, (u - .12) / .12)) if ph == 4 else 1.
        if ap > 0: O = Image.alpha_composite(self.panel(q, ti, ph, ap), O)

        def capa(al, fn):
            nonlocal O
            if al > 0: K = Image.new('RGBA', (W, H)); fn(ImageDraw.Draw(K)); K.putalpha(K.getchannel('A').point(lambda v: int(v * al))); O = Image.alpha_composite(O, K)
        if ph == 0:
            def tit(e):
                t = C['titulo'].upper(); e.rectangle([0, 0, W, H], fill=(6, 12, 20, 95)); tx(e, (W / 2, 430), t, ajusta(e, t, W - 160, 150, 'Black'), BL, 'mm'); tx(e, (W / 2, 545), C['subtitulo'], ajusta(e, C['subtitulo'] or ' ', W - 160, 46, 'Medium'), BL, 'mm'); tx(e, (W / 2, 612), C['fecha'], F(36, 'Medium'), GR, 'mm')
            capa(min(1, u / .08) * (1 - min(1, max(0, (u - .58) / .14))), tit)
        if ph == 2:
            def cum(e):
                S = R['subida']; e.rounded_rectangle([W / 2 - 430, 170, W / 2 + 430, 372], 24, fill=OSC + (205,)); tx(e, (W / 2, 228), f"{C['alto']} · {R['alt_max']} m", ajusta(e, f"{C['alto']} · {R['alt_max']} m", 800, 66, 'Black'), BL, 'mm')
                tx(e, (W / 2, 288), f"Subida en {hm(S['min'])} · +{S['desnivel_m']} m en {num(S['km'], 1)} km", F(34, 'Medium'), BL, 'mm'); tx(e, (W / 2, 336), f"{hm(R['arriba_min'])} arriba" if R['arriba_min'] >= 2 else '', F(30, 'Medium'), GR, 'mm')
            capa(min(1, u / .08, (1 - u) / .08), cum)
        if ph == 4: capa(min(1, max(0, (u - .35) / .12)), self.ficha)
        I = Image.alpha_composite(I, O).convert('RGB'); g = min(1, f / 15, (len(self.t) - 1 - f) / 20); return I if g >= 1 else Image.blend(Image.new('RGB', (W, H)), I, max(0, g))

    def panel(self, q, ti, ph, ap):
        P = self.base.copy(); xx = int(self.X(q)); P.alpha_composite(self.pg, (0, 880)); P.alpha_composite(self.pc.crop((0, 0, max(1, xx), H - 880)), (0, 880)); K = Image.new('RGBA', (W, H)); e = ImageDraw.Draw(K); C = self.cfg
        a = max(ImageDraw.Draw(P).textlength(C['titulo'], font=F(46, 'Black')), 280); e.rounded_rectangle([44, 28, 94 + a, 138], 16, fill=OSC + (165,))
        if self.recon: e.rounded_rectangle([1426, 28, 1876, 122], 16, fill=OSC + (165,))
        P.alpha_composite(K); e = ImageDraw.Draw(P); tx(e, (70, 42), C['titulo'], F(46, 'Black')); tx(e, (70, 96), C['fecha'], F(25, 'Medium'), GR); zi = float(np.interp(q, self.s, self.z)); y = self.Y(zi); e.ellipse([xx - 9, y - 9, xx + 9, y + 9], fill=BL, outline=NAR, width=4)
        if self.recon:
            for i, (c, v) in enumerate(((NAR, 'Medido por el reloj'), (AMB, 'Reconstruido con senderos'))): y = 58 + i * 36; w = e.textlength(v, font=F(25, 'Medium')); tx(e, (1850, y), v, F(25, 'Medium'), BL, 'rm'); e.line([(1788 - w, y), (1834 - w, y)], fill=c, width=8)
        km = self.s3[-1] / 1000; paso = 1 if km <= 10 else 2 if km <= 22 else 5 if km <= 55 else 10
        for i in range(0, int(km) + 1, paso): tx(e, (X0 + (X1 - X0) * i / km, 1042), f'{i} km', F(20, 'Medium'), GR, 'ma')
        zi += self.zpico * np.exp(-((q - self.s[self.ic]) / 60)**2); h = int(self.local + ti) % 86400
        M = [('DISTANCIA', num(np.interp(q, self.s, self.s3) / 1000, 2), 'km'), ('ALTITUD', num(zi), 'm'), ('DESNIVEL +', num(np.interp(q, self.s, self.gan)), 'm'), ('TIEMPO', f'{ti // 3600}:{ti // 60 % 60:02d}', 'h'), ('HORA', f'{h // 3600}:{h // 60 % 60:02d}', ''), ('PENDIENTE', num(np.interp(q, self.s, self.pen)) if ph in (1, 3) else '0', '%')]
        if self.hay_fc: M.append(('PULSO', f'{self.fc[ti]:.0f}' if self.med[ti] and ph != 4 else '– –', 'lpm'))
        for i, (a, b, c) in enumerate(M): x = X0 + i * 1834 // len(M); tx(e, (x, 790), a, F(21), GR); tx(e, (x, 815), b, F(56, 'Black')); tx(e, (x + e.textlength(b, font=F(56, 'Black')) + 8, 843), c, F(27, 'Medium'), GR)
        if ap < 1: P.putalpha(P.getchannel('A').point(lambda v: int(v * ap)))
        return P

    def ficha(self, e):
        R, C = self.R, self.cfg; T = R['total']; h = [int(self.local + v) % 86400 for v in (0, len(self.med) - 1)]; e.rounded_rectangle([40, 90, 690, 960], 28, fill=OSC + (215,)); tx(e, (80, 135), C['titulo'], ajusta(e, C['titulo'], 570, 72, 'Black')); tx(e, (80, 222), C['fecha'] + ' · ' + ' a '.join(f'{v // 3600}:{v // 60 % 60:02d}' for v in h), F(26, 'Medium'), GR)
        F_ = [('Distancia', num(R['distancia_km'], 1) + ' km'), ('Desnivel', f"+{R['sube_m']} m"), ('Tiempo total', hm(T['min'])), ('En movimiento', '≈ ' + hm(round(T['min_mov'] / 5) * 5)), *([('Subida', hm(R['subida']['min']))] if (C.get('segundos') or {}).get('alto') != 0 else [])]
        if 'fc_media' in T: F_.append(('Pulso medio / máximo', f"{T['fc_media']:.0f} / {T['fc_max']:.0f} lpm"))
        for i, (a, b) in enumerate(F_): y = 310 + i * 88; tx(e, (80, y), a, F(30, 'Medium'), GR, 'lm'); tx(e, (650, y), b, F(38, 'Black'), BL, 'rm'); e.line([(80, y + 44), (650, y + 44)], fill=BL + (40,), width=2)
        n = []; p = 100 - R['trazado_pct']['medido']
        if self.recon and p: n.append(f'{p} % del trazado, reconstruido')
        if C.get('nieve'): n.append('Nieve simulada')
        tx(e, (80, 850), 'Mapa: PNOA y MDT © IGN · Senderos © OpenStreetMap', F(22, 'Medium'), GR); tx(e, (80, 885), ' · '.join(n), F(23, 'Medium'), AMB)

    def montar(self, salida):
        n = len(self.t); self.cargar(n); global _R; _R = self
        p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '30', '-i', '-', '-vf', 'scale=out_color_matrix=bt709', '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', salida], stdin=subprocess.PIPE)
        with multiprocessing.get_context('fork').Pool(8) as P:  # Python 3.14 ya no usa fork por defecto
            for b in P.imap(_bytes, range(n), chunksize=4): p.stdin.write(b)
        p.stdin.close()
        if p.wait(): raise SystemExit('ffmpeg ha fallado.')


def _bytes(f): return _R.cuadro(f).tobytes()
