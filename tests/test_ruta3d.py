"""Pruebas sin red ni Blender: python -m unittest discover -s tests"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r3d import encajar, geo, guion
from r3d.leer import leer
from r3d.rotulos import Rotulos


def via(pts, **tags):
    la, lo = geo.inversa(*np.array(pts, float).T, 40.84, -3.96)
    return dict(type='way', id=1, nodes=list(range(len(pts))), tags=dict(highway='path') | tags, geometry=[dict(lat=a, lon=b) for a, b in zip(la, lo)])


class Geo(unittest.TestCase):
    def test_ida_y_vuelta(self):
        la, lo = np.array([40.84, 40.92, 40.5]), np.array([-3.96, -4.4, -3.3]); a, b = geo.inversa(*geo.utm(la, lo), 40.8, -3.9)
        self.assertLess(max(abs(a - la).max(), abs(b - lo).max()) * 111e3, 1e-3)  # m


class Leer(unittest.TestCase):
    def escribir(self, puntos):
        f = tempfile.NamedTemporaryFile('w', suffix='.gpx', delete=False); f.write('<gpx><trk><trkseg>' + puntos + '</trkseg></trk></gpx>'); f.close(); self.addCleanup(os.remove, f.name); return f.name

    def test_gpx(self):
        d, e = leer(self.escribir(''.join(f'<trkpt lat="40.{8000 + i}" lon="-3.9"><ele>{800 + i}</ele><time>2026-01-02T10:{i // 60:02d}:{i % 60:02d}Z</time></trkpt>' for i in range(100))))
        self.assertEqual((len(d['t']), d['t'][-1], e['tz'], d['alt'][3]), (100, 99, 3600, 803)); self.assertTrue(np.isnan(d['fc']).all())

    def test_sin_hora(self):
        with self.assertRaises(SystemExit): leer(self.escribir('<trkpt lat="40.8" lon="-3.9"><ele>1</ele></trkpt>'))


class Encaje(unittest.TestCase):
    """Sendero en L de 1 000 + 1 000 m; se anda a 1 m/s y el reloj pierde la señal entre los 700 y los 1 300 s."""
    def setUp(self):
        x0, y0 = map(float, geo.utm(40.84, -3.96)); self.osm = [via([(x0 + i, y0) for i in range(0, 1001, 50)] + [(x0 + 1000, y0 + i) for i in range(50, 1001, 50)])]
        t = np.arange(0, 2001.); x, y = x0 + np.minimum(t, 1000), y0 + np.maximum(t - 1000, 0); la, lo = geo.inversa(x, y, 40.84, -3.96); m = (t > 700) & (t < 1300)
        self.d = dict(t=t, lat=np.where(m, np.nan, la), lon=np.where(m, np.nan, lo), alt=np.full(len(t), 800.), fc=np.full(len(t), 120.), v=np.ones(len(t)), t0=0.); self.alt = lambda x, y: 800 + 0 * np.asarray(x, float)

    def test_hueco_por_el_sendero(self):
        L, av = encajar.encajar(self.d, self.osm, self.alt); self.assertAlmostEqual(L['s'][-1], 2000, delta=40)  # en línea recta serían 1 824 m
        self.assertTrue(any('HUECO' in v for v in av)); self.assertTrue((np.diff(L['sT']) >= -1e-6).all())

    def test_sin_encaje_sigue_el_gps(self):
        self.osm[0]['geometry'] = [dict(lat=g['lat'] + .0002, lon=g['lon']) for g in self.osm[0]['geometry']]; L, _ = encajar.encajar(self.d, self.osm, self.alt, encaje=False)
        self.assertLess(abs(L['y'][:300] - L['y'][0]).max(), 1); self.assertTrue(any(L['est'] == 0))

    def test_hueco_corto_entre_tramos_es_parada(self):
        p = lambda i: (self.d['lat'][i], self.d['lon'][i])
        c = [dict(t=[0, 600], modo='sendero', por=[p(0), p(600)]), dict(t=[720, 2000], modo='sendero', por=[p(600), p(2000)])]; L, _ = encajar.encajar(self.d, self.osm, self.alt, c)
        self.assertAlmostEqual(L['s'][-1], 2000, delta=40); self.assertAlmostEqual(L['sT'][700], L['sT'][620], delta=5)


class Reconstruir(unittest.TestCase):
    """Red en rejilla (calles cada 400 m). Se anda en L y a los 900 s el GPS salta 600 m al oeste y ya no vuelve."""
    def setUp(self):
        x0, y0 = map(float, geo.utm(40.84, -3.96)); self.o = np.array([x0, y0]); V = []
        for k in range(0, 2001, 400):
            for p in ([(k, j) for j in range(0, 2001, 50)], [(j, k) for j in range(0, 2001, 50)]):
                v = via([(x0 + a, y0 + b) for a, b in p]); v['nodes'] = [a * 10000 + b for a, b in p]; V.append(v)
        self.osm = V; t = np.arange(0, 2401.); self.x, self.y = np.minimum(t, 1200), np.clip(t - 1200, 0, 1200); self.t = t; self.alt = lambda x, y: 800 + 0 * np.asarray(x, float)

    def datos(self, dx, dy, v=1.):
        la, lo = geo.inversa(self.o[0] + self.x + dx, self.o[1] + self.y + dy, 40.84, -3.96); n = np.full(len(self.t), np.nan); return dict(t=self.t, lat=la, lon=lo, alt=n, fc=n, v=n if v is None else np.full(len(n), v), t0=0.)

    def ruta(self, d): L, av = encajar.encajar(d, self.osm, self.alt); return np.c_[L['x'], L['y']] - self.o, L, av

    def test_salto_no_se_dibuja(self):
        for v in (1., None):
            X, L, av = self.ruta(self.datos(np.where(self.t > 900, -600., 0), np.where(self.t > 900, 150., 0), v)); d = np.minimum(np.where(X[:, 0] <= 1210, abs(X[:, 1]), 1e9), abs(X[:, 0] - 1200)); self.assertLess(d.max(), 15); self.assertAlmostEqual(L['s'][-1], 2400, delta=80 if v else 250)
            self.assertAlmostEqual(np.interp(1500, L['T'], L['sT']), 1500, delta=60 if v else 200); self.assertFalse([a for a in av if a.startswith('IMPOSIBLE')])

    def test_atajo_de_verdad_se_respeta(self):
        self.x, self.y = [np.interp(self.t, [0, 600, 1200, 2400], p) for p in ([0, 600, 1000, 2000], [0, 0, 400, 400])]; X, L, _ = self.ruta(self.datos(0, 0))  # diagonal por el prado
        from scipy.spatial import cKDTree
        self.assertLess(cKDTree(X).query(np.c_[self.x, self.y])[0].max(), 45)

    def test_ida_y_vuelta_no_se_deshace(self):
        self.x = np.where(self.t <= 1200, self.t, 2400 - self.t); self.y = 0 * self.t; _, L, _ = self.ruta(self.datos(0, 0)); self.assertAlmostEqual(L['s'][-1], 2400, delta=60)

    def test_comprobacion_final(self):
        red = encajar.Red(self.osm); s, xy = encajar.densa(self.o + np.array([[200., 100], [200., 300]])); pared = np.interp(s, [80, 120], [800, 900])
        self.assertIn('IMPOSIBLE', encajar.imposibles(red, s, xy, pared, np.arange(200.), 3.)[0]); self.assertEqual(encajar.imposibles(red, s, xy, 0 * s, np.arange(200.), 3.), [])
        self.assertIn('IMPOSIBLE', encajar.imposibles(red, s, xy, 0 * s, np.arange(200.) * 9, 3.)[0])


class Camara(unittest.TestCase):
    """Ida y vuelta por el mismo camino: el caso que daba un latigazo de 332 °/s arriba."""
    def medir(self, alto):
        u = np.arange(0, 3000, 2.); x = np.r_[u, u[::-1][1:]]; s = np.arange(len(x)) * 2.; y = 200 * np.sin(x / 400); z = 500 + .2 * x; o = np.zeros(len(s), int)
        G = guion.guion(dict(s=s, x=x, y=y, z=z, tun=o > 0, est=o), lambda a, b: 500 + .2 * np.asarray(a, float), int(np.argmax(z)), 0, dict(segundos=dict(inicio=5, subida=25, alto=alto, bajada=15, final=7)), [0, 0])
        v = G['tgt'] - G['cam']; w = np.abs(np.gradient(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))) * 30 * 180 / np.pi; px, py = guion.pantalla(G); k = (G['fase'] == 1) | (G['fase'] == 3); return w.max(), px[k], py[k]

    def test_giro_y_encuadre(self):
        for alto in (5, 0):
            w, x, y = self.medir(alto); self.assertLess(w, 90); self.assertTrue((x > .05).all() and (x < .95).all() and (y > .2).all() and (y < .95).all())


class Etiquetas(unittest.TestCase):
    def test_no_pisan_ni_leyenda_ni_entre_si(self):
        from PIL import Image, ImageDraw
        R = Rotulos.__new__(Rotulos); R.recon = True; R.med_ = ImageDraw.Draw(Image.new('L', (1, 1))); c = R.zonas(1); n = len(c)
        self.assertFalse(R.coloca([.88, .9, 1], 'Bajo la leyenda', c)[2]); a, b = R.coloca([.5, .5, 1], 'Uno', c), R.coloca([.5, .5, 1], 'Dos', c)
        self.assertTrue(a[2] and b[2]); self.assertGreaterEqual(a[1] - b[1], 54); self.assertEqual(len(c), n + 2)


if __name__ == '__main__': unittest.main()
