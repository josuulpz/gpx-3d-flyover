#!/usr/bin/env python3
"""Vídeo 3D de una salida de monte a partir del archivo del reloj (FIT, TCX o GPX). Uso y opciones: README.

  ruta3d.py nuevo ARCHIVO NOMBRE [--titulo T] [--subtitulo S] [--nieve MANCHAS CONTINUA]
  ruta3d.py preparar NOMBRE     descargas, encaje en senderos, cifras, GPX, gráfica y mapa (≈ 2-4 min)
  ruta3d.py prueba NOMBRE       hoja con 10 fotogramas ya rotulados (≈ 1 min)
  ruta3d.py terminar NOMBRE     render y montaje del MP4 (1-2 s por fotograma con una gráfica integrada)
  ruta3d.py limpiar NOMBRE      borra fotogramas y teselas y conserva el resultado
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

AQUI = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, AQUI)
import cv2
import numpy as np

from r3d import analisis, descargar, encajar, geo, grafica, guion as gui, rotulos
from r3d.leer import leer

try: from r3d import local  # opcional: carpetas, perfil, entrega y segundo plano de esta máquina
except ImportError: local = None

BASE = os.path.abspath(os.environ.get('RUTA3D_BASE', local.BASE if local else 'rutas'))
MESES = 'enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre'.split()
DEF = dict(titulo='', subtitulo='', fecha='', alto='', nieve=None, encaje=True, tramos=[], sitios={}, ocultar=[], vmax=None, segundos={}, fc_max=190, fc_reposo=60, tmb_kcal_dia=1700) | (local.PERFIL if local else {})


def carpeta(n):
    d = f'{BASE}/{n}'
    if not os.path.exists(d + '/ruta.json'): sys.exit(f'No existe {d}. Empieza por: ruta3d.py nuevo ARCHIVO {n}')
    c = DEF | json.load(open(d + '/ruta.json')); raros = set(c) - set(DEF) - {'archivo'}
    if raros: sys.exit(f'Claves desconocidas en ruta.json: {", ".join(sorted(raros))}')
    return d, c


def nuevo(a):
    if not re.fullmatch(r'[A-Za-z0-9ÁÉÍÓÚÜÑáéíóúüñ_-]+', a.nombre): sys.exit('El nombre solo puede llevar letras, números, guion y guion bajo (compatibles con Windows).')
    d = f'{BASE}/{a.nombre}'
    if os.path.exists(d): sys.exit(f'Ya existe {d}: usa otro nombre o edita su ruta.json.')
    datos, ex = leer(a.archivo); os.makedirs(d + '/datos'); fn = 'original' + os.path.splitext(a.archivo)[1].lower(); shutil.copy(a.archivo, f'{d}/{fn}'); f = dt.datetime.fromtimestamp(datos['t0'] + ex['tz'], dt.timezone.utc)
    c = DEF | dict(archivo=fn, titulo=a.titulo or a.nombre, subtitulo=a.subtitulo or '', fecha=f'{f.day} de {MESES[f.month - 1]} de {f.year}', nieve=dict(manchas=a.nieve[0], continua=a.nieve[1]) if a.nieve else None)
    json.dump(c, open(d + '/ruta.json', 'w'), ensure_ascii=False, indent=1); print(f'Creada {d}\nSigue con: ruta3d.py preparar {a.nombre}')


def sitios(osm, L, c, alt, ic):
    """Cimas a menos de 1,2 km de la ruta y túneles, collados, refugios y ermitas a menos de 60 m; lo de ruta.json manda."""
    from scipy.spatial import cKDTree
    kd = cKDTree(np.c_[L['x'], L['y']]); o = {}
    for e in osm:
        t = e.get('tags', {}); n = t.get('name'); g = e if e['type'] == 'node' else (e.get('geometry') or [{}])[0]; pico = t.get('natural') == 'peak'
        if e['type'] == 'way' and t.get('highway') and not t.get('tunnel'): continue
        if not n or n in c['ocultar'] or 'lat' not in g: continue
        x, y = map(float, geo.utm(g['lat'], g['lon']))
        if kd.query([x, y])[0] > (1200 if pico else 60) or any(np.hypot(x - v[0], y - v[1]) < 120 for v in o.values()): continue
        o.setdefault(t.get('name:es', n), (x, y))
    for n, (la, lo) in c['sitios'].items():
        x, y = map(float, geo.utm(la, lo)); o = {k: v for k, v in o.items() if np.hypot(x - v[0], y - v[1]) > 60}; o[n] = (x, y)
    cimas = [(np.hypot(v[0] - L['x'][ic], v[1] - L['y'][ic]), k) for k, v in o.items()]; d, k = min(cimas, default=(1e9, ''))
    if d > 80: k = 'Punto más alto'; o[k] = (float(L['x'][ic]), float(L['y'][ic]))
    return {n: [*v, float(alt([v[0]], [v[1]])[0])] for n, v in o.items()}, k


def preparar(a):
    d, c = carpeta(a.nombre); D = d + '/datos'; datos, ex = leer(f"{d}/{c['archivo']}"); k = np.isfinite(datos['lat']); la, lo = datos['lat'][k], datos['lon'][k]; x, y = geo.utm(la, lo)
    M = 2200; x0, y0, x1, y1 = [float(v) for v in (np.floor(x.min() / 100) * 100 - M, np.floor(y.min() / 100) * 100 - M, np.ceil(x.max() / 100) * 100 + M, np.ceil(y.max() / 100) * 100 + M)]; lado = max(x1 - x0, y1 - y0)
    if lado > 26000: sys.exit(f'La ruta ocupa {lado / 1000:.0f} km: demasiado para una sola escena (tope 26 km).')
    print('Descargando senderos y relieve…'); osm = descargar.senderos(D, la.min() - .015, lo.min() - .02, la.max() + .015, lo.max() + .02); Z, zx, zy = descargar.relieve(D, 'mdt5', 5, x0, y0, x1, y1); alt = encajar.alturas(Z, zx, zy, 5.)
    L, av = encajar.encajar(datos, osm, alt, c['tramos'], c['vmax'], c['encaje']); R, A = analisis.analizar(L, datos, ex, c); P, alto = sitios(osm, L, c, alt, A['ic']); c['alto'] = c['alto'] or alto
    np.savez(D + '/linea.npz', **L); json.dump(R, open(d + '/cifras.json', 'w'), ensure_ascii=False, indent=1); json.dump(dict(avisos=av, sC=float(L['s'][A['ic']]), S=float(L['s'][-1])), open(D + '/calidad.json', 'w'), ensure_ascii=False); gpx(d, c, L, A, datos['t0'], la.mean(), lo.mean()); grafica.grafica(d + '/rendimiento.png', c, L, A, R)
    print('Descargando ortofoto…'); r1 = max(.65, lado / 12000); ta = 1200 * r1; n, m = int(np.ceil((x1 - x0) / ta)), int(np.ceil((y1 - y0) / ta)); descargar.ortofoto(D, 'orto', x0, y0, ta, n, m, 1200)
    fx, fy = L['x'].min() - 300, L['y'].min() - 300; fa, fb = np.ptp(L['x']) + 600, np.ptp(L['y']) + 600; r2 = max(.25, max(fa, fb) / 10800); tb = 1200 * r2; p, q = int(np.ceil(fa / tb)), int(np.ceil(fb / tb)); descargar.ortofoto(D, 'fina', fx, fy, tb, p, q, 1200)
    lx, ly = round((x0 + x1) / 2 - 20000, -2), round((y0 + y1) / 2 - 20000, -2); descargar.ortofoto(D, 'lejos', lx, ly, 5000, 8, 8, 1000); Zl, gx, gy = descargar.relieve(D, 'mdt25', 25, lx, ly, lx + 40000, ly + 40000)
    s = 1
    while Z[::s, ::s].size > 2.6e6: s += 1  # límite de memoria de la iGPU
    cx, cy = zx + np.arange(Z.shape[1])[::s] * 5., zy - np.arange(Z.shape[0])[::s] * 5.; np.savez(D + '/mallas.npz', core=Z[::s, ::s], cx=cx, cy=cy, far=Zl[::2, ::2], fx=gx + np.arange(Zl.shape[1])[::2] * 25., fy=gy - np.arange(Zl.shape[0])[::2] * 25.)
    o = [round((x0 + x1) / 2), round((y0 + y1) / 2)]; hm = encajar.alturas(Z[::s, ::s], zx, zy, 5. * s); G = gui.guion(L, hm, A['ic'], A['ts'], c, o); np.savez(D + '/guion.npz', **G)
    json.dump(dict(origen=o, orto=[x0, y0, n * ta, m * ta], fina=[fx, fy, p * tb, q * tb], lejos=[lx, ly, 40000, 40000], nieve=c['nieve'], sitios=P, alto=alto), open(D + '/escena.json', 'w'), ensure_ascii=False); mapa(d, L, osm, x0, y0, n * ta, m * ta)
    huella(d, True); shutil.rmtree(d + '/f', ignore_errors=True)
    T, U, V = R['total'], R['subida'], R['reloj']; reloj = ' · '.join(f'{k} {v}' for k, v in V.items() if v is not None); print(f"\nRUTA {R['distancia_km']} km · +{R['sube_m']} / −{R['baja_m']} m · {rotulos.hm(T['min'])} · alto: {c['alto']} ({R['alt_max']} m)\nRELOJ {reloj}\nSUBIDA {U['desnivel_m']} m en {rotulos.hm(U['min'])}: {U['m_h']} m/h ({U['m_h_mov']} en movimiento), {U.get('fc_media', 0):.0f} lpm\nTRAZADO {R['trazado_pct']}  VÍDEO {len(G['q']) / 30:.0f} s, render ≈ {len(G['q']) * 1.2 / 60:.0f} min\nSITIOS {', '.join(P)}")
    print('\nAVISOS' if av else '\nSin avisos: el GPS encaja.'); [print(' -', v) for v in av]; print(f'\nMira {d}/mapa.png antes de seguir. Si algo no encaja, corrige «tramos» en ruta.json y repite. Después: ruta3d.py prueba {a.nombre}')


def huella(d, escribir=False):
    """Impide renderizar con un ruta.json cambiado después de preparar."""
    h = hashlib.sha256(open(d + '/ruta.json', 'rb').read()).hexdigest(); f = d + '/datos/huella'
    if escribir: open(f, 'w').write(h)
    elif not os.path.exists(f) or open(f).read() != h: sys.exit('ruta.json ha cambiado o la ruta no está preparada: ejecuta antes «preparar».')


def gpx(d, c, L, A, t0, la0, lo0):
    la, lo = geo.inversa(L['x'], L['y'], la0, lo0); T, sT, s = L['T'], L['sT'], L['s']; f = lambda v: v.replace('&', '&amp;').replace('<', '&lt;')
    o = [f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="ruta-3d" xmlns="http://www.topografix.com/GPX/1/1" xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1"><metadata><desc>Trazado encajado en senderos de OpenStreetMap; altitud del MDT 5 m del IGN; horas y pulso del reloj</desc></metadata><trk><name>{f(c["titulo"])}</name><trkseg>']
    for i in sorted({*range(0, len(T), 5), len(T) - 1}):
        hr = f'<extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>{A["h"][i]:.0f}</gpxtpx:hr></gpxtpx:TrackPointExtension></extensions>' if A['med'][i] else ''
        o.append(f'<trkpt lat="{np.interp(sT[i], s, la):.7f}" lon="{np.interp(sT[i], s, lo):.7f}"><ele>{np.interp(sT[i], s, L["z"]):.1f}</ele><time>{dt.datetime.fromtimestamp(t0 + i, dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}</time>{hr}</trkpt>')
    open(d + '/ruta.gpx', 'w').write('\n'.join(o) + '\n</trkseg></trk></gpx>\n')


def mapa(d, L, osm, x0, y0, w, h):
    """Planta para revisar: senderos en cian, ruta elegida en blanco, GPS del reloj coloreado por tiempo con el minuto."""
    im = cv2.imread(d + '/datos/orto.jpg'); r = w / im.shape[1]; X, Y = L['P'][:, 1], L['P'][:, 2]; a0, a1 = min(X.min(), L['x'].min()) - 150, max(X.max(), L['x'].max()) + 150; b0, b1 = min(Y.min(), L['y'].min()) - 150, max(Y.max(), L['y'].max()) + 150
    c = im[max(0, int((y0 + h - b1) / r)):int((y0 + h - b0) / r), max(0, int((a0 - x0) / r)):int((a1 - x0) / r)]; e = 1900 / max(c.shape[:2]) / r; c = (cv2.resize(c, None, fx=e * r, fy=e * r) * .6).astype('u1'); q = lambda P: np.round((np.asarray(P) - [a0, b1]) * [e, -e]).astype(int)
    for v in osm:
        if v['type'] == 'way' and 'highway' in v['tags']: cv2.polylines(c, [q(np.c_[geo.utm(np.array([g['lat'] for g in v['geometry']]), np.array([g['lon'] for g in v['geometry']]))])], False, (230, 220, 60), 1, 16)
    cv2.polylines(c, [q(np.c_[L['x'], L['y']])], False, (255, 255, 255), 4, 16); T = L['P'][:, 0]; col = cv2.applyColorMap((255 * T / T[-1]).astype('u1')[:, None], cv2.COLORMAP_JET)[:, 0]; z = q(L['P'][:, 1:3]); sig = 0
    for i in range(0, len(z), 3): cv2.circle(c, tuple(map(int, z[i])), 2, col[i].tolist(), -1, 16)
    for i in range(len(z)):
        if T[i] >= sig: cv2.putText(c, str(int(T[i] // 60)), tuple(map(int, z[i] + 6)), 0, .5, (0, 255, 255), 1, 16); sig = (T[i] // 600 + 1) * 600
    cv2.imwrite(d + '/mapa.png', c)


def rotulador(d, c):
    datos, ex = leer(f"{d}/{c['archivo']}"); L = dict(np.load(d + '/datos/linea.npz')); G = dict(np.load(d + '/datos/guion.npz')); R, A = analisis.analizar(L, datos, ex, c); E = json.load(open(d + '/datos/escena.json')); c['alto'] = c['alto'] or E['alto']; c['_fijos'] = {E['alto']}
    return rotulos.Rotulos(d, c, L, G, A, R, datos['t0'] + ex['tz'])


def libre():
    return int(re.search(r'MemAvailable:\s+(\d+)', open('/proc/meminfo').read())[1]) / 2**20  # GiB


def blender(d, cuales):
    """Cede la memoria: espera a que haya 7 GiB libres, se aparta si quedan menos de 0,8 GiB y sigue donde iba.

    Una gráfica integrada usa la RAM común: un render junto a otro programa pesado puede dejar el equipo sin memoria."""
    o = ['blender', '-b', '--python-exit-code', '1', '--python', AQUI + '/r3d/escena.py', '--', d, cuales, '1920', '1080']; nulos = 0; hechos = lambda: len(glob.glob(d + '/f/[0-9]*[0-9].jpg')); fin = time.time() + 12 * 3600
    while True:
        while libre() < 7:
            if time.time() > fin: sys.exit('Blender ha fallado: sin memoria libre durante horas; repite la orden y sigue donde iba.')
            time.sleep(20)
        n = hechos(); cedido = False
        with open(d + '/blender.log', 'w') as g:
            p = subprocess.Popen(o, env=os.environ | {'MUESTRAS': os.environ.get('MUESTRAS', '8')}, stdout=g, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(1)
                if not cedido and libre() < .8: cedido = True; p.kill()
        if not p.returncode: return
        nulos = 0 if hechos() > n else nulos + (.2 if cedido else 1)  # ceder 15 veces sin avanzar también es un fallo
        if cuales != 'todos' or nulos >= 3: break
        time.sleep(30)
    sys.exit(''.join([v for v in open(d + '/blender.log') if not v.startswith(('Fra:', 't '))][-12:]) + f'\nBlender ha fallado; registro en {d}/blender.log')


def prueba(a):
    d, c = carpeta(a.nombre); huella(d); fase, n = (lambda f: (f, len(f)))(np.load(d + '/datos/guion.npz')['fase']); F = []
    for i, u in ((0, .4), (1, .08), (1, .35), (1, .65), (1, .95), (2, .5), (3, .12), (3, .5), (3, .85), (4, .85)):
        k = np.where(fase == i)[0]
        if len(k): F.append(int(k[int(u * (len(k) - 1))]))
    blender(d, ','.join(map(str, F))); r = rotulador(d, c); r.cargar(n, suave=False); I = [np.array(r.cuadro(f).resize((960, 540)))[..., ::-1] for f in F]; I += [np.zeros_like(I[0])] * (len(I) % 2)
    cv2.imwrite(d + '/prueba.jpg', np.vstack([np.hstack(I[i:i + 2]) for i in range(0, len(I), 2)]), [1, 90]); print(f'{d}/prueba.jpg  (fotogramas {F})\nSi está bien: ruta3d.py terminar {a.nombre}')


def terminar(a):
    d, c = carpeta(a.nombre); huella(d)
    if a.aqui or not local: return _terminar(d, c, a)
    o = [sys.executable, AQUI + '/ruta3d.py', 'terminar', a.nombre, '--aqui'] + ['--sin-entregar'] * a.sin_entregar + ['--sin-aviso'] * a.sin_aviso
    local.lanzar('ruta3d', d, [f'RUTA3D_BASE={BASE}', *o])


def _terminar(d, c, a):
    n = len(np.load(d + '/datos/guion.npz')['q']); blender(d, 'todos'); hay = len(glob.glob(d + '/f/[0-9]*[0-9].jpg'))
    if hay != n: sys.exit(f'Faltan fotogramas: {hay} de {n}. Repite «terminar»: sigue donde se quedó.')
    v = f'{d}/{a.nombre}-3D.mp4'; r = rotulador(d, c); r.montar(v); mal = control(d, r); json.dump(mal, open(d + '/datos/control.json', 'w'), ensure_ascii=False); p = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', v], capture_output=True, text=True).stdout.strip().strip(',')
    if p != str(n): sys.exit(f'El vídeo tiene {p} fotogramas y debería tener {n}.')
    print(v, *mal, sep='\n')
    if local and not a.sin_entregar: local.entregar(d, c, a)


def control(d, r):
    """Lo que se miraría a ojo: que la ruta se vea en pantalla y que no haya fotogramas vacíos o negros."""
    m = []; fase = r.G['fase']; k = np.where((fase == 1) | (fase == 3))[0]; M = [r.JS[f].get('_marca') for f in k]
    if len(k) and np.mean([bool(v and v[2] > 0 and .02 < v[0] < .98 and .02 < v[1] < .98) for v in M]) < .95: m.append('la ruta se sale de plano')
    I = [cv2.imread(f'{d}/f/{f:05d}.jpg', 0) for f in np.linspace(0, len(fase) - 1, 60).astype(int)]
    if any(i is None or i.std() < 8 or i.mean() < 15 for i in I): m.append('fotogramas vacíos')
    return m


def limpiar(a):
    d, _ = carpeta(a.nombre); t = lambda: sum(os.path.getsize(os.path.join(r, f)) for r, _, F in os.walk(d) for f in F) / 2**20; x = t()
    for s in ('f', 'datos/orto', 'datos/fina', 'datos/lejos'): shutil.rmtree(f'{d}/{s}', ignore_errors=True)
    print(f'Liberados {x - t():.0f} MiB; se conservan el vídeo, el GPX, la gráfica, ruta.json y los mosaicos.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(required=True); q = s.add_parser('nuevo'); q.add_argument('archivo'); q.add_argument('nombre'); q.add_argument('--titulo'); q.add_argument('--subtitulo'); q.add_argument('--nieve', nargs=2, type=float, metavar=('MANCHAS', 'CONTINUA')); q.set_defaults(f=nuevo)
    for n, f in (('preparar', preparar), ('prueba', prueba), ('terminar', terminar), ('limpiar', limpiar)):
        q = s.add_parser(n); q.add_argument('nombre'); q.set_defaults(f=f)
        if n == 'terminar': [q.add_argument(o, action='store_true', help=argparse.SUPPRESS if not local else None) for o in ('--sin-entregar', '--sin-aviso', '--aqui')]; q.add_argument('--nube', help=argparse.SUPPRESS)
    if local:
        from r3d import lote
        q = s.add_parser('lote'); q.add_argument('que', choices=('preparar', 'estado', 'aceptar', 'descartar', 'render')); q.add_argument('rutas', nargs='*', type=int); q.add_argument('--origen', help='carpeta local en vez de la nube'); q.add_argument('--aqui', action='store_true'); q.set_defaults(f=lote.lote)
    a = p.parse_args(); a.f(a)


if __name__ == '__main__': main()
