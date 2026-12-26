"""Relieve (IGN, MDT 5 m y 25 m), ortofoto (PNOA) y senderos (OpenStreetMap). Reintenta; lo ya bajado no se repite."""
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

UA = 'route-map-script/1.0'  # genérico: nunca datos de quien lo usa
WMS = 'https://www.ign.es/wms-inspire/pnoa-ma'
WCS = 'https://servicios.idee.es/wcs-inspire/mdt'
OSM = ['overpass-api.de', 'overpass.private.coffee', 'overpass.kumi.systems', 'maps.mail.ru/osm/tools/overpass']


def curl(url, fn, *a, tope=150):
    subprocess.run(['curl', '-s', '-m', str(tope), '-A', UA, *a, url, '-o', fn], check=False)


def _tesela(a):
    caja, px, fn = a
    if os.path.exists(fn) and cv2.imread(fn) is not None: return True
    for k in range(9):  # el WMS da errores 500 sueltos: alternar formato los esquiva
        curl(f"{WMS}?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=OI.OrthoimageCoverage&STYLES=&CRS=EPSG:25830"
             f"&BBOX={','.join(f'{v:.3f}' for v in caja)}&WIDTH={px}&HEIGHT={px}&FORMAT=image/{('jpeg', 'png')[k % 2]}", fn + '.tmp')
        im = cv2.imread(fn + '.tmp')
        if im is not None and im.shape[:2] == (px, px):
            cv2.imwrite(fn, im, [1, 95]); os.remove(fn + '.tmp'); return True
        time.sleep(2 + k)
    return False


def ortofoto(d, nombre, x0, y0, lado, n, m, px):
    """Mosaico de n x m teselas de `lado` metros y `px` píxeles, con origen en la esquina suroeste."""
    sal = f'{d}/{nombre}.jpg'
    if os.path.exists(sal): return
    os.makedirs(f'{d}/{nombre}', exist_ok=True)
    J = [((x0 + i * lado, y0 + j * lado, x0 + (i + 1) * lado, y0 + (j + 1) * lado), px, f'{d}/{nombre}/{i}_{j}.jpg') for i in range(n) for j in range(m)]
    with ThreadPoolExecutor(4) as e: ok = list(e.map(_tesela, J))
    if not all(ok): raise SystemExit(f'Faltan {ok.count(False)} teselas de ortofoto ({nombre}): repite la orden, lo bajado se conserva.')
    im = np.vstack([np.hstack([cv2.imread(f'{d}/{nombre}/{i}_{j}.jpg') for i in range(n)]) for j in range(m - 1, -1, -1)])
    cv2.imwrite(sal, im, [1, 93]); print(f'  ortofoto {nombre}: {im.shape[1]}x{im.shape[0]} px')


def relieve(d, nombre, paso, x0, y0, x1, y1):
    """Devuelve (Z con la fila 0 al norte, x del primer centro, y del primer centro)."""
    fn = f'{d}/{nombre}.asc'
    for k in range(5):
        if os.path.exists(fn):
            L = open(fn, encoding='latin1').read().split('\n'); i = next((q for q, l in enumerate(L) if l.startswith('ncols')), None)
            if i is not None:
                H = {}
                while L[i][:1].isalpha(): a, b = L[i].split(); H[a.lower()] = float(b); i += 1
                nc, nr = int(H['ncols']), int(H['nrows']); v = ' '.join(L[i:i + nr]).split()
                if len(v) >= nc * nr:
                    Z = np.array(v[:nc * nr], float).reshape(nr, nc)
                    if (Z < -50).mean() > .3: raise SystemExit('Sin relieve del IGN en la zona: la herramienta solo cubre España.')
                    c = H['cellsize']; return np.maximum(Z, 0), H['xllcorner'] + c / 2, H['yllcorner'] + c * nr - c / 2
            if any('ExtentError' in v for v in L[:9]): raise SystemExit('Sin relieve del IGN en la zona: la herramienta solo cubre España.')
            os.remove(fn)
        time.sleep(3 * k)
        curl(f'{WCS}?service=WCS&version=2.0.1&request=GetCoverage&CoverageId=Elevacion25830_{paso}&SUBSET=x({x0:.0f},{x1:.0f})&SUBSET=y({y0:.0f},{y1:.0f})&format=ArcGrid', fn, tope=300)
    raise SystemExit(f'No se pudo descargar el relieve {nombre} del IGN.')


def senderos(d, s, w, n, e):
    fn = f'{d}/osm.json'
    if not os.path.exists(fn):
        c = f'({s:.4f},{w:.4f},{n:.4f},{e:.4f})'
        q = f'[out:json][timeout:120];(way["highway"]{c};node["natural"~"peak|saddle|cave_entrance"]["name"]{c};node["tourism"~"alpine_hut|wilderness_hut"]["name"]{c};way["amenity"="place_of_worship"]["name"]{c};);out geom;'
        for k in range(8):
            for h in OSM:
                curl(f'https://{h}/api/interpreter', fn + '.tmp', '--data-urlencode', 'data=' + q)
                try: json.load(open(fn + '.tmp'))['elements']
                except (ValueError, KeyError, OSError): continue
                os.replace(fn + '.tmp', fn); return json.load(open(fn))['elements']
            time.sleep(10)
        raise SystemExit('OpenStreetMap (Overpass) no responde: repite más tarde.')
    return json.load(open(fn))['elements']
