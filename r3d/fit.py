"""Lector mínimo de archivos FIT, sin dependencias. `decodificar` devuelve {número de mensaje: [{campo: valor}]}."""
import collections
import struct

BASE = {0: ('B', 1), 1: ('b', 1), 2: ('B', 1), 3: ('h', 2), 4: ('H', 2), 5: ('i', 4), 6: ('I', 4),
        7: ('s', 1), 8: ('f', 4), 9: ('d', 8), 10: ('B', 1), 11: ('H', 2), 12: ('I', 4), 13: ('B', 1),
        14: ('q', 8), 15: ('Q', 8), 16: ('Q', 8)}
INVALIDO = {0: 0xFF, 1: 0x7F, 2: 0xFF, 3: 0x7FFF, 4: 0xFFFF, 5: 0x7FFFFFFF, 6: 0xFFFFFFFF,
            10: 0, 11: 0, 12: 0, 13: 0xFF}


def leer_campos(d, pos, df):
    rec = {}
    for num, tam, bt in df['campos']:
        crudo = d[pos:pos + tam]
        pos += tam
        fmt, bs = BASE.get(bt, ('B', 1))
        if fmt == 's':
            rec[num] = crudo.split(b'\0')[0].decode('utf8', 'replace')
            continue
        n = tam // bs
        if n == 0:
            continue
        vals = struct.unpack(df['en'] + fmt * n, crudo[:n * bs])
        inv = INVALIDO.get(bt)
        vals = tuple(None if (inv is not None and v == inv) else v for v in vals)
        rec[num] = vals[0] if n == 1 else vals
    for _, tam, _ in df['dev']:
        pos += tam
    return rec, pos


def decodificar(ruta):
    d = open(ruta, 'rb').read()
    cab = d[0]
    fin = cab + struct.unpack('<I', d[4:8])[0]
    pos, defs, msgs = cab, {}, collections.defaultdict(list)
    while pos < fin:
        h = d[pos]
        pos += 1
        if h & 0x80:  # cabecera de marca de tiempo comprimida
            df = defs[(h >> 5) & 3]
            rec, pos = leer_campos(d, pos, df)
            msgs[df['num']].append(rec)
            continue
        local = h & 0x0F
        if h & 0x40:  # definición
            pos += 1
            en = '>' if d[pos] else '<'
            pos += 1
            num = struct.unpack(en + 'H', d[pos:pos + 2])[0]
            pos += 2
            nf = d[pos]
            pos += 1
            campos = []
            for _ in range(nf):
                campos.append((d[pos], d[pos + 1], d[pos + 2] & 0x1F))
                pos += 3
            dev = []
            if h & 0x20:
                nd = d[pos]
                pos += 1
                for _ in range(nd):
                    dev.append((d[pos], d[pos + 1], d[pos + 2]))
                    pos += 3
            defs[local] = {'num': num, 'en': en, 'campos': campos, 'dev': dev}
        else:
            df = defs[local]
            rec, pos = leer_campos(d, pos, df)
            msgs[df['num']].append(rec)
    return msgs
