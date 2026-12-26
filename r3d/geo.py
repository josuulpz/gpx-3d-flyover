import math,numpy as np
# lat/lon ETRS89 -> UTM30N (serie de Krüger, error < 1 mm)
a=6378137.0;f=1/298.257222101;n=f/(2-f);A=a/(1+n)*(1+n*n/4+n**4/64);k0=.9996
al=[n/2-2*n*n/3+5*n**3/16,13*n*n/48-3*n**3/5,61*n**3/240]
def utm(lat,lon):
    p=np.radians(lat);l=np.radians(np.asarray(lon)+3.0);e=2*math.sqrt(n)/(1+n)
    t=np.sinh(np.arctanh(np.sin(p))-e*np.arctanh(e*np.sin(p)))
    xi=np.arctan2(t,np.cos(l));et=np.arctanh(np.sin(l)/np.sqrt(1+t*t))
    E=et+sum(al[j]*np.cos(2*(j+1)*xi)*np.sinh(2*(j+1)*et) for j in range(3))
    N=xi+sum(al[j]*np.sin(2*(j+1)*xi)*np.cosh(2*(j+1)*et) for j in range(3))
    return 500000+k0*A*E,k0*A*N


def inversa(x, y, la0, lo0):
    """UTM30N -> lat, lon por Newton (error < 1e-6 m), desde una semilla cercana."""
    la = np.full(len(x), la0); lo = np.full(len(x), lo0); e = 1e-5
    for _ in range(10):
        E, N = utm(la, lo); E1, N1 = utm(la + e, lo); E2, N2 = utm(la, lo + e)
        a_, b_, c_, d_ = (E1 - E) / e, (E2 - E) / e, (N1 - N) / e, (N2 - N) / e
        det = a_ * d_ - b_ * c_; rx, ry = x - E, y - N
        la = la + (d_ * rx - b_ * ry) / det; lo = lo + (-c_ * rx + a_ * ry) / det
    return la, lo
