"""Equilibrium-ish geometries (Angstrom)."""

import numpy as np


def h2o(r=0.9572, ang=104.52):
    a = np.radians(ang / 2)
    return [
        ("O", (0, 0, 0)),
        ("H", (r * np.sin(a), 0, r * np.cos(a))),
        ("H", (-r * np.sin(a), 0, r * np.cos(a))),
    ]


def hf(r=0.917):
    return [("F", (0, 0, 0)), ("H", (0, 0, r))]


def n2(r=1.098):
    return [("N", (0, 0, 0)), ("N", (0, 0, r))]


def nh3(r=1.012, ang=106.7):
    # C3v: H-N-H angle -> polar angle
    a = np.radians(ang)
    c = np.cos(a)
    # cos(HNH) = cos^2(t) + sin^2(t) cos(120deg) = cos^2 t - 0.5 sin^2 t  -> cos^2 t = (2c+1)/3
    ct = np.sqrt((2 * c + 1) / 3)
    st = np.sqrt(1 - ct**2)
    return [("N", (0, 0, 0))] + [
        ("H", (r * st * np.cos(p), r * st * np.sin(p), r * ct))
        for p in np.radians([0, 120, 240])
    ]


GEOMS = dict(
    h2o=h2o(),
    hf=hf(),
    n2=n2(),
    nh3=nh3(),
    h2o_s=h2o(r=1.5),
    h2o_s2=h2o(r=1.9),
    n2_s=n2(1.6),
)
