"""Independent numpy implementation of the MP2-F12 pair functional (3C, SP fixed amplitudes).

Reads the integral tensors written by ``ferric-mp2/tests/f12_tensor_dump.rs`` and forms
V, X and B from the working equations of book section 10.12 with einsum, without any
code from ferric. Prints the pair-functional energy (the number the Rust unit test
``he_energy_matches_numpy_port`` pins) and the gaps to the dense RI-limit reference.

    python3 numpy_port.py DUMP_DIR
"""

import sys

import numpy as np


def read(path, ndim):
    raw = np.fromfile(path, dtype=np.uint8)
    shape = tuple(np.frombuffer(raw[: 8 * ndim].tobytes(), dtype="<u8"))
    return np.frombuffer(raw[8 * ndim :].tobytes(), dtype="<f8").reshape(shape)


def load(d):
    t = {k: read(f"{d}/{k}.bin", 4) for k in ("coul", "stg", "stg2", "yuk")}
    t.update({k: read(f"{d}/{k}.bin", 2) for k in ("fock", "kmat")})
    t["eps"] = read(f"{d}/eps.bin", 1)
    meta = read(f"{d}/meta.bin", 1)
    t["nocc"], t["nmo"], t["ncabs"], t["gamma"] = (
        int(meta[0]),
        int(meta[1]),
        int(meta[2]),
        meta[4],
    )
    return t


def removed(np_, no, nmo):
    w = np.zeros((np_, np_), bool)
    for p in range(np_):
        for q in range(np_):
            w[p, q] = (
                (p < nmo and q < nmo) or (p < no and q >= nmo) or (p >= nmo and q < no)
            )
    return w


def dense(t):
    """V, X, B with every integral by RI in the pair space and Q as a diagonal projector."""
    no, nmo = t["nocc"], t["nmo"]
    np_ = nmo + t["ncabs"]
    keep = ~removed(np_, no, nmo)
    rk = t["stg"].transpose(1, 3, 0, 2)[:no, :no] * keep  # <mn|F|PQ> over kept pairs
    vk = t["coul"].transpose(1, 3, 0, 2)[:no, :no] * keep
    f = t["fock"]
    fz = np.einsum("mnPQ,PR->mnRQ", rk, f) + np.einsum("mnPQ,QR->mnPR", rk, f)
    fz = fz * keep
    v = np.einsum("ijPQ,mnPQ->mnij", vk, rk)
    x = np.einsum("mnPQ,ijPQ->mnij", rk, rk)
    b = np.einsum("mnPQ,ijPQ->mnij", fz, rk)
    return v, x, b


def three_c(t):
    """The 3C intermediates: exact full-space terms, RI only inside the removed pairs."""
    no, nmo = t["nocc"], t["nmo"]
    np_ = nmo + t["ncabs"]
    w = removed(np_, no, nmo)
    g, g2 = t["gamma"], t["stg2"]
    eps, f, k = t["eps"][:no], t["fock"], t["kmat"]
    rfull = t["stg"].transpose(1, 3, 0, 2)[:no, :no]  # <mn|F|PQ>
    rw = rfull * w
    vw = t["coul"].transpose(1, 3, 0, 2)[:no, :no] * w
    x0 = np.einsum("minj->mnij", g2[:no, :no, :no, :no])
    y = np.einsum("minj->mnij", t["yuk"])
    v = y - np.einsum("mnPQ,ijPQ->mnij", rw, vw)
    x = x0 - np.einsum("mnPQ,ijPQ->mnij", rw, rw)

    def pair_f(m):  # (f1 + f2) acting on the pair index
        return np.einsum("...PQ,PR->...RQ", m, f) + np.einsum("...PQ,QR->...PR", m, f)

    ii = np.einsum("mnPQ,ijPQ->mnij", rw, pair_f(rfull))
    iv = np.einsum("mnPQ,ijPQ->mnij", rw, pair_f(rw))
    e4 = (
        eps[:, None, None, None]
        + eps[None, :, None, None]
        + eps[None, None, :, None]
        + eps[None, None, None, :]
    )
    u = (0.5 * e4 + g * g) * x0
    g2o = g2[:, :no, :no, :no]
    kf = (
        np.einsum("mP,Pinj->mnij", k[:no], g2o)
        + np.einsum("nP,Pjmi->mnij", k[:no], g2o)
        + np.einsum("iP,Pmnj->mnij", k[:no], g2o)
        + np.einsum("jP,Pnmi->mnij", k[:no], g2o)
    )
    u += 0.5 * kf
    fci = f[nmo:, :no]  # Brillouin violation: f|i> has CABS components
    g2c = g2[nmo:, :no, :no, :no]
    fc = (
        np.einsum("ci,cmnj->mnij", fci, g2c)
        + np.einsum("cj,cnmi->mnij", fci, g2c)
        + np.einsum("cm,cinj->mnij", fci, g2c)
        + np.einsum("cn,cjmi->mnij", fci, g2c)
    )
    u += 0.5 * fc
    u -= np.einsum("mnPQ,PR,ijRQ->mnij", rfull, k, rfull) + np.einsum(
        "mnPQ,QS,ijPS->mnij", rfull, k, rfull
    )
    return v, x, u - ii - ii.transpose(2, 3, 0, 1) + iv


def energy(v, x, b, t, frozen=0):
    """E = sum 2 c V + t B c - (e_m + e_n) t X c with the cusp amplitudes t, c = 2t - t^T."""
    no, g, eps = t["nocc"], t["gamma"], t["eps"]
    d = np.eye(no)
    amp = (
        -(
            0.375 * np.einsum("mi,nj->mnij", d, d)
            + 0.125 * np.einsum("mj,ni->mnij", d, d)
        )
        / g
    )
    act = np.zeros((no, no, no, no), bool)
    act[frozen:, frozen:, frozen:, frozen:] = True
    amp = amp * act
    c = 2 * amp - amp.transpose(1, 0, 2, 3)
    emn = eps[:no, None] + eps[None, :no]
    e = 2 * np.einsum("mnij,mnij->", v, c)
    e += np.einsum("mnij,mnij->", np.einsum("mnkl,klij->mnij", amp, b), c)
    e -= np.einsum("mn,mnij,mnij->", emn, np.einsum("mnkl,klij->mnij", amp, x), c)
    return e


if __name__ == "__main__":
    t = load(sys.argv[1])
    v3, x3, b3 = three_c(t)
    vd, xd, bd = dense(t)
    print(f"E_F12 (3C pair functional) = {energy(v3, x3, b3, t):.12f}")
    print(f"E_F12 (dense RI-limit)     = {energy(vd, xd, bd, t):.12f}")
    print(
        f"max gaps V {abs(v3 - vd).max():.2e} X {abs(x3 - xd).max():.2e} B {abs(b3 - bd).max():.2e}"
    )
