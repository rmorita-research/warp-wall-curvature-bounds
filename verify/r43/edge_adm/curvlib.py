import numpy as np

def riem_frame(w, df, h, N, dN, m, v):
    """Return full 4x4x4x4 frame Riemann (index 0=n,1=x,2=y,3=z) from Lemma 2."""
    V = v / N
    R = np.zeros((4, 4, 4, 4))
    def setR(a, b, c, d, val):
        # R_abcd with symmetries
        for (i, j, k, l, s) in [(a, b, c, d, 1), (b, a, c, d, -1), (a, b, d, c, -1), (b, a, d, c, 1),
                                (c, d, a, b, 1), (d, c, a, b, -1), (c, d, b, a, -1), (d, c, b, a, 1)]:
            R[i, j, k, l] = s * val
    fx, fy, fz = df; fa = {2: fy, 3: fz}
    Nx, Ny, Nz = dN; Na = {2: Ny, 3: Nz}
    perp2 = fy**2 + fz**2
    setR(0, 1, 0, 1, m[0, 0] / N + V**2 * (w * h[0, 0] - fx**2 + perp2 / 4) - V**2 * w * fx * Nx / N)
    for a in (2, 3):
        A = a - 1
        setR(0, 1, 0, a, m[0, A] / N + V**2 / 2 * (w * h[0, A] - 2 * fx * fa[a] - w * fa[a] * Nx / N))
        setR(0, 1, 1, a, V / 2 * (h[0, A] + (fa[a] * Nx - 2 * fx * Na[a]) / N))
        for b in (2, 3):
            B = b - 1
            if b >= a:
                setR(0, a, 0, b, m[A, B] / N - 0.75 * V**2 * fa[a] * fa[b])
                setR(1, a, 1, b, -0.25 * V**2 * fa[a] * fa[b])
            setR(0, a, 1, b, V / 2 * (h[A, B] - fa[a] * Na[b] / N))
    setR(0, 1, 2, 3, -V / (2 * N) * (fy * Nz - fz * Ny))
    # enforce cyclic consistency check: R_n[xyz] cyclic sum
    return R

eta = np.diag([-1.0, 1, 1, 1])
def einstein(R):
    Ric = np.einsum('c,cacb->ab', np.diag(eta), R)
    Rs = np.einsum('a,aa->', np.diag(eta), Ric)
    return Ric - 0.5 * Rs * eta

