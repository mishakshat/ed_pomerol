#!/usr/bin/env python3
"""Run with mpirun -n 1 python pomerol_ed.py in the pomerol2triqs environment.

A0 -- B0 -- A1 -- B1 -- A0. The AB bonds are strong and real.
The BA bonds carry equal phases. The spin basis per cell is A up, A down,
B up, B down. The local fields multiply Pauli matrices, so each splits the
two spin levels by 2*FIELD. This explicitly breaks spin symmetry.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
from h5 import HDFArchive
from triqs.operators import c, c_dag, n
from triqs.utility import mpi
import pomerol2triqs as p2t

# All energies are in units of the strong bond.
T = 1.0
T_WEAK = 0.1 * T
U = 2 * T
MU = U / 2
FIELD = T / 4
BETA = 4 / T
RING_PHASE_DEG = 90.0       # 0 = no flux, 90 = quarter flux, 180 = half flux
N_F = 4                     # vertex fermionic indices -4,...,3
N_B = 3                     # transfer indices -2,...,2
N_G = N_F + N_B - 1         # include every shifted frequency n+w
OUT = Path(__file__).with_name("pomerol_ring.h5")
BLOCK = "spinor"


def model():
    identity = np.eye(2)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    cell = np.block([[FIELD * sx - MU * identity, -T * identity],
                     [-T * identity, FIELD * sy - MU * identity]])
    # Convention: sum_r c_r^dagger link c_{r+1} + h.c.
    link = np.zeros((4, 4), complex)
    phase = np.deg2rad(RING_PHASE_DEG / 2)
    link[2:, :2] = -T_WEAK * np.exp(1j * phase) * identity
    # In a two-cell ring both directed links join the same pair of cells
    # but connect distinct sites. Each bond and its adjoint occur once.
    cross = link + link.conj().T
    ring = np.block([[cell, cross], [cross, cell]])
    return cell, link, ring


def diagonalize(h):
    """Use one TRIQS block for all sites and both spins, preserving spin flips."""
    m = len(h)
    np.testing.assert_allclose(h, h.conj().T, atol=1e-14)
    # Pomerol labels identify modes. No spin block symmetry is imposed.
    def converter(spins):
        return {(BLOCK, i): ("site", i // 2, spins[i % 2]) for i in range(m)}

    try:
        solver = p2t.PomerolED(converter(("up", "down")), verbose=False)
    except TypeError:
        spin = getattr(p2t, "SpinProjection", None)
        if spin is None:
            raise
        labels = (spin.Up, spin.Down) if hasattr(spin, "Up") else (spin.up, spin.down)
        solver = p2t.PomerolED(converter(labels), verbose=False)

    ham = sum(complex(h[i, j]) * c_dag(BLOCK, i) * c(BLOCK, j)
              for i in range(m) for j in range(m) if h[i, j] != 0)
    if U:
        ham += sum(U * n(BLOCK, i) * n(BLOCK, i+1) for i in range(0, m, 2))
    solver.diagonalize(ham)
    return solver


def one_particle(solver, m):
    """Handle the list and dictionary gf_struct conventions of TRIQS wrappers."""
    for structure in ([(BLOCK, m)], {BLOCK: list(range(m))}, {BLOCK: m}):
        try:
            blocks = solver.G_iw(gf_struct=structure, beta=BETA, n_iw=N_G)
        except TypeError as exc:
            last_error = exc
            continue
        return blocks[BLOCK].copy(), structure
    raise TypeError(f"Check the installed G_iw signature\n{solver.G_iw.__doc__}") from last_error


def two_particle(solver, structure):
    # AABB here indexes a single 4-flavor block. All 4**4 legs are measured.
    fn = getattr(solver, "G2_iw_inu_inup", None)
    if fn is None:
        names = [name for name in dir(solver) if name.startswith("G2")]
        raise AttributeError(f"Expected G2_iw_inu_inup. Installed G2 methods {names}")
    try:
        blocks = fn(gf_struct=structure, beta=BETA, n_iw=N_B, n_inu=N_F,
                    channel="PH", block_order="AABB")
    except TypeError as exc:
        raise TypeError(f"Check the installed PH G2 signature\n{fn.__doc__}") from exc
    return blocks[BLOCK, BLOCK].copy()


def main():
    if mpi.size != 1:
        raise RuntimeError("Run this example with one MPI rank")
    start = perf_counter()
    cell, link, ring = model()
    print("Pomerol dimer ED, including full G2", flush=True)
    dimer = diagonalize(cell)
    g, structure = one_particle(dimer, 4)
    g2 = two_particle(dimer, structure)
    print("Pomerol four-site ED, one-particle G only", flush=True)
    lattice = diagonalize(ring)
    ref, _ = one_particle(lattice, 8)

    for gf, shape in ((g, (4, 4)), (g2, (4,)*4), (ref, (8, 8))):
        if tuple(gf.target_shape) != shape or not np.isfinite(gf.data).all():
            raise ValueError(f"Expected finite Pomerol data with target {shape}")
    w, f, fp = g2.mesh.components
    for mesh, indices in ((w, range(1-N_B, N_B)), (f, range(-N_F, N_F)),
                          (fp, range(-N_F, N_F)), (g.mesh, range(-N_G, N_G)),
                          (ref.mesh, range(-N_G, N_G))):
        np.testing.assert_array_equal([int(x.index) for x in mesh], list(indices))
        np.testing.assert_allclose(mesh.beta, BETA)

    # The second script reads all model data from this one archive.
    with HDFArchive(str(OUT), "w") as ar:
        ar["G_iw"], ar["G2_iw"], ar["ref"] = g, g2, ref
        ar["cell"], ar["link"] = cell, link
        ar["parameters"] = dict(t=T, t_weak=T_WEAK, U=U, mu=MU, field=FIELD,
                                beta=BETA, ring_phase_deg=RING_PHASE_DEG)
    print(f"Saved {OUT} in {perf_counter()-start:.2f} s")
    print("G, G2, ring G shapes", g.data.shape, g2.data.shape, ref.data.shape)


if __name__ == "__main__":
    main()
