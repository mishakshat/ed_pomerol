#!/usr/bin/env python3
"""mpirun -n 1 python3 pomerol_rings.py 6 [--flux 90]

Run the isolated A-B dimer and a periodic L-site ring. Each cell has the
spinor (A up, A down, B up, B down). Only the dimer needs G2. By default
each weak bond carries +45 degrees in c^dagger_B(R) c_A(R+1). --flux sets
the total phase instead. A new run at the same size replaces that size's
archive. Eight sites may require hundreds of GiB with dense operators.
"""
import argparse
import resource
import os
from pathlib import Path
from time import perf_counter

# Pomerol requires an initialized MPI runtime even for a single task.
# Set this before any import that might load triqs.utility.mpi.
os.environ["TRIQS_FORCE_MPI_INIT"] = "1"

from triqs.utility import mpi
if getattr(mpi, "world", None) is None:
    raise SystemExit("TRIQS selected serial mode. Restart Python with the MPI "
                     "launcher matching your TRIQS and Pomerol installation.")
if mpi.size != 1:
    raise SystemExit("This example writes one HDF5 file. Launch with -n 1.")

import numpy as np
from h5 import HDFArchive
from triqs.operators import c, c_dag, n
import pomerol2triqs as p2t

# All energies are in units of the strong bond.
T = 1.0
T_WEAK = 0.1 * T
U = 2 * T
MU = U / 2
FIELD = T / 4
BETA = 4 / T
BOND_PHASE_DEG = 45.0
N_F = 4                     # vertex fermionic indices -4,...,3
N_B = 3                     # transfer indices -2,...,2
N_G = N_F + N_B - 1         # include every shifted frequency n+w
COEFF_TOL = 1e-14           # Lehmann coefficient cutoff for both G_iw calls
BLOCK = "spinor"


def model(ncells, bond_phase_deg):
    identity = np.eye(2)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    cell = np.block([[FIELD * sx - MU * identity, -T * identity],
                     [-T * identity, FIELD * sy - MU * identity]])
    # Convention: sum_r c_r^dagger link c_{r+1} + h.c.
    link = np.zeros((4, 4), complex)
    phase = np.deg2rad(bond_phase_deg)
    link[2:, :2] = -T_WEAK * np.exp(1j * phase) * identity
    # Add both directed bonds for two cells, even though their endpoints
    # are in the same pair of cells. Each bond joins different orbitals.
    shift = np.roll(np.eye(ncells), 1, axis=1)  # shift[R,R+1] = 1 mod ncells
    hops = np.kron(shift, link)
    ring = np.kron(np.eye(ncells), cell) + hops + hops.conj().T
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
            blocks = solver.G_iw(gf_struct=structure, beta=BETA, n_iw=N_G,
                                 coeff_tol=COEFF_TOL)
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


def report(stage, start):
    # Linux reports ru_maxrss in KiB. This is the process high-water mark.
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{stage} took {perf_counter()-start:.3f} s, peak RSS so far {mib:.0f} MiB",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=int, choices=(4, 6, 8))
    parser.add_argument("--flux", type=float, help="total ring phase in degrees")
    args = parser.parse_args()
    sites = args.sites
    ncells = sites // 2
    phase = BOND_PHASE_DEG if args.flux is None else args.flux / ncells
    if not np.isfinite(phase):
        parser.error("Use a finite phase")
    if sites == 8:
        print("Eight-site full ED can require hundreds of GiB of RAM.", flush=True)
    out = Path(__file__).with_name(f"pomerol_ring_{sites}.h5")
    start = perf_counter()
    cell, link, ring = model(ncells, phase)
    print(f"{sites} sites, {phase:g} deg per weak link, {phase*ncells:g} deg total",
          flush=True)
    print(f"Dimer and ring G_iw coeff_tol={COEFF_TOL:g}", flush=True)
    dimer = diagonalize(cell)
    g, structure = one_particle(dimer, 4)
    g2 = two_particle(dimer, structure)
    del dimer
    report("Dimer ED including G and G2", start)
    print(f"Pomerol {sites}-site ED, one-particle G only", flush=True)
    tick = perf_counter()
    lattice = diagonalize(ring)
    report("Ring diagonalization", tick)
    tick = perf_counter()
    ref, _ = one_particle(lattice, len(ring))
    report("Ring Green function", tick)
    del lattice

    for gf, shape in ((g, (4, 4)), (g2, (4,)*4), (ref, ring.shape)):
        if tuple(gf.target_shape) != shape or not np.isfinite(gf.data).all():
            raise ValueError(f"Expected finite Pomerol data with target {shape}")
    w, f, fp = g2.mesh.components
    for mesh, indices in ((w, range(1-N_B, N_B)), (f, range(-N_F, N_F)),
                          (fp, range(-N_F, N_F)), (g.mesh, range(-N_G, N_G)),
                          (ref.mesh, range(-N_G, N_G))):
        np.testing.assert_array_equal([int(x.index) for x in mesh], list(indices))
        np.testing.assert_allclose(mesh.beta, BETA)

    # The second script reads all model data from this one archive.
    with HDFArchive(str(out), "w") as ar:
        ar["G_iw"], ar["G2_iw"], ar["ref"] = g, g2, ref
        ar["cell"], ar["link"] = cell, link
        ar["ring"] = ring
        ar["parameters"] = dict(t=T, t_weak=T_WEAK, U=U, mu=MU, field=FIELD,
                                beta=BETA, sites=sites, bond_phase_deg=phase,
                                ring_phase_deg=phase*ncells, coeff_tol=COEFF_TOL)
    print(f"Saved {out} in {perf_counter()-start:.2f} s")
    print("G, G2, ring G shapes", g.data.shape, g2.data.shape, ref.data.shape)


if __name__ == "__main__":
    main()
