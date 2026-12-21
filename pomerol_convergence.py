#!/usr/bin/env python3
"""Prepare Pomerol inputs for one of two independent studies.

mpirun -n 1 python3 pomerol_convergence.py 6 --t-weak 0.1 0.3 0.5
mpirun -n 1 python3 pomerol_convergence.py 6 --cutoff --t-weak 0.1

The hopping study uses NF=4, NB=3 and NG=6. The cutoff study uses a
single hopping and stores the largest requested vertex once. Duperty
selects smaller windows from it. Copy the whole output folder, including
scan.json, to the machine running duperty_convergence.py.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["TRIQS_FORCE_MPI_INIT"] = "1"
import numpy as np

T, U, MU, FIELD, BETA = 1.0, 2.0, 1.0, 0.25, 4.0
PHASE, COEFF_TOL = 45.0, 1e-14       # degrees per weak bond, both G_iw calls
BLOCK = "spinor"


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sites", type=int, nargs="?", choices=[4, 6, 8], default=6)
    p.add_argument("--cutoff", action="store_true",
                   help="vary the Matsubara cutoffs at one hopping (default: vary hopping)")
    p.add_argument("--t-weak", nargs="+", type=float,
                   help="default 0.1 0.3 0.5 for hopping, one value (default 0.1) for cutoff")
    p.add_argument("--nf", type=int, help="maximum fermionic cutoff for --cutoff (default 8)")
    p.add_argument("--nb", type=int, help="maximum transfer cutoff for --cutoff (default 5)")
    p.add_argument("--out", type=Path, help="directory (default ed_hopping_SITES or ed_cutoff_SITES)")
    a = p.parse_args()
    a.mode = "cutoff" if a.cutoff else "hopping"
    if a.cutoff:
        a.t_weak = a.t_weak or [0.1]
        if len(a.t_weak) != 1:
            p.error("--cutoff requires exactly one t_weak")
        a.nf = 8 if a.nf is None else a.nf
        a.nb = 5 if a.nb is None else a.nb
        if a.nf < 4 or a.nb < 3 or (a.nf, a.nb) == (4, 3):
            p.error("Start at NF:NB=4:3 and raise at least one cutoff")
    else:
        if a.nf is not None or a.nb is not None:
            p.error("Use --cutoff to change NF or NB. Hopping uses NF:NB=4:3.")
        a.nf, a.nb = 4, 3
        a.t_weak = a.t_weak or [0.1, 0.3, 0.5]
    if any(not np.isfinite(t) or t < 0 for t in a.t_weak):
        p.error("Hopping must be finite and nonnegative")
    a.t_weak = sorted(set(abs(t) for t in a.t_weak))
    a.out = a.out or Path(f"ed_{a.mode}_{a.sites}")
    return a


def model(ncells, t_weak):
    identity = np.eye(2)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    cell = np.block([[FIELD * sx - MU * identity, -T * identity],
                     [-T * identity, FIELD * sy - MU * identity]])
    # Convention: sum_r c_r^dagger link c_{r+1} + h.c.
    link = np.zeros((4, 4), complex)
    phase = np.deg2rad(PHASE)
    link[2:, :2] = -t_weak * np.exp(1j * phase) * identity
    # Add both directed bonds for two cells, even though their endpoints
    # are in the same pair of cells. Each bond joins different orbitals.
    shift = np.roll(np.eye(ncells), 1, axis=1)  # shift[R,R+1] = 1 mod ncells
    hops = np.kron(shift, link)
    ring = np.kron(np.eye(ncells), cell) + hops + hops.conj().T
    return cell, link, ring


def diagonalize(h):
    """Use one TRIQS block for all sites and both spins, preserving spin flips."""
    import pomerol2triqs as p2t
    from triqs.operators import c, c_dag, n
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


def one_particle(solver, m, ng):
    """Handle the list and dictionary gf_struct conventions of TRIQS wrappers."""
    for structure in ([(BLOCK, m)], {BLOCK: list(range(m))}, {BLOCK: m}):
        try:
            blocks = solver.G_iw(gf_struct=structure, beta=BETA, n_iw=ng,
                                 coeff_tol=COEFF_TOL)
        except TypeError as exc:
            last_error = exc
            continue
        return blocks[BLOCK].copy(), structure
    raise TypeError(f"Check the installed G_iw signature\n{solver.G_iw.__doc__}") from last_error


def two_particle(solver, structure, nf, nb):
    # AABB here indexes a single 4-flavor block. All 4**4 legs are measured.
    fn = getattr(solver, "G2_iw_inu_inup", None)
    if fn is None:
        names = [name for name in dir(solver) if name.startswith("G2")]
        raise AttributeError(f"Expected G2_iw_inu_inup. Installed G2 methods {names}")
    try:
        blocks = fn(gf_struct=structure, beta=BETA, n_iw=nb, n_inu=nf,
                    channel="PH", block_order="AABB")
    except TypeError as exc:
        raise TypeError(f"Check the installed PH G2 signature\n{fn.__doc__}") from exc
    return blocks[BLOCK, BLOCK].copy()


def validate(gf, shape, axes):
    if tuple(gf.target_shape) != shape or not np.isfinite(gf.data).all():
        raise ValueError(f"Expected finite Pomerol data with target {shape}")
    meshes = [gf.mesh] if len(axes) == 1 else gf.mesh.components
    if len(meshes) != len(axes):
        raise ValueError("Unexpected number of frequency axes")
    for mesh, indices in zip(meshes, axes):
        np.testing.assert_array_equal([int(x.index) for x in mesh], list(indices))
        np.testing.assert_allclose(mesh.beta, BETA)


def generate(path, params, t_weak=None):
    """Only publish a complete file. Never silently mix parameter sets."""
    from h5 import HDFArchive
    start = perf_counter()
    if path.exists():
        with HDFArchive(str(path), "r") as ar:
            if dict(ar["parameters"]) != params:
                raise ValueError(f"Incompatible {path}. Use a new --out directory.")
            required = ("G_iw", "G2_iw", "cell") if t_weak is None else ("ref", "link", "ring")
            if not all(key in ar for key in required):
                raise ValueError(f"Incomplete input archive {path}")
        print("Reusing", path, flush=True)
        return
    nf, nb, ng = params["nf"], params["nb"], params["ng"]
    cell, link, ring = model(params["sites"] // 2, t_weak or 0.0)
    print("Computing", path, flush=True)
    if t_weak is None:
        solver = diagonalize(cell)
        g, structure = one_particle(solver, 4, ng)
        g2 = two_particle(solver, structure, nf, nb)
        validate(g, (4, 4), [range(-ng, ng)])
        validate(g2, (4,)*4, [range(1-nb, nb), range(-nf, nf), range(-nf, nf)])
        data = {"cell": cell, "G_iw": g, "G2_iw": g2}
    else:
        solver = diagonalize(ring)
        ref, _ = one_particle(solver, len(ring), ng)
        validate(ref, ring.shape, [range(-ng, ng)])
        data = {"link": link, "ring": ring, "ref": ref}
    del solver
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with HDFArchive(str(tmp), "w") as ar:
            ar["parameters"] = params
            for key, val in data.items():
                ar[key] = val
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {path} in {perf_counter()-start:.2f} s", flush=True)


def main():
    a = arguments()
    from triqs.utility import mpi
    if getattr(mpi, "world", None) is None or mpi.size != 1:
        raise SystemExit("Use the TRIQS MPI launcher with one rank, e.g. mpirun -n 1.")
    if a.sites == 8:
        print("Warning: eight-site dense Pomerol ED can require hundreds of GiB.", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    # Padded g and reference mesh cover every shifted index n+m.
    params = dict(sites=a.sites, U=U, t=T, mu=MU, field=FIELD, beta=BETA,
                  bond_phase_deg=PHASE, ring_phase_deg=PHASE*(a.sites//2),
                  coeff_tol=COEFF_TOL, nf=a.nf, nb=a.nb, ng=a.nf+a.nb-1)
    print(params, flush=True)
    generate(a.out / "dimer.h5", params)
    for tw in a.t_weak:
        generate(a.out / f"ring_{tw}.h5", dict(params, t_weak=tw), tw)
    # Select only this invocation's inputs, even if the directory has other cached rings.
    run = dict(mode=a.mode, t_weak=a.t_weak, sites=a.sites, nf=a.nf, nb=a.nb, ng=params["ng"])
    tmp = a.out / f"scan.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(run, indent=2) + "\n")
    tmp.replace(a.out / "scan.json")
    print("Transfer this directory to the Duperty machine:", a.out.resolve())


if __name__ == "__main__":
    main()
