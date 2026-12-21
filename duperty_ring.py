#!/usr/bin/env python3
"""Run python duperty_ring.py after pomerol_ed.py. No Pomerol import is needed.

The two-cell calculation has exact ED data for k=0,pi. An extra three-cell
mesh tests Fourier phases and momentum routing using the same dimer.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
from h5 import HDFArchive
from triqs.gfs import Gf, MeshBrZone
from triqs.lattice.lattice_tools import BravaisLattice, BrillouinZone
from triqs.utility import mpi
from triqs_tprf.lattice import fourier_wk_to_wr, fourier_wr_to_wk
import duperty as dpt

INPUT = Path(__file__).with_name("pomerol_ring.h5")
OUTPUT = Path(__file__).with_name("duperty_ring.h5")


def check(label, actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8,
                               equal_nan=False, err_msg=label)


def index_map(mesh):
    return {int(p.index): i for i, p in enumerate(mesh)}


def connected(g, g2):
    """Use all 256 entries. Check the two disconnected contractions and crossing."""
    wm, fm, pm = g2.mesh.components
    w, f, p = map(index_map, (wm, fm, pm))
    n = index_map(g.mesh)
    if f != p or 0 not in w or any(v+om not in n for v in f for om in w):
        raise ValueError("Incompatible PH meshes or missing shifted frequencies")
    beta = g.mesh.beta
    vertex = dpt.dual_vertex(g2, g)
    # Check the connected-to-raw identity across the entire tensor.
    raw = vertex.data.copy()
    for v, iv in f.items():
        gv = g.data[n[v]]
        for vp, ip in p.items():
            raw[w[0], iv, ip] += beta * np.einsum("ji,lk->ijkl", gv, g.data[n[vp]])
        for om, iw in w.items():
            raw[iw, iv, iv] -= beta * np.einsum("li,jk->ijkl", gv, g.data[n[v+om]])
    check("connected vertex plus disconnected terms", raw, g2.data)
    for name, gf in (("G2", g2), ("vertex", vertex)):
        a = gf.data
        if not np.isfinite(a).all():
            raise ValueError(f"{name} contains nonfinite entries")
        active = np.max(abs(a), axis=(0, 1, 2)) > 1e-10
        print(f"{name} has {active.sum()}/256 components above 1e-10")
        for om, iw in w.items():
            for v, iv in f.items():
                for vp, ip in p.items():
                    if v-vp in w and vp+om in f:
                        crossed = a[w[v-vp], f[vp+om], ip].swapaxes(0, 2)
                        check(f"{name} crossing at {(om,v,vp)}", a[iw, iv, ip], -crossed)
    return vertex


def run_df(g, vertex, link, nk):
    lattice = BravaisLattice(units=[(1, 0, 0)], orbital_positions=[[0, 0, 0]])
    km = MeshBrZone(BrillouinZone(lattice), [nk, 1, 1])
    k = np.array([q.value[0] for q in km])
    check("momentum grid", np.exp(1j*k), np.exp(2j*np.pi*np.arange(nk)/nk))
    # Intracell terms and -mu are already in the isolated dimer g.
    h = Gf(mesh=km, target_shape=[4, 4])
    forward = np.exp(1j*k[:, None, None]) * link
    h.data[:] = forward + forward.conj().swapaxes(-1, -2)
    delta = g.copy()
    delta.zero()
    g0 = dpt.bare_dual_greens_function(h, g, delta)
    gr = fourier_wk_to_wr(g0)
    check("k to R", gr.data, np.fft.fft(g0.data, axis=1) / nk)
    check("Fourier round trip", fourier_wr_to_wk(gr).data, g0.data)
    first = dpt.Sigma_1_dual(vertex, gr)
    second = dpt.Sigma_2_dual_nda_tensor(vertex, gr)
    check("DF2 scalar and NDA", dpt.Sigma_2_dual(vertex, gr).data, second.data)
    zero = g0.copy()
    zero.zero()
    dual = {"DF0": zero, "DF1": fourier_wr_to_wk(first),
            "DF2": fourier_wr_to_wk(first + second),
            "LDFA": dpt.Sigma_ladder_dual(vertex, g0)}  # already includes DF1
    lat = {name: dpt.lattice_greens_function(h, g, delta, s) for name, s in dual.items()}
    for name, gf in lat.items():
        if not np.isfinite(gf.data).all() or not np.isfinite(dual[name].data).all():
            raise ValueError(f"Nonfinite {name} result")
    return k, h, dual, lat

def fermionic_iw(mesh):
    n = np.array([int(p.index) for p in mesh], dtype=np.int64)
    return 1j * np.pi * (2*n + 1) / float(mesh.beta)

def compare_ring(g, vertex, ref, cell, link, params):
    k, h, dual, lat = run_df(g, vertex, link, 2)
    z = fermionic_iw(g.mesh)
    check("ED and dimer frequencies", fermionic_iw(ref.mesh), z)
    # Full 8x8 site Green function -> two 4x4 cluster momentum blocks.
    transform = np.kron(np.exp(-1j*np.outer(k, [0, 1])) / np.sqrt(2), np.eye(4))
    blocks = transform @ ref.data @ transform.conj().T
    check("translation symmetry", blocks[:, :4, 4:], 0)
    check("translation symmetry", blocks[:, 4:, :4], 0)
    exact = np.stack((blocks[:, :4, :4], blocks[:, 4:, 4:]), axis=1)
    bare_inv = z[:, None, None, None]*np.eye(4) - cell - h.data
    sigma_ed = bare_inv - np.linalg.inv(exact)
    # Exclude padding used only for shifted propagators in the vertex.
    n = index_map(g.mesh)
    use = [n[v] for v in index_map(vertex.mesh.components[1])]
    flip = np.arange(4)[:, None] % 2 != np.arange(4) % 2
    print("\nFour-site ED errors over the vertex frequency window")
    print("method  k/pi     max |dG|   max |dSigma|    flip |dG|  flip |dSigma|")
    with HDFArchive(str(OUTPUT), "w") as out:
        out["parameters"], out["k"], out["vertex"] = params, k, vertex
        out["G_ED"], out["Sigma_ED"] = exact, sigma_ed
        out["iw"] = z
        for method, gf in lat.items():
            sigma = bare_inv - np.linalg.inv(gf.data)
            if not np.isfinite(sigma).all():
                raise ValueError(f"Nonfinite {method} self-energy")
            out["G_"+method] = gf.data
            out["Sigma_"+method] = sigma
            out["dual_"+method] = dual[method].data
            for j in range(2):
                dg = abs(gf.data[use, j] - exact[use, j])
                ds = abs(sigma[use, j] - sigma_ed[use, j])
                print(f"{method:5s} {k[j]/np.pi:5.1f} {dg.max():12.4e} {ds.max():14.4e}"
                      f" {dg[:, flip].max():12.4e} {ds[:, flip].max():14.4e}")
            if params["U"] == 0 or params["t_weak"] == 0:
                check(method+" exact limit", gf.data, exact)
    print("max |dual LDFA - DF2|", np.max(abs(dual["LDFA"].data-dual["DF2"].data)))
    print("Saved", OUTPUT)


def main():
    if mpi.size != 1:
        raise RuntimeError("Run this example with one MPI rank")
    start = perf_counter()
    with HDFArchive(str(INPUT), "r") as ar:
        g, g2, ref = ar["G_iw"], ar["G2_iw"], ar["ref"]
        cell, link, params = ar["cell"], ar["link"], ar["parameters"]
    print(params)
    vertex = connected(g, g2)
    if params["U"] == 0:
        check("Wick limit", vertex.data, 0)
    compare_ring(g, vertex, ref, cell, link, params)

    # At k=0,pi the two Fourier signs coincide. This probe distinguishes them.
    _, _, _, probe = run_df(g, vertex, link, 3)
    print("\nThree-cell momentum probe, max |G(+2pi/3) - G(-2pi/3)|")
    for method, gf in probe.items():
        distance = np.max(abs(gf.data[:, 1] - gf.data[:, 2]))
        print(f"{method:5s} {distance:.5e}")
        if params["t_weak"] and distance < 1e-10:
            raise AssertionError(f"{method} lost momentum dependence")
    print(f"Finished in {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
