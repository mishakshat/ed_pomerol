#!/usr/bin/env python3
"""python3 duperty_rings.py 6 after pomerol_rings.py 6.

Use only the Pomerol archive for the same periodic ring as the ED reference.
Require translation symmetry to absolute tolerance 1e-10 before comparison.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from h5 import HDFArchive
from triqs.gfs import Gf, MeshBrZone
from triqs.lattice.lattice_tools import BravaisLattice, BrillouinZone
from triqs.utility import mpi
from triqs_tprf.lattice import fourier_wk_to_wr, fourier_wr_to_wk
import duperty as dpt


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
    # G(R) = sum_k exp(-ikR) G(k) / nk. The signs differ only for nk > 2.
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
    """Return numeric i*nu_n in the mesh's storage order."""
    n = np.array([int(p.index) for p in mesh], dtype=np.int64)
    return 1j * np.pi * (2*n + 1) / float(mesh.beta)


def momentum_blocks(values, k, *, ed_diagnostics=None):
    """Check all k != k' blocks before extracting the full 4x4 blocks."""
    nk = len(k)
    F = np.exp(-1j*np.outer(k, np.arange(nk))) / np.sqrt(nk)
    transform = np.kron(F, np.eye(4))
    blocks = transform @ values @ transform.conj().T
    if not np.isfinite(blocks).all():
        raise ValueError("Nonfinite entries in transformed matrix")
    blocks = blocks.reshape(*blocks.shape[:-2], nk, 4, nk, 4)
    # Max over the two spin-orbital axes, leaving (..., k, k').
    mixing = np.max(np.abs(blocks), axis=(-3, -1))
    idx = np.arange(nk)
    mixing[..., idx, idx] = 0
    worst = np.unravel_index(mixing.argmax(), mixing.shape)
    label = "Hamiltonian" if ed_diagnostics is None else "Pomerol G"
    np.testing.assert_allclose(
        mixing, 0, atol=1e-10, rtol=0, equal_nan=False,
        err_msg=f"Translation symmetry of {label}, largest mixing at index {worst}")
    diagonal = np.stack([blocks[..., i, :, i, :] for i in range(nk)], axis=-3)
    if ed_diagnostics is not None:
        peak = np.max(mixing, axis=(-2, -1))
        scale = np.max(np.abs(diagonal), axis=(-3, -2, -1))
        relative = peak / np.maximum(scale, np.finfo(float).tiny)
        print(f"ED max |G(k,k')| for k != k': {peak.max():.6e} "
              f"(frequency index {worst[0]}, blocks {worst[1]},{worst[2]})")
        print(f"ED maximum relative momentum mixing: {relative.max():.6e}")
        ed_diagnostics["ED_mixing_by_iw_k_kprime"] = mixing
        ed_diagnostics["ED_mixing_relative_by_iw"] = relative
    return diagonal


def compare_ring(g, vertex, ref, cell, link, ring, params, output):
    sites = int(params["sites"])
    nk = sites // 2
    z = fermionic_iw(g.mesh)
    check("ED and dimer frequencies", fermionic_iw(ref.mesh), z)
    k, h, dual, lat = run_df(g, vertex, link, nk)
    # Check the convention against the actual one-body Hamiltonian used in ED.
    check("ED and DF Bloch Hamiltonians", momentum_blocks(ring, k), cell + h.data)
    diagnostics = {}
    exact = momentum_blocks(ref.data, k, ed_diagnostics=diagnostics)
    signed_k = np.where(k > np.pi + 1e-10, k - 2*np.pi, k)
    bare_inv = z[:, None, None, None]*np.eye(4) - cell - h.data
    sigma_ed = bare_inv - np.linalg.inv(exact)
    if not np.isfinite(sigma_ed).all():
        raise ValueError("Nonfinite ED self-energy")
    # Exclude padding used only for shifted propagators in the vertex.
    n = index_map(g.mesh)
    use = [n[v] for v in index_map(vertex.mesh.components[1])]
    flip = np.arange(4)[:, None] % 2 != np.arange(4) % 2
    print(f"\n{sites}-site Pomerol ED errors over the vertex frequency window")
    print("method  k/pi     max |dG|   max |dSigma|    flip |dG|  flip |dSigma|")
    with HDFArchive(str(output), "w") as out:
        out["parameters"], out["k"], out["vertex"] = params, k, vertex
        out["G_ED"], out["Sigma_ED"] = exact, sigma_ed
        for key, value in diagnostics.items():
            out[key] = value
        out["iw"] = z
        out["k_signed"] = signed_k
        out["vertex_window"] = np.asarray(use, dtype=np.int64)
        for method, gf in lat.items():
            sigma = bare_inv - np.linalg.inv(gf.data)
            if not np.isfinite(sigma).all():
                raise ValueError(f"Nonfinite {method} self-energy")
            out["G_"+method] = gf.data
            out["Sigma_"+method] = sigma
            out["dual_"+method] = dual[method].data
            for j in range(nk):
                dg = abs(gf.data[use, j] - exact[use, j])
                ds = abs(sigma[use, j] - sigma_ed[use, j])
                print(f"{method:5s} {signed_k[j]/np.pi:7.4f} {dg.max():12.4e} {ds.max():14.4e}"
                      f" {dg[:, flip].max():12.4e} {ds[:, flip].max():14.4e}")
            if params["U"] == 0 or params["t_weak"] == 0:
                check(method+" exact limit", gf.data, exact)
    print("max |dual LDFA - DF2|", np.max(abs(dual["LDFA"].data-dual["DF2"].data)))
    if nk > 2:
        print(f"Opposite momenta k = +/-{2/nk:.5g} pi, full frequency mesh")
        print("method    max |G(+) - G(-)|    max |difference error vs ED|")
        ed_diff = exact[:, 1] - exact[:, -1]
        print(f"ED        {np.max(abs(ed_diff)):.8e}")
        for method, gf in lat.items():
            diff = gf.data[:, 1] - gf.data[:, -1]
            distance = np.max(abs(diff))
            print(f"{method:5s}     {distance:.8e}         {np.max(abs(diff-ed_diff)):.8e}")
            if params["t_weak"] and distance < 1e-10:
                raise AssertionError(f"{method} lost momentum dependence")
    print("Saved", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=int, choices=(4, 6, 8))
    sites = parser.parse_args().sites
    if mpi.size != 1:
        raise RuntimeError("Run this example with one MPI rank")
    start = perf_counter()
    source = Path(__file__).with_name(f"pomerol_ring_{sites}.h5")
    output = Path(__file__).with_name(f"duperty_ring_{sites}.h5")
    with HDFArchive(str(source), "r") as ar:
        g, g2, ref = ar["G_iw"], ar["G2_iw"], ar["ref"]
        cell, link, ring = ar["cell"], ar["link"], ar["ring"]
        params = ar["parameters"]
    if params["sites"] != sites or tuple(ref.target_shape) != (2*sites, 2*sites):
        raise ValueError("Ring size does not match the requested ED data")
    print(params)
    vertex = connected(g, g2)
    if params["U"] == 0:
        check("Wick limit", vertex.data, 0)
    compare_ring(g, vertex, ref, cell, link, ring, params, output)
    print(f"Finished in {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
