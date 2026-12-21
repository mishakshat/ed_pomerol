#!/usr/bin/env python3
"""Run the single study selected by pomerol_convergence.py.

python3 duperty_convergence.py ed_hopping_6
python3 duperty_convergence.py ed_cutoff_6
python3 duperty_convergence.py ed_cutoff_6 --windows 4:5 6:5 8:5 --resume

Hopping varies only t_weak on the original NF:NB:NG=4:3:6 mesh. Cutoff
varies NF:NB at one t_weak using a fixed padded one-particle mesh.
Every error and window change uses n=-4,...,3. DF2 uses the NDA kernel,
LDFA uses the public collective ladder. No changes to Duperty are needed.
Omit --resume after upgrading installed solver libraries.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from triqs.gfs import Gf

METHODS = ("DF0", "DF1", "DF2", "LDFA")
FLIP = np.arange(4)[:, None] % 2 != np.arange(4) % 2


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", type=Path, default=Path("ed_hopping_6"),
                   help="Pomerol directory including scan.json (default ed_hopping_6)")
    p.add_argument("--windows", nargs="+", metavar="NF:NB",
                   help="cutoff study only, default 4:3 6:4 8:5 within the archive plus its maximum")
    p.add_argument("--resume", action="store_true", help="reuse finished DF points with matching inputs")
    p.add_argument("--no-plots", action="store_true", help="write only HDF5 and CSV")
    return p.parse_args()


def plan(scan, tokens):
    mode = scan["mode"]
    nf, nb, ng = (scan[k] for k in ("nf", "nb", "ng"))
    ts = scan["t_weak"]
    if not ts or any(not np.isfinite(t) or t < 0 for t in ts) or ts != sorted(set(ts)):
        raise ValueError("Invalid hopping list in scan.json")
    if mode == "hopping":
        if tokens or (nf,nb,ng) != (4,3,6):
            raise ValueError("Hopping requires the original NF:NB:NG=4:3:6 and no --windows")
        return [(4,3)]
    if mode != "cutoff" or len(ts) != 1 or ng < nf + nb - 1:
        raise ValueError("The cutoff study requires one t_weak and a padded one-particle mesh")
    if tokens is None:
        windows = [(f,b) for f,b in ((4,3), (6,4), (8,5)) if f <= nf and b <= nb]
        if not windows or windows[-1] != (nf,nb):
            windows.append((nf, nb))
    else:
        windows = [tuple(map(int, t.split(":"))) for t in tokens]
    if len(windows) < 2:
        raise ValueError("Supply at least two nested windows for a cutoff comparison")
    prev = (0,0)
    for pair in windows:
        if len(pair) != 2 or not (4 <= pair[0] <= nf and 1 <= pair[1] <= nb):
            raise ValueError(f"Expected 4 <= NF <= {nf}, 1 <= NB <= {nb}, received {pair}")
        if pair == prev or pair[0] < prev[0] or pair[1] < prev[1]:
            raise ValueError("Increase at least one cutoff per step without decreasing the other")
        prev = pair
    return windows


def check(label, actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8,
                               equal_nan=False, err_msg=label)


def index_map(mesh):
    return {int(p.index): i for i, p in enumerate(mesh)}


def connected(g, g2):
    """Use all 256 entries. Check the two disconnected contractions and crossing."""
    import duperty as dpt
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
    import duperty as dpt
    from triqs.gfs import Gf, MeshBrZone
    from triqs.lattice.lattice_tools import BravaisLattice, BrillouinZone
    from triqs_tprf.lattice import fourier_wk_to_wr, fourier_wr_to_wk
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
    first_k = fourier_wr_to_wk(first)
    # The existing public PH ladder already includes its first-order contribution.
    ladder = dpt.Sigma_ladder_dual(vertex, g0)
    zero = g0.copy()
    zero.zero()
    dual = {"DF0": zero, "DF1": first_k,
            "DF2": fourier_wr_to_wk(first + second),
            "LDFA": ladder}
    lat = {name: dpt.lattice_greens_function(h, g, delta, s) for name, s in dual.items()}
    for name, gf in lat.items():
        if not np.isfinite(gf.data).all() or not np.isfinite(dual[name].data).all():
            raise ValueError(f"Nonfinite {name} result")
    return k, h.data.copy(), dual, lat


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


def crop(vertex, nf, nb):
    """Select integer Matsubara indices on all three axes, preserving all 4**4 legs."""
    from triqs.gfs import MeshImFreq, MeshProduct, Gf
    old = vertex.mesh.components
    beta = float(old[0].beta)
    w = MeshImFreq(beta=beta, statistic="Boson", n_iw=nb)
    f = MeshImFreq(beta=beta, statistic="Fermion", n_iw=nf)
    out = Gf(mesh=MeshProduct(w, f, f), target_shape=[4]*4)
    indices = []
    for source, target in zip(old, out.mesh.components):
        lookup = index_map(source)
        indices.append([lookup[int(p.index)] for p in target])
    out.data[:] = vertex.data[np.ix_(*indices)]
    return out


def load_dimer(path):
    from h5 import HDFArchive
    with HDFArchive(str(path), "r") as ar:
        p = dict(ar["parameters"])
        cell, g, g2 = ar["cell"], ar["G_iw"], ar["G2_iw"]
    nf, nb, ng = (int(p[key]) for key in ("nf", "nb", "ng"))
    if ng < nf+nb-1 or g.data.shape != (2*ng,4,4) or g2.data.shape != (2*nb-1,2*nf,2*nf,4,4,4,4):
        raise ValueError("Dimer data do not match the stored frequency limits")
    for mesh, expected in zip((g.mesh, *g2.mesh.components),
                              (range(-ng,ng), range(1-nb,nb), range(-nf,nf), range(-nf,nf))):
        np.testing.assert_array_equal(list(index_map(mesh)), list(expected))
        check("Dimer beta", mesh.beta, p["beta"])
    vertex = connected(g, g2)
    if p["U"] == 0:
        check("Wick limit", vertex.data, 0)
    return p, cell, g, vertex


def reference(path, common, cell, g):
    from h5 import HDFArchive
    with HDFArchive(str(path), "r") as ar:
        p = dict(ar["parameters"])
        ref, link, ring = ar["ref"], ar["link"], ar["ring"]
    if {k:v for k,v in p.items() if k != "t_weak"} != common:
        raise ValueError(f"Mismatched dimer and ring parameters in {path}")
    tw = float(p["t_weak"])
    if path.name != f"ring_{tw}.h5" or not np.isfinite(tw) or tw < 0:
        raise ValueError(f"Inconsistent t_weak in {path}")
    nk = int(p["sites"]) // 2
    k = 2*np.pi*np.arange(nk)/nk
    z = fermionic_iw(g.mesh)
    check("ED and dimer frequencies", fermionic_iw(ref.mesh), z)
    expected = np.zeros((4,4), complex)
    expected[2:,:2] = -tw*np.exp(1j*np.deg2rad(p["bond_phase_deg"]))*np.eye(2)
    check("weak link", link, expected)
    hop = np.exp(1j*k[:,None,None])*link
    h = hop + hop.conj().swapaxes(-1,-2)
    check("Bloch Hamiltonian", momentum_blocks(ring,k), cell+h)
    diag = {}
    exact = momentum_blocks(ref.data, k, ed_diagnostics=diag)
    inv = z[:,None,None,None]*np.eye(4) - cell - h
    sigma = inv - np.linalg.inv(exact)
    if not np.isfinite(sigma).all():
        raise ValueError("Nonfinite ED self-energy")
    return p, link, inv, {"G_ED":exact, "Sigma_ED":sigma, "iw":z, "h":h,
                          "k_signed":np.where(k>np.pi, k-2*np.pi, k), **diag}


def digest(*paths):
    token = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                token.update(chunk)
    return token.hexdigest()


def solve(path, g, vertex, link, inv, ed, params, signature, resume):
    """Save full matrices once per (t_weak, NF, NB). Metrics use a separate fixed slice."""
    from h5 import HDFArchive
    if resume and path.exists():
        with HDFArchive(str(path), "r") as ar:
            if ar["signature"] == signature and dict(ar["parameters"]) == params:
                print("Reusing", path, flush=True)
                return {x+"_"+m:ar[x+"_"+m] for m in METHODS for x in ("G","Sigma","dual")}
    start = perf_counter()
    target = (params["vertex_nf"], params["vertex_nb"])
    v = vertex if target == (params["nf"], params["nb"]) else crop(vertex, *target)
    k, h, dual, lat = run_df(g, v, link, len(ed["k_signed"]))
    check("DF momentum order", np.exp(1j*k), np.exp(1j*ed["k_signed"]))
    check("DF and ED dispersion", h, ed["h"])
    data = {}
    for method in METHODS:
        value = lat[method].data.copy()
        sigma = inv - np.linalg.inv(value)
        if not np.isfinite(sigma).all():
            raise ValueError(f"Nonfinite {method} self-energy")
        if params["t_weak"] == 0 or params["U"] == 0:
            check(method+" exact limit", value, ed["G_ED"])
        if len(k)>2 and params["t_weak"] and np.max(abs(value[:,1]-value[:,-1])) < 1e-10:
            raise AssertionError(f"{method} lost momentum dependence")
        data["G_"+method], data["Sigma_"+method] = value, sigma
        data["dual_"+method] = dual[method].data.copy()
    tmp = path.with_suffix(".tmp")
    with HDFArchive(str(tmp), "w") as ar:
        ar["parameters"] = params
        ar["signature"] = signature
        ar["vertex_window"] = np.array([index_map(g.mesh)[n] for n in
                                         range(-params["vertex_nf"], params["vertex_nf"])])
        for key, val in {**ed, **data}.items():
            ar[key] = val
    tmp.replace(path)
    print(f"Saved {path.name} in {perf_counter()-start:.2f} s", flush=True)
    return data


def peak(a):
    return float(np.max(np.abs(a)))


def metrics(p, ed, data, previous, use, prior):
    """Take differences of complex arrays first. Never subtract two error maxima."""
    nk = len(ed["k_signed"])
    rows = []
    for method in METHODS:
        for j in [None, *range(nk)]:
            row = dict(t_weak=float(p["t_weak"]), nf=p["vertex_nf"], nb=p["vertex_nb"],
                       n_test=len(use)//2, previous_nf=prior[0], previous_nb=prior[1],
                       method=method, k_over_pi="all" if j is None else ed["k_signed"][j]/np.pi)
            sel = slice(None) if j is None else j
            for name in ("G","Sigma"):
                key = name+"_"+method
                a = data[key][use,sel]
                err = a - ed[name+"_ED"][use,sel]
                step = None if previous is None else a - previous[key][use,sel]
                row["err_"+name] = peak(err)
                row["flip_err_"+name] = peak(err[...,FLIP])
                row["step_"+name] = None if step is None else peak(step)
                row["flip_step_"+name] = None if step is None else peak(step[...,FLIP])
            if j is None:
                row["mixing_ED"] = peak(ed["ED_mixing_by_iw_k_kprime"])
                row["dual_LDFA_minus_DF2"] = peak(data["dual_LDFA"][use]-data["dual_DF2"][use])
                row["opposite_G_error"] = None
                if nk > 2:
                    dg = data["G_"+method][use]-ed["G_ED"][use]
                    row["opposite_G_error"] = peak(dg[:,1]-dg[:,-1])
            rows.append(row)
    return rows


def hopping_orders(rows):
    """Local log slopes of ED error versus hopping, at fixed window and momentum.

    A slope p corresponds to E(t_weak) proportional to t_weak**p on that
    interval. Leave undefined values blank. No monotonicity is assumed.
    """
    last = {}
    for row in sorted(rows, key=lambda x: x["t_weak"]):
        key = (row["nf"], row["nb"], row["method"], row["k_over_pi"])
        prev = last.get(key)
        t = row["t_weak"]
        row["previous_t_weak"] = None if prev is None else prev["t_weak"]
        for obs in ("G", "Sigma"):
            error = "err_" + obs
            order = None
            if prev is not None and 0 < prev["t_weak"] < t and min(prev[error], row[error]) > 0:
                ratio = np.log1p((t-prev["t_weak"])/prev["t_weak"])
                order = (np.log(row[error])-np.log(prev[error]))/ratio
            row["order_" + obs] = order
        last[key] = row


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def plots(path, rows, windows, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator

    ts = sorted({r["t_weak"] for r in rows})
    lookup = {(r["t_weak"],r["nf"],r["nb"],r["method"]):r for r in rows}
    styles = [("#444444","s","-"), ("#9C6114","^","-"), ("#000080","o","-"), ("#008575","x","--")]
    n = rows[0]["n_test"]
    subtitle = (f'{p["sites"]} sites    U={p["U"]:g}    B={p["field"]:g}    μ={p["mu"]:g}    '
                f'β={p["beta"]:g}    φ={p["bond_phase_deg"]:g}°    n = −{n} … {n-1}')

    def page(pdf, title, points, hopping):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5))
        fig.subplots_adjust(left=.10, right=.97, top=.79, bottom=.11, wspace=.26, hspace=.52)
        fig.text(.10,.945,title,fontsize=17,weight="bold")
        fig.text(.10,.902,subtitle,fontsize=10,color="#444444")
        for ax, metric, observable in zip(axes.flat,
                ["err","err","flip_err" if hopping else "step","flip_err" if hopping else "step"],
                ["G","Sigma","G","Sigma"]):
            is_step = metric == "step"
            name = "G" if observable == "G" else "Σ"
            caption = {"err":"Error vs ED", "flip_err":"Spin-flip error vs ED",
                       "step":"Change from previous window"}[metric]
            ax.set_title(f"{caption}  ·  {name}", loc="left",fontsize=11)
            x = ts if hopping else np.arange(len(points))
            if is_step and len(points) == 1:
                ax.text(.5,.5,"A second window is required",ha="center",transform=ax.transAxes)
                ax.set_axis_off()
                continue
            values = []
            for method,(color,marker,line) in zip(METHODS,styles):
                if is_step and method == "DF0":
                    continue  # no vertex dependence, separately asserted
                y = [lookup[t,f,b,method][metric+"_"+observable] for t,f,b in points]
                values.extend(v for v in y if v is not None)
                ax.plot(x, y, color=color, marker=marker, ls=line, label=method,
                        mfc="white", ms=7 if method=="DF2" else 5, lw=1.45)
            if min(values) > 0:
                ax.set_yscale("log")
            elif max(values) > 1e-13:
                ax.set_yscale("symlog",linthresh=1e-14)
            elif max(values) == 0:
                ax.set_ylim(0,1e-14)
            ax.set_ylabel("Max. absolute difference", fontsize=9)
            if hopping:
                ax.set_xlabel("Weak hopping / t")
                if len(ts) <= 8:
                    ax.set_xticks(ts)
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(7))
            else:
                ax.set_xticks(x, [f"{f}:{b}" for _,f,b in points], rotation=30 if len(points)>7 else 0)
                ax.set_xlabel("Vertex cutoff  NF:NB")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="y", alpha=.22)
            ax.tick_params(labelsize=9)
        fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper left",
                   bbox_to_anchor=(.09,.884), frameon=False, ncol=4)
        if not hopping:
            fig.text(.1,.017,"DF0 is independent of the vertex window and is omitted from the change panels.",
                     color="#555555",fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)

    tmp = path.with_suffix(".tmp.pdf")
    with PdfPages(tmp) as pdf:
        if len(windows) == 1:
            f,b = windows[0]
            page(pdf, "Hopping dependence at NF:NB:NG = 4:3:6", [(t,f,b) for t in ts], True)
        else:
            t = ts[0]
            page(pdf, f"Vertex convergence at weak hopping / t = {t:g}",
                 [(t,f,b) for f,b in windows], False)
    tmp.replace(path)


def main():
    a = arguments()
    from triqs.utility import mpi
    if mpi.size != 1:
        raise SystemExit("Run Duperty with a single process.")
    manifest = a.folder / "scan.json"
    if not manifest.is_file():
        raise SystemExit(f"Missing {manifest}. Transfer the complete Pomerol study directory.")
    scan = json.loads(manifest.read_text())
    try:
        windows = plan(scan, a.windows)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    hopping = scan["mode"] == "hopping"
    dimer = a.folder / "dimer.h5"
    files = [a.folder / f"ring_{float(t)}.h5" for t in scan["t_weak"]]
    for path in [dimer, *files]:
        if not path.is_file():
            raise SystemExit(f"Missing study input {path}")
    p, cell, g, vertex = load_dimer(dimer)
    if any(p[k] != scan[k] for k in ("sites", "nf", "nb", "ng")):
        raise ValueError("scan.json does not match the dimer archive")
    n = 4
    print("Study:", scan["mode"], "hoppings:", scan["t_weak"], flush=True)
    ng = index_map(g.mesh)
    use = np.array([ng[i] for i in range(-n,n)], dtype=np.int64)
    print("Fixed comparison indices:", list(range(-n,n)), "windows:", windows, flush=True)
    results = a.folder / "df"
    hopping_label = "_".join(f.stem[5:] for f in files)
    if len(hopping_label) > 90:
        hopping_label = hashlib.sha256(hopping_label.encode()).hexdigest()[:16]
    run = results / ("t_" + hopping_label) / ("test"+str(n)+"_"+"_".join(f"{f}x{b}" for f,b in windows))
    run.mkdir(parents=True, exist_ok=True)
    summary, resolved = [], []
    base = digest(dimer, Path(__file__))
    for path in files:
        params, link, inverse, ed = reference(path, p, cell, g)
        tw = float(params["t_weak"])
        signature = base+digest(path)
        previous, prior = None, (None,None)
        for f,b in windows:
            print(f"\nt_weak={tw:g}  NF={f}  NB={b}", flush=True)
            case = dict(params, vertex_nf=f, vertex_nb=b, study=scan["mode"],
                        df2_kernel="Sigma_2_dual_nda_tensor", ldfa_kernel="Sigma_ladder_dual")
            point = results / f"df_{tw}_f{f}_b{b}.h5"
            data = solve(point,g,vertex,link,inverse,ed,case,signature,a.resume)
            if previous is not None:
                for key in ("G_DF0","Sigma_DF0"):
                    check(key+" independent of cutoff", data[key], previous[key])
            rows = metrics(case, ed, data, previous, use, prior)
            columns = ["err_G", "err_Sigma"]
            if hopping:
                columns.extend(["flip_err_G", "flip_err_Sigma"])
            else:
                columns.extend(["step_G", "step_Sigma"])
            print("method", " ".join(f"{key:>14s}" for key in columns))
            for r in rows:
                if r["k_over_pi"] == "all":
                    summary.append(r)
                    values = [r[k] for k in columns]
                    print(f'{r["method"]:5s} '+" ".join(f"{v:14.4e}" if v is not None else "             -" for v in values))
                else:
                    resolved.append(r)
            previous, prior = data, (f,b)
    for name, rows in (("summary", summary), ("by_momentum", resolved)):
        if hopping:
            hopping_orders(rows)
            for row in rows:
                for key in list(row):
                    if "step_" in key or key in ("previous_nf", "previous_nb"):
                        del row[key]
        write_csv(run / (name+".csv"), rows)
    print("Results:", run.resolve(), flush=True)
    if not a.no_plots:
        try:
            plots(run / "convergence.pdf", summary, windows, p)
        except ModuleNotFoundError as ex:
            if ex.name != "matplotlib":
                raise
            print("Matplotlib unavailable. Install it and rerun with --resume to generate the PDF.")


if __name__ == "__main__":
    main()
