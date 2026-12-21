#!/usr/bin/env python3
"""Check or privately rebuild Pomerol for the six-site spinor benchmark.

probe: run under one MPI rank in the actual Pomerol environment.
build: use local, trusted Pomerol and pomerol2triqs Git source checkouts.
Only committed HEADs are copied. Source checkouts and installed files stay intact.
check: run in the TRIQS environment with the benchmark HDF5 and NPZ files.
"""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def probe():
    os.environ["TRIQS_FORCE_MPI_INIT"] = "1"
    from triqs.utility import mpi
    import pomerol2triqs as p
    if mpi.size != 1:
        raise SystemExit("Use one MPI rank")
    cls = p.PomerolED
    print("Python:", sys.executable)
    print("Wrapper:", p.__file__)
    print("PomerolED.G_iw:", cls.G_iw.__doc__)
    for name in dir(cls):
        if any(s in name.lower() for s in ("tol", "cutoff", "threshold", "coeff", "resol")):
            print(name, getattr(cls, name).__doc__)


def run(*cmd):
    print("+", shlex.join(list(map(str, cmd))), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def snapshot(src, dst):
    src = src.resolve()
    rev = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", src, "status", "--porcelain", "-uno"]):
        print(f"Warning: using committed {rev} only, ignoring local changes in {src}")
    run("git", "clone", "--no-hardlinks", "--no-checkout", src, dst)
    run("git", "-C", dst, "checkout", "--detach", rev)


def patch(src, cutoff):
    # Only the single-particle classes. Keep PoleResolution and G2 unchanged.
    pattern = re.compile(
        rb'(?m)^([ \t]*(?:RealType|double)\s+CoefficientTolerance\s*(?:=\s*|\{\s*))'
        rb'([0-9.]+(?:[Ee][+-]?[0-9]+)?)(?=\s*\}?\s*;)')
    changes = []
    for name in ("GFContainer.hpp", "GreensFunction.hpp"):
        files = list(src.rglob(name))
        if len(files) != 1:
            raise SystemExit(f"Expected one {name} in the Pomerol source, got {files}")
        f = files[0]
        data = f.read_bytes()
        hits = list(pattern.finditer(data))
        if len(hits) != 1 or float(hits[0][2]) != 1e-8:
            raise SystemExit(f"Unexpected CoefficientTolerance declaration in {f}. "
                             "Inspect this version before changing it.")
        new = pattern.sub(lambda m: m[1]+cutoff.encode(), data)
        changes.append((f, new))
    for f, new in changes:
        f.write_bytes(new)
        print(f"{f}: CoefficientTolerance 1e-8 -> {cutoff}")


def build(args):
    root = args.dest.resolve()
    if root.exists():
        raise SystemExit(f"Choose a fresh --dest directory. Already exists: {root}")
    for directory in (args.pomerol, args.wrapper):
        if not (directory/"CMakeLists.txt").is_file():
            raise SystemExit(f"Expected CMakeLists.txt in {directory}")
        if directory.resolve() in root.parents:
            raise SystemExit("Choose a destination outside both source checkouts")
    root.mkdir(parents=True)
    p, w, prefix = root/"pomerol", root/"wrapper", root/"install"
    snapshot(args.pomerol, p)
    snapshot(args.wrapper, w)
    patch(p, args.cutoff)
    run("git", "-C", p, "diff")
    for f in w.rglob("*"):
        if f.suffix not in (".cpp", ".hpp", ".h", ".cc", ".cxx", ".py"):
            continue
        for line in f.read_text(errors="replace").splitlines():
            if "CoefficientTolerance" in line:
                print(f"Check for an explicit wrapper override in {f}: {line.strip()}")
    libs = [prefix/"lib", prefix/"lib64"]
    for source in (p, w):
        b = root/(source.name+"-build")
        extra = [f"-DPOMEROL_PATH={prefix}", f"-DCMAKE_PREFIX_PATH={prefix}"] if source == w else []
        run("cmake", "-S", source, "-B", b, "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={prefix}", "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
            "-DCMAKE_INSTALL_RPATH="+";".join(map(str, libs)), *extra)
        run("cmake", "--build", b, "--parallel", str(args.jobs))
        run("cmake", "--install", b)
    packages = [f.parent.parent for f in prefix.rglob("__init__.py")
                if f.parent.name == "pomerol2triqs"]
    if not packages:
        packages = [f.parent for f in prefix.rglob("pomerol2triqs*.so")]
    if not packages:
        raise SystemExit(f"Locate the installed Python module under {prefix}")
    env = root/"activate.sh"
    with env.open("w") as f:
        for var, paths in (("PYTHONPATH", packages), ("LD_LIBRARY_PATH", libs)):
            dirs = shlex.quote(os.pathsep.join(map(str, paths)))
            f.write('export '+var+'='+dirs+'${'+var+':+:"$'+var+'"}\n')
    print("In your current TRIQS environment run: source", shlex.quote(str(env)))
    print("Run probe again. Confirm the wrapper loads from", prefix)


def compare(g, sigma, k, iw, params, use, ref):
    import numpy as np
    for name in ("U","mu","field","t","t_weak","beta","sites","bond_phase_deg","ring_phase_deg"):
        np.testing.assert_allclose(params[name], ref[name], atol=1e-12, rtol=0, err_msg=name)
    for actual,key in ((k,"k_signed"),(iw,"iw"),(use,"vertex_window")):
        np.testing.assert_allclose(actual,ref[key],atol=1e-12,rtol=0,err_msg=key)
    for name, a in (("G",g), ("Sigma",sigma)):
        if a.shape != ref[name].shape or not np.isfinite(a).all():
            raise SystemExit(f"Invalid {name} array")
        print(f"max |{name}_ED - {name}_uncut| over vertex window: "
              f"{np.max(np.abs(a[use]-ref[name][use])):.6e}")
    print("Im G(A up,A up) at the first positive frequency:",g[6,:,0,0].imag)


def check(args):
    import numpy as np
    from h5 import HDFArchive
    with HDFArchive(str(args.archive), "r") as a, np.load(args.reference) as ref:
        compare(a["G_ED"], a["Sigma_ED"], a["k_signed"], a["iw"], a["parameters"],
                np.asarray(a["vertex_window"],dtype=int), ref)
        if "ED_mixing_by_iw_k_kprime" in a:
            print("Max momentum mixing:", np.max(a["ED_mixing_by_iw_k_kprime"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("probe")
    b = sub.add_parser("build")
    b.add_argument("pomerol", type=Path)
    b.add_argument("wrapper", type=Path)
    b.add_argument("--dest", type=Path, default=Path("pomerol-precise"))
    b.add_argument("--cutoff", choices=("1e-12","1e-14","1e-16"), default="1e-14")
    b.add_argument("--jobs", type=int, default=2)
    c = sub.add_parser("check")
    c.add_argument("archive", type=Path, nargs="?", default=Path("duperty_ring_6.h5"))
    c.add_argument("reference", type=Path, nargs="?", default=Path("ring6_uncut.npz"))
    args = cli.parse_args()
    if args.action == "probe":
        probe()
    elif args.action == "build":
        build(args)
    else:
        check(args)
