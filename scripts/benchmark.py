"""Reproduce the four-layout comparison and rank every candidate by worst powered margin."""

import argparse
import csv
import itertools
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter, strftime

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
CHIPS = ("jpeg", "tinyrocket", "swerv", "tpu")
COLD = ("batch", "independent", "independent_pin")
WARM = ("batch_pin", "batch")


def compile_native(out):
    """Compile the two row kernels once, before any timed process starts."""
    source = SRC / "kernels.cpp"
    if os.name == "nt":
        target = out / "kernels.dll"
        flags = [
            "cl",
            "/nologo",
            "/O2",
            "/fp:precise",
            "/std:c++17",
            "/EHsc",
            "/LD",
            str(source),
            "/Fe:kernels.dll",
        ]
        if shutil.which("cl"):
            subprocess.run(flags, cwd=out, check=True)
        else:
            finder = (
                Path(os.environ["ProgramFiles(x86)"])
                / "Microsoft Visual Studio/Installer/vswhere.exe"
            )
            install = subprocess.check_output(
                [
                    str(finder),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                    "-utf8",
                ],
                encoding="utf-8",
            ).strip()
            init = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
            if not init.is_file():
                raise RuntimeError("Install Visual Studio C++ tools or run in a developer shell")
            subprocess.run(
                f'call "{init}" >nul && ' + subprocess.list2cmdline(flags),
                shell=True,
                cwd=out,
                check=True,
            )
    else:
        target = out / "kernels.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(target),
            ],
            check=True,
        )
    return target


def worker(chip, mode, dest, library, layouts, extracted):
    import psutil

    host = psutil.Process()
    if hasattr(host, "cpu_affinity"):
        host.cpu_affinity([min(host.cpu_affinity())])
    from threadpoolctl import threadpool_limits
    from margin import run, load_native

    with threadpool_limits(limits=1):
        if extracted:
            source = extracted / chip
            for fn in (
                "patch_base/pdn.sp",
                "base.def",
                "pg_shapes.tsv",
                "selection.tsv",
                "tech.lef",
                "template_deltas.json",
            ):
                with (source / fn).open("rb") as f:
                    while f.read(1024 * 1024):
                        pass
        else:
            from prepare import prepare

            source = prepare(chip, dest, layouts)
        load_native(library)
        count, seconds = run(source, mode, dest)
        (dest / "solve_seconds.txt").write_text(str(seconds))
        print(f"{chip} {mode}: {count} cases, solve and write {seconds:.3f} s", flush=True)


def order(a, b):
    if a == b:
        return 0
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1 if a == math.inf else -1
    width = max(0.1, 1e-4 * a) + max(0.1, 1e-4 * b)
    return int(a - b > width) - int(b - a > width)


def summarize(sites):
    intact = max(sites, key=lambda r: r["intact_R_ohm"])
    robust = max(sites, key=lambda r: r["all_powered_R_ohm"])
    reverse = sum(
        order(a["intact_R_ohm"], b["intact_R_ohm"])
        * order(a["all_powered_R_ohm"], b["all_powered_R_ohm"])
        < 0
        for a, b in itertools.combinations(sites, 2)
    )
    return dict(
        design=sites[0]["design"],
        sites=len(sites),
        states=sum(r["states"] for r in sites),
        unpowered=sum(r["unpowered"] for r in sites),
        intact_choice=intact["site"],
        intact_choice_actual_R=intact["all_powered_R_ohm"],
        robust_choice=robust["site"],
        robust_choice_actual_R=robust["all_powered_R_ohm"],
        pairs=math.comb(len(sites), 2),
        reversals=reverse,
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def benchmark(args):
    from threadpoolctl import threadpool_limits
    from margin import load_native, rank_sites

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {out}", flush=True)
    library = compile_native(out)
    load_native(library)
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    choices = []
    rankings = []
    timings = []
    methods = WARM if args.ablation else COLD
    chips = args.chips
    for j, chip in enumerate(chips):
        extracted = args.extracted
        if not extracted:
            from prepare import place, prepare

            place(chip, args.layouts)
            if args.ablation:
                dest = out / chip / "extraction"
                dest.mkdir(parents=True)
                extracted = prepare(chip, dest, args.layouts).parent
        elapsed = {mode: [] for mode in methods}
        for rep in range(args.reps):
            offset = (rep + (j if args.ablation else 0)) % len(methods)
            for mode in methods[offset:] + methods[:offset]:
                dest = out / chip / f"{rep:02}_{mode}"
                dest.mkdir(parents=True)
                cmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker",
                    chip,
                    mode,
                    str(dest),
                    str(library),
                    "--layouts",
                    str(args.layouts),
                ]
                if extracted:
                    cmd.extend(["--extracted", str(extracted)])
                start = perf_counter()
                subprocess.run(cmd, env=env, check=True)
                seconds = perf_counter() - start
                if extracted:
                    seconds = float((dest / "solve_seconds.txt").read_text())
                elapsed[mode].append(seconds)
                print(f"  {rep + 1}/{args.reps}  {seconds:.3f} s", flush=True)
        data = out / chip / "00_batch"
        source = (extracted or data / "input") / chip
        with threadpool_limits(limits=1):
            sites = rank_sites(source, data / "batch.csv", args.exact)
        rankings.extend(sites)
        choices.append(summarize(sites))
        print(choices[-1], flush=True)
        timings.append(dict(design=chip, **{m + "_s": median(v) for m, v in elapsed.items()}))
        write(out / "sites.csv", rankings)
        write(out / "choices.csv", choices)
    timings.append(
        dict(design="Total", **{m + "_s": sum(r[m + "_s"] for r in timings) for m in methods})
    )
    for row in timings:
        base = row["batch_pin_s" if args.ablation else "independent_s"]
        row["saved_s"] = base - row["batch_s"]
        row["saved_percent"] = 100 * row["saved_s"] / base
    write(
        out / ("solver_times.csv" if args.extracted or args.ablation else "cold_times.csv"), timings
    )
    print(timings[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layouts",
        type=Path,
        default=Path("layouts"),
        help="placed designs under <chip>/3_place.{odb,sdc}",
    )
    parser.add_argument(
        "--extracted",
        type=Path,
        help="reuse an extraction directory with one folder per chip for solver-only timings",
    )
    parser.add_argument("--chips", nargs="+", choices=CHIPS, default=CHIPS)
    parser.add_argument("--reps", type=int)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs") / strftime("%Y%m%d-%H%M%S"),
        help="new output directory",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="compare per-pin and M1-grouped batch kernels on warm inputs",
    )
    parser.add_argument(
        "--exact", action="store_true", help="recompute every powered reference root after timing"
    )
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        chip, mode, dest, library = args.worker
        worker(chip, mode, Path(dest), Path(library), args.layouts, args.extracted)
    else:
        if args.reps is None:
            args.reps = 1 if args.ablation else 3
        if args.reps < 1 or len(set(args.chips)) != len(args.chips):
            parser.error("Use positive reps and distinct designs")
        if args.ablation and args.chips == CHIPS:
            args.chips = ("jpeg", "tinyrocket", "tpu", "swerv")
        benchmark(args)
