"""Place Nangate45 designs and extract equal-cost M4–M7 edits with OpenROAD."""

import argparse
import csv
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

IMAGE = "openroad/orfs@sha256:b9c6f3507495a45619b90e02308e6eda124f8215f23012be2b1bba7757a37a69"
DESIGNS = {"jpeg": "jpeg", "tinyrocket": "tinyRocket", "swerv": "swerv", "tpu": "tpu"}
DOCKER = [
    "docker",
    "run",
    "--rm",
    "--network",
    "none",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
]


def place(chip, layouts):
    """Keep only the ODB and constraints. All flow intermediates stay in the container."""
    folder = layouts.resolve() / chip
    files = [folder / f"3_place.{ext}" for ext in ("odb", "sdc")]
    if all(f.is_file() and f.stat().st_size for f in files):
        # With external placements the image may not have been pulled yet.
        if subprocess.run(
            ["docker", "image", "inspect", IMAGE], capture_output=True, check=False
        ).returncode:
            subprocess.run(["docker", "pull", IMAGE], check=True)
        return
    if any(f.exists() for f in files):
        raise FileExistsError(f"Incomplete placement in {folder}. Use a new directory.")
    folder.mkdir(parents=True, exist_ok=True)
    name = DESIGNS[chip]
    cores = 1 if chip == "swerv" else 2
    extra = "VERILOG_DEFINES=-DOPENROAD_CLKGATE" if chip == "swerv" else ""
    work = {
        "swerv": "/out/swerv_flow",
        "tinyrocket": "/work/rocket_place",
        "tpu": "/out/tpu_place",
        "jpeg": "/work/jpeg_place",
    }[chip]
    command = f"""
        set -eo pipefail
        cd /OpenROAD-flow-scripts/flow
        source ../env.sh
        if [ "{name}" = swerv ]; then export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; fi
        make DESIGN_CONFIG=designs/nangate45/{name}/config.mk WORK_HOME={work} NUM_CORES={cores} {extra} place
        cp {work}/results/nangate45/{name}/base/3_place.{{odb,sdc}} /export/
    """
    print(f"Placing {name}...", flush=True)
    result = subprocess.run(
        DOCKER
        + [
            "--cpus",
            str(cores),
            "-v",
            f"{folder}:/export",
            "--entrypoint",
            "/bin/bash",
            IMAGE,
            "-c",
            command,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode or not all(f.is_file() and f.stat().st_size for f in files):
        raise RuntimeError(result.stdout[-4000:].decode(errors="replace"))


def select(folder, chip):
    """Offset a complete stack by 2.4 um (4800 DBU) in either direction."""
    layout = (folder / "base.def").read_text()
    keepouts = []
    block = re.search(r"(?ms)^BLOCKAGES (\d+) ;(.*?)^END BLOCKAGES", layout)
    if block:
        # Include both storage macro halos on tinyRocket.
        rects = re.findall(
            r"PLACEMENT \+ SOFT \+ COMPONENT \S+ RECT \( (\d+) (\d+) \) \( (\d+) (\d+) \)", block[2]
        )
        if len(rects) != int(block[1]):
            raise ValueError("Unsupported placement blockage")
        keepouts = [tuple(map(int, rect)) for rect in rects]

    stacks, ground, top = defaultdict(dict), [], []
    with (folder / "pg_shapes.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rect = tuple(int(r[k]) for k in ("xl", "yl", "xh", "yh"))
            layer = int(r["layer"][5:])
            if r["net"] == "VSS":
                if layer >= 4:
                    ground.append(rect)
            elif r["type"] == "via" and 4 <= layer <= 6:
                stacks[tuple(map(int, r["center"].split()))][layer] = r["name"]
            elif r["type"] == "metal" and layer == 7:
                top.append(rect)

    def gap(a, b):
        return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])

    rows = []
    for (x, y), stack in sorted(stacks.items()):
        if len(stack) != 3:
            if chip == "tinyrocket":
                continue
            raise ValueError(f"Incomplete stack at {(x, y)}")
        for nx in (x + 4800, x - 4800):
            stub = (min(x, nx) - 480, y - 1400, max(x, nx) + 480, y + 1400)
            if any(gap(r, stub) <= 0 for r in keepouts):
                continue
            if not any(
                l <= nx - 480 and b <= y - 1400 and h >= nx + 480 and t >= y + 1400
                for l, b, h, t in top
            ):
                continue
            if min(gap(r, stub) for r in ground) >= 1600:
                rows.append((f"u{len(rows):03}", x, y, nx, stack[4], stack[5], stack[6]))
                break
    if not rows:
        raise ValueError("No legal M4–M7 sites")
    with (folder / "selection.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("id", "old_x", "old_y", "new_x", "name4", "name5", "name6"))
        writer.writerow(("base", 0, 0, 0, "-", "-", "-"))
        writer.writerows(rows)
    return {row[0]: row[1:4] for row in rows}


def stripes(sites):
    """Simultaneous probe edits must share neither a vertical nor a horizontal stripe."""
    xs = sorted({x for x, y, nx in sites.values()})
    ys = sorted({y for x, y, nx in sites.values()})
    groups = defaultdict(list)
    for site, (x, y, nx) in sites.items():
        color = (xs.index(x) - ys.index(y)) % max(len(xs), len(ys))
        groups[f"g{color:03}"].append(site)
    return dict(sorted(groups.items()))


def owner(key, choices):
    """Identify the unique edit responsible for a changed network element."""
    kind, a, b, _ = key
    points = [
        tuple(map(int, m.groups()))
        for n in (a, b)
        if (m := re.fullmatch(rb"Node_metal(\d+)_(\d+)_(\d+)", n))
    ]
    if kind == b"I" or not points:
        raise ValueError(f"Unexpected load or node change: {key}")
    vertical = [x for z, x, y in points if z == 4]
    horizontal = [y for z, x, y in points if z == 7]
    if vertical:
        hits = [
            s for s, (x, y, nx) in choices.items() if all(abs(cx - x) <= 6000 for cx in vertical)
        ]
    elif horizontal:
        hits = [s for s, (x, y, nx) in choices.items() if all(cy == y for cy in horizontal)]
    else:
        hits = [
            s
            for s, (x, y, nx) in choices.items()
            if all(z in (5, 6) and cy == y and cx in (x, nx) for z, cx, cy in points)
        ]
    if len(hits) != 1:
        raise ValueError(f"Ambiguous stripe: {key}")
    return hits[0]


def prepare(chip, out, layouts=Path("layouts")):
    """Extract the full grid, then separate grouped geometric probes into per-site edits."""
    from pdn import encode, read

    source = layouts.resolve() / chip
    for ext in ("odb", "sdc"):
        path = source / f"3_place.{ext}"
        if not path.is_file():
            raise FileNotFoundError(path)
    folder = out.resolve() / "input" / chip
    folder.mkdir(parents=True)
    driver = Path(__file__).resolve().with_suffix(".tcl")
    cmd = DOCKER + [
        "--pull",
        "never",
        "--cpus",
        "1",
        "--cpuset-cpus",
        "0",
        "--memory",
        "4g",
        "-v",
        f"{source}:/input:ro",
        "-v",
        f"{driver}:/prepare.tcl:ro",
        "-v",
        f"{folder}:/out",
        "-e",
        f"CHIP={chip}",
        "--entrypoint",
        "/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad",
        IMAGE,
        "-no_init",
        "-exit",
        "-threads",
        "1",
        "/prepare.tcl",
    ]
    log = out / "openroad.log"

    def wait(name):
        deadline = time.monotonic() + 300
        while not (folder / name).is_file():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"OpenROAD stopped before {name}. See {log}")
            time.sleep(0.01)

    with log.open("wb") as f, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT) as proc:
        try:
            wait("geometry_ready")
            sites = select(folder, chip)
            groups = stripes(sites)
            (folder / "selection_ready").touch()
            wait("probe_ready")
            base = read(folder / "patch_base/pdn.sp")
            with (folder / "requests.tmp").open("w", newline="") as stream:
                csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(
                    (group, *ids) for group, ids in groups.items()
                )
            (folder / "requests.tmp").rename(folder / "requests.tsv")
            if proc.wait(timeout=600):
                raise RuntimeError(f"OpenROAD failed. See {log}")
        finally:
            if proc.poll() is None:
                (folder / "abort").touch()

    probe = read(folder / "probe_base/pdn.sp")
    deltas = {s: {"add": Counter(), "remove": Counter()} for s in sites}
    for group, ids in groups.items():
        changes = read(folder / group / "pdn.sp")
        choices = {s: sites[s] for s in ids}
        for action, diff in (("add", changes - probe), ("remove", probe - changes)):
            for key, count in diff.items():
                deltas[owner(key, choices)][action][key] = count
    for s, edit in deltas.items():
        if not edit["add"] or any(n > base[k] for k, n in edit["remove"].items()):
            raise ValueError(f"Invalid probe delta at {s}")
        deltas[s] = {k: encode(v) for k, v in edit.items()}
    (folder / "template_deltas.json").write_text(json.dumps(deltas, separators=(",", ":")))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build placed ODB/SDC pairs with OpenROAD.")
    parser.add_argument("--layouts", type=Path, default=Path("layouts"))
    parser.add_argument("--chips", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    args = parser.parse_args()
    for name in args.chips:
        place(name, args.layouts)
