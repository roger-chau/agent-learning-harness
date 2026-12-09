#!/usr/bin/env python3
"""Lab Y2 checker: your two layers and their priorities, the version BitBake chose, the bbappend's patch,
the package in the image, and the latest testimage results. Writes results.json.
Run it from a shell where the build environment is sourced."""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402


def show_layers():
    """(name, path, priority) for each layer, from bitbake-layers show-layers."""
    yplab.need("bitbake-layers")
    out = subprocess.run(["bitbake-layers", "show-layers"], capture_output=True, text=True, timeout=1800).stdout
    rows = []
    for line in out.splitlines():
        m = re.match(r"^(\S+)\s+(/\S+)\s+(-?\d+)\s*$", line.strip())
        if m:
            rows.append((m.group(1), m.group(2), int(m.group(3))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", default="gwhello")
    ap.add_argument("--image", default="core-image-minimal")
    ap.add_argument("--version", default="2.0")
    ap.add_argument("--patch", default="0001-say-patched.patch")
    a = ap.parse_args()
    yplab.builddir()
    r = yplab.Results("Y2")

    print("Layers")
    layers = show_layers()
    r.details["layers"] = [f"{n} {p} {pr}" for n, p, pr in layers]
    base = [l for l in layers if os.path.basename(l[1]) == "meta-groundwork"]
    prod = [l for l in layers if os.path.basename(l[1]) == "meta-groundwork-product"]
    r.check("layer_meta_groundwork", bool(base), "meta-groundwork isn't in bblayers.conf")
    r.check("layer_meta_groundwork_product", bool(prod), "meta-groundwork-product isn't in bblayers.conf")
    if base and prod:
        r.check("product_layer_outranks_base", prod[0][2] > base[0][2], "give the product layer the higher BBFILE_PRIORITY")

    print("Recipe")
    pv = yplab.getvar("PV", a.recipe)
    fn = yplab.getvar("FILE", a.recipe) or ""
    src = yplab.getvar("SRC_URI", a.recipe) or ""
    r.details.update({"PV": pv, "FILE": fn, "SRC_URI": src})
    r.check("preferred_version_chosen", pv == a.version and fn.endswith(f"{a.recipe}_{a.version}.bb"),
            f"BitBake chose {fn or 'nothing'} (PV {pv}); expected {a.recipe}_{a.version}.bb")
    r.check("bbappend_adds_patch", a.patch in src, f"{a.patch} isn't in {a.recipe}'s SRC_URI")

    print("Image")
    machine = yplab.getvar("MACHINE")
    deploy = yplab.getvar("DEPLOY_DIR_IMAGE") or ""
    manifest = os.path.join(deploy, f"{a.image}-{machine}.rootfs.manifest")
    try:
        pkgs = [line.split()[0] for line in open(manifest) if line.strip()]
    except OSError:
        pkgs = []
    r.check("package_in_image", a.recipe in pkgs, f"{a.recipe} isn't in {manifest}")
    results = yplab.test_results(a.image) or {}
    passed = sorted(t for t, s in results.items() if s == "PASSED")
    r.details["tests"] = results
    r.metric("tests_passed", len(passed), "testimage tests passed")
    r.check("runtime_test_passed", any(a.recipe in t and s == "PASSED" for t, s in results.items()),
            "no passing gwhello test in the latest testimage run")
    r.write()


if __name__ == "__main__":
    main()
