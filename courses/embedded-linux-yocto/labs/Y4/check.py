#!/usr/bin/env python3
"""Lab Y4 checker: the SDK and the binary you built with it outside BitBake, the recipe devtool wrote, the image,
and the latest testimage results. Writes results.json. Run it from a shell where the build environment is sourced."""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402

EM_AARCH64 = 183


def shlib_providers(pkgdata, soname):
    """Recipe package names whose pkgdata registers this soname (shlibs2/<pkg>.list lines soname:dir:version)."""
    out = set()
    for lst in glob.glob(os.path.join(pkgdata, "shlibs2", "*.list")):
        try:
            if any(line.split(":", 1)[0] == soname for line in open(lst)):
                out.add(os.path.basename(lst)[:-len(".list")])
        except OSError:
            pass
    return out


def installed_name(pkgdata, pkg):
    """The name a package is installed under, after renaming (PKG:<pkg> in pkgdata), else the name itself."""
    try:
        for line in open(os.path.join(pkgdata, "runtime", pkg)):
            if line.startswith("PKG:%s:" % pkg):
                return line.split(":", 2)[2].strip()
    except OSError:
        pass
    return pkg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdk", default=os.path.expanduser("~/gw-sdk"), help="where you installed the SDK")
    ap.add_argument("--binary", default="build/gwcalc", help="the binary you built with the SDK")
    ap.add_argument("--image", default="core-image-minimal")
    ap.add_argument("--recipe", default="gwcalc")
    a = ap.parse_args()
    yplab.builddir()
    r = yplab.Results("Y4")

    print("SDK")
    deploy = yplab.getvar("DEPLOY_DIR") or ""
    installers = sorted(glob.glob(os.path.join(deploy, "sdk", "*%s*.sh" % a.image)))
    r.details["sdk_installers"] = installers
    r.check("sdk_built", bool(installers), "no SDK installer for %s in %s/sdk: bitbake %s -c populate_sdk" % (a.image, deploy, a.image))
    envs = glob.glob(os.path.join(a.sdk, "environment-setup-*"))
    r.details["sdk_env"] = envs
    r.check("sdk_installed", bool(envs), "no environment-setup script in %s: install the SDK there (or pass --sdk)" % a.sdk)

    print("Built outside BitBake")
    info = yplab.elf_info(a.binary)
    dyn = yplab.elf_dynamic(a.binary) or {"needed": [], "runpath": None}
    r.details["binary"] = {"path": a.binary, "elf": info, "dynamic": dyn}
    r.check("binary_is_aarch64", bool(info) and info["machine"] == EM_AARCH64 and info["bits"] == 64,
            "%s isn't a 64-bit Arm binary: was the SDK environment sourced when you ran cmake?" % a.binary)
    r.check("binary_uses_target_loader", bool(info) and info["interp"] == "/lib/ld-linux-aarch64.so.1",
            "its program interpreter is %s" % (info or {}).get("interp"))
    r.check("binary_links_zlib", "libz.so.1" in dyn["needed"], "it doesn't link libz.so.1: %s" % dyn["needed"])
    pkgdata = yplab.getvar("PKGDATA_DIR") or ""
    machine = yplab.getvar("MACHINE")
    manifest = os.path.join(yplab.getvar("DEPLOY_DIR_IMAGE") or "", "%s-%s.rootfs.manifest" % (a.image, machine))
    try:
        installed = {line.split()[0] for line in open(manifest) if line.strip()}
    except OSError:
        installed = set()
    missing = []
    for soname in dyn["needed"]:
        names = {installed_name(pkgdata, p) for p in shlib_providers(pkgdata, soname)}
        if not names & installed:
            missing.append(soname)
    r.details["needed_not_in_image"] = missing
    r.check("image_has_its_libraries", bool(dyn["needed"]) and bool(installed) and not missing,
            "no package in %s provides %s" % (a.image, ", ".join(missing)) if missing else "no manifest at %s" % manifest)

    print("Recipe")
    fn = yplab.getvar("FILE", a.recipe) or ""
    r.details["recipe"] = fn
    r.check("recipe_in_your_layer", "/meta-groundwork/" in fn and "/workspace/" not in fn,
            "%s is %s: finish it into meta-groundwork with devtool finish" % (a.recipe, fn or "not found"))
    try:
        text = open(fn).read()
    except OSError:
        text = ""
    r.check("recipe_uses_cmake", "cmake" in text, "the recipe doesn't inherit cmake")
    depends = (yplab.getvar("DEPENDS", a.recipe) or "").split()
    r.check("zlib_in_depends", "zlib" in depends, "zlib isn't in the recipe's DEPENDS")
    r.check("package_in_image", a.recipe in installed, "%s isn't in %s" % (a.recipe, manifest))

    print("Tests")
    results = yplab.test_results(a.image) or {}
    r.details["tests"] = results
    passed = sorted(t for t, st in results.items() if st == "PASSED")
    r.metric("tests_passed", len(passed), "testimage tests passed")
    r.check("gwcalc_test_passed", "gwcalc.GwCalcTest.test_gwcalc_crc32" in passed,
            "add labs/Y4/oeqa/gwcalc.py to your layer and \"gwcalc\" to TEST_SUITES")
    r.write()


if __name__ == "__main__":
    main()
