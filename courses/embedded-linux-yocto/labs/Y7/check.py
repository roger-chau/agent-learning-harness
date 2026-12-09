#!/usr/bin/env python3
"""Lab Y7 checker: your distro and its policies, the product image (read-only, its size, its licences and SBOM),
whether your recipes' packages came out identical from build B, the testimage results, and a timed QEMU boot to
the login prompt. Writes results.json. Run it from build A's shell, with the build environment sourced."""
import argparse
import glob
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402

GPL3 = re.compile(r"^(A|L)?GPL-3\.0")
HEAVY = ("x11", "wayland", "opengl", "vulkan", "pulseaudio")
DEV = ("allow-empty-password", "empty-root-password", "allow-root-login", "debug-tweaks")
LOGIN = " login:"


def newest(paths):
    paths = [p for p in paths if os.path.exists(p)]
    return max(paths, key=os.path.getmtime) if paths else None


def manifest_packages(path):
    """{package: licence expression} from an image's license.manifest."""
    out, pkg = {}, None
    for line in open(path):
        if line.startswith("PACKAGE NAME:"):
            pkg = line.split(":", 1)[1].strip()
        elif line.startswith("LICENSE:") and pkg:
            out[pkg] = line.split(":", 1)[1].strip()
            pkg = None
    return out


def package_name(filename):
    """The package name in an rpm (name-version-release.arch.rpm) or ipk/deb (name_version_arch) file name."""
    base = os.path.basename(filename)
    if base.endswith(".rpm"):
        return base[:-4].rsplit(".", 1)[0].rsplit("-", 2)[0]
    return base.split("_", 1)[0]


def pkgdata_value(pkgdata, pkg, key):
    """A value from pkgdata/runtime-reverse/<pkg>, e.g. PN or PKGSIZE (lines look like 'PKGSIZE:zlib: 123')."""
    try:
        for line in open(os.path.join(pkgdata, "runtime-reverse", pkg)):
            k, _, v = line.partition(": ")
            if k == key or k.startswith(key + ":"):
                return v.strip()
    except OSError:
        pass
    return None


def tree_bytes(root):
    """Bytes in the files under root, each rounded up to 4 KiB blocks; hard links counted once."""
    total, seen = 0, set()
    for d, _, files in os.walk(root):
        for name in files:
            try:
                st = os.lstat(os.path.join(d, name))
            except OSError:
                continue
            if st.st_nlink > 1:
                if (st.st_dev, st.st_ino) in seen:
                    continue
                seen.add((st.st_dev, st.st_ino))
            total += (st.st_size + 4095) // 4096 * 4096
    return total


def find_layer(name):
    for p in (yplab.getvar("BBLAYERS") or "").split():
        if os.path.basename(os.path.normpath(p)) == name:
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="gw-product-image")
    ap.add_argument("--b", default="", help="build B's package directory, e.g. ~/yocto/build-reproducible-b/tmp/deploy/rpm")
    ap.add_argument("--recipes", default="recipes.txt", help="the recipes you rebuilt in build B")
    ap.add_argument("--layer", default=None, help="your layer (default: the meta-groundwork in BBLAYERS)")
    ap.add_argument("--no-boot", action="store_true", help="skip the timed QEMU boot")
    ap.add_argument("--boot-timeout", type=int, default=300)
    ap.add_argument("--runqemu-args", default="", help="extra runqemu arguments, e.g. kvm")
    a = ap.parse_args()
    yplab.builddir()
    r = yplab.Results("Y7")
    layer = a.layer or find_layer("meta-groundwork")
    r.details["layer"] = layer
    if not layer:
        print("  no meta-groundwork in BBLAYERS: pass --layer")

    print("Distro")
    distro = yplab.getvar("DISTRO") or ""
    conf = os.path.join(layer or "/nonexistent", "conf", "distro", distro + ".conf")
    r.details["DISTRO"] = distro
    r.check("distro_is_yours", bool(distro) and not distro.startswith("poky") and distro != "nodistro" and os.path.isfile(conf),
            "DISTRO is %r: put your distro in %s and set DISTRO to its name" % (distro, conf))
    features = (yplab.getvar("DISTRO_FEATURES") or "").split()
    heavy = [f for f in HEAVY if f in features]
    r.details["DISTRO_FEATURES"] = features
    r.details["INIT_MANAGER"] = yplab.getvar("INIT_MANAGER")
    r.check("lean_distro_features", bool(features) and not heavy,
            "DISTRO_FEATURES still has %s" % ", ".join(heavy) if heavy else "couldn't read DISTRO_FEATURES")
    bad = (yplab.getvar("INCOMPATIBLE_LICENSE") or "").split()
    r.details["INCOMPATIBLE_LICENSE"] = bad
    r.check("gplv3_policy_set", "GPL-3.0*" in bad or {"GPL-3.0-only", "GPL-3.0-or-later"} <= set(bad),
            "set INCOMPATIBLE_LICENSE in your distro to exclude GPL-3.0 (GPL-3.0*)")

    print("Image")
    recipe = yplab.getvar("FILE", a.image) or ""
    r.details["recipe"] = recipe
    inside = bool(layer and recipe) and os.path.realpath(recipe).startswith(os.path.realpath(layer) + os.sep)
    r.check("image_recipe_in_layer", inside, "%s isn't a recipe in your layer (%s)" % (a.image, recipe or "not found"))
    feats = (yplab.getvar("IMAGE_FEATURES", a.image) or "").split()
    r.details["IMAGE_FEATURES"] = feats
    r.check("read_only_rootfs", "read-only-rootfs" in feats, "add read-only-rootfs to the image's IMAGE_FEATURES")
    try:
        text = open(recipe).read()
    except OSError:
        text = ""
    dev = [f for f in DEV if f in text]
    r.check("no_dev_features_in_recipe", bool(text) and not dev,
            "keep %s out of the product recipe: enable them from configuration for testing" % ", ".join(dev)
            if dev else "couldn't read the image recipe %s" % recipe)

    deploy = yplab.getvar("DEPLOY_DIR_IMAGE") or ""
    link = yplab.getvar("IMAGE_LINK_NAME", a.image) or "%s-%s.rootfs" % (a.image, yplab.getvar("MACHINE"))
    pkgdata = yplab.getvar("PKGDATA_DIR") or ""
    rootfs = yplab.getvar("IMAGE_ROOTFS", a.image)
    size, how = None, None
    if rootfs and os.path.isdir(rootfs) and os.listdir(rootfs):
        size, how = tree_bytes(rootfs), "IMAGE_ROOTFS"
    else:
        manifest = os.path.join(deploy, link + ".manifest")
        try:
            pkgs = [line.split()[0] for line in open(manifest) if line.strip()]
            size = sum(int(pkgdata_value(pkgdata, p, "PKGSIZE") or 0) for p in pkgs)
            how = "package sizes in " + manifest
        except OSError:
            pass
    r.check("rootfs_measured", size is not None,
            "neither IMAGE_ROOTFS nor %s.manifest found: build the image (and keep rm_work off for it)" % link)
    if size is not None:
        r.metric("rootfs_mib", round(size / 2 ** 20, 2), "MiB of root filesystem contents")
        r.details["rootfs_measured_from"] = how
        print("  root filesystem contents: %.2f MiB (from %s)" % (size / 2 ** 20, how))

    licdir = yplab.getvar("LICENSE_DIRECTORY") or ""
    manifest = newest(glob.glob(os.path.join(licdir, "*", link, "license.manifest")) +
                      glob.glob(os.path.join(licdir, "*", link + "-*", "license.manifest")))
    pkgs = manifest_packages(manifest) if manifest else {}
    offenders = sorted(p for p, lic in pkgs.items() if any(GPL3.match(t) for t in re.split(r"[&|() ]+", lic) if t))
    r.details.update({"license_manifest": manifest, "gplv3_packages": offenders})
    if pkgs:
        r.metric("image_packages", len(pkgs), "packages in the image")
    r.check("no_gplv3_in_image", bool(pkgs) and not offenders,
            "GPLv3-family licences in: %s" % ", ".join(offenders) if offenders else "no license.manifest for %s under %s" % (link, licdir))
    sbom = newest([os.path.join(deploy, link + ".spdx.json")] + glob.glob(os.path.join(deploy, link + "-*.spdx.json")))
    graph = []
    if sbom:
        try:
            graph = json.load(open(sbom)).get("@graph", [])
        except ValueError:
            pass
    names = {o.get("name") for o in graph if o.get("type") == "software_Package"}
    lic_rels = [o for o in graph if o.get("type") == "Relationship"
                and o.get("relationshipType") in ("hasDeclaredLicense", "hasConcludedLicense")]
    r.details["sbom"] = sbom
    if names:
        r.metric("sbom_packages", len(names), "software packages in the SBOM")
    r.check("sbom_with_licences", bool(names) and bool(lic_rels),
            "no %s.spdx.json with packages and licences in %s" % (link, deploy))

    print("Reproducibility")
    try:
        wanted = {w for line in open(a.recipes) for w in line.split("#", 1)[0].split()}
    except OSError:
        wanted = set()
    same, different = [], []
    if a.b:
        root_b = os.path.expanduser(a.b)
        kind = os.path.basename(os.path.normpath(root_b))
        kind = kind if kind in ("rpm", "ipk", "deb") else "rpm"
        root_a = yplab.getvar("DEPLOY_DIR_" + kind.upper()) or ""
        for path in sorted(glob.glob(os.path.join(root_b, "**", "*.%s" % kind), recursive=True)):
            rel = os.path.relpath(path, root_b)
            if pkgdata_value(pkgdata, package_name(rel), "PN") not in wanted:
                continue
            other = os.path.join(root_a, rel)
            if not os.path.exists(other):
                continue
            (same if open(other, "rb").read() == open(path, "rb").read() else different).append(rel)
    compared = len(same) + len(different)
    r.details.update({"recipes": sorted(wanted), "different": different})
    r.metric("packages_compared", compared, "packages of your recipes built in both A and B")
    if compared:
        r.metric("reproducible_pct", round(100.0 * len(same) / compared, 1), "% identical")
    r.check("packages_reproducible", compared >= 5 and not different,
            "pass B=<build B>/tmp/deploy/<rpm|ipk|deb> after make rebuild-b in build B" if not a.b else
            "%d of %d packages differ (try diffoscope on them)" % (len(different), compared) if different else
            "only %d packages compared: rebuild the recipes in recipes.txt in build B" % compared)
    for rel in different[:5]:
        print("  differs: %s" % rel)

    print("Tests")
    results = yplab.test_results(a.image) or {}
    passed = sorted(t for t, st in results.items() if st == "PASSED")
    r.details["tests"] = results
    r.metric("tests_passed", len(passed), "testimage tests passed")
    r.check("image_tested", bool(results), "no testimage results for %s: bitbake -c testimage %s" % (a.image, a.image))
    r.check("ping_and_ssh_passed", "ping.PingTest.test_ping" in passed and "ssh.SSHTest.test_ssh" in passed,
            "ping and ssh must both pass")
    r.check("read_only_test_passed", "readonly.ReadOnlyTest.test_root_is_read_only" in passed,
            "add Lab Y3's readonly test to your layer and to TEST_SUITES")

    print("Boot")
    machine = yplab.getvar("MACHINE") or ""
    if a.no_boot:
        r.check("boots_to_login", False, "skipped (--no-boot)")
    elif not shutil.which("runqemu"):
        r.check("boots_to_login", False, "runqemu isn't on PATH: source the build environment")
    else:
        extra = a.runqemu_args.split()
        if machine.startswith("qemux86") and os.access("/dev/kvm", os.R_OK | os.W_OK) and "kvm" not in extra:
            extra.append("kvm")
        cmd = ["runqemu", machine, a.image, "nographic", "slirp", "snapshot"] + extra
        r.details["boot_command"] = " ".join(cmd)
        found, secs, _ = yplab.run_until(cmd, LOGIN, a.boot_timeout, log_path="boot.log")
        r.check("boots_to_login", found, "no login prompt within %d s; see boot.log" % a.boot_timeout)
        if found:
            r.metric("boot_s", round(secs, 2), "s from runqemu to the login prompt")
            print("  login prompt after %.1f s" % secs)
    r.write()


if __name__ == "__main__":
    main()
