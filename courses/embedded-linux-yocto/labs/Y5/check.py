#!/usr/bin/env python3
"""Lab Y5 checker: the licence policy and the image's licence manifest, the image SBOM, the CVE report and your
CVE_STATUS, and how many packages came out identical from a second build in another directory. Writes results.json.
Run it from build A's shell, with the build environment sourced."""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402

GPL3 = re.compile(r"^(A|L)?GPL-3\.0")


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
        nvr = base[:-4].rsplit(".", 1)[0]
        return nvr.rsplit("-", 2)[0]
    return base.split("_", 1)[0]


def recipe_of(pkgdata, pkg):
    try:
        for line in open(os.path.join(pkgdata, "runtime-reverse", pkg)):
            if line.startswith("PN:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="gw-image-small")
    ap.add_argument("--b", required=True, help="build B's package directory, e.g. ~/yocto/build-reproducible-b/tmp/deploy/rpm")
    ap.add_argument("--recipes", default="recipes.txt", help="the recipes you rebuilt in build B")
    ap.add_argument("--layer", default=None, help="your layer (default: the meta-groundwork in BBLAYERS)")
    a = ap.parse_args()
    yplab.builddir()
    r = yplab.Results("Y5")
    deploy_img = yplab.getvar("DEPLOY_DIR_IMAGE") or ""
    link = yplab.getvar("IMAGE_LINK_NAME", a.image) or ""

    print("Licence policy")
    bad = (yplab.getvar("INCOMPATIBLE_LICENSE") or "").split()
    exceptions = (yplab.getvar("INCOMPATIBLE_LICENSE_EXCEPTIONS") or "").split()
    r.details.update({"INCOMPATIBLE_LICENSE": bad, "exceptions": exceptions})
    r.check("gplv3_policy_set", "GPL-3.0*" in bad or {"GPL-3.0-only", "GPL-3.0-or-later"} <= set(bad),
            "set INCOMPATIBLE_LICENSE to exclude GPL-3.0 (GPL-3.0*)")
    licdir = yplab.getvar("LICENSE_DIRECTORY") or ""
    manifest = newest(glob.glob(os.path.join(licdir, "*", link, "license.manifest")) +
                      glob.glob(os.path.join(licdir, "*", link + "-*", "license.manifest")))
    r.check("license_manifest_found", bool(manifest), "no license.manifest for %s under %s" % (link, licdir))
    if manifest:
        pkgs = manifest_packages(manifest)
        excepted = {e.split(":")[0] for e in exceptions}
        offenders = sorted(p for p, lic in pkgs.items() if p not in excepted
                           and any(GPL3.match(t) for t in re.split(r"[&|() ]+", lic) if t))
        r.details["manifest"] = manifest
        r.details["gplv3_packages"] = offenders
        r.metric("image_packages", len(pkgs), "packages in the image")
        r.check("no_gplv3_in_image", not offenders, "GPLv3-family licences in: %s" % ", ".join(offenders))

    print("SBOM")
    sbom = newest([os.path.join(deploy_img, link + ".spdx.json")] + glob.glob(os.path.join(deploy_img, link + "-*.spdx.json")))
    r.check("sbom_found", bool(sbom), "no %s.spdx.json in %s" % (link, deploy_img))
    if sbom:
        try:
            graph = json.load(open(sbom)).get("@graph", [])
        except ValueError:
            graph = []
        names = {o.get("name") for o in graph if o.get("type") == "software_Package"}
        exprs = [o for o in graph if o.get("type") == "simplelicensing_LicenseExpression"]
        lic_rels = [o for o in graph if o.get("type") == "Relationship"
                    and o.get("relationshipType") in ("hasDeclaredLicense", "hasConcludedLicense")]
        r.details["sbom"] = sbom
        r.metric("sbom_packages", len(names), "software packages in the SBOM")
        r.check("sbom_lists_your_packages", "gwhello" in names, "gwhello isn't a package in the SBOM")
        r.check("sbom_has_licences", bool(exprs) and bool(lic_rels), "no licence expressions linked to packages in the SBOM")

    print("CVEs")
    report = newest([os.path.join(deploy_img, link + ".sbom-cve-check.yocto.json")] +
                    glob.glob(os.path.join(deploy_img, link + "-*.sbom-cve-check.yocto.json")))
    r.check("cve_report_found", bool(report), "no CVE report: enable the core/yocto/sbom-cve-check fragment and rebuild")
    status = {}
    if report:
        try:
            for p in json.load(open(report)).get("package", []):
                for issue in p.get("issue", []):
                    status[issue.get("id")] = issue.get("status")
        except ValueError:
            pass
        r.details["cve_report"] = report
        r.metric("cves_unpatched", sum(1 for s in status.values() if s == "Unpatched"), "CVEs reported unpatched")
        r.metric("cves_total", len(status), "CVEs reported")
    layer = a.layer
    if not layer:
        layer = next((p for p in (yplab.getvar("BBLAYERS") or "").split() if os.path.basename(p) == "meta-groundwork"), None)
    yours = set()
    for path in glob.glob(os.path.join(layer or "/nonexistent", "**", "*.bb*"), recursive=True):
        try:
            yours.update(re.findall(r"CVE_STATUS\[(CVE-\d+-\d+)\]", open(path).read()))
        except OSError:
            pass
    r.details["your_cve_status"] = sorted(yours)
    applied = sorted(c for c in yours if status.get(c) in ("Ignored", "Patched"))
    r.check("cve_status_applied", bool(applied),
            "set CVE_STATUS for a CVE in the report from your layer; yours: %s" % (", ".join(sorted(yours)) or "none"))

    print("Reproducibility")
    deploy_a = {"rpm": yplab.getvar("DEPLOY_DIR_RPM"), "ipk": yplab.getvar("DEPLOY_DIR_IPK"), "deb": yplab.getvar("DEPLOY_DIR_DEB")}
    kind = next((k for k in ("rpm", "ipk", "deb") if os.path.basename(os.path.normpath(a.b)) == k), "rpm")
    root_a, root_b = deploy_a.get(kind) or "", os.path.expanduser(a.b)
    try:
        wanted = {w for line in open(a.recipes) for w in line.split("#", 1)[0].split()}
    except OSError:
        wanted = set()
    pkgdata = yplab.getvar("PKGDATA_DIR") or ""
    same, different, missing = [], [], []
    for path in sorted(glob.glob(os.path.join(root_b, "**", "*.%s" % kind), recursive=True)):
        rel = os.path.relpath(path, root_b)
        if recipe_of(pkgdata, package_name(rel)) not in wanted:
            continue
        other = os.path.join(root_a, rel)
        if not os.path.exists(other):
            missing.append(rel)
        elif open(other, "rb").read() == open(path, "rb").read():
            same.append(rel)
        else:
            different.append(rel)
    compared = len(same) + len(different)
    r.details.update({"recipes": sorted(wanted), "different": different, "missing_in_a": missing})
    r.metric("packages_compared", compared, "packages of your recipes built in both A and B")
    if compared:
        r.metric("reproducible_pct", round(100.0 * len(same) / compared, 1), "% identical")
    r.check("enough_packages_compared", compared >= 10, "only %d packages compared: rebuild your recipes in build B" % compared)
    for rel in different[:10]:
        print("  differs: %s  (try: diffoscope %s %s)" % (rel, os.path.join(root_a, rel), os.path.join(root_b, rel)))
    r.write()


if __name__ == "__main__":
    main()
