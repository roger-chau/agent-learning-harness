#!/usr/bin/env python3
"""Lab Y3 checker: reads your image's .wic partition table and root filesystem, compares the root partition with
predicted.txt, and reads the latest testimage results for the image. Writes results.json.
Run it from a shell where the build environment is sourced."""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402

ENTRY = "<B3sB3sII"          # MBR partition entry: status, CHS, type, CHS, first LBA, sectors


def partitions(path):
    """[(number, first sector, sectors)] from an MBR or GPT disk image, or None if it has no table."""
    with open(path, "rb") as f:
        mbr = f.read(512)
        if len(mbr) < 512 or mbr[510:512] != b"\x55\xaa":
            return None
        entries = [struct.unpack_from(ENTRY, mbr, 446 + 16 * i) for i in range(4)]
        if any(e[2] == 0xEE for e in entries):                 # protective MBR: the real table is GPT
            f.seek(512)
            hdr = f.read(92)
            if hdr[:8] != b"EFI PART":
                return None
            lba, count, size = struct.unpack_from("<QII", hdr, 72)
            f.seek(lba * 512)
            raw = f.read(count * size)
            out = []
            for i in range(count):
                e = raw[i * size:(i + 1) * size]
                if len(e) < 48 or e[:16] == b"\0" * 16:
                    continue
                first, last = struct.unpack_from("<QQ", e, 32)
                out.append((i + 1, first, last - first + 1))
            return out
        out = []
        for i, (_, _, ptype, _, start, count) in enumerate(entries):
            if ptype == 0:
                continue
            if ptype in (0x05, 0x0F, 0x85):                    # extended: follow the chain of EBRs
                cur, n = start, 5
                for _ in range(128):
                    f.seek(cur * 512)
                    ebr = f.read(512)
                    if len(ebr) < 512 or ebr[510:512] != b"\x55\xaa":
                        break
                    e1 = struct.unpack_from(ENTRY, ebr, 446)
                    e2 = struct.unpack_from(ENTRY, ebr, 462)
                    if e1[2]:
                        out.append((n, cur + e1[4], e1[5]))
                        n += 1
                    if not e2[2]:
                        break
                    cur = start + e2[4]
                continue
            out.append((i + 1, start, count))
        return sorted(out)


def ext_superblock(path, first_sector):
    """(label, block size, blocks, free blocks) of an ext2/3/4 filesystem starting at that sector, or None."""
    with open(path, "rb") as f:
        f.seek(first_sector * 512 + 1024)
        sb = f.read(136)
    if len(sb) < 136 or struct.unpack_from("<H", sb, 56)[0] != 0xEF53:
        return None
    blocks, _, free = struct.unpack_from("<III", sb, 4)
    block_size = 1024 << struct.unpack_from("<I", sb, 24)[0]
    label = sb[120:136].split(b"\0", 1)[0].decode("utf-8", "replace")
    return label, block_size, blocks, free


def read_prediction(path):
    want = {}
    try:
        for line in open(path):
            for word in line.split("#", 1)[0].split():
                k, eq, v = word.partition("=")
                if eq and k in ("start", "sectors") and v.strip().isdigit():
                    want[k] = int(v)
    except OSError:
        pass
    return want


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="gw-image-small")
    ap.add_argument("--predicted", default="predicted.txt")
    ap.add_argument("--wic", help="path to the .wic file (default: the deployed link for the image)")
    a = ap.parse_args()
    yplab.builddir()
    r = yplab.Results("Y3")

    print("Disk image")
    path = a.wic
    if not path:
        deploy = yplab.getvar("DEPLOY_DIR_IMAGE") or ""
        link = yplab.getvar("IMAGE_LINK_NAME", a.image) or "%s-%s.rootfs" % (a.image, yplab.getvar("MACHINE"))
        path = os.path.join(deploy, link + ".wic")
    r.details["wic"] = path
    found = os.path.isfile(path)
    r.check("wic_found", found, "no %s: add wic to IMAGE_FSTYPES and build the image" % path)
    parts = partitions(path) if found else None
    r.details["partitions"] = [{"num": n, "start": s, "sectors": c} for n, s, c in parts or []]
    root = None
    for n, s, c in parts or []:
        sb = ext_superblock(path, s)
        if sb and (root is None or sb[0] == "root" or (root[3][0] != "root" and c > root[2])):
            root = (n, s, c, sb)
    r.check("root_partition_found", root is not None, "no ext2/3/4 partition in the image's partition table")
    if root:
        n, s, c, (label, bs, blocks, free) = root
        mib = c * 512 / 2 ** 20
        headroom = 100.0 * free / blocks if blocks else 0.0
        r.details["root"] = {"num": n, "start": s, "sectors": c, "label": label, "block_size": bs,
                             "blocks": blocks, "free_blocks": free}
        r.metric("rootfs_mib", round(mib, 2), "MiB, root partition")
        r.metric("headroom_pct", round(headroom, 1), "% of the root filesystem free")
        r.check("headroom_at_least_10pct", headroom >= 10.0,
                "only %.1f%% of the root filesystem is free: leave at least 10%%" % headroom)
        want = read_prediction(a.predicted)
        r.details["predicted"] = want
        r.check("prediction_matches", want.get("start") == s and want.get("sectors") == c,
                "predicted %s, built start=%d sectors=%d" % (want or "nothing", s, c))
        print("  root partition %d: start=%d sectors=%d (%.2f MiB), %.1f%% free" % (n, s, c, mib, headroom))
    rootfs = yplab.getvar("IMAGE_ROOTFS", a.image)
    if rootfs and os.path.isdir(rootfs):
        total = 0
        for d, _, files in os.walk(rootfs):
            for name in files:
                try:
                    total += (os.lstat(os.path.join(d, name)).st_size + 4095) // 4096 * 4096
                except OSError:
                    pass
        r.metric("content_mib", round(total / 2 ** 20, 2), "MiB in IMAGE_ROOTFS")

    print("Image")
    features = (yplab.getvar("IMAGE_FEATURES", a.image) or "").split()
    r.details["image_features"] = features
    r.check("read_only_rootfs", "read-only-rootfs" in features, "add read-only-rootfs to the image's IMAGE_FEATURES")
    recipe = yplab.getvar("FILE", a.image) or ""
    try:
        text = open(recipe).read()
    except OSError:
        text = ""
    dev = [f for f in ("allow-empty-password", "empty-root-password", "allow-root-login", "debug-tweaks") if f in text]
    r.details["recipe"] = recipe
    r.check("no_dev_features_in_recipe", bool(text) and not dev,
            "keep %s out of the image recipe: enable them from configuration (a fragment or local.conf)" % ", ".join(dev)
            if dev else "couldn't read the image recipe %s" % recipe)

    print("Tests")
    results = yplab.test_results(a.image) or {}
    r.details["tests"] = results
    passed = sorted(t for t, st in results.items() if st == "PASSED")
    r.metric("tests_passed", len(passed), "testimage tests passed")
    r.check("image_tested", bool(results), "no testimage results for %s" % a.image)
    r.check("ping_and_ssh_passed", "ping.PingTest.test_ping" in passed and "ssh.SSHTest.test_ssh" in passed,
            "ping and ssh must both pass")
    r.check("read_only_test_passed", "readonly.ReadOnlyTest.test_root_is_read_only" in passed,
            "add labs/Y3/oeqa/readonly.py to your layer and \"readonly\" to TEST_SUITES")
    r.write()


if __name__ == "__main__":
    main()
