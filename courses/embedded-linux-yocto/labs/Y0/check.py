#!/usr/bin/env python3
"""Lab Y0 checker: inspects your kernel Image and initramfs (and the BusyBox inside it), boots them in
QEMU without a display, and times the boot to your marker. Writes results.json."""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402

MARKER = "GROUNDWORK-Y0-OK"
HINTS = [
    ("No working init found", "the kernel found no executable /init: check the archive listing, its mode and rdinit="),
    ("Attempted to kill init", "your /init exited: end it with exec sh (or a loop), never a return"),
    ("unable to open an initial console", "no /dev/console in the archive: add the nod line, or mount devtmpfs and redirect"),
    ("Unable to mount root fs", "no initramfs reached the kernel: check the -initrd path and its compression"),
    ("not found", "a binary or its loader is missing: is BusyBox static, and is /bin/sh a link to it?"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernel", default="Image", help="arch/arm64/boot/Image from your kernel build")
    ap.add_argument("--initramfs", default="initramfs.cpio.gz")
    ap.add_argument("--qemu", default="qemu-system-aarch64")
    ap.add_argument("--timeout", type=int, default=240, help="seconds to wait for the marker")
    a = ap.parse_args()
    r = yplab.Results("Y0")

    print("Kernel")
    r.check("kernel_is_arm64_image", yplab.arm64_image(a.kernel), f"{a.kernel} has no arm64 Image header")
    if os.path.exists(a.kernel):
        r.metric("kernel_mib", round(os.path.getsize(a.kernel) / 2 ** 20, 2), "MiB")

    print("Initramfs")
    entries = []
    try:
        entries = yplab.cpio_newc_entries(a.initramfs, want=("bin/busybox", "init"))
    except (OSError, EOFError, ValueError) as e:
        print(f"  couldn't read {a.initramfs}: {e}")
    r.check("initramfs_is_newc_cpio", bool(entries), "not a (gzip-compressed) newc cpio archive")
    if os.path.exists(a.initramfs):
        r.metric("initramfs_kib", round(os.path.getsize(a.initramfs) / 1024, 1), "KiB")
    by = {e["name"]: e for e in entries}
    init = by.get("init")
    is_reg = lambda e: e is not None and (e["mode"] & 0o170000) == 0o100000
    r.check("init_is_executable", is_reg(init) and init["mode"] & 0o111, "no regular, executable /init in the archive")
    if is_reg(init):
        first = init.get("data", b"").split(b"\n", 1)[0].decode(errors="replace")
        r.details["init_first_line"] = first
    bb = by.get("bin/busybox")
    info = yplab.elf_info(bb["data"]) if is_reg(bb) else None
    r.check("busybox_is_static_aarch64", bool(info) and info["machine"] == 183 and not info["interp"],
            "bin/busybox missing, not AArch64, or dynamically linked" + (f" ({info})" if info else ""))
    if is_reg(bb):
        r.metric("busybox_kib", round(bb["size"] / 1024, 1), "KiB")
    console = by.get("dev/console")
    r.details["console_node"] = bool(console and (console["mode"] & 0o170000) == 0o020000 and (console["rmaj"], console["rmin"]) == (5, 1))
    r.details["entries"] = len(entries)

    print("Boot")
    if not shutil.which(a.qemu):
        r.check("boots_to_marker", False, f"{a.qemu} isn't installed")
    else:
        cmd = [a.qemu, "-M", "virt", "-cpu", "cortex-a57", "-m", "512", "-nographic", "-no-reboot",
               "-kernel", a.kernel, "-initrd", a.initramfs, "-append", "console=ttyAMA0 rdinit=/init panic=-1"]
        found, secs, out = yplab.run_until(cmd, MARKER, a.timeout, log_path="boot.log")
        r.check("boots_to_marker", found, f"no {MARKER} within {a.timeout} s; see boot.log")
        if found:
            r.metric("boot_s", round(secs, 2), "s from QEMU start to the marker")
        else:
            for needle, hint in HINTS:
                if needle in out:
                    print(f"  hint: {hint}")
                    r.details.setdefault("hints", []).append(hint)
                    break
    r.write()


if __name__ == "__main__":
    main()
