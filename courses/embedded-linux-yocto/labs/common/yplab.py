"""Shared helpers for the Yocto labs' checkers. Standard library only, Python 3.8 or later.

Each lab's check.py gathers facts from your build (files, bitbake-getvar, BitBake's own logs and test
results), records checks and metrics, and writes results.json for `make submit`."""
import datetime
import glob
import gzip
import json
import os
import platform
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import time

COURSE = "embedded-linux-yocto"


# ------------------------------------------------------------------ results
class Results:
    def __init__(self, lab):
        self.lab = lab
        self.checks = {}
        self.metrics = {}
        self.details = {}

    def check(self, name, ok, why=""):
        ok = bool(ok)
        self.checks[name] = ok
        print(f"  {'✓' if ok else '✗'} {name}" + (f"  ({why})" if why and not ok else ""))
        return ok

    def metric(self, name, value, unit=""):
        self.metrics[name] = value
        print(f"  {name} = {value} {unit}".rstrip())

    def write(self, path="results.json"):
        data = {"lab": self.lab, "course": COURSE,
                "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                         "cpus": os.cpu_count()},
                "metrics": self.metrics, "checks": self.checks, "details": self.details}
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        passed = sum(self.checks.values())
        print(f"\nwrote {path}: {passed} of {len(self.checks)} checks passed. Next: make submit")
        return passed == len(self.checks)


def die(msg):
    sys.exit(f"error: {msg}")


# ------------------------------------------------------------------ binaries
EM_NAMES = {3: "x86", 40: "Arm", 62: "x86-64", 183: "AArch64", 243: "RISC-V"}


def elf_info(path):
    """Machine, class, endianness, whether it has a program interpreter (dynamic) and its path; None if not ELF.
    path may also be the file's bytes."""
    import io
    try:
        with (io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else open(path, "rb")) as f:
            head = f.read(64)
            if len(head) < 52 or head[:4] != b"\x7fELF":
                return None
            is64, little = head[4] == 2, head[5] == 1
            e = "<" if little else ">"
            machine = struct.unpack(e + "H", head[18:20])[0]
            if is64:
                phoff, = struct.unpack(e + "Q", head[32:40])
                phentsize, phnum = struct.unpack(e + "HH", head[54:58])
            else:
                phoff, = struct.unpack(e + "I", head[28:32])
                phentsize, phnum = struct.unpack(e + "HH", head[42:46])
            interp = None
            for i in range(phnum):
                f.seek(phoff + i * phentsize)
                ph = f.read(phentsize)
                ptype = struct.unpack(e + "I", ph[:4])[0]
                if ptype == 3:  # PT_INTERP
                    if is64:
                        off, = struct.unpack(e + "Q", ph[8:16])
                        size, = struct.unpack(e + "Q", ph[32:40])
                    else:
                        off, = struct.unpack(e + "I", ph[4:8])
                        size, = struct.unpack(e + "I", ph[16:20])
                    f.seek(off)
                    interp = f.read(size).rstrip(b"\0").decode(errors="replace")
            return {"bits": 64 if is64 else 32, "little": little, "machine": machine,
                    "machine_name": EM_NAMES.get(machine, str(machine)), "interp": interp}
    except OSError:
        return None


def elf_dynamic(path):
    """DT_NEEDED entries and RUNPATH (or RPATH) of an ELF file: {"needed": [...], "runpath": str or None};
    None if it isn't ELF. A static binary has no needed entries."""
    try:
        data = open(path, "rb").read()
    except OSError:
        return None
    if len(data) < 52 or data[:4] != b"\x7fELF":
        return None
    is64, e = data[4] == 2, "<" if data[5] == 1 else ">"
    if is64:
        phoff, = struct.unpack_from(e + "Q", data, 32)
        phentsize, phnum = struct.unpack_from(e + "HH", data, 54)
    else:
        phoff, = struct.unpack_from(e + "I", data, 28)
        phentsize, phnum = struct.unpack_from(e + "HH", data, 42)
    loads, dyn = [], None
    for i in range(phnum):
        off = phoff + i * phentsize
        if is64:
            ptype, _, poff, vaddr, _, filesz = struct.unpack_from(e + "IIQQQQ", data, off)
        else:
            ptype, poff, vaddr, _, filesz = struct.unpack_from(e + "IIIII", data, off)
        if ptype == 1:
            loads.append((vaddr, poff, filesz))
        elif ptype == 2:
            dyn = (poff, filesz)
    if not dyn:
        return {"needed": [], "runpath": None}
    size, fmt = (16, e + "qQ") if is64 else (8, e + "iI")
    entries = []
    for k in range(dyn[1] // size):
        tag, val = struct.unpack_from(fmt, data, dyn[0] + k * size)
        if tag == 0:
            break
        entries.append((tag, val))
    strtab = next((v for t, v in entries if t == 5), None)
    base = next((o + strtab - va for va, o, sz in loads if strtab is not None and va <= strtab < va + sz), None)
    if base is None:
        return {"needed": [], "runpath": None}

    def string(o):
        end = data.index(b"\0", base + o)
        return data[base + o:end].decode(errors="replace")
    return {"needed": [string(v) for t, v in entries if t == 1],
            "runpath": next((string(v) for t, v in entries if t in (29, 15)), None)}


def arm64_image(path):
    """True if the file is an arm64 kernel Image (magic 'ARM\\x64' at byte 56)."""
    try:
        with open(path, "rb") as f:
            head = f.read(64)
        return len(head) >= 60 and head[56:60] == b"ARM\x64"
    except OSError:
        return False


def cpio_newc_entries(path, want=()):
    """Entries of a newc cpio archive, gzip-compressed or not: list of dicts (name, mode, size, rmaj, rmin),
    with the file's bytes under "data" for the names in want."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    out, pos = [], 0
    while pos + 110 <= len(raw):
        if raw[pos:pos + 6] not in (b"070701", b"070702"):
            break
        h = raw[pos:pos + 110]
        fld = [int(h[6 + 8 * i: 14 + 8 * i], 16) for i in range(13)]
        mode, size, rmaj, rmin, namesize = fld[1], fld[6], fld[9], fld[10], fld[11]
        name = raw[pos + 110: pos + 110 + namesize - 1].decode(errors="replace")
        pos += (110 + namesize + 3) & ~3
        data = raw[pos:pos + size]
        pos += (size + 3) & ~3
        if name == "TRAILER!!!":
            break
        name = name[2:] if name.startswith("./") else name.lstrip("/")
        e = {"name": name, "mode": mode, "size": size, "rmaj": rmaj, "rmin": rmin}
        if name in want:
            e["data"] = data
        out.append(e)
    return out


# ------------------------------------------------------------------ QEMU
def run_until(cmd, marker, timeout, log_path=None, stop_after_marker=2.0):
    """Run cmd (a list), watching its output for marker. Returns (found, seconds_to_marker, output)."""
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    buf, found, at, at_abs = b"", False, None, None
    try:
        while True:
            now = time.time()
            if now - t0 > timeout or (found and now - at_abs > stop_after_marker):
                break
            r, _, _ = select.select([proc.stdout], [], [], 0.2)
            if r:
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                buf += chunk
                if not found and marker.encode() in buf:
                    found, at, at_abs = True, time.time() - t0, time.time()
            elif proc.poll() is not None:
                break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    out = buf.decode(errors="replace")
    if log_path:
        with open(log_path, "w") as f:
            f.write(out)
    return found, at, out


# ------------------------------------------------------------------ BitBake
def builddir():
    b = os.environ.get("BUILDDIR")
    if not b or not os.path.isdir(os.path.join(b, "conf")):
        die("source your build environment first (. <setup>/build/init-build-env, or oe-init-build-env on Scarthgap)")
    return b


def need(tool):
    if not shutil.which(tool):
        die(f"{tool} isn't on PATH; source your build environment first")


def getvar(var, recipe=None, default=None):
    """A variable's expanded value from bitbake-getvar (global, or for one recipe), or default on failure."""
    need("bitbake-getvar")
    cmd = ["bitbake-getvar", "--value", "-q", var] + (["-r", recipe] if recipe else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return default
    if out.returncode != 0:
        return default
    lines = [ln for ln in out.stdout.splitlines() if not ln.startswith(("NOTE:", "WARNING:", "Loading cache", "Loaded "))]
    return lines[-1].strip() if lines else ""


def bitbake(args, timeout=None):
    """Run bitbake with args; returns (returncode, combined output)."""
    need("bitbake")
    p = subprocess.run(["bitbake"] + args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def recipe_name_from_taskstring(ts):
    """'virtual:native:/path/zlib_1.3.1.bb:do_compile' -> ('zlib-native', 'do_compile')."""
    fn, _, task = ts.rpartition(":")
    prefix = ""
    while fn.startswith(("virtual:", "mc:")):
        head, fn = fn.split(":", 1)
        if head == "virtual":
            kind, fn = fn.split(":", 1)
            prefix = kind
        else:  # mc:<name>:
            _, fn = fn.split(":", 1)
    base = os.path.basename(fn)
    pn = re.sub(r"\.bb$", "", base).split("_")[0]
    if prefix == "native":
        pn += "-native"
    elif prefix == "nativesdk":
        pn = "nativesdk-" + pn
    elif prefix:
        pn = f"{prefix}-{pn}"
    return pn, task


TASK_RE = re.compile(r"NOTE: Running (setscene task|task|noexec task) \d+ of \d+ \((.+)\)\s*$")


def parse_console_log(path):
    """Executed, restored (setscene) and noexec tasks from a BitBake console log, as 'pn:task' strings."""
    run, scene, noexec = [], [], []
    with open(path, errors="replace") as f:
        for line in f:
            m = TASK_RE.search(line)
            if not m:
                continue
            pn, task = recipe_name_from_taskstring(m.group(2))
            key = f"{pn}:{task}"
            if m.group(1) == "task":
                run.append(key)
            elif m.group(1) == "setscene task":
                scene.append(f"{pn}:{task[:-len('_setscene')] if task.endswith('_setscene') else task}")
            else:
                noexec.append(key)
    return {"run": run, "setscene": scene, "noexec": noexec}


def console_logs(machine=None):
    """BitBake console logs for this build, oldest first."""
    tmp = getvar("TMPDIR")
    if not tmp:
        die("couldn't read TMPDIR with bitbake-getvar")
    machine = machine or getvar("MACHINE")
    logs = sorted(p for p in glob.glob(os.path.join(tmp, "log", "cooker", machine, "*.log"))
                  if not os.path.islink(p))
    return logs


def test_results(image, log_dir=None):
    """Latest testimage results for an image: dict test -> status, or None."""
    log_dir = log_dir or getvar("LOG_DIR")
    path = os.path.join(log_dir or "", "oeqa", "testresults.json")
    try:
        data = json.load(open(path))
    except (OSError, ValueError):
        return None
    runs = [(v["configuration"].get("STARTTIME", ""), v) for v in data.values()
            if v.get("configuration", {}).get("IMAGE_BASENAME") == image]
    if not runs:
        return None
    latest = max(runs, key=lambda kv: kv[0])[1]
    return {name: r.get("status") for name, r in latest.get("result", {}).items()}
