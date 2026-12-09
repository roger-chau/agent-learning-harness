#!/usr/bin/env python3
"""Lab Y6 checker: the kas configuration (from gw.json, written by make dump), the fresh build's console log and how
much of it was restored from shared state, and optionally the producer build's buildstats. Writes results.json.
Needs no build environment."""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402

SHA = re.compile(r"^[0-9a-f]{40}$")


def longest_tasks(buildstats, n=5):
    """[(seconds, recipe:task)] of the longest tasks in a buildstats directory."""
    out = []
    for path in glob.glob(os.path.join(buildstats, "*", "do_*")):
        try:
            for line in open(path):
                if line.startswith("Elapsed time:"):
                    secs = float(line.split()[2])
                    out.append((secs, "%s:%s" % (os.path.basename(os.path.dirname(path)), os.path.basename(path))))
                    break
        except (OSError, ValueError, IndexError):
            pass
    return sorted(out, reverse=True)[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kas", default="gw.json", help="kas dump --format json of gw.yml:fresh.yml")
    ap.add_argument("--fresh", required=True, help="the fresh build's build directory")
    ap.add_argument("--machine", default="qemuarm64")
    ap.add_argument("--buildstats", help="the producer build's tmp/buildstats/<date> directory")
    a = ap.parse_args()
    r = yplab.Results("Y6")

    print("kas")
    try:
        cfg = json.load(open(a.kas))
    except (OSError, ValueError):
        cfg = None
    r.check("kas_dump_found", cfg is not None, "no %s: run make dump" % a.kas)
    if cfg:
        repos = cfg.get("repos", {}) or {}
        unpinned = sorted(name for name, repo in repos.items()
                          if (repo or {}).get("url") and not SHA.match(str((repo or {}).get("commit", ""))))
        r.details["repos"] = {n: {k: v for k, v in (rp or {}).items() if k in ("url", "branch", "commit", "path")}
                              for n, rp in repos.items()}
        r.check("repos_pinned", bool(repos) and not unpinned, "not pinned to a commit: %s" % ", ".join(unpinned))
        r.check("machine_distro_target", all(cfg.get(k) for k in ("machine", "distro", "target")),
                "set machine, distro and target in the kas file")
        conf = "\n".join(str(v) for v in (cfg.get("local_conf_header") or {}).values())
        hashserve = re.search(r'^\s*BB_HASHSERVE\s*\??=\s*"([^"]*)"', conf, re.M)
        r.check("shared_hashserve", bool(hashserve) and hashserve.group(1) not in ("", "auto"),
                "BB_HASHSERVE should name your shared server, not auto")
        r.check("sstate_mirror", re.search(r'^\s*SSTATE_MIRRORS\s*\??=.*PATH', conf, re.M) is not None,
                "the fresh overlay should set SSTATE_MIRRORS")

    print("Fresh build")
    log = os.path.join(a.fresh, "tmp", "log", "cooker", a.machine, "console-latest.log")
    found = os.path.exists(log)
    r.check("fresh_log_found", found, "no %s" % log)
    if found:
        tasks = yplab.parse_console_log(log)
        text = open(log, errors="replace").read()
        ok = re.search(r"Tasks Summary: Attempted (\d+) tasks of which (\d+) didn't need to be rerun and all succeeded", text)
        r.check("fresh_build_succeeded", ok is not None, "the fresh build's log has no successful Tasks Summary")
        restored, ran = len(tasks["setscene"]), len(tasks["run"])
        r.metric("tasks_restored", restored, "setscene tasks")
        r.metric("tasks_run", ran, "tasks that ran")
        if restored + ran:
            r.metric("reuse_pct", round(100.0 * restored / (restored + ran), 1), "% restored from shared state")
        r.check("enough_reuse_to_measure", restored >= 100, "only %d tasks restored: was the mirror reachable?" % restored)
        r.details["ran"] = sorted(tasks["run"])[:200]
        for t in sorted(tasks["run"])[:15]:
            print("  ran: %s" % t)

    if a.buildstats:
        print("Producer build")
        top = longest_tasks(a.buildstats)
        r.details["longest_tasks"] = [{"task": t, "seconds": s} for s, t in top]
        if top:
            r.metric("longest_task_s", round(top[0][0], 1), "s, %s" % top[0][1])
        for s, t in top:
            print("  %8.1f s  %s" % (s, t))
    r.write()


if __name__ == "__main__":
    main()
