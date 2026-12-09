#!/usr/bin/env python3
"""Lab Y1 checker: reads the console logs BitBake keeps for your build, compares the tasks your latest build
ran with predictions.txt, and records the size of your first full build. Writes results.json.
Run it from a shell where the build environment is sourced."""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import yplab  # noqa: E402


def read_predictions(path):
    out = set()
    try:
        for line in open(path):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            pn, _, task = line.partition(":")
            if not task:
                continue
            task = task.strip()
            out.add(f"{pn.strip()}:{task if task.startswith('do_') else 'do_' + task}")
    except OSError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", default="predictions.txt")
    ap.add_argument("--image", default="core-image-minimal")
    ap.add_argument("--show", action="store_true", help="only print the tasks the latest build ran, then stop")
    a = ap.parse_args()
    yplab.builddir()
    machine = yplab.getvar("MACHINE")
    logs = yplab.console_logs(machine)
    if a.show:
        if not logs:
            yplab.die("no BitBake console logs yet")
        for t in sorted(set(yplab.parse_console_log(logs[-1])["run"])):
            print(t)
        return
    r = yplab.Results("Y1")
    print(f"Machine {machine}: {len(logs)} console logs")
    r.check("two_or_more_builds_logged", len(logs) >= 2, "build the image, clean busybox's shared state, then build again")
    parsed = [(p, yplab.parse_console_log(p)) for p in logs]
    if parsed:
        first_path, first = max(parsed, key=lambda pl: len(pl[1]["run"]))
        r.metric("first_build_tasks", len(first["run"]), "tasks run in your largest build")
        r.metric("first_build_setscene", len(first["setscene"]), "tasks restored in it")
        r.details["first_build_log"] = first_path
        last_path, last = parsed[-1]
        actual = set(last["run"])
        r.details["latest_log"] = last_path
        r.metric("latest_build_tasks", len(actual), "tasks run in your latest build")
        r.metric("latest_build_setscene", len(last["setscene"]), "tasks restored in it")
        pred = read_predictions(a.predictions)
        r.check("predictions_written", len(pred) > 0, f"no predictions in {a.predictions}")
        r.check("latest_build_ran_tasks", len(actual) > 0, "your latest build ran nothing: did you clean busybox's shared state first?")
        if pred or actual:
            hit = len(pred & actual)
            prec = hit / len(pred) if pred else 0.0
            rec = hit / len(actual) if actual else 0.0
            f1 = 2 * hit / (len(pred) + len(actual)) if (pred or actual) else 0.0
            r.metric("prediction_precision", round(prec, 3))
            r.metric("prediction_recall", round(rec, 3))
            r.metric("prediction_f1", round(f1, 3))
            r.details["ran_but_not_predicted"] = sorted(actual - pred)
            r.details["predicted_but_not_run"] = sorted(pred - actual)
            for label, items in (("ran but not predicted", actual - pred), ("predicted but didn't run", pred - actual)):
                if items:
                    print(f"  {label}: {', '.join(sorted(items)[:12])}{' …' if len(items) > 12 else ''}")
    deploy = yplab.getvar("DEPLOY_DIR_IMAGE") or ""
    images = glob.glob(os.path.join(deploy, f"{a.image}-{machine}*.ext4")) + glob.glob(os.path.join(deploy, f"{a.image}-{machine}*.wic*"))
    r.check("image_built", bool(images), f"no {a.image} image for {machine} in {deploy}")
    r.write()


if __name__ == "__main__":
    main()
