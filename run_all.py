"""One-command reproduction of the final leaderboard submission (v16) from the raw Kaggle zip.

    python run_all.py              # build everything -> submission_latest.csv  (== v16)
    python run_all.py --cv         # also run the session-held-out validation (~1 h on a GPU)
    python run_all.py --live       # also validate and train the live / on-device models
    python run_all.py --force      # redo steps even if their outputs already exist

Each step is a separate script so it can be re-run on its own; settings live as defaults
inside the scripts (see README.md), nothing needs to be passed on the command line.
"""
import os
import subprocess
import sys
import time
import zipfile

ZIP = "vr-calibration-free-emg-challenge-pieeg.zip"
PY = sys.executable
FORCE = "--force" in sys.argv


def step(name, cmd, outputs=(), env=None):
    if outputs and not FORCE and all(os.path.exists(o) for o in outputs):
        print(f"[skip] {name} (outputs exist)")
        return
    print(f"[run ] {name}: {' '.join(cmd)}", flush=True)
    t = time.time()
    e = dict(os.environ, **(env or {}))
    r = subprocess.run(cmd, env=e)
    if r.returncode:
        sys.exit(f"step '{name}' failed with exit code {r.returncode}")
    print(f"[done] {name} in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    if not os.path.exists("data/train") or FORCE:
        print("[run ] unzip competition data -> data/")
        with zipfile.ZipFile(ZIP) as z:
            z.extractall("data")
    os.makedirs("cache", exist_ok=True)
    step("convert xlsx -> pickle", [PY, "pipeline/convert.py"], ["cache/test/test_5.pkl"])
    step("detect 50/60 Hz recording groups", [PY, "pipeline/groups.py"], ["cache/groups.json"])
    step("window features", [PY, "pipeline/features.py"], ["cache/feat_train.pkl", "cache/feat_test.pkl"])
    step("network input arrays", [PY, "pipeline/cnn.py", "prep"], ["cache/raw_train.npz", "cache/raw_test.npz"])
    step("Riemannian features", [PY, "pipeline/riemann.py"], ["cache/rm_train.pkl", "cache/rm_test.pkl"])
    step("camera finger-curl targets", [PY, "pipeline/curls.py"], ["cache/curl_train.npy"])
    if "--cv" in sys.argv:
        step("CV deep CNN", [PY, "pipeline/cnn.py", "cv"], env={"ARCH": "deep"})
        step("CV CovNet", [PY, "pipeline/cnn.py", "cv"], env={"ARCH": "cov"})
        step("CV full pipeline", [PY, "pipeline/final.py", "cv"])
    step("train deep CNN on all data", [PY, "pipeline/cnn.py", "test"], ["cache/cnn_test.npy"], {"ARCH": "deep"})
    step("train CovNet on all data", [PY, "pipeline/cnn.py", "test"], ["cache/cnn3_test.npy"], {"ARCH": "cov"})
    step("final pipeline -> submission", [PY, "pipeline/final.py", "submit"])
    if "--live" in sys.argv:
        step("live-mode validation", [PY, "pipeline/live.py", "cv"])
        step("train live models", [PY, "pipeline/live.py", "train"], ["models/live_meta.json"])
    print("\nWrote submission_latest.csv (v16 recipe: prototype EM, per-group blend, regularised LightGBM) and "
          "submission_latest_argmax.csv (the same blend without the prototype step)")
