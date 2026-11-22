"""Convert the competition .xlsx files to pickle for fast loading."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

SRC = "data"
DST = "cache"


def convert(path):
    out = os.path.join(DST, os.path.basename(os.path.dirname(path)),
                       os.path.basename(path).replace(".xlsx", ".pkl"))
    if os.path.exists(out):
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df = pd.read_excel(path, engine="openpyxl")
    df.to_pickle(out)
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(f"{SRC}/train/*.xlsx") + glob.glob(f"{SRC}/test/*.xlsx"))
    with ProcessPoolExecutor() as ex:
        for out in ex.map(convert, files):
            print("done", out, flush=True)
