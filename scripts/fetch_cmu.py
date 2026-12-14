"""Download the few CMU Graphics Lab Motion Capture Database files the demo uses.

Source: http://mocap.cs.cmu.edu (official). Terms, as stated on the site: "This data is free for
use in research projects. You may include this data in commercially-sold products, but you may not
resell this data directly, even in converted form." The site asks for this acknowledgement:
"The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with
funding from NSF EIA-0196217." The site also asks not to crawl it, so this script fetches only the
listed files, one at a time, and skips files already present.

The files are not part of this repository. Usage::

    python scripts/fetch_cmu.py            # into data/cmu/
    python scripts/fetch_cmu.py --dest somewhere
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request

BASE = "http://mocap.cs.cmu.edu/subjects"

#: (subject, trial, description on the site)
CLIPS = [
    ("35", "01", "walk"),
    ("35", "17", "run/jog"),
    ("02", "01", "walk"),
    ("02", "05", "punch/strike"),
    ("02", "07", "swordplay"),
    ("09", "01", "run"),
]


def fetch(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"have {dest}")
        return
    print(f"get  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "motion-polish-demo-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    tmp = dest + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, dest)
    time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(__file__), "..", "data", "cmu"))
    a = ap.parse_args(argv)
    os.makedirs(a.dest, exist_ok=True)
    for subj in sorted({s for s, _, _ in CLIPS}):
        fetch(f"{BASE}/{subj}/{subj}.asf", os.path.join(a.dest, f"{subj}.asf"))
    for subj, trial, _ in CLIPS:
        fetch(f"{BASE}/{subj}/{subj}_{trial}.amc", os.path.join(a.dest, f"{subj}_{trial}.amc"))
    print("done. Terms: free for research; may be included in commercial products; do not resell the data, "
          "even converted. See http://mocap.cs.cmu.edu")
    return 0


if __name__ == "__main__":
    sys.exit(main())
