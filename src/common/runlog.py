"""Run logs: everything a step prints also goes to a log file next to its outputs.

    with tee_log(results_dir / "run.log"):
        ...            # print(...) and tracebacks reach the console AND the file

The file is opened in append mode with a header (time, command line), so reruns of a step stack up in the
same log instead of overwriting it. Works on a laptop, in a terminal and in a Colab cell.
"""
from __future__ import annotations

import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):          # some libraries (tqdm, transformers) ask
        return False

    def __getattr__(self, name):   # fileno, encoding... -> the console stream
        return getattr(self.streams[0], name)


@contextmanager
def tee_log(path: Path, header: str = ""):
    """Duplicate stdout and stderr into `path` (append) for the duration of the block."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", buffering=1) as fh:
        fh.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(sys.argv)}\n")
        if header:
            fh.write(header.rstrip() + "\n")
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out, fh), _Tee(err, fh)
        try:
            yield path
        except BaseException:
            fh.write(traceback.format_exc())
            raise
        finally:
            sys.stdout, sys.stderr = out, err
            fh.write(f"===== end {datetime.now():%H:%M:%S}\n")
