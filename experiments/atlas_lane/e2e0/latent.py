"""Numerical serving state for the isolated Nomic atlas."""
from pathlib import Path
import json
import os
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np

def rank(scores, keys):
    if scores.shape != keys.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid score roster")
    return np.lexsort((keys, -scores))


class LatentBank:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as bank:
            self.rows = bank["rows"]
            self.late = bank["late"]
            self.keys = bank["keys"]
        if (self.rows.ndim != 2 or self.late.shape != self.rows.shape
                or self.keys.shape != (len(self.rows),)
                or not np.isfinite(self.rows).all() or not np.isfinite(self.late).all()):
            raise ValueError("Invalid persisted atlas")

    def isolated(self, query):
        if query.shape != self.rows.shape[1:] or not np.isfinite(query).all():
            raise ValueError("Invalid query vector")
        return rank(self.rows @ query, self.keys)

    def orders(self, query):
        isolated = self.isolated(query)
        late = rank(self.late @ query, self.keys)
        fusion = 1 / (61 + isolated.argsort()) + 1 / (61 + late.argsort())
        return {"atlas": rank(fusion, self.keys), "atlas_dense": isolated, "late": late}


def restart():
    """A fresh interpreter with filesystem opens restricted to the numeric bank."""
    bank = Path(sys.argv[1]).resolve()
    request = json.load(sys.stdin)

    def audit(event, args):
        if event == "open":
            path, _, flags = args
            if Path(os.fsdecode(path)).resolve() != bank or flags & (os.O_WRONLY | os.O_RDWR):
                raise PermissionError("Restart permits only the numeric bank")
        if event.startswith(("socket.", "subprocess.")):
            raise PermissionError("Restart disallows network and child processes")

    # Preload NumPy's archive reader before installing the audit hook.
    import codecs
    import zipfile  # noqa: F401
    codecs.lookup('cp437')
    sys.addaudithook(audit)
    state = LatentBank(bank)
    result = state.orders(np.asarray(request["vector"], dtype=np.float32))
    print(json.dumps({k: v[:100].tolist() for k, v in result.items()}))


if __name__ == "__main__":
    restart()
