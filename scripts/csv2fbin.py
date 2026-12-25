#!/usr/bin/python3.11
"""Convert a headerless float CSV (one vector per row) to bigann .fbin (int32 n, int32 d, float32 rows)."""
import sys, struct, time
import numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
t0 = time.time(); n = 0; d = None
with open(dst, 'wb') as f:
    f.write(struct.pack('<ii', 0, 0))
    for df in pd.read_csv(src, header=None, dtype=np.float32, chunksize=chunk, engine='c'):
        a = np.ascontiguousarray(df.to_numpy(dtype=np.float32))
        if d is None:
            d = a.shape[1]
        if a.shape[1] != d:
            raise SystemExit(f"row width changed: {a.shape[1]} != {d} at row {n}")
        if not np.isfinite(a).all():
            raise SystemExit(f"non-finite value in rows {n}:{n+a.shape[0]}")
        f.write(a.tobytes()); n += a.shape[0]
        print(f"{n} rows {time.time()-t0:.0f}s", flush=True)
    f.seek(0); f.write(struct.pack('<ii', n, d))
print(f"done n={n} d={d} {time.time()-t0:.0f}s", flush=True)
