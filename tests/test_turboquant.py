"""TurboQuant correctness on synthetic unit vectors: it compresses, preserves
inner products, and keeps neighbours that match the full-precision flat index.
Reports TurboQuant vs PQ side by side at their respective bit budgets."""
import numpy as np

from mmrag.index.flat import FlatIndex
from mmrag.index.pq import PQIndex
from mmrag.index.turboquant import TurboQuantIndex


def unit(n, d, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, d)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def recall_at_k(approx_ids, true_ids, k):
    return np.mean([len(set(a[:k]) & set(t[:k])) / k
                    for a, t in zip(approx_ids, true_ids)])


def main():
    d, n, q, k = 256, 4000, 200, 10
    db = unit(n, d, 0)
    queries = unit(q, d, 1)             # held-out queries, real ANN test
    ids = [f"c{i}" for i in range(n)]

    flat = FlatIndex(d); flat.build(db, ids)
    fid, _ = flat.search(queries, k)    # ground-truth neighbours

    turbo = TurboQuantIndex(d, bits=4); turbo.build(db, ids)
    tid, tsc = turbo.search(queries, k)

    pq = PQIndex(d, m=32, nbits=8); pq.build(db, ids)
    pid, _ = pq.search(queries, k)

    r_turbo = recall_at_k(tid, fid, k)
    r_pq = recall_at_k(pid, fid, k)

    # inner-product fidelity: TurboQuant score vs true IP for the top hit
    true_ip = (queries * db[[ids.index(tid[i, 0]) for i in range(q)]]).sum(1)
    ip_err = float(np.mean(np.abs(true_ip - tsc[:, 0])))

    flat_b, turbo_b, pq_b = flat.size_bytes(), turbo.size_bytes(), pq.size_bytes()
    print(f"flat   : {flat_b//n} B/vec  (1x)")
    print(f"turbo4 : {turbo_b//n} B/vec  ({flat_b/turbo_b:.0f}x)   recall@{k} vs flat = {r_turbo:.3f}")
    print(f"pq     : {pq_b//n} B/vec  ({flat_b/pq_b:.0f}x)   recall@{k} vs flat = {r_pq:.3f}")
    print(f"turbo inner-product abs error (top hit): {ip_err:.4f}")

    assert turbo_b < flat_b, "turbo must be smaller than full precision"
    assert r_turbo >= 0.4, f"turbo recall too low: {r_turbo}"
    assert ip_err < 0.05, f"turbo IP error too high: {ip_err}"
    print("turboquant: compresses + preserves IP + keeps neighbours OK")


if __name__ == "__main__":
    main()
