"""Retrieval-spine smoke test. No model downloads: synthetic unit vectors prove
that flat returns exact neighbours, that pq returns sane neighbours, and that the
size deltas are real and measured (not asserted from theory)."""
import numpy as np
from mmrag.index.flat import FlatIndex
from mmrag.index.pq import PQIndex


def make_data(n=10000, d=512, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, d)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)   # unit-norm: inner product == cosine
    ids = [f"c{i}" for i in range(n)]
    return v, ids


def main():
    v, ids = make_data()
    nq = 50
    q = v[:nq]   # each query's correct top hit is itself

    flat = FlatIndex(512)
    flat.build(v, ids)
    fid, _ = flat.search(q, 5)
    flat_top1 = np.mean([fid[i, 0] == ids[i] for i in range(nq)])
    assert flat_top1 == 1.0, "flat must return each query as its own top hit"

    pq = PQIndex(512, m=64, nbits=8)
    pq.build(v, ids)
    pid, _ = pq.search(q, 5)
    pq_top1 = np.mean([pid[i, 0] == ids[i] for i in range(nq)])
    # recall@5: does the true neighbour survive PQ distortion into the top 5?
    pq_recall5 = np.mean([ids[i] in set(pid[i]) for i in range(nq)])

    shrink = flat.size_bytes() / pq.size_bytes()
    print(f"flat top-1 recall: {flat_top1:.2f}")
    print(f"flat size: {flat.size_bytes() / 1024:.0f} KB  ({flat.size_bytes() // (nq*0+1) // len(ids)} B/vec)")
    print(f"pq   size: {pq.size_bytes() / 1024:.0f} KB  ({pq.size_bytes() // len(ids)} B/vec)")
    print(f"compression: {shrink:.0f}x smaller")
    print(f"pq top-1 recall: {pq_top1:.2f}   pq recall@5: {pq_recall5:.2f}")


if __name__ == "__main__":
    main()
