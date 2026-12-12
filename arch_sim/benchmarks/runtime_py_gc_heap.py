#!/usr/bin/env python3
"""Real Managed Runtime / Tagged-Pointer GC Heap Workload (CPython 3).
Allocates a ~70 MB object graph of PyObjects (dicts, lists, small ints, interned strings,
class instances with cyclic refs) and runs object traversals, dict lookups, mutations, & gc.collect()."""
import gc
import random


class Node:
    __slots__ = ("nid", "tag", "attrs", "children", "parent", "score")

    def __init__(self, nid: int, tag: str):
        self.nid = nid
        self.tag = tag
        self.attrs = {"id": nid, "kind": tag, "ver": nid & 7, "active": True}
        self.children = []
        self.parent = None
        self.score = (nid * 0.013) % 100.0


def main():
    rng = random.Random(2026)
    tags = ["user", "session", "order", "event", "cache_entry", "metric", "span", "shard"]
    # Build ~120,000 live PyObjects + dicts + cyclic parent/child pointers (~75 MB CPython heap!)
    N = 120000
    nodes = [Node(i, tags[i & 7]) for i in range(N)]
    by_key = {}
    for i, nd in enumerate(nodes):
        if i > 0:
            p = nodes[(i * 7 + 3) % i]
            nd.parent = p
            p.children.append(nd)
        by_key[f"obj:{i:06d}:{nd.tag}"] = nd

    # ROI: pointer-chasing object graph traversals, dict lookups, attribute updates, & cyclic GC sweeps!
    acc = 0
    for step in range(400000):
        idx = (step * 104729) % N
        nd = nodes[idx]
        # Chase parent pointers + inspect dict attributes
        cur = nd
        for _ in range(5):
            acc += cur.attrs["ver"] + cur.nid
            if cur.parent is None:
                break
            cur = cur.parent
        # Mutate & occasionally re-allocate objects to trigger GC pressure
        if (step & 15) == 0:
            nd.attrs["ver"] = (nd.attrs["ver"] + 1) & 255
            nd.score += 0.5
        if (step & 63) == 0:
            k = f"obj:{idx:06d}:{nd.tag}"
            hit = by_key.get(k)
            if hit is not None:
                acc += len(hit.children)
        if step > 0 and step % 100000 == 0:
            gc.collect(1)
    print(f"PY_GC_HEAP_DONE nodes={len(nodes)} acc={acc}", flush=True)


if __name__ == "__main__":
    main()
