#!/usr/bin/env python3
"""Large-Footprint Managed Runtime / Tagged-Pointer GC Heap Workload (~550 MB CPython heap!)."""
import gc


class Node:
    __slots__ = ("nid", "tag", "attrs", "children", "parent", "score")

    def __init__(self, nid: int, tag: str):
        self.nid = nid
        self.tag = tag
        self.attrs = {"id": nid, "kind": tag, "ver": nid & 7, "active": True, "shard": nid & 63}
        self.children = []
        self.parent = None
        self.score = (nid * 0.013) % 100.0


def main():
    tags = ["user", "session", "order", "event", "cache_entry", "metric", "span", "shard"]
    # ~600,000 live PyObjects + dicts + cyclic parent/child pointers (~550 MB CPython heap!)
    N = 600000
    nodes = [Node(i, tags[i & 7]) for i in range(N)]
    by_key = {}
    for i, nd in enumerate(nodes):
        if i > 0:
            p = nodes[(i * 7 + 3) % i]
            nd.parent = p
            p.children.append(nd)
        by_key[f"obj:{i:07d}:{nd.tag}"] = nd

    print(f"PY_GC_LARGE_READY nodes={N}", flush=True)
    acc = 0
    for step in range(4000000):
        idx = (step * 104729 + (step >> 5)) % N
        nd = nodes[idx]
        cur = nd
        for _ in range(6):
            acc += cur.attrs["ver"] + cur.nid
            if cur.parent is None:
                break
            cur = cur.parent
        # Heavy mutation + object churn (33% writes!)
        if (step % 3) == 0:
            nd.attrs["ver"] = (nd.attrs["ver"] + 1) & 255
            nd.attrs["shard"] = (nd.attrs["shard"] + 3) & 63
            nd.score += 0.5
        if (step & 15) == 0:
            k = f"obj:{idx:07d}:{nd.tag}"
            hit = by_key.get(k)
            if hit is not None:
                acc += len(hit.children)
        if (step & 63) == 0:
            # Allocate & replace a transient dict/object to trigger real generational GC churn!
            nd.attrs = {"id": nd.nid, "kind": nd.tag, "ver": (step & 255), "active": True, "shard": (step & 63)}
        if step > 0 and step % 250000 == 0:
            gc.collect(1)
    print(f"PY_GC_LARGE_DONE nodes={len(nodes)} acc={acc}", flush=True)


if __name__ == "__main__":
    main()
