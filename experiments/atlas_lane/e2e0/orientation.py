"""Cluster a query's raw isolated-vector neighbourhood before text readout."""
from collections import Counter

import numpy as np


NEIGHBOURS = 64
REGIONS = 3


def regions(rows, vectors, metadata):
    """Deterministic spherical clustering, seeded from the best-ranked row."""
    if not len(rows):
        return []
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    centers = [vectors[0]]
    while len(centers) < min(REGIONS, len(rows)):
        coverage = (vectors @ np.asarray(centers).T).max(axis=1)
        farthest = int(coverage.argmin())
        if coverage[farthest] >= 1 - 1e-6:
            break
        centers.append(vectors[farthest])
    for _ in range(8):
        labels = (vectors @ np.asarray(centers).T).argmax(axis=1)
        for i in range(len(centers)):
            subset = vectors[labels == i]
            if len(subset):
                center = subset.mean(axis=0)
                centers[i] = center / max(float(np.linalg.norm(center)), 1e-12)
    labels = (vectors @ np.asarray(centers).T).argmax(axis=1)
    result = []
    for i in range(len(centers)):
        members = rows[labels == i]
        if not len(members):
            continue
        documents = {}
        for row in members:
            item = metadata(int(row))
            documents.setdefault(item["id"], dict(item, row=int(row)))
        representatives = list(documents.values())[:2]
        result.append({
            "units": len(members), "documents": len(documents),
            "types": dict(Counter(item["type"] for item in documents.values())),
            "dates": sorted({item["date"] for item in documents.values() if item["date"]}),
            "statuses": dict(Counter(item["status"] or "unspecified" for item in documents.values())),
            "representatives": representatives,
            "best_rank": int(np.flatnonzero(labels == i)[0]) + 1,
        })
    return sorted(result, key=lambda region: region["best_rank"])


def describe(region, label, *, title_cap, examples, concise):
    dates = region["dates"]
    dates = dates if len(dates) < 2 else [min(dates), max(dates)]
    if concise:
        kinds = "/".join(sorted(region["types"])[:3])
        statuses = "/".join(sorted(region["statuses"])[:3])
        date = "–".join(dict.fromkeys(value[:10] for value in dates)) or "undated"
        item = region["representatives"][0]
        return (f"{label}: {region['units']} units/{region['documents']} docs, {kinds}, {date}, "
                f"{statuses}. {item['title'][:title_cap]} [{item['pointer']}]")
    kinds = ", ".join(f"{key} {count}" for key, count in sorted(region["types"].items()))
    statuses = ", ".join(f"{key} {count}" for key, count in sorted(region["statuses"].items()))
    items = []
    for item in region["representatives"][:examples]:
        date = item["date"] or "undated"
        status = item["status"] or "status unspecified"
        items.append(f"{item['title'][:title_cap]} ({item['type']}, {date}, {status}, {item['pointer']})")
    return (f"{label} | {region['units']} units / {region['documents']} docs | {kinds} | "
            f"{', '.join(dates) or 'undated'} | {statuses}. " + "; ".join(items))
