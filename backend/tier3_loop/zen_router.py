import json
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

# Demo clips carry no GPS. These explicit anchors are points on the bundled road geometry.
DEMO_BRAKE = (19.10659, 72.89048)
DEMO_JUNCTION = (19.1135, 72.9037)


class ZenRouter:
    def __init__(self):
        self.edges = json.loads(
            (
                Path(__file__).resolve().parents[2] / "data/configs/powai_roads.json"
            ).read_text()
        )["edges"]
        self.xy = [np.asarray(e["points"]) * [111195, 105050] for e in self.edges]

    def routes(self, snapshot):
        markers = []
        for row in snapshot["friction_tokens"]:
            tok = row.get("token")
            if tok:
                markers.append(
                    {
                        "id": f"F{row['id']}",
                        "kind": "friction",
                        "label": tok["cls"],
                        "lat": tok["lat"],
                        "lng": tok["lng"],
                        "location_source": row["location_source"],
                    }
                )
        groups = {}
        for h in snapshot["hotspots"]:
            if h["pet_sec"] < 1.5:
                groups.setdefault(h["junction"], []).append(h)
        for junction, rows in groups.items():
            h = rows[0]
            count = len(rows)
            verified = all(r.get("verified") for r in rows)
            if h["pet_sec"] >= 1.5:
                continue
            if h.get("lat") is not None and h.get("lng") is not None:
                point = (h["lat"], h["lng"])
                source = "junction calibration"
            elif h["junction"] == "junction_a":
                point = DEMO_JUNCTION
                source = "demo junction anchor"
            else:
                continue
            markers.append(
                {
                    "id": f"P{h['id']}",
                    "kind": "PET",
                    "label": f"{junction} ({count} "
                    + (
                        "verified conflicts)"
                        if verified
                        else "playback-s candidates · simulated)"
                    ),
                    "penalty": min(28, 16 + 4 * (count - 1)),
                    "lat": point[0],
                    "lng": point[1],
                    "location_source": source
                    if verified
                    else "simulated / demo-anchored",
                }
            )
        hits = []
        for xy in self.xy:
            a, d = xy[:-1], np.diff(xy, axis=0)
            nearby = []
            for m in markers:
                q = np.array([m["lat"] * 111195, m["lng"] * 105050]) - a
                u = np.clip(
                    (q * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-8), 0, 1
                )
                if np.linalg.norm(q - u[:, None] * d, axis=1).min() <= 100:
                    nearby.append(m)
            hits.append(nearby)
        stress = [
            e["stress"] + sum(h.get("penalty", 12) for h in group)
            for e, group in zip(self.edges, hits)
        ]

        def route(weight):
            queue = [(0.0, "IIT Main Gate", ())]
            seen = set()
            while queue:
                cost, node, path = heappop(queue)
                if node in seen:
                    continue
                seen.add(node)
                if node == "BKC":
                    break
                for i, e in enumerate(self.edges):
                    if e["a"] == node:
                        heappush(
                            queue,
                            (
                                cost + e["minutes"] + weight * stress[i],
                                e["b"],
                                (*path, i),
                            ),
                        )
            else:
                raise ValueError("No corridor to BKC")
            return {
                "eta_min": round(sum(self.edges[i]["minutes"] for i in path), 2),
                "stress_score": round(min(100, sum(stress[i] for i in path)), 1),
                "hazards": sorted({h["id"] for i in path for h in hits[i]}),
                "nodes": ["IIT Main Gate"] + [self.edges[i]["b"] for i in path],
                "polyline": [p for i in path for p in self.edges[i]["points"]],
            }

        fast, zen = route(0), route(0.8)
        all_points = np.array([p for e in self.edges for p in e["points"]])
        return {
            "fastest_route": fast,
            "zen_route": zen,
            "markers": markers,
            "bounds": [
                all_points.min(axis=0).tolist(),
                all_points.max(axis=0).tolist(),
            ],
            "eta_delta_min": round(zen["eta_min"] - fast["eta_min"], 2),
            "avoided_hazards": sorted(set(fast["hazards"]) - set(zen["hazards"])),
        }
