import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useWebSocket } from "../hooks/useWebSocket";
import { Heading } from "./Controls";
import { ReceiptCheck } from "./Stage2Fairness";
import { api, errorMessage } from "../api";
import type { CityState, Routes } from "../types/fairness";

function Corridor({ routes }: { routes: Routes }) {
  const el = useRef<HTMLDivElement>(null),
    map = useRef<L.Map | null>(null),
    fitted = useRef(false);
  const [offline, setOffline] = useState(!navigator.onLine);
  useEffect(() => {
    const m = L.map(el.current!, { renderer: L.svg() });
    map.current = m;
    let blocked = false;
    const tiles = L.tileLayer(
      "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      { attribution: "© OpenStreetMap contributors", maxZoom: 19 },
    );
    tiles
      .on("tileerror", () => setOffline(true))
      .on("tileload", () => {
        if (!blocked) setOffline(false);
      })
      .addTo(m);
    fetch("https://a.basemaps.cartocdn.com/dark_all/0/0/0.png", {
      mode: "no-cors",
    }).catch(() => {
      blocked = true;
      setOffline(true);
    });
    return () => {
      m.remove();
      map.current = null;
      fitted.current = false;
    };
  }, []);
  useEffect(() => {
    const m = map.current!;
    const layer = L.layerGroup().addTo(m);
    const fast = routes.fastest_route,
      zen = routes.zen_route;
    L.polyline(fast.polyline, {
      color: "#f59e0b",
      weight: 7,
      opacity: 0.85,
    }).addTo(layer);
    L.polyline(zen.polyline, {
      color: "#22c55e",
      weight: 4,
      dashArray: "8 4",
    }).addTo(layer);
    for (const [i, name] of [
      [0, "IIT Bombay"],
      [fast.polyline.length - 1, "BKC"],
    ] as const) {
      L.circleMarker(fast.polyline[i], { radius: 4, color: "#f4f5f7" })
        .bindTooltip(name, { permanent: true })
        .addTo(layer);
    }
    routes.markers.forEach((pin) => {
      const text = document.createElement("span");
      text.textContent =
        pin.id + " · " + pin.label + " · " + pin.location_source;
      L.circleMarker([pin.lat, pin.lng], {
        radius: 7,
        color: pin.kind === "PET" ? "#ef4444" : "#f59e0b",
        fillOpacity: 0.85,
      })
        .bindTooltip(text)
        .addTo(layer);
    });
    if (!fitted.current) {
      m.fitBounds(routes.bounds, { padding: [25, 25] });
      fitted.current = true;
    }
    return () => {
      m.removeLayer(layer);
    };
  }, [routes]);
  return (
    <>
      <div ref={el} className="citymap" aria-label="Mumbai corridor map" />
      {offline && (
        <small className="digest">Offline map · bundled road geometry</small>
      )}
    </>
  );
}

export function Tier3ZenMap() {
  const { data, connection } = useWebSocket<CityState>("/ws/tier3?v=2");
  const [error, setError] = useState("");
  async function reset() {
    if (
      !window.confirm(
        "Clear the demo ledger, tokens and junction hotspots? Locked clips stay on disk.",
      )
    )
      return;
    try {
      await api("/api/tier3/reset_demo", {});
      setError("");
    } catch (e) {
      setError(errorMessage(e));
    }
  }
  return (
    <>
      <Heading
        title="Zen map & PHYD"
        subtitle="IIT Bombay Powai to Bandra Kurla Complex"
        connection={connection}
        actions={<button onClick={reset}>Reset demo</button>}
      />
      {error && <p role="alert">{error}</p>}
      {data?.routes ? (
        <>
          <section className="split lower">
            <article>
              <h2>
                Proactive blackspot map{" "}
                <small>{data.routes.markers.length} active markers</small>
              </h2>
              <Corridor routes={data.routes} />
            </article>
            <article>
              <h2>Route comparison</h2>
              <div className="route-pair">
                {(
                  [
                    ["Fastest route", data.routes.fastest_route, false],
                    ["SAHAJ Zen route", data.routes.zen_route, true],
                  ] as const
                ).map(([name, r, isZen]) => (
                  <div
                    className={"evidence route-col" + (isZen ? " route-zen" : "")}
                    key={name}
                  >
                    <h3 className={isZen ? "green" : "orange"}>{name}</h3>
                    <strong className="eta">{r.eta_min.toFixed(1)} min</strong>
                    <div className="stress-meter">
                      <div className="stress-head">
                        <span>Stress</span>
                        <b className={isZen ? "green" : r.stress_score >= 20 ? "orange" : ""}>
                          {r.stress_score} / 100
                        </b>
                      </div>
                      <div className="stress-track">
                        <i
                          className={isZen ? "bar-zen" : "bar-fast"}
                          style={{ width: Math.min(100, r.stress_score) + "%" }}
                        />
                      </div>
                    </div>
                    <p className="route-hazards">
                      Hazards hit{" "}
                      <b>{r.hazards.join(", ") || "none"}</b>
                    </p>
                    <small className="route-path">{r.nodes.join(" → ")}</small>
                  </div>
                ))}
              </div>
              <p className="route-takeaway">
                Zen adds <b>{data.routes.eta_delta_min.toFixed(1)} min</b> · Avoids{" "}
                <b className={data.routes.avoided_hazards.length ? "green" : ""}>
                  {data.routes.avoided_hazards.join(", ") ||
                    "no additional hazards"}
                </b>
              </p>
            </article>
          </section>
          <article className="lower">
            <h2>
              PHYD reward ledger{" "}
              <small>IRDAI PHYD demo · simulated pricing</small>
            </h2>
            <div className="sectionfoot">
              Defensive skill <b>{data.skill_score} / 100</b> · Estimated
              discount tier {data.discount_tier}
            </div>
            {data.phyd_ledger.length ? (
              [...data.phyd_ledger].reverse().map((row, idx) => (
                <div key={`${row.event_id}-${idx}`} className="evidence ledger-row">
                  <h3>
                    {row.badge}
                    <small>
                      {row.delta >= 0 ? "+" : ""}
                      {row.delta} points
                    </small>
                  </h3>
                  <p>{row.note}</p>
                  <small>{row.inference_mode}</small>
                  <code className="digest">{row.receipt_sha256}</code>
                  <ReceiptCheck
                    id={row.event_id}
                    receipt={row.receipt_sha256}
                  />
                </div>
              ))
            ) : (
              <p className="empty">
                A reviewed brake event creates the first receipt-linked entry.
              </p>
            )}
          </article>
        </>
      ) : (
        <p className="empty">Waiting for the Tier 3 snapshot.</p>
      )}
    </>
  );
}
