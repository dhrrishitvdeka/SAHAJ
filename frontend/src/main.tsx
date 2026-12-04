import { useState } from "react";
import { createRoot } from "react-dom/client";
import { Stage1GazeGate } from "./components/Stage1GazeGate";
import { Stage3IcccBev } from "./components/Stage3IcccBev";
import { Stage2Fairness } from "./components/Stage2Fairness";
import { Tier3ZenMap } from "./components/Tier3ZenMap";
import "./style.css";

import { StereoAlert } from "./audio/stereoAlert";

function App() {
  const [audio] = useState(() => new StereoAlert());
  const [stage, setStage] = useState(1);
  return (
    <>
      <header className="mast">
        <div className="brand">
          <svg viewBox="0 0 30 30" aria-hidden="true">
            <path
              d="M2 23 14 3h5L8 23zm11 0 7-12 8 12h-5l-3-5-3 5z"
              fill="currentColor"
            />
          </svg>
          SAHAJ
        </div>
        <span>Spatial attention &amp; hazard-aware joint vision</span>
      </header>
      <div className="shell">
        <nav aria-label="Vision engines">
          <span className="navtitle">Control room</span>
          {[
            ["01", "Driver attention"],
            ["02", "Causal fairness"],
            ["03", "Junction radar"],
            ["04", "Zen map & PHYD"],
          ].map(([id, label]) => (
            <button
              key={id}
              aria-current={stage === Number(id) ? "page" : undefined}
              onClick={() => setStage(Number(id))}
            >
              <i>{id}</i>
              {label}
            </button>
          ))}
        </nav>
        <main>
          {stage === 1 ? (
            <Stage1GazeGate audio={audio} />
          ) : stage === 2 ? (
            <Stage2Fairness />
          ) : stage === 3 ? (
            <Stage3IcccBev />
          ) : (
            <Tier3ZenMap />
          )}
        </main>
      </div>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
