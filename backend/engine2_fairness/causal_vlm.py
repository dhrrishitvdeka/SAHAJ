import asyncio
import base64
import json
import os
from time import perf_counter
from typing import Literal

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Cause = Literal[
    "crater_pothole_evasion",
    "pedestrian_dart_out",
    "sudden_cut_in",
    "open_sightline_tailgating",
    "distracted_late_brake",
]


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    verdict: Literal["DEFENSIVE_EVASION", "AVOIDABLE_RISK"]
    root_cause: Cause
    driver_fault_score: float = Field(ge=0, le=1)
    defensive_skill_delta: int = Field(ge=-15, le=15)
    evidence_summary: str = Field(min_length=1, max_length=650)
    coaching_note: str = Field(min_length=1, max_length=400)
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def consistent(self):
        defensive = self.verdict == "DEFENSIVE_EVASION"
        if defensive != (
            self.root_cause
            in {"pedestrian_dart_out", "crater_pothole_evasion", "sudden_cut_in"}
        ):
            raise ValueError("Inconsistent verdict and cause")
        if defensive and (self.driver_fault_score or self.defensive_skill_delta < 0):
            raise ValueError("Defensive events carry zero fault")
        if not defensive and self.defensive_skill_delta > 0:
            raise ValueError("Coaching cannot award defensive credit")
        return self


class Verdict(Decision):
    inference_mode: Literal["LIVE_VLM", "OFFLINE_FALLBACK"]
    latency_ms: int = Field(ge=0)


def obstacle_fraction(jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if image is None:
        raise ValueError("Invalid contact sheet")
    ratios = []
    for panel in np.hsplit(image, 3):
        roi = panel[50:80, 35:93]
        mask = (roi < min(90, float(np.median(roi)) - 32)).astype("uint8")
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        ratios.append(float(max(stats[1:, cv2.CC_STAT_AREA], default=0)) / roi.size)
    return ratios


def fallback(jpeg, f):
    areas = obstacle_fraction(jpeg)
    patch = areas[-1] > 0.045 and areas[-1] > areas[0] + 0.035
    lateral = f["new_lateral_track_entered_corridor"]
    ttc = f["lead_vehicle_ttc_t_minus_2s"]
    gaze = f["gaze_on_road_pct_last_2s"]
    defensive = bool(lateral or patch) and (ttc is None or ttc > 1.5)
    if defensive:
        lat_cls = f.get("lateral_class")
        cause = (
            (
                "pedestrian_dart_out"
                if lat_cls == "person"
                else "sudden_cut_in"
            )
            if lateral
            else "crater_pothole_evasion"
        )
        evidence = (
            f"Detected {lat_cls or 'lateral'} intrusion into the forward corridor across T-2s / T-1s / T-0s."
            if lateral
            else "A growing dark road patch across T-2s / T-1s / T-0s is consistent with an obstacle."
        )
        coaching = "Leave clearance and recover speed gradually."
    else:
        cause = (
            "distracted_late_brake"
            if gaze is not None and gaze < 50
            else "open_sightline_tailgating"
        )
        evidence = (
            "Short lead TTC across T-2s / T-1s / T-0s supports earlier braking."
            if ttc is not None and ttc < 2
            else "The available observations across T-2s / T-1s / T-0s do not establish an external obstruction."
        )
        coaching = "Review the approach and allow extra following space."
    strong = (
        defensive or (ttc is not None and ttc < 2) or (gaze is not None and gaze < 50)
    )
    confidence = 0.80 if lateral else (0.65 if strong else 0.2)
    return Decision(
        verdict="DEFENSIVE_EVASION" if defensive else "AVOIDABLE_RISK",
        root_cause=cause,
        driver_fault_score=0.0 if defensive or not strong else 0.55,
        defensive_skill_delta=15 if defensive else -3 if strong else 0,
        evidence_summary=f"T-2s / T-1s / T-0s road-patch fractions: {areas[0]:.2f}, {areas[1]:.2f}, {areas[2]:.2f}. {evidence}",
        coaching_note=coaching,
        confidence=confidence,
    )


class CausalVLM:
    async def _live(self, jpeg, f, key, gemini):
        encoded = base64.b64encode(jpeg).decode()
        schema = Decision.model_json_schema()
        prompt = (
            "Assess this dashcam event from three time-stamped road panels and telemetry. Null means unknown. Give a tentative binary verdict. Reference all three panels. Defensive events require zero fault. Uncertain coaching must carry zero delta. Facts: "
            + json.dumps(f)
        )
        if gemini:
            model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            headers = {"x-goog-api-key": key}
            body = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": encoded,
                                }
                            },
                        ]
                    }
                ],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                },
            }
        else:
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": "Bearer " + key}
            body = {
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/jpeg;base64," + encoded
                                },
                            },
                        ],
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "decision",
                        "schema": schema,
                        "strict": True,
                    },
                },
            }
        async with httpx.AsyncClient(timeout=3.5) as client:
            res = await client.post(url, json=body, headers=headers)
            res.raise_for_status()
            data = res.json()
        raw = (
            data["candidates"][0]["content"]["parts"][-1]["text"]
            if gemini
            else data["choices"][0]["message"]["content"]
        )
        return Decision.model_validate_json(raw)

    def classify(self, jpeg, facts):
        start = perf_counter()
        gemini = os.getenv("GEMINI_API_KEY")
        key = gemini or os.getenv("OPENAI_API_KEY")
        decision = None
        if key:
            try:
                decision = asyncio.run(
                    asyncio.wait_for(self._live(jpeg, facts, key, bool(gemini)), 3.5)
                )
            except (
                TimeoutError,
                httpx.HTTPError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ):
                pass
        mode = "LIVE_VLM" if decision else "OFFLINE_FALLBACK"
        decision = decision or fallback(jpeg, facts)
        return Verdict(
            **decision.model_dump(),
            inference_mode=mode,
            latency_ms=round((perf_counter() - start) * 1000),
        )
