from typing import Literal

import h3
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .dispute_locker import canonical


class FrictionToken(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )
    v: Literal["1.0"]
    cell: str
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    cls: Literal[
        "animal_present",
        "animal_intrusion",
        "crater_pothole_evasion",
        "pedestrian_dart_out",
        "sudden_cut_in",
    ]
    g: float = Field(le=0)
    ts5m: int = Field(ge=0, multiple_of=300)
    def_: Literal[True] = Field(alias="def")

    @model_validator(mode="after")
    def validate_cell(self):
        if self.cell != h3.latlng_to_cell(self.lat, self.lng, 9):
            raise ValueError("Cell does not match coordinates")
        return self

    @classmethod
    def make(cls, point, cause, g, now):
        lat, lng = (round(v, 4) for v in point)
        return cls.model_validate(
            {
                "v": "1.0",
                "cell": h3.latlng_to_cell(lat, lng, 9),
                "lat": lat,
                "lng": lng,
                "cls": cause,
                "g": -round(abs(g), 2),
                "def": True,
                "ts5m": int(now) // 300 * 300,
            }
        )

    def wire(self):
        raw = canonical(self.model_dump(by_alias=True))
        if len(raw) > 500:
            raise ValueError("Token exceeds 500 bytes")
        return raw
