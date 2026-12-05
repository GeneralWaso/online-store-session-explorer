from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ValidMonth = Literal["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ValidVisitorType = Literal["Returning_Visitor", "New_Visitor", "Other"]


class SessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Live mid-session behavioral counters & dwell times
    Administrative: int = Field(ge=0, le=100, description="Account/admin pages viewed")
    Administrative_Duration: float = Field(ge=0.0, le=86400.0, description="Seconds on admin pages")
    Informational: int = Field(ge=0, le=100, description="FAQ/policy/info pages viewed")
    Informational_Duration: float = Field(ge=0.0, le=86400.0, description="Seconds on info pages")
    ProductRelated: int = Field(ge=0, le=1000, description="Product/catalog pages viewed")
    ProductRelated_Duration: float = Field(ge=0.0, le=86400.0, description="Seconds on product pages")

    # Session-start calendar & HTTP header context (exact PRODUCTION_INPUT_COLUMNS order)
    SpecialDay: float = Field(default=0.0, ge=0.0, le=1.0, description="Holiday proximity [0.0, 1.0]")
    Month: ValidMonth = Field(default="Nov")
    OperatingSystems: int = Field(default=2, ge=1, le=20)
    Browser: int = Field(default=2, ge=1, le=20)
    Region: int = Field(default=1, ge=1, le=20)
    TrafficType: int = Field(default=2, ge=1, le=30)
    VisitorType: ValidVisitorType = Field(default="Returning_Visitor")
    Weekend: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_clickstream_consistency(self) -> "SessionInput":
        pairs = [
            ("Administrative", self.Administrative, "Administrative_Duration", self.Administrative_Duration),
            ("Informational", self.Informational, "Informational_Duration", self.Informational_Duration),
            ("ProductRelated", self.ProductRelated, "ProductRelated_Duration", self.ProductRelated_Duration),
        ]
        for count_name, count_val, dur_name, dur_val in pairs:
            if count_val == 0 and dur_val > 0:
                raise ValueError(f"{dur_name} must be 0 when {count_name} is 0.")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session: SessionInput
    threshold: float = Field(default=0.22, gt=0.0, lt=1.0)


class DriverItem(BaseModel):
    feature: str
    value: Any
    direction: Literal["up", "down"]
    prob_impact: float
    log_odds_impact: float
    description: str


class CounterfactualHint(BaseModel):
    flipped: bool
    feature: str | None = None
    current_value: Any | None = None
    target_value: Any | None = None
    delta: float | None = None
    new_prob: float | None = None
    message: str


class PredictResponse(BaseModel):
    purchase_likelihood: float
    predicted_purchase: bool
    threshold_used: float
    risk_band: Literal["Low", "Medium", "High"]
    top_drivers: list[DriverItem]
    counterfactual_hint: CounterfactualHint
    latency_ms: float