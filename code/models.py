from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CaseScope(BaseModel):
    scope_id: str
    case_id: str | None = None
    country: str
    region: str
    audience: str
    platform: str
    channel: str
    device: str
    os: str
    language: str | None = None
    age_band: str
    eligible: int | None = None
    max_spend_usd: float | None = None


class Ad(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str | None = None
    ad_source: str
    brand: str


class AdLimit(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class DeliveryReport(BaseModel):
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int
    video_starts: int | None = None
    spend_usd: float
    ad_id: str


class OutcomeReport(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class SecondaryReport(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int
    window_days: int
    reported_on: str
    settles_on: str | None = None


class PrimaryMetric(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetric(BaseModel):
    name: str
    value: float | None
    unit: str = "percent"
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: str
    limit: float
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricRecord(BaseModel):
    ad_variant_id: str
    scope: dict[str, str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class AllocationRecord(BaseModel):
    ad_variant_id: str
    scope: dict[str, str]
    allocation_usd: float | int


class CaseCalculationResult(BaseModel):
    case_id: str
    allocations: list[AllocationRecord]
    unallocated_budget_usd: float | int
    decision_metrics: list[DecisionMetricRecord]
    evidence_refs: list[dict[str, str]] = []
    notes: list[str] = []


class AbTestArm(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentMetric(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    reported_on: str
