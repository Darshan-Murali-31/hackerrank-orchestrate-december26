from __future__ import annotations

import csv
import glob
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from models import (
    AbTestArm,
    Ad,
    AdLimit,
    CaseScope,
    DeliveryReport,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


def _to_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


class DatasetStore:
    """Loads CSVs, campaign briefs, and SQLite tables from dataset/."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs: dict[str, str] = self._load_briefs()
        self.case_scopes: list[CaseScope] = self._load_table("case_scopes", CaseScope)
        self.ads: dict[str, Ad] = {a.ad_id: a for a in self._load_table("ads", Ad)}
        self.ad_limits: list[AdLimit] = self._load_table("ad_limits", AdLimit)
        self.deliveries: list[DeliveryReport] = self._load_table("delivery_report", DeliveryReport)
        self.outcome_reports: list[OutcomeReport] = self._load_table("outcome_reports", OutcomeReport)
        self.secondary_reports: list[SecondaryReport] = self._load_table("secondary_reports", SecondaryReport)
        self.ab_tests: list[AbTestArm] = self._load_table("ab_tests", AbTestArm)
        self.video_segments: list[VideoSegmentMetric] = self._load_table("video_segment_metrics", VideoSegmentMetric)

    def _load_briefs(self) -> dict[str, str]:
        briefs: dict[str, str] = {}
        for path in glob.glob(str(self.dataset_dir / "campaign_briefs" / "*.md")):
            text = Path(path).read_text(encoding="utf-8")
            m = re.search(r"campaign_\d+", text)
            if m:
                briefs[m.group(0)] = text
        return briefs

    def _load_table(self, db_and_table: str, model_cls: type[Any]) -> list[Any]:
        db_path = self.dataset_dir / f"{db_and_table}.sqlite"
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(f'SELECT * FROM "{db_and_table}"').fetchall()
        conn.close()
        return [model_cls(**dict(r)) for r in rows]

    @staticmethod
    def load_requests(csv_path: str | Path) -> list[MarketingRequest]:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            requests: list[MarketingRequest] = []
            for row in reader:
                requests.append(
                    MarketingRequest(
                        case_id=row["case_id"],
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=row["as_of"],
                        decision_deadline=row["decision_deadline"],
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"],  # type: ignore[arg-type]
                        success_event=row["success_event"],
                        outcome_value_usd=_to_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_to_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                    )
                )
            return requests
