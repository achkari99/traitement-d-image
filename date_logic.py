from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional


@dataclass
class ClassificationResult:
    status: str
    days_to_expiry: int
    message: str


def classify_expiry(expiry_date: date, today: Optional[date] = None) -> ClassificationResult:
    if today is None:
        today = date.today()

    delta_days = (expiry_date - today).days

    if delta_days > 3:
        return ClassificationResult(
            status="VALIDE",
            days_to_expiry=delta_days,
            message="Product is valid (more than 3 days before expiry).",
        )

    if 0 <= delta_days <= 3:
        return ClassificationResult(
            status="ALERTE_GASPILLAGE",
            days_to_expiry=delta_days,
            message="Product is close to expiry (consume soon).",
        )

    return ClassificationResult(
        status="PERIME_ANOMALIE",
        days_to_expiry=delta_days,
        message="Product is expired (date passed).",
    )


def boundary_date(today: Optional[date] = None) -> date:
    if today is None:
        today = date.today()
    return today + timedelta(days=3)
