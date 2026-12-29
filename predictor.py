"""Prediction service for the OLAX-8 Flask page and JSON API."""

from datetime import date as Date, timedelta
from pathlib import Path
from math import isfinite, expm1
from train import load_bundle, predict_sale

MAX_HORIZON_DAYS = 730
MAX_KILOS = 100_000


class Predictor:
    def __init__(self, path=None):
        default = Path(__file__).resolve().parent / "olax_outputs_improved/models/model.joblib"
        path = Path(path) if path else default
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python train.py first.")
        self.bundle = load_bundle(path)
        self.cutoff = self.bundle["cutoff"].date()
        self.version = self.bundle["version"]
        self.label = f"{self.bundle['name']} · {self.version}"
        # OLAX-8 stores a snapshot, without the raw workbook.
        table, _ = self.bundle["state"]
        self.estates = sorted(table["estate"].astype(str).unique().tolist())
        self.grades = sorted(table["tea grade"].astype(str).unique().tolist())
        self.counts = {}
        for estate, grade, count in table[
            ["estate", "tea grade", "Prior_Count"]
        ].itertuples(index=False, name=None):
            self.counts[estate, grade] = round(expm1(count))
        self.first_day = (self.cutoff + timedelta(days=1)).isoformat()

    def options(self):
        return dict(
            estates=self.estates,
            grades=self.grades,
            history_ends=self.cutoff.isoformat(),
            model=self.label,
            version=self.version,
            min_date=self.first_day,
        )

    @staticmethod
    def _match(value, choices, field):
        text = value.strip() if isinstance(value, str) else ""
        if text in choices:
            return text
        matches = [item for item in choices if item.casefold() == text.casefold()]
        if len(matches) != 1:
            raise ValueError(f"Select a valid {field} from the list.")
        return matches[0]

    def predict(self, date, estate, grade, kilos):
        try:
            day = Date.fromisoformat(date)
        except (TypeError, ValueError):
            raise ValueError("Enter a sale date in YYYY-MM-DD format.") from None
        gap = (day - self.cutoff).days
        if not 1 <= gap <= MAX_HORIZON_DAYS:
            raise ValueError(
                f"Choose a date from {self.first_day} to {self.cutoff+timedelta(days=MAX_HORIZON_DAYS)}."
            )
        estate = self._match(estate, self.estates, "estate")
        grade = self._match(grade, self.grades, "grade")
        count = self.counts.get((estate, grade))
        if count is None:
            raise ValueError("No past sale for this combination. Choose another grade.")
        try:
            if isinstance(kilos, bool):
                raise ValueError
            kilos = float(kilos)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("Enter a numeric quantity in kilograms.") from None
        if not isfinite(kilos) or not 0 < kilos <= MAX_KILOS:
            raise ValueError(f"Enter more than zero and at most {MAX_KILOS:,} kg.")
        r = predict_sale(self.bundle, day.isoformat(), estate, grade, kilos)
        if count < 10:
            r["warnings"].append(
                f"Only {count} earlier sale dates for this estate and grade."
            )
        if gap > 30:
            r["warnings"].append(
                f"History ends {self.cutoff}. Longer forecasts may be less reliable."
            )
        review = grade in self.bundle["high_value_grades"]
        return dict(
            r,
            model=self.label,
            expected_kilos=kilos,
            history_ends=self.cutoff.isoformat(),
            predicted_price_per_kg=r["price"],
            estimated_proceeds=r["proceeds"],
            expert_review=review,
            review=review,
        )
