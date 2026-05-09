import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("STAN_BACKEND", "CMDSTANPY")

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional
from utils.common import cfg, logger, load_pkl, save_pkl


TURBOFAN_COLS = [
    "unit", "cycle",
    "os1", "os2", "os3",
    *[f"s{i}" for i in range(1, 22)]
]

# sensors that actually carry signal in CMAPSS
USEFUL_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]


@dataclass
class ForecastResult:
    current_rul: float
    risk: str          # low / medium / high / critical
    risk_score: float
    trend: str
    summary: str
    forecast_df: object  # pd.DataFrame


def _risk(rul):
    if rul < 10:   return "critical", min(1.0, 1 - rul / 30)
    if rul < 30:   return "high",     0.75
    if rul < 90:   return "medium",   0.45
    return "low", 0.15


def load_turbofan(data_dir: str, subset="FD001", max_rul=125) -> pd.DataFrame:
    train_path = Path(data_dir) / f"train_{subset}.txt"
    rul_path   = Path(data_dir) / f"RUL_{subset}.txt"

    df = pd.read_csv(train_path, sep=r"\s+", header=None, names=TURBOFAN_COLS)

    # compute RUL per unit
    max_cycles = df.groupby("unit")["cycle"].max()
    df["RUL"] = df.apply(lambda r: max_cycles[r["unit"]] - r["cycle"], axis=1)
    df["RUL"] = df["RUL"].clip(upper=max_rul)

    return df


def load_milling(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    logger.info(f"Milling columns: {list(df.columns)}")
    # mill.csv from NASA milling dataset typically has wear measurements
    wear_col = next((c for c in df.columns if "wear" in c.lower() or "vb" in c.lower()), df.columns[-1])
    df = df.rename(columns={wear_col: "wear"})
    df["RUL"] = df["wear"].max() - df["wear"]
    return df


def build_prophet_df(df: pd.DataFrame) -> pd.DataFrame:
    from datetime import datetime, timedelta
    # aggregate RUL over time — use mean RUL per cycle across all units
    if "cycle" in df.columns:
        agg = df.groupby("cycle")["RUL"].mean().reset_index()
        agg.columns = ["cycle", "y"]
    else:
        agg = df.reset_index()[["index", "RUL"]].rename(columns={"index": "cycle", "RUL": "y"})

    start = datetime.now() - timedelta(days=len(agg))
    agg["ds"] = pd.date_range(start=start, periods=len(agg), freq="D")
    return agg[["ds", "y"]].dropna()


class Forecaster:
    def __init__(self, config=None):
        self.config = config or cfg()
        self.model = None
        self._try_load()

    def _try_load(self):
        p = self.config["paths"]["prophet_model"]
        if Path(p).exists():
            try:
                self.model = load_pkl(p)
                logger.info("Prophet model loaded from cache")
            except Exception as e:
                logger.warning(f"Could not load cached model: {e}")

    def train_turbofan(self):
        fc = self.config["forecasting"]
        df = load_turbofan(self.config["paths"]["turbofan_dir"], subset=fc["turbofan_set"], max_rul=fc["max_rul"])
        prophet_df = build_prophet_df(df)
        self._fit(prophet_df)
        logger.info("Trained on NASA CMAPSS Turbofan")

    def train_milling(self):
        df = load_milling(self.config["paths"]["milling_csv"])
        prophet_df = build_prophet_df(df)
        self._fit(prophet_df)
        logger.info("Trained on NASA Milling dataset")

    def train_from_upload(self, df: pd.DataFrame):
        prophet_df = build_prophet_df(df)
        self._fit(prophet_df)

    def _fit(self, df: pd.DataFrame):
        from prophet import Prophet
        m = Prophet(
            changepoint_prior_scale=self.config["forecasting"]["changepoint_prior"],
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            uncertainty_samples=100,
        )
        m.fit(df)
        self.model = m
        save_pkl(m, self.config["paths"]["prophet_model"])

    def forecast(self, horizon=None) -> ForecastResult:
        if self.model is None:
            raise RuntimeError("No model — call train_turbofan() or train_milling() first")

        h = horizon or self.config["forecasting"]["forecast_horizon"]
        future = self.model.make_future_dataframe(periods=h)
        fdf = self.model.predict(future)

        rul = float(fdf["yhat"].iloc[-h])
        risk_label, risk_score = _risk(rul)

        tail = fdf["yhat"].tail(h)
        slope = tail.iloc[-1] - tail.iloc[0]
        trend = "improving" if slope > 2 else ("degrading" if slope < -2 else "stable")

        warn = " ⚠ Schedule maintenance." if risk_label in ("high", "critical") else ""
        summary = f"Est. RUL: {rul:.1f} cycles. Risk: {risk_label.upper()}. Trend: {trend}.{warn}"

        out_df = fdf[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(h).reset_index(drop=True)
        return ForecastResult(round(rul, 2), risk_label, round(risk_score, 3), trend, summary, out_df)

    def forecast_dict(self, horizon=None) -> dict:
        r = self.forecast(horizon)
        return {
            "current_rul": r.current_rul,
            "failure_risk": r.risk,
            "risk_score": r.risk_score,
            "trend": r.trend,
            "summary": r.summary,
            "table": r.forecast_df.to_dict(orient="records"),
        }

    @property
    def ready(self):
        return self.model is not None


if __name__ == "__main__":
    f = Forecaster()
    f.train_turbofan()
    print(f.forecast_dict())
