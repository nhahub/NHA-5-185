"""
Darra AI -- UCI (Taiwan) monthly-tracking model: 30-day and 90-day risk.

Ported from `Taiwan_full_pipeline_2.ipynb` (sections 6-15). Same as-of features,
same targets, same tuned XGBoost settings, calibration (Platt instead of isotonic, see README) and
threshold rule. Changes vs the notebook are marked "CHANGE" and explained in
the README (monotone constraints so scenarios move in the sensible direction).

Month index used everywhere: 1 = Apr (oldest) ... 6 = Sep (latest).
Raw UCI columns use the reverse suffix: PAY_1 / BILL_AMT1 / PAY_AMT1 = Sep.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

W = 3
MONTH_NAME = {1: "Apr", 2: "May", 3: "Jun", 4: "Jul", 5: "Aug", 6: "Sep"}
MONTH_NAME_AR = {1: "أبريل", 2: "مايو", 3: "يونيو", 4: "يوليو", 5: "أغسطس", 6: "سبتمبر"}
STATIC_COLS = ["LIMIT_BAL", "AGE", "SEX", "EDUCATION", "MARRIAGE"]   # raw columns kept in the data, see CAT_COLS
# CHANGE (fairness): SEX, EDUCATION and MARRIAGE are NOT model inputs any more. A financial-risk score must not
# change with a person's sex or marital status, and the website never asked for them (it sent fixed defaults).
# Cost on the test set is in notebooks/01 (section "Fairness").
CAT_COLS: list = []
DEMOGRAPHIC_COLS = ["SEX", "EDUCATION", "MARRIAGE"]          # used only by the comparison variants in train_uci.py

# CHANGE: `pay_status_now` (a code that is not ordered: -2, -1, 0, 1..8) is split into
# `delay_now` (months late now, ordered) + two flags, so a monotone constraint can be set.
FEAT_COLS = [
    "delay_now", "is_no_consumption_now", "is_paid_duly_now",
    "n_late_months", "max_delay", "delay_trend", "consecutive_late_to_now",
    "latest_utilization", "avg_utilization", "bill_trend_over_limit",
    "avg_pay_ratio", "min_pay_ratio", "latest_pay_ratio", "n_low_pay_months",
    "n_zero_payment_months", "cash_gap_latest",
]
# CHANGE: `bill_volatility_over_limit` was removed. A bill that DROPS also counts as "volatile", so the advice
# "spend less on the card" raised the risk (85.1% -> 86.5% for a real test client). Removing it costs no accuracy.
# CHANGE: the credit-limit AMOUNT is not a feature (every other feature is a ratio), so the model works in any
# currency with no conversion. Cost: test AUC 30-day 0.839 -> 0.835, 90-day 0.763 -> 0.756 (notebooks/01).
NUM_COLS = ["AGE"] + FEAT_COLS

# +1 = can only raise risk, -1 = can only lower risk, 0 = free
MONOTONE = {
    "LIMIT_BAL": -1, "delay_now": +1, "n_late_months": +1, "max_delay": +1,
    "consecutive_late_to_now": +1, "delay_trend": +1, "latest_utilization": +1, "avg_utilization": +1,
    "avg_pay_ratio": -1, "min_pay_ratio": -1, "latest_pay_ratio": -1,
    "n_low_pay_months": +1, "n_zero_payment_months": +1, "cash_gap_latest": +1,
    # direction priors that the raw UCI correlations get backwards (see README):
    "is_paid_duly_now": -1,            # paying the bill in full must never raise risk
    "bill_trend_over_limit": +1,       # a bill that keeps growing must never lower risk
}

FEATURE_LABELS = {
    "LIMIT_BAL": ("Credit limit", "الحد الائتماني"),
    "AGE": ("Age", "العمر"),
    "delay_now": ("Months late now", "شهور التأخير الحالية"),
    "is_no_consumption_now": ("Card not used this month", "لم تُستخدم البطاقة هذا الشهر"),
    "is_paid_duly_now": ("Paid in full this month", "سداد كامل هذا الشهر"),
    "n_late_months": ("Late months (last 3)", "أشهر التأخير (آخر 3)"),
    "max_delay": ("Longest delay", "أطول تأخير"),
    "delay_trend": ("Lateness trend", "اتجاه التأخير"),
    "consecutive_late_to_now": ("Consecutive late months", "أشهر تأخير متتالية"),
    "latest_utilization": ("Card utilization now", "استخدام البطاقة الآن"),
    "avg_utilization": ("Average utilization", "متوسط الاستخدام"),
    "bill_trend_over_limit": ("Bill trend", "اتجاه الفاتورة"),
    "bill_volatility_over_limit": ("Bill volatility", "تذبذب الفاتورة"),
    "avg_pay_ratio": ("Share of bill paid (avg)", "نسبة السداد (متوسط)"),
    "min_pay_ratio": ("Share of bill paid (worst)", "نسبة السداد (الأسوأ)"),
    "latest_pay_ratio": ("Share of last bill paid", "نسبة سداد آخر فاتورة"),
    "n_low_pay_months": ("Months paying <10%", "أشهر سداد أقل من 10%"),
    "n_zero_payment_months": ("Months with no payment", "أشهر بدون سداد"),
    "cash_gap_latest": ("Unpaid part of last bill", "الجزء غير المسدد من الفاتورة"),
    "SEX": ("Sex", "النوع"), "EDUCATION": ("Education", "التعليم"), "MARRIAGE": ("Marital status", "الحالة الاجتماعية"),
}
FIXED_FEATURES = {"AGE", "n_late_months", "max_delay", "consecutive_late_to_now", "delay_trend"}


from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lo=0.005, hi=0.995):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanquantile(X, self.lo, axis=0), np.nanquantile(X, self.hi, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)




class LogitCalibrator:
    """Platt scaling on the model's log-odds: p = sigmoid(a * logit(raw) + b).
    Monotone (a > 0) and smooth -- unlike isotonic regression, small input changes are never
    flattened into a staircase, so what-if deltas stay visible. Same .predict() API as isotonic."""

    def fit(self, raw, y):
        from sklearn.linear_model import LogisticRegression
        z = self._z(raw).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
        self.a_, self.b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        assert self.a_ > 0, "calibrator must be increasing"
        return self

    @staticmethod
    def _z(raw):
        r = np.clip(np.asarray(raw, float), 1e-6, 1 - 1e-6)
        return np.log(r / (1 - r))

    def predict(self, raw):
        return 1 / (1 + np.exp(-(self.a_ * self._z(raw) + self.b_)))


# --------------------------------------------------------------------------- cleaning
def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Section 1 of the notebook: standard names, PAY_0 -> PAY_1, target -> DEFAULT."""
    d = df.copy()
    d.columns = (d.columns.str.strip().str.upper().str.replace(" ", "_")
                 .str.replace(r"[^A-Z0-9_]", "", regex=True))
    d = d.rename(columns={"PAY_0": "PAY_1"})
    tgt = [c for c in d.columns if "DEFAULT" in c]
    if tgt:
        d = d.rename(columns={tgt[0]: "DEFAULT"})
    return d.drop_duplicates().drop_duplicates(subset="ID").reset_index(drop=True)


def _merge_codes(s, undocumented):
    return s.map(lambda v: np.nan if pd.isna(v) else ("other" if v in undocumented else str(int(v))))


def _prep(df_clean):
    d = df_clean.copy()
    d["EDUCATION"] = _merge_codes(d["EDUCATION"], {0, 5, 6})
    d["MARRIAGE"] = _merge_codes(d["MARRIAGE"], {0})
    return d


def _slope(M):
    t = np.arange(M.shape[1]) - (M.shape[1] - 1) / 2
    return ((M - M.mean(1, keepdims=True)) * t).sum(1) / (t ** 2).sum()


def asof_features(d: pd.DataFrame, a: int, w: int = W) -> pd.DataFrame:
    """Features for every client AS OF month a, using ONLY months a-w+1 .. a (no future leak)."""
    assert w <= a <= 6
    P = d[[f"PAY_{k}" for k in range(6, 0, -1)]].values.astype(float)
    B = d[[f"BILL_AMT{k}" for k in range(6, 0, -1)]].values.astype(float)
    A = d[[f"PAY_AMT{k}" for k in range(6, 0, -1)]].values.astype(float)
    L = d["LIMIT_BAL"].values.astype(float)
    Pw, Bw, Aw = P[:, a - w:a], B[:, a - w:a], A[:, a - w:a]
    Dw = np.clip(Pw, 0, None)

    run = np.zeros(len(d)); alive = np.ones(len(d), bool)
    for j in range(w - 1, -1, -1):
        alive &= Pw[:, j] >= 1
        run += alive

    with np.errstate(divide="ignore", invalid="ignore"):
        RR = np.clip(np.where(Bw[:, :-1] > 0, Aw[:, 1:] / Bw[:, :-1], np.nan), 0, 1)

    f = pd.DataFrame({"ID": d["ID"].values if "ID" in d else np.arange(len(d)),
                      "asof_month": a, "asof_name": MONTH_NAME[a]})
    for c in STATIC_COLS:
        f[c] = d[c].values
    f["pay_status_now"] = Pw[:, -1]
    f["delay_now"] = Dw[:, -1]
    f["is_no_consumption_now"] = (Pw[:, -1] == -2).astype(float)
    f["is_paid_duly_now"] = (Pw[:, -1] == -1).astype(float)
    f["n_late_months"] = (Pw >= 1).sum(1)
    f["max_delay"] = Dw.max(1)
    f["delay_trend"] = _slope(Dw)
    f["consecutive_late_to_now"] = run
    f["latest_utilization"] = Bw[:, -1] / L
    f["avg_utilization"] = Bw.mean(1) / L
    f["bill_trend_over_limit"] = _slope(Bw) / L
    f["bill_volatility_over_limit"] = Bw.std(1) / L
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f["avg_pay_ratio"] = np.nanmean(RR, 1)
            f["min_pay_ratio"] = np.nanmin(RR, 1)
    f["latest_pay_ratio"] = RR[:, -1]
    f["n_low_pay_months"] = (RR < .1).sum(1)
    f["n_zero_payment_months"] = (Aw == 0).sum(1)
    f["cash_gap_latest"] = (Bw[:, -2] - Aw[:, -1]) / L
    return f


def build_panel(df_clean, w=W):
    d = _prep(df_clean)
    return pd.concat([asof_features(d, a, w) for a in range(w, 7)], ignore_index=True)


def add_targets(panel, df_clean):
    """Notebook step 2: target_30 (late next month) and target_90 (late in any of next 3)."""
    s = df_clean.set_index("ID")
    status = {m: s[f"PAY_{7 - m}"] for m in range(1, 7)}
    real = s["DEFAULT"].astype(int)
    p = panel.copy()
    p["target_30"] = np.nan
    p["target_90"] = np.nan
    for a in sorted(p["asof_month"].unique()):
        m = (p["asof_month"] == a).values
        ids = p.loc[m, "ID"]
        if a <= 5:
            p.loc[m, "target_30"] = (status[a + 1].reindex(ids).values >= 1).astype(float)
        else:
            p.loc[m, "target_30"] = real.reindex(ids).values.astype(float)
        if a + 3 <= 6:
            fut = np.column_stack([status[a + j].reindex(ids).values for j in (1, 2, 3)])
            p.loc[m, "target_90"] = (fut >= 1).any(axis=1).astype(float)
        elif a + 3 == 7:
            fut = np.column_stack([status[a + 1].reindex(ids).values >= 1,
                                   status[a + 2].reindex(ids).values >= 1,
                                   real.reindex(ids).values == 1])
            p.loc[m, "target_90"] = fut.any(axis=1).astype(float)
    return p


def trajectory_label(delay_by_month: np.ndarray) -> tuple[str, str, str]:
    """Notebook 2.8 'trajectory archetypes', computed on the client's months up to now."""
    D = np.clip(np.asarray(delay_by_month, float), 0, None)
    if D.max() == 0:
        return "never_late", "Never late", "لم يتأخر أبداً"
    t = np.arange(len(D)) - (len(D) - 1) / 2
    slope = ((D - D.mean()) * t).sum() / (t ** 2).sum()
    if slope > .15:
        return "deteriorating", "Deteriorating", "في تدهور"
    if slope < -.15:
        return "improving", "Improving", "في تحسن"
    return "late_flat", "Late, flat trend", "متأخر بثبات"


# --------------------------------------------------------------------------- scorer
def _norm_cat(v):
    if pd.isna(v):
        return "nan"
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


class UCIScorer:
    BAND_EDGES = (0.5, 1.0, 2.0)                    # multiples of the threshold
    BAND_NAMES = ("Low", "Moderate", "High", "Critical")

    def __init__(self, artifact_dir):
        with open(os.path.join(artifact_dir, "uci_meta.json")) as f:
            self.meta = json.load(f)
        self.num_cols, self.cat_cols = self.meta["num_cols"], self.meta["cat_cols"]
        self.window = self.meta["window_months"]
        self.h = {}
        import shap
        for hz, info in self.meta["horizons"].items():
            b = joblib.load(os.path.join(artifact_dir, f"uci_{hz}d.joblib"))
            b["threshold"] = info["threshold"]
            b["modes"] = info.get("modes", {"balanced": {"threshold": info["threshold"]}})
            b["valid_asof"] = info["valid_asof_months"]
            b["explainer"] = shap.TreeExplainer(b["model"])
            b["names"] = [n.split("__", 1)[-1] for n in b["pre"].get_feature_names_out()]
            self.h[hz] = b

    def features_from_raw(self, wide_df, asof_month):
        return asof_features(_prep(wide_df), asof_month, self.window)

    def _X(self, df):
        X = df[self.num_cols + self.cat_cols].copy()
        for c in self.cat_cols:
            X[c] = X[c].map(_norm_cat)
        return X

    def thr(self, hz, mode=None):
        m = self.h[str(hz)]["modes"]
        return float(m.get(mode or "balanced", m["balanced"])["threshold"])

    def band(self, p, thr):
        return str(np.array(self.BAND_NAMES)[np.digitize([p / thr], self.BAND_EDGES)][0])

    def proba(self, feats, horizon="30"):
        b = self.h[str(horizon)]
        raw = b["model"].predict_proba(b["pre"].transform(self._X(feats)))[:, 1]
        return b["calibrator"].predict(raw)

    def explain(self, feats_row, horizon="30", top_k=6):
        b = self.h[str(horizon)]
        Xt = b["pre"].transform(self._X(feats_row.iloc[[0]]))
        sv = b["explainer"].shap_values(Xt)[0]
        # group one-hot / missing-indicator columns back to their source feature (SHAP is additive)
        grouped = {}
        for name, v in zip(b["names"], sv):
            base = name.replace("missingindicator_", "")
            for c in self.cat_cols:
                if base.startswith(c + "_"):
                    base = c
            grouped[base] = grouped.get(base, 0.0) + float(v)
        order = sorted(grouped, key=lambda k: -abs(grouped[k]))[:top_k]
        out = []
        for k in order:
            en, ar = FEATURE_LABELS.get(k, (k, k))
            val = feats_row[k].iloc[0] if k in feats_row else None
            out.append({"feature": k, "label_en": en, "label_ar": ar,
                        "value": None if val is None or (isinstance(val, float) and np.isnan(val)) else (float(val) if not isinstance(val, str) else val),
                        "shap": round(grouped[k], 4), "fixed": k in FIXED_FEATURES})
        return out


# --------------------------------------------------------------------------- client input
MONTH_COLS = ("PAY_", "BILL_AMT", "PAY_AMT")


def wide_from_history(limit, age, history, sex=2, education=2, marriage=2, client_id=0):
    """
    history: list of up to 6 dicts, OLDEST first, each {"bill":..., "paid":..., "status":...}
      status follows the UCI code: -2 card not used, -1 paid in full, 0 paid minimum (revolving), k>=1 = k months late.
    Months are aligned so the LAST entry is month 6 (Sep). Missing older months are filled
    with the oldest provided month (only matters for the earliest as-of windows).
    """
    if not 3 <= len(history) <= 6:
        raise ValueError("history must have between 3 and 6 months (oldest first)")
    h = list(history)
    while len(h) < 6:
        h.insert(0, dict(h[0]))
    row = {"ID": client_id, "LIMIT_BAL": float(limit), "AGE": float(age),
           "SEX": int(sex), "EDUCATION": int(education), "MARRIAGE": int(marriage)}
    for m, mo in enumerate(h, start=1):
        k = 7 - m
        row[f"PAY_{k}"] = int(mo.get("status", 0))
        row[f"BILL_AMT{k}"] = float(mo.get("bill", 0))
        row[f"PAY_AMT{k}"] = float(mo.get("paid", 0))
    return pd.DataFrame([row]), len(history)


def history_from_wide(row: pd.Series):
    return [{"month": m, "name": MONTH_NAME[m],
             "status": int(row[f"PAY_{7 - m}"]), "bill": float(row[f"BILL_AMT{7 - m}"]),
             "paid": float(row[f"PAY_AMT{7 - m}"])} for m in range(1, 7)]


# --------------------------------------------------------------------------- scenarios
def _c(prefix, m):
    return f"{prefix}{7 - m}"


def sc_pay_ratio(r, a, ratio=1.0):
    prev_bill = max(float(r[_c("BILL_AMT", a - 1)].iloc[0]), 0.0)
    r[_c("PAY_AMT", a)] = ratio * prev_bill
    status = float(r[_c("PAY_", a)].iloc[0])
    if ratio >= 1:                       # paying the whole previous bill clears the delay
        r[_c("PAY_", a)] = -1


def sc_miss_payment(r, a):
    r[_c("PAY_AMT", a)] = 0.0
    status = float(r[_c("PAY_", a)].iloc[0])
    r[_c("PAY_", a)] = min(status + 1, 8) if status >= 1 else 1


def sc_cut_bill(r, a, pct=0.3):
    r[_c("BILL_AMT", a)] = float(r[_c("BILL_AMT", a)].iloc[0]) * (1 - pct)


def sc_raise_limit(r, a, factor=1.5):
    r["LIMIT_BAL"] = float(r["LIMIT_BAL"].iloc[0]) * factor


def sc_shock(r, a, amount=15000.0):
    """A sudden expense charged to the card this month (bill goes up, payment unchanged)."""
    r[_c("BILL_AMT", a)] = float(r[_c("BILL_AMT", a)].iloc[0]) + amount


SCENARIOS = {
    "pay_full": (sc_pay_ratio, {"ratio": 1.0}, "Pay previous bill in full", "سداد الفاتورة السابقة كاملة"),
    "pay_half": (sc_pay_ratio, {"ratio": 0.5}, "Pay 50% of previous bill", "سداد 50% من الفاتورة"),
    "pay_min": (sc_pay_ratio, {"ratio": 0.1}, "Pay only 10% (minimum)", "سداد 10% فقط (الحد الأدنى)"),
    "miss": (sc_miss_payment, {}, "Miss this month's payment", "عدم السداد هذا الشهر"),
    "cut_bill": (sc_cut_bill, {"pct": 0.3}, "Cut latest bill by 30%", "خفض الفاتورة 30%"),
    "raise_limit": (sc_raise_limit, {"factor": 1.5}, "Raise credit limit +50%", "رفع الحد الائتماني 50%"),
    "shock": (sc_shock, {"amount": 15000.0}, "Emergency expense 15,000 on card", "طوارئ 15,000 على البطاقة"),
}


@dataclass
class UCIEngine:
    scorer: UCIScorer

    def _apply(self, wide, a, fn, kw):
        r = wide.iloc[[0]].reset_index(drop=True).copy()
        before = r.copy()
        fn(r, a, **kw)
        for m in range(a + 1, 7):                 # no-future-edit rule from the notebook
            for p in MONTH_COLS:
                assert r[_c(p, m)].iloc[0] == before[_c(p, m)].iloc[0]
        return r

    def score(self, wide, a=6, top_k=6, mode=None):
        f = self.scorer.features_from_raw(wide, a)
        out = {}
        for hz, b in self.scorer.h.items():
            p = float(self.scorer.proba(f, hz)[0])
            t = self.scorer.thr(hz, mode)
            out[hz] = {"horizon_days": int(hz), "probability": p, "threshold": t,
                       "flag": int(p >= t), "band": self.scorer.band(p, t),
                       "validated_window": a in b["valid_asof"],
                       "drivers": self.scorer.explain(f, hz, top_k)}
        return out

    def tracking(self, wide, first_month=W):
        """Risk as of each month (Jun..Sep) using only the history up to that month."""
        rows = []
        for a in range(first_month, 7):
            f = self.scorer.features_from_raw(wide, a)
            rows.append({"asof_month": a, "name": MONTH_NAME[a], "name_ar": MONTH_NAME_AR[a],
                         **{f"p{hz}": float(self.scorer.proba(f, hz)[0]) for hz in self.scorer.h}})
        delays = [float(wide[f"PAY_{7 - m}"].iloc[0]) for m in range(1, 7)]
        key, en, ar = trajectory_label(delays[-4:])
        return {"points": rows, "trajectory": {"key": key, "en": en, "ar": ar}}

    def scenarios(self, wide, a=6, shock_amount=15000.0):
        names = list(SCENARIOS)
        rows = [wide.iloc[[0]].reset_index(drop=True)]
        for k in names:
            fn, kw, _, _ = SCENARIOS[k]
            kw = dict(kw, amount=shock_amount) if k == "shock" else kw
            rows.append(self._apply(wide, a, fn, kw))
        f = self.scorer.features_from_raw(pd.concat(rows, ignore_index=True), a)
        res = {hz: self.scorer.proba(f, hz) for hz in self.scorer.h}
        out = []
        for i, k in enumerate(names, start=1):
            _, _, en, ar = SCENARIOS[k]
            if k == "shock":
                en, ar = f"Emergency expense {shock_amount:,.0f} on card", f"طوارئ {shock_amount:,.0f} على البطاقة"
            out.append({"key": k, "label_en": en, "label_ar": ar,
                        **{f"p{hz}": float(res[hz][i]) for hz in res},
                        **{f"d{hz}": float(res[hz][i] - res[hz][0]) for hz in res}})
        return out

    MIN_EFFECT = 0.01                            # an action that lowers the risk by less than 1 point is not shown

    def recommend(self, wide, a=6, horizon="30", mode=None, budget=None):
        """Smallest realistic change per lever that brings the risk under the threshold.

        budget: the most money the person can put toward the card this month on top of what they already paid
        (savings + spare income). CHANGE: payment advice never asks for more than that; levers that do not lower
        the risk by at least MIN_EFFECT are dropped instead of being shown with no effect."""
        thr = self.scorer.thr(horizon, mode)
        target = thr * 0.95                      # aim 5% below the threshold, not just under it
        base_p = float(self.scorer.proba(self.scorer.features_from_raw(wide, a), horizon)[0])
        prev_bill = max(float(wide[_c("BILL_AMT", a - 1)].iloc[0]), 0.0)
        bill_now = float(wide[_c("BILL_AMT", a)].iloc[0])
        paid_now = max(float(wide[_c("PAY_AMT", a)].iloc[0]), 0.0)
        pay_grid = [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]
        if budget is not None and prev_bill > 0:
            pay_grid = [g for g in pay_grid if g * prev_bill <= paid_now + budget + 1e-6]
        levers = [
            ("pay_more", "Pay more of last bill", "سداد المزيد من الفاتورة السابقة",
             pay_grid, lambda r, g: sc_pay_ratio(r, a, g),
             lambda g: (f"pay {g:.0%} of last bill = {g * prev_bill:,.0f}", f"سدد {g:.0%} من الفاتورة = {g * prev_bill:,.0f}"), 1.0),
            ("cut_spend", "Cut this month's spending", "خفض إنفاق هذا الشهر",
             [.1, .2, .3, .4, .5, .6], lambda r, g: sc_cut_bill(r, a, g),
             lambda g: (f"-{g:.0%} (≈ {g * bill_now:,.0f})", f"-{g:.0%} (≈ {g * bill_now:,.0f})"), 1.2),
            ("raise_limit", "Ask for a higher limit", "طلب رفع الحد الائتماني",
             [1.25, 1.5, 1.75, 2.0], lambda r, g: sc_raise_limit(r, a, g),
             lambda g: (f"+{g - 1:.0%}", f"+{g - 1:.0%}"), 1.5),
        ]
        out = []
        for key, en, ar, grid, fn, desc, effort in levers:
            if not grid:
                continue
            rows = []
            for g in grid:
                r = wide.iloc[[0]].reset_index(drop=True).copy()
                fn(r, g)
                rows.append(r)
            ps = self.scorer.proba(self.scorer.features_from_raw(pd.concat(rows, ignore_index=True), a), horizon)
            i = next((j for j, p in enumerate(ps) if p < target), None)
            best_j = int(np.argmin(ps))
            item = {"key": key, "label_en": en, "label_ar": ar, "enough": i is not None}
            j = i if i is not None else len(grid) - 1      # not enough: show the strongest option tried
            d_en, d_ar = desc(grid[j])
            item.update({"amount": grid[j], "desc_en": d_en, "desc_ar": d_ar,
                         "from": base_p, "to": float(ps[j]),
                         "effort": (j + 1) / len(grid) * effort if i is not None else 99})
            if base_p - item["to"] >= self.MIN_EFFECT:
                out.append(item)
        out.sort(key=lambda x: x["effort"])
        return {"base": base_p, "threshold": thr, "safe": base_p < thr, "actions": out,
                "budget": budget, "max_affordable_payment": (paid_now + budget) if budget is not None else None}
