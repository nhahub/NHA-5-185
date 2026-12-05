"""
Darra AI -- GMSC (Give Me Some Credit) long-term structural risk (24 months).

Ported from `FullGivemesome.ipynb` Parts 3, 6-13: same `build_gmsc_features`, same
feature set, train-percentile clipping, XGBoost, isotonic calibration, threshold
at 80% recall, Low / Medium / High bands, rule-based savings coverage and the
multi-lever recommendation engine.

CHANGE vs notebook: monotone constraints (see MONOTONE) so that "what if" answers
always move in the sensible direction, and an income-scale adapter for EGP input.
"""
from __future__ import annotations

import os
from itertools import combinations, product

import joblib
import numpy as np
import pandas as pd

RAW_COLS = [
    "RevolvingUtilizationOfUnsecuredLines", "age", "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio",
    "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents",
]
# CHANGE: ratio-only feature set. Money amounts (log income, obligations, surplus) were dropped so the
# model works in ANY currency with no conversion: test AUC 0.8644 -> ~0.864 (see notebooks/02).
CONT_COLS = ["age", "derived_expense_ratio", "derived_utilization_capped"]
COUNT_COLS = ["dependents", "derived_late_count", "derived_late_severity"]
FLAG_COLS = ["income_missing_flag", "dependents_missing_flag", "derived_placeholder_code_flag",
             "derived_debt_ratio_outlier", "derived_overspend_flag", "derived_utilization_outlier_flag"]
NUMERIC_COLS = CONT_COLS + COUNT_COLS
FEATURE_COLS = NUMERIC_COLS + FLAG_COLS

MONOTONE = {
    "derived_log_income": -1, "derived_monthly_surplus": -1,
    "derived_obligations": +1, "derived_expense_ratio": +1, "derived_utilization_capped": +1,
    "dependents": +1, "derived_late_count": +1, "derived_late_severity": +1,
    "derived_placeholder_code_flag": +1, "derived_overspend_flag": +1, "derived_utilization_outlier_flag": +1,
}

GROUPS = {
    "late": ["derived_late_count", "derived_late_severity", "derived_placeholder_code_flag"],
    "utilization": ["derived_utilization_capped", "derived_utilization_outlier_flag"],
    "debt_ratio": ["derived_expense_ratio", "derived_debt_ratio_outlier", "derived_overspend_flag", "income_missing_flag"],
    "age": ["age"],
    "dependents": ["dependents", "dependents_missing_flag"],
}
GROUP_LABELS = {
    "late": ("Late payments", "تأخر السداد"), "utilization": ("Credit utilization", "استخدام الائتمان"),
    "debt_ratio": ("Debt + expenses vs income", "الأقساط والمصاريف مقابل الدخل"),
    "age": ("Age", "العمر"), "dependents": ("Dependents", "المعالون"),
}
FIXED_GROUPS = {"late", "age", "dependents"}

# --------------------------------------------------------------------------- features
def build_gmsc_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Identical to the notebook's build_gmsc_features, but takes a DataFrame."""
    df = df.copy()
    id_like = [c for c in df.columns if c.startswith("Unnamed") or c == ""]
    df = df.drop(columns=id_like)
    out = pd.DataFrame(index=df.index)
    out["income_missing_flag"] = df["MonthlyIncome"].isna().astype(int)
    out["income"] = df["MonthlyIncome"]
    valid_income = out["income"].notna() & (out["income"] > 0)
    debt_ratio_clean = df["DebtRatio"].where(valid_income)
    out["derived_debt_ratio_outlier"] = (df["DebtRatio"] > 5).astype(int)

    past_due = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]
    placeholder = pd.Series(False, index=df.index)
    pd_clean = pd.DataFrame(index=df.index)
    for col in past_due:
        is_ph = df[col].isin([96, 98])
        placeholder |= is_ph
        pd_clean[col] = df[col].where(~is_ph)
    out["derived_placeholder_code_flag"] = placeholder.astype(int)
    out["age"] = df["age"].replace(0, np.nan)
    out["dependents_missing_flag"] = df["NumberOfDependents"].isna().astype(int)
    out["dependents"] = df["NumberOfDependents"].fillna(0)
    out["derived_late_count"] = pd_clean.sum(axis=1, skipna=True)
    out["derived_late_severity"] = (pd_clean[past_due[0]].fillna(0) * 1 + pd_clean[past_due[1]].fillna(0) * 2
                                    + pd_clean[past_due[2]].fillna(0) * 3)
    oblig_mask = valid_income & (df["DebtRatio"] <= 5)
    out["derived_obligations"] = np.where(oblig_mask, df["DebtRatio"] * out["income"], np.nan)
    out["derived_expense_ratio"] = debt_ratio_clean
    out["derived_monthly_surplus"] = out["income"] - out["derived_obligations"]
    out["derived_overspend_flag"] = (debt_ratio_clean > 1).astype(int)
    util = df["RevolvingUtilizationOfUnsecuredLines"]
    out["derived_utilization_capped"] = util.clip(upper=1)
    out["derived_utilization_outlier_flag"] = (util > 1).astype(int)
    out["derived_log_income"] = np.log1p(out["income"].clip(lower=0))
    if "SeriousDlqin2yrs" in df:
        out["target"] = df["SeriousDlqin2yrs"]
    return out


def build_raw_customer(age, monthly_income, monthly_debt_payments, fixed_expenses=0.0, utilization=0.0,
                       late_30_59=0, late_60_89=0, late_90_plus=0, dependents=0, currency=None):
    """
    Friendly input -> raw GMSC columns (notebook Part 13).
    GMSC's data dictionary defines DebtRatio = (monthly debt payments + alimony + living costs) / income,
    so the household's fixed living costs (rent, food, school...) go INTO the ratio, together with debt.
    The model only sees ratios, so amounts can be in any currency (EGP, USD...) with no conversion.
    The extra "_" keys keep the user's own amounts for scenarios / recommendations.
    """
    if not 18 <= age <= 100:
        raise ValueError("Age must be between 18 and 100")
    if monthly_income <= 0:
        raise ValueError("Monthly income must be greater than 0")
    if monthly_debt_payments < 0 or fixed_expenses < 0:
        raise ValueError("Debt payments and expenses can't be negative")
    k = 1.0
    return {
        "RevolvingUtilizationOfUnsecuredLines": float(utilization), "age": float(age),
        "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
        "DebtRatio": (monthly_debt_payments + fixed_expenses) / monthly_income,
        "MonthlyIncome": monthly_income * k,
        "NumberOfOpenCreditLinesAndLoans": 0, "NumberOfTimes90DaysLate": late_90_plus,
        "NumberRealEstateLoansOrLines": 0, "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
        "NumberOfDependents": dependents,
        "_income": float(monthly_income), "_debt": float(monthly_debt_payments), "_fixed": float(fixed_expenses),
        "_k": k,
    }


def _rebuild(c, income=None, debt=None, fixed=None):
    """Same customer with new money amounts (in the user's currency)."""
    c = dict(c)
    inc = c["_income"] if income is None else income
    d = c["_debt"] if debt is None else max(0.0, debt)
    f = c["_fixed"] if fixed is None else max(0.0, fixed)
    c.update({"_income": inc, "_debt": d, "_fixed": f, "MonthlyIncome": inc * c["_k"], "DebtRatio": (d + f) / inc})
    return c


# --------------------------------------------------------------------------- spending more than income
# CHANGE: in the training data, people whose debt + living costs exceed their income are rare (3.5% of rows with an
# income) and noisy, so the model barely reacts above 100% (it stayed near 4% from 125% to 250%). Two guards:
#  1) a data-backed FLOOR: the risk shown is never below the default rate actually observed in the TRAINING split
#     for people with the same late-payment group whose ratio is above 1 (numbers computed in notebooks/02):
#        no late payments:  ratio 1.00-1.25 -> 6.5%   ratio > 1.25 -> 9.4%
#        any late payment:  ratio 1.00-1.25 -> 31.0%  ratio > 1.25 -> 31.2%
#     (above 2 the observed rate falls again because those records are mostly data errors, so the floor is kept flat)
#  2) the level is forced to "High" in darra/api.py: spending more than you earn is a cash-flow crisis by arithmetic,
#     whatever the model says (savings run out in savings / monthly gap months).
OVERSPEND_FLOOR = {False: ((1.25, 0.065), (float("inf"), 0.094)), True: ((1.25, 0.310), (float("inf"), 0.312))}


def overspend_floor(c):
    """Minimum risk for a user whose (debt + living costs) / income is above 1; 0 otherwise."""
    if "_income" not in c or c["_income"] <= 0:
        return 0.0
    ratio = (c["_debt"] + c["_fixed"]) / c["_income"]
    if ratio <= 1:
        return 0.0
    late = (c["NumberOfTime30-59DaysPastDueNotWorse"] + c["NumberOfTime60-89DaysPastDueNotWorse"]
            + c["NumberOfTimes90DaysLate"]) > 0
    for upper, rate in OVERSPEND_FLOOR[bool(late)]:
        if ratio <= upper:
            return rate
    return 0.0


def monthly_gap(c):
    """How much more than the income the person spends each month (0 if they don't)."""
    return max(0.0, c.get("_debt", 0) + c.get("_fixed", 0) - c.get("_income", 0))


# --------------------------------------------------------------------------- scorer
class GMSCScorer:
    def __init__(self, artifact_dir):
        art = joblib.load(os.path.join(artifact_dir, "gmsc_model.joblib"))
        self.pipe, self.cal = art["xgb_pipeline"], art["calibrator"]
        self.threshold = float(art["threshold"])               # default mode ("balanced")
        self.modes = art.get("modes", {"balanced": {"threshold": self.threshold}})
        self.medium_cut = self.medium_from()
        self.lower, self.upper = art["clip_lower"], art["clip_upper"]
        self.meta = art.get("meta", {})
        import shap
        self.pre, self.model = self.pipe.named_steps["pre"], self.pipe.named_steps["clf"]
        self.names = [n.split("__", 1)[-1] for n in self.pre.get_feature_names_out()]
        self.explainer = shap.TreeExplainer(self.model)

    def prepare(self, customers):
        df = pd.DataFrame([{k: c[k] for k in RAW_COLS} for c in customers]).astype(float)
        X = build_gmsc_features_df(df)[FEATURE_COLS].copy()
        # User input is trusted: in training, DebtRatio > 5 marked a data-entry error. For a real person it is
        # a real, extreme burden, so the error flag is switched off (the ratio itself is clipped below).
        X.loc[(df["DebtRatio"] > 5).values, "derived_debt_ratio_outlier"] = 0
        X[NUMERIC_COLS] = X[NUMERIC_COLS].clip(lower=self.lower, upper=self.upper, axis=1)
        return X

    # Neighbourhood averaging: trees are step functions, so in sparse regions a 15-25% change can land
    # on the same step and show "0.0". We report the mean risk over +-10% of the debt ratio and of the
    # card utilization (5 x 5 grid). An average of monotone functions stays monotone; test AUC is unchanged
    # (see README). smooth=False gives the raw single-point model output.
    JITTER = (0.90, 0.95, 1.00, 1.05, 1.10)

    def proba(self, customers, smooth=True, floor=True):
        customers = list(customers)
        if not smooth:
            p = self.cal.predict(self.pipe.predict_proba(self.prepare(customers))[:, 1])
        else:
            rows = [{**c, "RevolvingUtilizationOfUnsecuredLines": c["RevolvingUtilizationOfUnsecuredLines"] * fu,
                     "DebtRatio": c["DebtRatio"] * fd}
                    for c in customers for fu in self.JITTER for fd in self.JITTER]
            p = self.cal.predict(self.pipe.predict_proba(self.prepare(rows))[:, 1])
            p = p.reshape(len(customers), -1).mean(axis=1)
        if floor:                                   # spending more than income: see OVERSPEND_FLOOR
            p = np.maximum(p, [overspend_floor(c) for c in customers])
        return p

    def thr(self, mode=None):
        return float(self.modes.get(mode or "balanced", self.modes["balanced"])["threshold"])

    def medium_from(self, thr=None):
        """Medium = above the high-sensitivity threshold (above-average risk) but below the alert threshold."""
        thr = self.threshold if thr is None else thr
        hi = float(self.modes.get("high", {"threshold": thr / 2})["threshold"])
        return hi if hi < thr else thr / 2

    def level(self, p, thr=None):
        thr = self.threshold if thr is None else thr
        return "High" if p >= thr else "Medium" if p >= self.medium_from(thr) else "Low"

    def explain(self, customer):
        X = self.prepare([customer])
        s = pd.Series(self.explainer.shap_values(self.pre.transform(X))[0], index=self.names)
        out = []
        for g, cols in GROUPS.items():
            en, ar = GROUP_LABELS[g]
            out.append({"feature": g, "label_en": en, "label_ar": ar,
                        "shap": round(float(s[cols].sum()), 4), "fixed": g in FIXED_GROUPS})
        return sorted(out, key=lambda d: -abs(d["shap"]))


# --------------------------------------------------------------------------- scenarios
def _late(c, n=1):
    c = dict(c)
    c["NumberOfTime30-59DaysPastDueNotWorse"] += n
    return c


def scenario_list(c, shock=15000.0, financing_months=12):
    """What-ifs from the proposal (all money in the user's currency)."""
    inc, d, f = c["_income"], c["_debt"], c["_fixed"]
    return [
        ("income_up_25", "Income rises 25%", "زيادة الدخل 25%", _rebuild(c, income=inc * 1.25)),
        ("income_down_20", "Income drops 20%", "انخفاض الدخل 20%", _rebuild(c, income=inc * 0.80)),
        ("expenses_down_15", "Cut expenses 15%", "تقليل المصاريف 15%", _rebuild(c, fixed=f * 0.85)),
        ("rent_up_15", "Rent & fixed costs +15%", "زيادة الإيجار والمصاريف الثابتة 15%", _rebuild(c, fixed=f * 1.15)),
        ("expenses_up_20", "Expenses +20%", "زيادة المصاريف 20%", _rebuild(c, fixed=f * 1.20)),
        ("new_loan", "New loan (+1,500/mo)", "قرض جديد (+1,500 شهرياً)", _rebuild(c, debt=d + 1500)),
        ("late", "One month late on a payment", "تأخر شهر في السداد", _late(c, 1)),
        ("shock", f"Emergency {shock:,.0f} (financed over {financing_months} mo)",
         f"طوارئ {shock:,.0f} (مقسطة على {financing_months} شهر)", _rebuild(c, debt=d + shock / financing_months)),
    ]


# --------------------------------------------------------------------------- recommendations
def levers(c):
    """(key, en, ar, grid, apply(c, x), describe_en(x), describe_ar(x), weight) -- notebook Part 13.2 + expenses."""
    inc, d, f = c["_income"], c["_debt"], c["_fixed"]
    out = []
    if c["RevolvingUtilizationOfUnsecuredLines"] > 0:
        def util(cc, pct):
            cc = dict(cc); cc["RevolvingUtilizationOfUnsecuredLines"] *= (1 - pct); return cc
        out.append(("utilization", "Pay the card down", "خفض رصيد البطاقة", list(np.round(np.arange(.1, 1.0001, .1), 2)),
                    util, lambda x: f"Cut card balance by {x:.0%}", lambda x: f"قلّل رصيد البطاقة {x:.0%}", 1.0))
    if f > 0:
        out.append(("expenses", "Cut living expenses", "تقليل المصاريف", [.05, .10, .15, .20, .25, .30, .35, .40],
                    lambda cc, x: _rebuild(cc, fixed=cc["_fixed"] * (1 - x)),
                    lambda x: f"Cut expenses {x:.0%} (≈ {x * f:,.0f}/month)", lambda x: f"قلّل المصاريف {x:.0%} (≈ {x * f:,.0f} شهرياً)", 1.2))
    if d > 0:
        step = max(50, round(d / 10 / 50) * 50)
        grid = [float(g) for g in np.arange(step, d + step / 2, step)][:12]
        out.append(("debt", "Reduce debt instalments", "خفض الأقساط الشهرية", grid,
                    lambda cc, x: _rebuild(cc, debt=cc["_debt"] - x),
                    lambda x: f"Pay {x:,.0f}/month less in instalments", lambda x: f"قلّل الأقساط {x:,.0f} شهرياً", 1.5))
    out.append(("income", "Raise income", "زيادة الدخل", list(np.round(np.arange(.05, .5001, .05), 2)),
                lambda cc, x: _rebuild(cc, income=cc["_income"] * (1 + x)),
                lambda x: f"Increase income {x:.0%} (≈ +{x * inc:,.0f}/month)", lambda x: f"زوّد دخلك {x:.0%} (≈ +{x * inc:,.0f} شهرياً)", 2.5))
    return out


SAFETY_MARGIN = 0.95   # recommendations aim 5% below the threshold, not just under it


def recommend(scorer: GMSCScorer, c, thr=None, max_levers=2):
    thr = scorer.threshold if thr is None else thr
    target = thr * SAFETY_MARGIN
    base = float(scorer.proba([c])[0])
    lv = levers(c)
    res = {"base": base, "target": target, "threshold": thr, "safe": base < thr, "reachable": True}
    if res["safe"]:
        res["plans"] = []
        return res
    plans, customers = [], []
    for n in range(1, max_levers + 1):
        for combo in combinations(lv, n):
            for xs in product(*[l[3] for l in combo]):
                cc = dict(c)
                for l, x in zip(combo, xs):
                    cc = l[4](cc, x)
                cost = sum(l[7] * x / max(l[3]) for l, x in zip(combo, xs))
                plans.append((combo, xs, cost)); customers.append(cc)
    # fast search on the single-point model, then confirm the best candidates with the smoothed score
    raw = scorer.proba(customers, smooth=False)
    by_set = {}
    for i in range(len(plans)):
        if raw[i] < target * 1.1:
            by_set.setdefault(frozenset(l[0] for l in plans[i][0]), []).append((plans[i][2], i))
    idx = [i for v in by_set.values() for _, i in sorted(v)[:15]]    # cheapest few per lever combination
    ps = np.full(len(plans), np.inf)
    if idx:
        ps[idx] = scorer.proba([customers[i] for i in idx])
    ok = sorted([(cost, len(combo), i) for i, (combo, xs, cost) in enumerate(plans) if ps[i] < target])

    def pack(i):
        combo, xs, cost = plans[i]
        return {"changes": [{"lever": l[0], "label_en": l[1], "label_ar": l[2], "amount": float(x),
                             "text_en": l[5](x), "text_ar": l[6](x)} for l, x in zip(combo, xs)],
                "to": float(ps[i]), "effort": round(cost, 3), "level": scorer.level(float(ps[i]), thr)}

    if ok:
        seen, out = [], []
        for cost, n, i in sorted(ok, key=lambda t: (t[1], t[0])):     # fewest levers, then cheapest
            key = frozenset(l[0] for l in plans[i][0])
            if any(prev <= key for prev in seen):     # same plan + an extra lever is not a real alternative
                continue
            seen.append(key); out.append(pack(i))
            if len(out) == 3:
                break
        res["plans"], res["reachable"] = out, True
    else:
        best = int(np.argmin(raw))
        ps[best] = scorer.proba([customers[best]])[0]
        res["plans"], res["reachable"] = [pack(best)], False
    return res


# --------------------------------------------------------------------------- savings (rule-based)
COVERAGE_CUTS = {"runway_months": {"critical": 1.0, "thin": 3.0}, "shock_coverage": {"critical": 1.0, "thin": 2.0}}
_RANK = {"critical": 0, "thin": 1, "safe": 2}


def _status(v, cut):
    return "critical" if v < cut["critical"] else "thin" if v < cut["thin"] else "safe"


def savings_coverage(income, debt_payments, fixed_expenses, liquid_savings, shock_amount):
    """All in the user's own currency. Same formulas as notebook Part 13.3."""
    outflow = fixed_expenses + debt_payments
    gap = max(0.0, outflow - income)
    after = liquid_savings - shock_amount
    runway = liquid_savings / outflow if outflow > 0 else None
    runway_after = max(0.0, after) / outflow if outflow > 0 else None
    cov = liquid_savings / shock_amount if shock_amount > 0 else None
    depletion = max(0.0, after) / gap if gap > 0 else None
    detail = {"runway": _status(runway_after, COVERAGE_CUTS["runway_months"]) if runway_after is not None else "safe",
              "shock": _status(cov, COVERAGE_CUTS["shock_coverage"]) if cov is not None else "safe",
              "depletion": _status(depletion, COVERAGE_CUTS["runway_months"]) if depletion is not None else "safe"}
    r = lambda v: None if v is None else round(float(v), 2)
    return {"monthly_outflow": round(outflow, 2), "monthly_gap": round(gap, 2), "runway_months": r(runway),
            "runway_after_shock_months": r(runway_after), "shock_coverage": r(cov),
            "savings_after_shock": round(after, 2), "months_to_depletion": r(depletion),
            "status_detail": detail, "status": min(detail.values(), key=_RANK.get)}
