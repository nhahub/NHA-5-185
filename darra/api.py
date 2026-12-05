"""
Darra AI -- FastAPI backend.

    uvicorn darra.api:app --host 0.0.0.0 --port 8000

Serves the UI at "/" and a JSON API under /api. Every number the UI shows comes from
the trained models (GMSC 24-month, UCI 30/90-day); savings coverage is rule-based.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from darra import gmsc as G
from darra import uci as U
from darra import insights as I
from darra import personal as P
from darra import accounts as A_

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.environ.get("DARRA_ARTIFACTS", os.path.join(ROOT, "artifacts"))
WEB = os.path.join(ROOT, "web")

app = FastAPI(title="Darra AI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(A_.router)        # accounts: /api/auth/*, /api/me (SQLite, see darra/db.py)


# ---------------------------------------------------------------------------- rate limit + no-store
# CHANGE (privacy / abuse): each visitor (IP) may make at most RATE_LIMIT analysis requests per minute, and
# responses are marked "no-store" so browsers and proxies do not cache personal numbers. Request bodies are never
# written to the log. Accounts and their data live in the SQLite database (darra/db.py, darra/accounts.py).
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse

RATE_LIMIT = int(os.environ.get("DARRA_RATE_LIMIT", "120"))     # requests per minute per IP (what-if sliders need ~4/s)
_hits: dict = defaultdict(deque)


@app.middleware("http")
async def _guard(request: Request, call_next):
    if request.method == "POST" and request.url.path.startswith("/api/") and RATE_LIMIT > 0:
        fwd = request.headers.get("x-forwarded-for", "")
        ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")
        now, q = time.monotonic(), _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return JSONResponse({"detail": "Too many requests: please wait a minute."}, status_code=429,
                                headers={"Retry-After": "60"})
        q.append(now)
        if len(_hits) > 10000:                                     # forget idle visitors
            for k in [k for k, v in _hits.items() if not v or now - v[-1] > 60]:
                _hits.pop(k, None)
    resp = await call_next(request)
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@lru_cache(maxsize=1)
def gmsc_scorer():
    return G.GMSCScorer(ART)


@lru_cache(maxsize=1)
def uci_engine():
    return U.UCIEngine(U.UCIScorer(ART))


def _clean(o):
    """JSON-safe: numpy -> python, NaN -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ============================================================================ schemas
class GMSCIn(BaseModel):
    age: float = Field(38, ge=18, le=100)
    monthly_income: float = Field(12000, gt=0)
    monthly_debt: float = Field(5000, ge=0, description="all monthly loan / card instalments")
    utilization: float = Field(60, ge=0, le=100, description="card balance as % of card limits")
    late_30_59: int = Field(0, ge=0, le=20)
    late_60_89: int = Field(0, ge=0, le=20)
    late_90: int = Field(0, ge=0, le=20)
    dependents: int = Field(2, ge=0, le=20)
    fixed_expenses: float = Field(4000, ge=0, description="rent, food, school... (part of DebtRatio in GMSC)")
    savings: float = Field(15000, ge=0)
    shock: float = Field(15000, ge=0)
    sensitivity: Literal["high", "balanced", "low"] = "balanced"


class Month(BaseModel):
    bill: float = 0
    paid: float = Field(0, ge=0)
    status: int = Field(0, ge=-2, le=8)


class UCIIn(BaseModel):
    limit: float = Field(120000, gt=0)
    age: float = Field(35, ge=18, le=100)
    history: List[Month] = Field(..., description="3 to 6 months, oldest first; last = current month")
    savings: float = Field(15000, ge=0)
    fixed_expenses: float = Field(0, ge=0)
    monthly_income: Optional[float] = Field(None, gt=0)
    shock: float = Field(15000, ge=0)
    sensitivity: Literal["high", "balanced", "low"] = "balanced"

    @field_validator("history")
    @classmethod
    def _len(cls, v):
        if not 3 <= len(v) <= 6:
            raise ValueError("history must contain 3 to 6 months")
        return v


# ============================================================================ meta
@app.on_event("startup")
def _warm():
    """Load models and reference populations once at startup, so the first user request is fast."""
    for f in (gmsc_scorer, uci_engine, _gmsc_reference, _uci_reference):
        try:
            f()
        except FileNotFoundError:
            pass


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    out = {}
    try:
        with open(os.path.join(ART, "uci_meta.json")) as f:
            m = json.load(f)
        out["uci"] = {h: {"threshold": v["threshold"], "test": v["test"], "modes": v.get("modes")} for h, v in m["horizons"].items()}
    except FileNotFoundError:
        out["uci"] = None
    try:
        s = gmsc_scorer()
        out["gmsc"] = {"threshold": s.threshold, "medium_cut": s.medium_cut, "test": s.meta.get("test"),
                       "modes": s.modes}
    except FileNotFoundError:
        out["gmsc"] = None
    return _clean(out)


# ============================================================================ reference populations
@lru_cache(maxsize=1)
def _gmsc_reference():
    """Model scores of the 30,000 held-out GMSC borrowers (for the stability score)."""
    path = os.path.join(ART, "gmsc_test_clients.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return np.sort(gmsc_scorer().proba([dict(r) for _, r in df[G.RAW_COLS].iterrows()]))


@lru_cache(maxsize=1)
def _uci_reference():
    path = os.path.join(ART, "uci_test_clients.csv")
    if not os.path.exists(path):
        return {}
    e = uci_engine()
    f = e.scorer.features_from_raw(pd.read_csv(path), 6)
    return {hz: np.sort(e.scorer.proba(f, hz)) for hz in e.scorer.h}


# ============================================================================ GMSC
def _gmsc_customer(x: GMSCIn, **override):
    v = {**x.model_dump(), **override}
    return G.build_raw_customer(age=v["age"], monthly_income=v["monthly_income"], monthly_debt_payments=v["monthly_debt"],
                                fixed_expenses=v["fixed_expenses"], utilization=v["utilization"] / 100,
                                late_30_59=v["late_30_59"], late_60_89=v["late_60_89"], late_90_plus=v["late_90"],
                                dependents=v["dependents"])


@app.post("/api/gmsc/analyze")
def gmsc_analyze(x: GMSCIn):
    try:
        s = gmsc_scorer()
    except FileNotFoundError:
        raise HTTPException(503, "GMSC model not trained yet")
    c = _gmsc_customer(x)
    p = float(s.proba([c])[0])
    thr = s.thr(x.sensitivity)
    level = s.level(p, thr)
    # Spending more than the income is a cash-flow crisis by arithmetic, whatever the model says (see darra/gmsc.py)
    gap = G.monthly_gap(c)
    overspending = None
    if gap > 0:
        level = "High"
        overspending = {"monthly_gap": gap, "share_of_income": gap / x.monthly_income,
                        "savings_last_months": (x.savings / gap) if gap > 0 else None,
                        "en": f"You spend {gap:,.0f} more than you earn every month. This is a crisis by itself: "
                              + (f"your savings cover the gap for {x.savings / gap:.1f} months." if x.savings > 0 else "you have no savings to cover it."),
                        "ar": f"بتصرف {gap:,.0f} أكتر من دخلك كل شهر. ده أزمة لوحده: "
                              + (f"مدخراتك تغطي الفرق {x.savings / gap:.1f} شهر." if x.savings > 0 else "ومفيش مدخرات تغطيه.")}

    sc = G.scenario_list(c, shock=x.shock)
    ps = s.proba([v[3] for v in sc])
    scenarios = [{"key": k, "label_en": en, "label_ar": ar, "p": float(q), "d": float(q - p),
                  "level": "High" if G.monthly_gap(v) > 0 else s.level(float(q), thr)}
                 for (k, en, ar, v), q in zip(sc, ps)]

    grid = np.unique(np.append(np.linspace(0, 100, 21), x.utilization))
    sens = s.proba([{**c, "RevolvingUtilizationOfUnsecuredLines": g / 100} for g in grid])
    inc = np.unique(np.append(np.round(np.linspace(max(1000, x.monthly_income * 0.3), x.monthly_income * 3, 24), -2),
                              x.monthly_income))
    income_curve = {"x": inc.tolist(), "p": s.proba([_gmsc_customer(x, monthly_income=float(v)) for v in inc]).tolist()}

    rec = G.recommend(s, c, thr)
    if gap > 0:   # first close the monthly gap (arithmetic), then the model's plans if any
        cut_fixed = min(gap, c["_fixed"]); cut_debt = gap - cut_fixed
        a1 = G._rebuild(c, fixed=c["_fixed"] - cut_fixed, debt=c["_debt"] - cut_debt)
        a2 = G._rebuild(c, income=c["_income"] + gap)
        q1, q2 = (float(v) for v in s.proba([a1, a2]))
        t1 = [f"cut living costs by {cut_fixed:,.0f}"] + ([f"cut instalments by {cut_debt:,.0f}"] if cut_debt else [])
        t1a = [f"قلّل المصاريف {cut_fixed:,.0f}"] + ([f"قلّل الأقساط {cut_debt:,.0f}"] if cut_debt else [])
        gap_plans = [
            {"changes": [{"lever": "expenses", "label_en": "Close the gap", "label_ar": "اقفل الفرق", "amount": gap,
                          "text_en": "Close the monthly gap: " + " and ".join(t1) + " a month",
                          "text_ar": "اقفل الفرق الشهري: " + " و".join(t1a) + " في الشهر"}], "to": q1, "level": s.level(q1, thr)},
            {"changes": [{"lever": "income", "label_en": "Close the gap", "label_ar": "اقفل الفرق", "amount": gap,
                          "text_en": f"Close the monthly gap: raise income by {gap:,.0f} a month",
                          "text_ar": f"اقفل الفرق الشهري: زوّد الدخل {gap:,.0f} في الشهر"}], "to": q2, "level": s.level(q2, thr)},
        ]
        rec = {**rec, "safe": False, "reachable": True, "plans": gap_plans + rec.get("plans", [])}
    sav = G.savings_coverage(x.monthly_income, x.monthly_debt, x.fixed_expenses, x.savings, x.shock)
    drivers = s.explain(c)
    ok, en, ar = I.gmsc_outlook(level)
    return _clean({
        "model": "gmsc", "horizon": "24 months",
        "probability": p, "level": level, "flag": p >= thr or gap > 0, "base_rate": 0.0668, "overspending": overspending,
        "threshold": thr, "medium_cut": s.medium_from(thr), "sensitivity": x.sensitivity,
        "stability_score": I.stability_score(p, _gmsc_reference()),
        "outlook": {"key": ok, "en": en, "ar": ar},
        "crisis_type": I.crisis_type(drivers, I.GMSC_GROUP, sav["status"], level != "Low"),
        "alerts": I.gmsc_alerts(x.monthly_income, x.monthly_debt, x.fixed_expenses, x.utilization,
                                x.late_30_59 + x.late_60_89 + x.late_90, x.savings),
        "drivers": drivers, "scenarios": scenarios, "recommend": rec, "savings": sav,
        "income_curve": income_curve,
        "sensitivity": {"feature": "utilization", "x": grid.tolist(), "p": sens.tolist(), "now": x.utilization},
    })


# ============================================================================ UCI
def _uci_wide(x: UCIIn):
    # sex / education / marriage are not model inputs any more (fairness), so they are not asked for
    return U.wide_from_history(x.limit, x.age, [m.model_dump() for m in x.history])


@app.post("/api/uci/analyze")
def uci_analyze(x: UCIIn):
    try:
        e = uci_engine()
    except FileNotFoundError:
        raise HTTPException(503, "UCI model not trained yet")
    wide, n_months = _uci_wide(x)
    a = 6
    scores = e.score(wide, a, mode=x.sensitivity)
    track = e.tracking(wide, first_month=9 - n_months)       # only as-of months fully covered by real input
    scen = e.scenarios(wide, a, shock_amount=x.shock)
    # what the person can actually pay this month: savings + spare income (if the income is known)
    budget = x.savings + (max(0.0, x.monthly_income - x.fixed_expenses) if x.monthly_income else 0.0)
    rec = {hz: e.recommend(wide, a, hz, mode=x.sensitivity, budget=budget) for hz in ("30", "90")}

    prev_bill = max(float(wide["BILL_AMT2"].iloc[0]), 0.0)
    paid_now = float(wide["PAY_AMT1"].iloc[0])
    now_ratio = min(1.0, paid_now / prev_bill) if prev_bill > 0 else 1.0
    grid = np.unique(np.append(np.linspace(0, 1, 21), now_ratio))
    rows = []
    for g in grid:
        r = wide.copy()
        if abs(g - now_ratio) > 1e-12:      # the exact current point is the client as-is
            U.sc_pay_ratio(r, a, float(g))
        rows.append(r)
    f = e.scorer.features_from_raw(pd.concat(rows, ignore_index=True), a)
    sens = {hz: e.scorer.proba(f, hz).tolist() for hz in e.scorer.h}

    # Monthly outflow = fixed living costs + what the client actually pays on the card (avg of last 3 months).
    # (The statement balance is a stock, not a monthly flow, so it is NOT used as monthly outflow.)
    card_pay = float(np.mean([m.paid for m in x.history[-3:]]))
    income = x.monthly_income if x.monthly_income else card_pay + x.fixed_expenses   # unknown income -> no gap
    sav = G.savings_coverage(income, card_pay, x.fixed_expenses, x.savings, x.shock)
    sav["card_balance"] = float(x.history[-1].bill)
    sav["covers_card_balance"] = x.savings >= x.history[-1].bill

    ref = _uci_reference()
    for hz, sc in scores.items():
        sc["stability_score"] = I.stability_score(sc["probability"], ref.get(hz))
    s30, s90 = scores["30"], scores["90"]
    hist = [m.model_dump() for m in x.history]
    return _clean({
        "model": "uci", "sensitivity": x.sensitivity, "scores": scores, "tracking": track, "scenarios": scen, "recommend": rec,
        "savings": sav, "card_payment": card_pay,
        "outlook": I.uci_outlook(s30["probability"], s30["threshold"], s90["probability"], s90["threshold"], track["points"]),
        "crisis_type": {hz: I.crisis_type(sc["drivers"], I.UCI_GROUP, sav["status"], sc["band"] != "Low")
                        for hz, sc in scores.items()},
        "alerts": I.uci_alerts(hist, x.limit),
        "sensitivity": {"feature": "pay_ratio", "x": (grid * 100).tolist(), **{f"p{h}": v for h, v in sens.items()},
                        "now": 100 * now_ratio},
    })


@lru_cache(maxsize=1)
def _uci_samples():
    """A few real test-set clients (never seen in training) for the demo picker."""
    path = os.path.join(ART, "uci_test_clients.csv")
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    e = uci_engine()
    f = e.scorer.features_from_raw(df, 6)
    p30 = e.scorer.proba(f, "30")
    thr = e.scorer.h["30"]["threshold"]
    D = np.clip(df[[f"PAY_{k}" for k in range(4, 0, -1)]].values, 0, None)
    trend = D[:, 3] - D[:, 0]
    picks = {
        "steady": np.where((p30 < thr * .3) & (D.max(1) == 0) & (df["BILL_AMT1"] > 5000))[0],
        "deteriorating": np.where((trend >= 2) & (p30 >= thr))[0],
        "borderline": np.where((np.abs(p30 - thr) < .04) & (D.max(1) > 0))[0],
        "high": np.where((p30 > .6) & (df["BILL_AMT2"] > 10000))[0],
    }
    labels = {"steady": ("Steady payer", "منتظم في السداد"), "deteriorating": ("Deteriorating", "في تدهور"),
              "borderline": ("Borderline", "على الحافة"), "high": ("High risk", "خطر مرتفع")}
    out = []
    for k, idx in picks.items():
        if len(idx):
            r = df.iloc[int(idx[len(idx) // 3])]
            out.append({"key": k, "label_en": labels[k][0], "label_ar": labels[k][1], "id": int(r["ID"]),
                        "limit": float(r["LIMIT_BAL"]), "age": float(r["AGE"]),
                        "history": U.history_from_wide(r), "defaulted_next_month": int(r["DEFAULT"])})
    return out


@app.get("/api/uci/samples")
def uci_samples():
    return _clean(_uci_samples())


# ============================================================================ personal (consumer) view
class PersonalIn(BaseModel):
    """Everything the personal website keeps for one user. Money in any currency (the models only use ratios)."""
    age: float = Field(30, ge=18, le=100)
    monthly_income: float = Field(12000, gt=0)
    instalments: float = Field(0, ge=0, description="all monthly loan / instalment payments")
    living_costs: float = Field(0, ge=0, description="rent, food, school, bills")
    savings: float = Field(0, ge=0)
    dependents: int = Field(0, ge=0, le=20)
    late_30_59: int = Field(0, ge=0, le=20, description="times 1-2 months late in the last 2 years")
    late_60_89: int = Field(0, ge=0, le=20, description="times 2-3 months late in the last 2 years")
    late_90: int = Field(0, ge=0, le=20, description="times 3+ months late in the last 2 years")
    card_limit: Optional[float] = Field(None, gt=0, description="credit-card limit; empty = no card")
    history: List[Month] = Field(default_factory=list, description="card months, oldest first, last = this month (3-6)")
    shock: Optional[float] = Field(None, ge=0, description="emergency amount to test; default = one month of income")

    @field_validator("history")
    @classmethod
    def _len(cls, v):
        if v and not 3 <= len(v) <= 6:
            raise ValueError("history must be empty or contain 3 to 6 months")
        return v


@app.post("/api/personal/analyze")
def personal_analyze(x: PersonalIn):
    """Both models for one person, worded for an ordinary user (the website at /)."""
    shock = x.shock if x.shock is not None else float(round(x.monthly_income, -3) or 1000)
    has_card = bool(x.card_limit) and len(x.history) >= 3
    # card utilization for the 2-year model = what is still OWED after this month's payment ÷ limit
    # (GMSC's RevolvingUtilization is a balance, so paying the bill must lower it)
    util = (min(100.0, 100.0 * max(x.history[-1].bill - x.history[-1].paid, 0.0) / x.card_limit)
            if has_card else 0.0)

    g_in = GMSCIn(age=x.age, monthly_income=x.monthly_income, monthly_debt=x.instalments, utilization=util,
                  late_30_59=x.late_30_59, late_60_89=x.late_60_89, late_90=x.late_90, dependents=x.dependents,
                  fixed_expenses=x.living_costs, savings=x.savings, shock=shock)
    g = gmsc_analyze(g_in)
    u = None
    if has_card:
        u = uci_analyze(UCIIn(limit=x.card_limit, age=x.age, history=x.history, savings=x.savings,
                              fixed_expenses=x.living_costs + x.instalments, monthly_income=x.monthly_income,
                              shock=shock))

    late_total = x.late_30_59 + x.late_60_89 + x.late_90
    bad, good = P.reasons(u["scores"]["30"]["drivers"] if u else None, g["drivers"], _gmsc_customer(g_in),
                          late_total, util if has_card else None)

    # headline: next month if there is a card history, otherwise the 2-year view
    if u:
        s30 = u["scores"]["30"]
        band, health = s30["band"], s30["stability_score"]
    else:
        band, health = g["level"], g["stability_score"]
    over = g.get("overspending")
    if over:   # spending more than the income: a crisis by arithmetic, whatever the models say
        band = "High" if band in ("Low", "Moderate", "Medium") else band
        if health is not None and g["stability_score"] is not None:
            health = min(health, g["stability_score"])      # the worse of the two views
        bad = [{"en": over["en"], "ar": over["ar"], "strength": "strong", "source": "rule"}] + bad[:3]
    label = P.HEALTH_LABEL.get(band, (band, band))

    # one best action
    action = None
    if over:                                  # close the monthly gap first (plan built in gmsc_analyze)
        pl = g["recommend"]["plans"][0]
        action = {"horizon": "two_years", "en": pl["changes"][0]["text_en"], "ar": pl["changes"][0]["text_ar"],
                  "from": g["probability"], "to": pl["to"], "enough": True, "kind": "gap"}
    elif u and not u["recommend"]["30"]["safe"]:
        acts = u["recommend"]["30"]["actions"]
        if acts:
            a = next((a for a in acts if a["enough"]), None) or min(acts, key=lambda a: a["to"])
            en, ar = P.action_text(a, max(x.history[-2].bill, 0.0), max(x.history[-1].bill, 0.0))
            action = {"horizon": "next_month", "en": en, "ar": ar, "from": a["from"], "to": a["to"], "enough": bool(a["enough"])}
        else:   # nothing they can afford moves the risk: say so honestly
            action = {"horizon": "next_month", "kind": "none_affordable", "enough": False,
                      "from": u["scores"]["30"]["probability"], "to": u["scores"]["30"]["probability"],
                      "en": "No payment you can afford this month lowers the risk much. Talk to your bank about a payment plan before you fall further behind.",
                      "ar": "مفيش مبلغ تقدر تدفعه الشهر ده بينزّل الخطر بشكل واضح. كلّم البنك عن جدولة للسداد قبل ما التأخير يزيد."}
    elif not g["recommend"]["safe"] and g["recommend"]["plans"]:
        pl = g["recommend"]["plans"][0]
        action = {"horizon": "two_years", "en": " + ".join(c["text_en"] for c in pl["changes"]),
                  "ar": " + ".join(c["text_ar"] for c in pl["changes"]), "from": g["probability"], "to": pl["to"],
                  "enough": bool(g["recommend"].get("reachable", True))}

    fmt = f"{shock:,.0f}"
    # what-ifs: each carries the level before / after, so the website can speak in words, not percentages
    what_if = {"next_month": [], "two_years": [], "now": {"two_years": P.level_info(g["level"])}}
    if u:
        e = uci_engine()
        thr30 = u["scores"]["30"]["threshold"]
        what_if["now"]["next_month"] = P.level_info(u["scores"]["30"]["band"])
        for sc in u["scenarios"]:
            if sc["key"] in P.UCI_SCEN:
                en, ar = P.UCI_SCEN[sc["key"]]
                what_if["next_month"].append({"key": sc["key"], "en": en.format(shock=fmt), "ar": ar.format(shock=fmt),
                                              "from": u["scores"]["30"]["probability"], "to": sc["p30"],
                                              "after": P.level_info(e.scorer.band(sc["p30"], thr30))})
    for sc in g["scenarios"]:
        if sc["key"] in P.GMSC_SCEN:
            en, ar = P.GMSC_SCEN[sc["key"]]
            what_if["two_years"].append({"key": sc["key"], "en": en.format(shock=fmt), "ar": ar.format(shock=fmt),
                                         "from": g["probability"], "to": sc["p"], "after": P.level_info(sc["level"])})
    if over:   # spending more than the income is a crisis for next month too: no card what-if can show "Healthy"
        if "next_month" in what_if["now"]:
            what_if["now"]["next_month"] = P.at_least_high(what_if["now"]["next_month"])
        for item in what_if["next_month"]:
            item["after"] = P.at_least_high(item["after"])

    sav = g["savings"]
    outflow = x.instalments + x.living_costs
    warnings = (u["alerts"] if u else []) + [a for a in g["alerts"] if a["key"] not in ("late", "util")]
    return _clean({
        "health": {"score": health, "band": band, "key": P.HEALTH_KEY.get(band, "watch"), "en": label[0], "ar": label[1],
                   "basis": "next_month" if u else "two_years"},
        "next_month": None if not u else {
            "probability": u["scores"]["30"]["probability"], "threshold": u["scores"]["30"]["threshold"],
            "band": u["scores"]["30"]["band"], "probability_90": u["scores"]["90"]["probability"],
            "outlook": u["outlook"],
            "tracking": [{"asof_month": pt["asof_month"], "p": pt["p30"]} for pt in u["tracking"]["points"]],
        },
        "two_years": {"probability": g["probability"], "level": g["level"], "threshold": g["threshold"],
                      "times_average": g["probability"] / g["base_rate"], "average": g["base_rate"], "outlook": g["outlook"]},
        "budget": {"income": x.monthly_income, "instalments": x.instalments, "living_costs": x.living_costs,
                   "left": x.monthly_income - outflow},
        "safety_net": {"savings": x.savings, "monthly_outflow": outflow,
                       "months": (x.savings / outflow) if outflow > 0 else None, "target_months": 6,
                       "shock": shock, "after_shock": x.savings - shock, "status": sav["status"]},
        "reasons": {"bad": bad, "good": good}, "warnings": warnings[:4],
        "action": action, "what_if": what_if, "card_utilization": util if has_card else None,
    })


# ============================================================================ UI
@app.get("/")
def index():
    """The personal website (for ordinary users)."""
    return FileResponse(os.path.join(WEB, "app.html"))


@app.get("/analyst")
def analyst():
    """The analyst dashboard: SHAP, thresholds, sample clients, both models in detail."""
    return FileResponse(os.path.join(WEB, "index.html"))
