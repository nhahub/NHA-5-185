"""
Darra AI -- insight layer on top of the models (proposal points 1-3).

Everything here is derived from model outputs + transparent rules, so each item can be
explained in one sentence at the defense:

* stability_score   : 0-100 = share of held-out reference clients whose risk is HIGHER than yours
                      (a percentile rank on the same model's scores; not a second model).
* outlook           : WHEN the deterioration is expected (UCI: next month / within 3 months,
                      from the 30- and 90-day models; GMSC: within 24 months).
* crisis_type       : WHAT kind of crisis, from the largest positive SHAP driver group
                      (+ liquidity shortage from the savings rule).
* alerts            : spending / payment PATTERNS read from the user's own history (rule-based).
"""
from __future__ import annotations

import numpy as np

CRISIS = {
    "repayment": ("Repayment spiral", "دوامة التأخر في السداد",
                  "Recent late payments drive the risk; once late, people usually stay late.",
                  "التأخيرات الأخيرة هي السبب الرئيسي؛ اللي بيتأخر غالباً بيفضل متأخر."),
    "over_indebted": ("Over-indebtedness", "إفراط في الاستدانة",
                      "Debt and card balances are too high relative to income / limit.",
                      "الديون ورصيد البطاقة عاليين بالنسبة للدخل أو الحد."),
    "payment_capacity": ("Payment-capacity squeeze", "عجز عن السداد الكامل",
                         "Only small parts of the bills are being paid; the balance keeps rolling over.",
                         "بيتسدد جزء صغير بس من الفواتير والرصيد بيترحّل."),
    "income": ("Income squeeze", "ضغط على الدخل",
               "Income leaves too little surplus after obligations.",
               "الدخل مش بيسيب فائض كفاية بعد الالتزامات."),
    "household": ("Household burden", "عبء الإعالة",
                  "Many dependents on the same income raise the pressure.",
                  "عدد المعالين كبير على نفس الدخل."),
    "liquidity": ("Liquidity shortage", "نقص السيولة",
                  "Savings cannot absorb a shock or cover a month of outflows.",
                  "المدخرات مش هتستحمل صدمة أو شهر من المصروفات."),
}

UCI_GROUP = {
    "delay_now": "repayment", "n_late_months": "repayment", "max_delay": "repayment",
    "consecutive_late_to_now": "repayment", "delay_trend": "repayment", "is_paid_duly_now": "repayment",
    "latest_utilization": "over_indebted", "avg_utilization": "over_indebted", "bill_trend_over_limit": "over_indebted",
    "bill_volatility_over_limit": "over_indebted", "LIMIT_BAL": "over_indebted", "cash_gap_latest": "payment_capacity",
    "avg_pay_ratio": "payment_capacity", "min_pay_ratio": "payment_capacity", "latest_pay_ratio": "payment_capacity",
    "n_low_pay_months": "payment_capacity", "n_zero_payment_months": "payment_capacity",
}
GMSC_GROUP = {"late": "repayment", "utilization": "over_indebted", "debt_ratio": "over_indebted",
              "income": "income", "dependents": "household"}


def stability_score(p, reference_sorted):
    if reference_sorted is None or len(reference_sorted) == 0:
        return None
    below = np.searchsorted(reference_sorted, p, side="left") / len(reference_sorted)
    return int(round(100 * (1 - below)))


def crisis_type(drivers, group_map, savings_status, at_risk):
    if not at_risk:
        return None
    score = {}
    for d in drivers:
        g = group_map.get(d["feature"])
        if g and d["shap"] > 0:
            score[g] = score.get(g, 0.0) + d["shap"]
    keys = sorted(score, key=lambda k: -score[k])
    out = [k for k in keys[:2]]
    if savings_status == "critical" and "liquidity" not in out:
        out.append("liquidity")
    if not out:
        return None
    return [{"key": k, "en": CRISIS[k][0], "ar": CRISIS[k][1], "why_en": CRISIS[k][2], "why_ar": CRISIS[k][3]} for k in out]


def uci_outlook(p30, t30, p90, t90, track_points):
    ps = [pt["p30"] for pt in track_points]
    slope = float(np.polyfit(range(len(ps)), ps, 1)[0]) if len(ps) >= 2 else 0.0
    if p30 >= t30:
        key, en, ar = "next_month", "Deterioration expected NEXT MONTH", "تدهور متوقع الشهر القادم"
    elif p90 >= t90:
        key, en, ar = "within_3_months", "Deterioration expected within 3 months", "تدهور متوقع خلال 3 شهور"
    else:
        key, en, ar = "none", "No deterioration expected in the next 3 months", "لا يُتوقع تدهور خلال 3 شهور"
    return {"key": key, "en": en, "ar": ar, "trend_pp_per_month": round(100 * slope, 1)}


def gmsc_outlook(level):
    return {"High": ("within_24_months", "High chance of serious delinquency within 24 months", "احتمال مرتفع لتعثر خطير خلال 24 شهر"),
            "Medium": ("watch", "Watch zone: risk is building up", "منطقة مراقبة: المخاطر بتزيد"),
            "Low": ("none", "No structural crisis signal", "لا توجد إشارة أزمة هيكلية")}[level]


def uci_alerts(history, limit):
    """history: list of {bill, paid, status}, oldest first (user's own months)."""
    h = history[-4:]
    bills = [m["bill"] for m in h]
    paid = [m["paid"] for m in h]
    st = [m["status"] for m in h]
    out = []
    if len(h) >= 3 and all(b2 > b1 for b1, b2 in zip(bills[-3:], bills[-2:])) and paid[-1] <= paid[-3]:
        g = (bills[-1] / bills[-3] - 1) * 100 if bills[-3] > 0 else 0
        out.append(("spending", f"Spending pattern deteriorating: bill up {g:.0f}% in 2 months while payments did not rise",
                    f"نمط الإنفاق في تدهور: الفاتورة زادت {g:.0f}% في شهرين والسداد مزادش"))
    low = sum(1 for i in range(1, len(h)) if h[i - 1]["bill"] > 0 and h[i]["paid"] < 0.1 * h[i - 1]["bill"])
    if low >= 2:
        out.append(("min_pay", f"Minimum-payment trap: paid under 10% of the bill in {low} of the last {len(h) - 1} months",
                    f"فخ الحد الأدنى: سداد أقل من 10% من الفاتورة في {low} من آخر {len(h) - 1} شهور"))
    if limit > 0 and bills[-1] / limit >= 0.9:
        out.append(("maxed", f"Card almost maxed out: {bills[-1] / limit:.0%} of the limit used",
                    f"البطاقة قربت توصل للحد: مستخدم {bills[-1] / limit:.0%}"))
    run = 0
    for s in reversed(st):
        if s >= 1:
            run += 1
        else:
            break
    if run >= 2:
        out.append(("late_run", f"Late {run} months in a row; delays tend to persist",
                    f"متأخر {run} شهور متتالية؛ التأخير غالباً بيستمر"))
    return [{"key": k, "en": e, "ar": a} for k, e, a in out]


def gmsc_alerts(income, debt, fixed, utilization_pct, late_total, savings):
    out = []
    gap = debt + fixed - income
    if gap > 0:
        out.append(("overspend", f"You spend more than you earn: monthly gap {gap:,.0f}",
                    f"مصروفاتك أكتر من دخلك: عجز شهري {gap:,.0f}"))
    if income > 0 and debt / income > 0.4:
        out.append(("debt_load", f"Debt instalments take {debt / income:.0%} of income (above 40%)",
                    f"الأقساط بتاخد {debt / income:.0%} من الدخل (أكتر من 40%)"))
    if income > 0 and (debt + fixed) / income > 1.5:
        out.append(("out_of_range", f"Debt + expenses are {(debt + fixed) / income:.0%} of income: very few households in the data "
                    "were this stretched, so further changes move the estimate less precisely",
                    f"الأقساط والمصاريف {(debt + fixed) / income:.0%} من الدخل: حالات قليلة جداً في الداتا كانت كده، "
                    "فتقدير الموديل هنا أقل دقة"))
    if utilization_pct >= 80:
        out.append(("util", f"Cards are {utilization_pct:.0f}% used", f"البطاقات مستخدمة {utilization_pct:.0f}%"))
    if late_total > 0:
        out.append(("late", f"{late_total} late payment(s) on record", f"{late_total} تأخير في السداد في السجل"))
    if debt + fixed > 0 and savings < debt + fixed:
        out.append(("buffer", "Savings cover less than one month of outflows", "المدخرات بتغطي أقل من شهر من المصروفات"))
    return [{"key": k, "en": e, "ar": a} for k, e, a in out]
