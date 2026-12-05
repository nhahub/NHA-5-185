"""
Darra AI -- personal (consumer) view.

Turns the two models' outputs into plain language for an ordinary user:
  * the monthly-tracking model (UCI, card history)  -> "next month" risk, health score, month-by-month line
  * the long-term model (GMSC, income / debts)       -> "next 2 years" risk
No model is retrained or changed here: this file only words and combines their results.
"""
from __future__ import annotations

# --------------------------------------------------------------------------- check-in answer -> model status code
# What the user picks on the check-in screen, and the UCI payment-status code the model reads.
STATUS_FROM_ANSWER = {"not_used": -2, "paid_all": -1, "paid_min": 0, "late_1": 1, "late_2": 2, "late_3": 3}

# --------------------------------------------------------------------------- user-facing labels
HEALTH_LABEL = {  # from the next-month band (UCI) or the 2-year level (GMSC)
    "Low": ("Healthy", "وضع صحي"),
    "Moderate": ("Watch", "انتبه"), "Medium": ("Watch", "انتبه"),
    "High": ("High risk", "خطر مرتفع"),
    "Critical": ("Critical", "خطر شديد"),
}
HEALTH_KEY = {"Low": "good", "Moderate": "watch", "Medium": "watch", "High": "high", "Critical": "high"}

DEMOGRAPHIC = {"SEX", "EDUCATION", "MARRIAGE", "AGE", "age", "dependents"}


def level_info(level):
    """A model level (Low / Moderate / Medium / High / Critical) as the website shows it: colour key + words."""
    en, ar = HEALTH_LABEL.get(level, (level, level))
    return {"level": level, "key": HEALTH_KEY.get(level, "watch"), "en": en, "ar": ar}


def at_least_high(info):
    """Raise a level to High (keep Critical): used when the person spends more than they earn."""
    return info if info["level"] in ("High", "Critical") else level_info("High")


def _pct(v):
    return f"{100 * float(v):.0f}%"


def _n(v):
    return int(round(float(v)))


def _uci_sentence(feat, v, bad):
    """Plain sentence for one monthly-model driver. bad=True: it raises risk; False: it lowers it."""
    if v is None:
        v = 0
    if feat == "delay_now":
        if _n(v) > 0:
            return (f"You are {_n(v)} month{'s' if _n(v) > 1 else ''} late on your card right now.",
                    f"إنت متأخر {_n(v)} شهر في سداد البطاقة دلوقتي.")
        return ("You are not late on your card this month.", "إنت مش متأخر في سداد البطاقة الشهر ده.")
    if feat == "n_late_months":
        if _n(v) > 0:
            return (f"You were late in {_n(v)} of the last 3 months.", f"اتأخرت في {_n(v)} من آخر 3 شهور.")
        return ("No late payments in the last 3 months.", "مفيش تأخير في آخر 3 شهور.")
    if feat == "consecutive_late_to_now":
        if _n(v) > 0:
            return (f"You have been late {_n(v)} month{'s' if _n(v) > 1 else ''} in a row.", f"متأخر {_n(v)} شهور ورا بعض.")
        return ("You are not in a run of late months.", "مفيش شهور تأخير ورا بعض.")
    if feat == "max_delay":
        if _n(v) > 0:
            return (f"Your longest recent delay was {_n(v)} month{'s' if _n(v) > 1 else ''}.", f"أطول تأخير مؤخراً كان {_n(v)} شهر.")
        return ("You have not been late recently.", "ما اتأخرتش مؤخراً.")
    if feat == "delay_trend":
        return (("Your delays are getting longer.", "التأخير بتاعك بيزيد.") if bad
                else ("Your delays are getting shorter.", "التأخير بتاعك بيقل."))
    if feat == "n_zero_payment_months":
        if _n(v) > 0:
            return (f"You paid nothing in {_n(v)} of the last 3 months.", f"ما دفعتش حاجة في {_n(v)} من آخر 3 شهور.")
        return ("You paid something every month.", "دفعت حاجة كل شهر.")
    if feat in ("latest_utilization", "avg_utilization"):
        when = "now" if feat == "latest_utilization" else "on average"
        when_ar = "دلوقتي" if feat == "latest_utilization" else "في المتوسط"
        return (f"Your card is {_pct(v)} used {when}.", f"البطاقة مستخدمة {_pct(v)} {when_ar}.")
    if feat == "bill_trend_over_limit":
        return (("Your card bill keeps growing.", "فاتورة البطاقة بتكبر.") if bad
                else ("Your card bill is going down.", "فاتورة البطاقة بتقل."))
    if feat == "bill_volatility_over_limit":
        return (("Your card bill jumps up and down a lot.", "فاتورة البطاقة بتطلع وتنزل كتير.") if bad
                else ("Your card bill is steady.", "فاتورة البطاقة ثابتة."))
    if feat in ("avg_pay_ratio", "min_pay_ratio", "latest_pay_ratio"):
        which = {"avg_pay_ratio": ("on average", "في المتوسط"), "min_pay_ratio": ("in your worst month", "في أسوأ شهر"),
                 "latest_pay_ratio": ("this month", "الشهر ده")}[feat]
        return (f"You paid {_pct(min(float(v), 1.0))} of your bill {which[0]}.",
                f"دفعت {_pct(min(float(v), 1.0))} من الفاتورة {which[1]}.")
    if feat == "n_low_pay_months":
        if _n(v) > 0:
            return (f"You paid less than 10% of the bill in {_n(v)} recent months.", f"دفعت أقل من 10% من الفاتورة في {_n(v)} شهور مؤخراً.")
        return ("You never paid less than 10% of the bill.", "عمرك ما دفعت أقل من 10% من الفاتورة.")
    if feat == "cash_gap_latest":
        return (("A big part of your last bill is still unpaid.", "جزء كبير من آخر فاتورة لسه ما اتدفعش.") if bad
                else ("Most of your last bill is paid.", "معظم آخر فاتورة اتدفعت."))
    if feat == "is_no_consumption_now":
        return ("You did not use your card this month.", "ما استخدمتش البطاقة الشهر ده.")
    if feat == "is_paid_duly_now":
        return ("You paid your bill in full this month.", "دفعت الفاتورة كاملة الشهر ده.")
    return None


def _gmsc_sentence(feat, c, bad, late_total, util_pct):
    if feat == "late":
        if late_total > 0:
            return (f"You have {late_total} late payment{'s' if late_total > 1 else ''} in the last 2 years.",
                    f"عندك {late_total} تأخير في السداد في آخر سنتين.")
        return ("No late payments in the last 2 years.", "مفيش تأخير في السداد في آخر سنتين.")
    if feat == "debt_ratio":
        r = (c["_debt"] + c["_fixed"]) / c["_income"]
        return (f"Instalments and living costs take {r:.0%} of your income.", f"الأقساط والمصاريف بتاخد {r:.0%} من دخلك.")
    if feat == "utilization":
        if util_pct is None:          # no credit card: nothing to say about card use
            return None
        return (f"Your cards are {util_pct:.0f}% used.", f"البطاقات مستخدمة {util_pct:.0f}%.")
    return None


def reasons(uci_drivers, gmsc_drivers, gmsc_customer, late_total, util_pct, k_bad=4, k_good=3):
    """'Why?' list: what raises the risk (red) and what helps (green), in plain words, strongest first."""
    bad, good, seen = [], [], set()
    items = []
    for d in uci_drivers or []:
        if d["feature"] in DEMOGRAPHIC:
            continue
        s = _uci_sentence(d["feature"], d.get("value"), d["shap"] > 0)
        if s:
            items.append((abs(d["shap"]), d["shap"] > 0, s, "next_month"))
    for d in gmsc_drivers or []:
        if d["feature"] in DEMOGRAPHIC:
            continue
        s = _gmsc_sentence(d["feature"], gmsc_customer, d["shap"] > 0, late_total, util_pct)
        if s:
            items.append((abs(d["shap"]), d["shap"] > 0, s, "two_years"))
    for w, is_bad, (en, ar), src in sorted(items, key=lambda t: -t[0]):
        if w < 0.03 or en in seen:
            continue
        seen.add(en)
        row = {"en": en, "ar": ar, "strength": "strong" if w >= 0.3 else "some", "source": src}
        (bad if is_bad else good).append(row)
    return bad[:k_bad], good[:k_good]


# --------------------------------------------------------------------------- what-if wording
UCI_SCEN = {  # model scenario key -> plain label
    "pay_full": ("Pay last month's bill in full", "ادفع فاتورة الشهر اللي فات كاملة"),
    "pay_half": ("Pay half of last month's bill", "ادفع نص فاتورة الشهر اللي فات"),
    "pay_min": ("Pay the minimum (10%) of last month's bill", "ادفع الحد الأدنى (10%) من فاتورة الشهر اللي فات"),
    "miss": ("Skip this month's payment", "ما تدفعش الشهر ده"),
    "shock": ("An emergency of {shock} on the card", "طوارئ {shock} على البطاقة"),
}
GMSC_SCEN = {
    "income_up_25": ("Income goes up 25%", "الدخل يزيد 25%"),
    "income_down_20": ("Income drops 20%", "الدخل يقل 20%"),
    "expenses_down_15": ("Cut living costs 15%", "قلّل المصاريف 15%"),
    "new_loan": ("New loan, 1,500 a month", "قرض جديد، 1,500 في الشهر"),
    "late": ("One more late payment", "تأخير زيادة مرة واحدة"),
    "shock": ("An emergency of {shock}, paid over 12 months", "طوارئ {shock} مقسطة على 12 شهر"),
}


def action_text(a, prev_bill, bill_now):
    """Plain wording for one monthly-model recommendation (darra/uci.py UCIEngine.recommend)."""
    g = float(a.get("amount") or 0)
    if a["key"] == "pay_more":
        amt = g * prev_bill
        return (f"Pay at least {amt:,.0f} of last month's bill ({g:.0%} of it)",
                f"ادفع {amt:,.0f} على الأقل من فاتورة الشهر اللي فات ({g:.0%} منها)")
    if a["key"] == "cut_spend":
        return (f"Spend about {g * bill_now:,.0f} less on the card this month ({g:.0%} less)",
                f"اصرف حوالي {g * bill_now:,.0f} أقل على البطاقة الشهر ده ({g:.0%} أقل)")
    if a["key"] == "raise_limit":
        return (f"Ask your bank to raise your card limit by {g - 1:.0%}", f"اطلب من البنك يرفع حد البطاقة {g - 1:.0%}")
    return a["label_en"] + ": " + a["desc_en"], a["label_ar"] + ": " + a["desc_ar"]
