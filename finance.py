"""USD only. A source is a canonical counterparty supplied by the importer."""

from datetime import date
import io
import re
import statistics
from decimal import Decimal
from itertools import combinations

import pandas as pd
import pymupdf

PERIODS = {"weekly": 52, "biweekly": 26, "semimonthly": 24, "monthly": 12}


def cents(value):
    s = str(value).strip().replace("$", "").replace(",", "")
    if not re.fullmatch(r"-?\d{1,9}(?:\.\d{1,2})?", s):
        raise ValueError("Expected USD with at most two decimals")
    return int(Decimal(s) * 100)


def money(x):
    return "—" if x is None else f"${Decimal(int(x)) / 100:,.2f}"


def parse_day(value):
    if isinstance(value, date):
        return date(value.year, value.month, value.day)
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
    ):
        raise ValueError("Use dates in YYYY-MM-DD format.")
    return date.fromisoformat(value)


def month_number(value):
    day = parse_day(value)
    return day.year * 12 + day.month - 1


def read_csv(raw):
    d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    cols = "id date account source description amount reference".split()
    if not set(cols) <= set(d) or not 1 <= len(d) <= 5000:
        raise ValueError("Use the CSV template, 1 to 5,000 rows.")
    d = d[cols].apply(lambda c: c.str.strip()).drop_duplicates()
    if (
        d.id.duplicated().any()
        or not d.id.str.fullmatch("[a-zA-Z0-9_-]{1,32}").all()
        or (d[cols[:-1]] == "").any().any()
    ):
        raise ValueError("Missing values, invalid IDs or conflicting transaction IDs")
    # Keep validated zero-padded ISO strings. No pandas datetime dtype conversions.
    for value in d.date.unique():
        parse_day(value)
    d["cents"] = d.amount.map(cents)
    d["owner"] = "single"
    return d.sort_values(["date", "id"]).reset_index(drop=True)


def documents(raw):
    stubs = []
    errors = []
    if not raw:
        return [], ["Missing pay statements"]
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if not 1 <= len(doc) <= 60:
                raise ValueError
            for i, page in enumerate(doc, 1):
                data = {
                    k.lower(): v.strip()
                    for k, v in re.findall(
                        r"^([A-Za-z ]+):[ \t]*(.+)$", page.get_text(), re.M
                    )
                }
                s = {k: cents(data[k]) for k in ("gross", "taxes", "deductions", "net")}
                s.update(
                    id=f"P{i}",
                    date=parse_day(data["date"]).isoformat(),
                    employer=data["employer"],
                    frequency=data["frequency"].lower(),
                )
                if (
                    s["frequency"] not in PERIODS
                    or min(s[k] for k in ["gross", "taxes", "deductions", "net"]) < 0
                    or s["net"] <= 0
                    or s["gross"] - s["taxes"] - s["deductions"] != s["net"]
                ):
                    raise ValueError
                stubs.append(s)
    except Exception:
        return [], [
            "Unreadable or inconsistent pay statement. Check every page against the template."
        ]
    return stubs, errors


def cadence(dates):
    dates = sorted(set(parse_day(x) for x in dates))
    if len(dates) < 3:
        return "unknown"
    gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
    if (
        len(dates) >= 4
        and len({d.day for d in dates}) == 2
        and all(12 <= x <= 17 for x in gaps)
    ):
        return "semimonthly"
    for name, n in [("weekly", 7), ("biweekly", 14), ("monthly", 30)]:
        if all(abs(x - n) <= (3 if n == 30 else 1) for x in gaps):
            return name
    return "irregular"


def analyze(d):
    d = d.copy()
    issues = []
    pairs = []
    d["treatment"] = "excluded"
    d.loc[
        (d.cents > 0) & d.category.isin(["salary", "gig", "freelance"]), "treatment"
    ] = "earnings"

    def flag(ix, msg):
        d.loc[ix, "treatment"] = "review"
        issues.append(msg + " " + ", ".join(d.loc[ix, "id"]))

    for _, g in d[d.reference != ""].groupby("reference"):
        if (g.cents > 0).any() and (g.cents < 0).any():
            if (
                len(g) == 2
                and g.account.nunique() == 2
                and g.cents.sum() == 0
                and (parse_day(g.date.max()) - parse_day(g.date.min())).days <= 2
            ):
                d.loc[g.index, "treatment"] = "transfer"
                pairs.append(g.id.tolist())
            else:
                flag(g.index, "Ambiguous transfer")
    pending = (d.cents > 0) & ~d.treatment.isin(["transfer", "review"])
    uncertain = pending & ((d.confidence < 0.55) | (d.category == "internal"))
    if uncertain.any():
        flag(d.index[uncertain], "Uncertain credit")
    dup = (
        d.duplicated(["date", "account", "source", "cents"], keep=False)
        & (d.cents > 0)
        & (d.treatment == "earnings")
    )
    if dup.any():
        flag(d.index[dup], "Possible duplicate")
    earned = d[d.treatment == "earnings"]
    salary = earned[earned.category == "salary"]
    periods = range(month_number(d.date.min()), month_number(d.date.max()) + 1)
    if len(periods) > 240:
        raise ValueError("Maximum 20 years")
    monthly = {f"{n // 12:04d}-{n % 12 + 1:02d}": 0 for n in periods}
    for rec in earned.itertuples():
        monthly[rec.date[:7]] += int(rec.cents)
    values = list(monthly.values())
    mean = statistics.mean(values)
    freq = cadence(salary.date) if salary.source.nunique() == 1 else "unknown"
    pay = salary.groupby("date").cents.sum()
    annual = (
        round(Decimal(int(pay.sum())) * PERIODS[freq] / len(pay))
        if freq in PERIODS
        else None
    )
    return d, dict(
        monthly=monthly,
        earned=sum(values),
        salary=int(salary.cents.sum()),
        frequency=freq,
        annual_net=annual,
        cv=round(statistics.pstdev(values) / mean, 4)
        if mean and len(values) > 1
        else None,
        pairs=pairs,
        issues=issues,
    )


def compare(d, summary, stubs, errors):
    issues = summary["issues"] + errors
    checks = []
    used = set()
    salary = d[(d.category == "salary") & (d.treatment == "earnings")]
    for s in stubs:
        g = salary[
            (salary.source.str.casefold() == s["employer"].casefold())
            & (salary.date == s["date"])
        ]
        evidence = d[
            (d.source.str.casefold() == s["employer"].casefold())
            & (d.date == s["date"])
            & (d.cents > 0)
            & (d.treatment != "transfer")
        ]
        if len(evidence) > len(g):
            issues.append(
                s["id"] + " category conflict. Review " + ", ".join(evidence.id)
            )
        cand = []
        if len(g) <= 12:
            for k in range(1, min(len(g), 4) + 1):
                for subset in combinations(g.itertuples(), k):
                    if (
                        len({r.account for r in subset}) == k
                        and sum(r.cents for r in subset) == s["net"]
                    ):
                        cand.append([r.id for r in subset])
        match = len(cand) == 1 and not used.intersection(cand[0])
        ids = cand[0] if match else evidence.id.tolist()
        status = (
            ("split" if len(ids) > 1 else "matched")
            if match
            else (
                "ambiguous"
                if cand or len(g) > 12
                else "missing"
                if evidence.empty
                else "mismatch"
            )
        )
        if match:
            used.update(ids)
        else:
            issues.append(
                f"{s['id']} {status}. Check payroll allocation and missing accounts."
            )
        checks.append(
            dict(
                page=s["id"],
                date=s["date"],
                status=status,
                ids=ids,
                expected=s["net"],
                observed=s["net"] if match else int(evidence.cents.sum()),
            )
        )
    extra = sorted(set(salary.id) - used)
    if extra:
        issues.append("Unverified salary deposits " + ", ".join(extra))
    if stubs and {s["frequency"] for s in stubs} != {summary["frequency"]}:
        issues.append("Pay cadence is inconsistent or incomplete")
    if stubs and len({s["employer"] for s in stubs}) > 1:
        issues.append("Review multiple employers separately")
    if len(stubs) > 1 and cadence([s["date"] for s in stubs]) != stubs[0]["frequency"]:
        issues.append("Check for missing pay periods")
    if (d.treatment.eq("earnings") & d.category.ne("salary")).any():
        issues.append("Provide earnings statements for non-payroll receipts")
    gross = (
        stubs[0]["gross"] * PERIODS[stubs[0]["frequency"]]
        if stubs
        and len({(s["employer"], s["frequency"], s["gross"]) for s in stubs}) == 1
        else None
    )
    return dict(
        checks=checks,
        issues=issues,
        status="NEEDS_REVIEW" if issues else "SUPPORTED",
        annual_gross=gross,
    )
