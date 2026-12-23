"""LangGraph orchestration. Only precomputed, redacted summaries reach remote tools."""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from finance import analyze, compare, documents, money, read_csv
from ml import ROOT, predict

load_dotenv(ROOT / ".env")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class State(TypedDict, total=False):
    raw: bytes
    pdf: bytes | None
    frame: object
    summary: dict
    stubs: list
    result: dict
    events: list
    remote: bool
    advice: str
    report: dict


def event(agent, action, outcome):
    return dict(time=now(), agent=agent, action=action, outcome=outcome)


def classify(s):
    d = predict(read_csv(s["raw"]))
    return dict(
        frame=d, events=[event("Transactions", "MiniLM + XGBoost", f"{len(d)} rows")]
    )


def analyze_income(s):
    d, t = analyze(s["frame"])
    return dict(
        frame=d,
        summary=t,
        events=s["events"]
        + [event("Income", "Group credits and check transfers", t["frequency"])],
    )


def extract(s):
    stubs, err = documents(s["pdf"])
    r = compare(s["frame"], s["summary"], stubs, err)
    return dict(
        stubs=stubs,
        result=r,
        events=s["events"]
        + [
            event(
                "Documents",
                "Cross-check pay statements",
                f"{len(stubs)} pages, {len(r['issues'])} flags",
            )
        ],
    )


def tools_for(s):
    d, t, r = s["frame"], s["summary"], s["result"]
    checks = r["checks"]
    return {
        "get_income_transactions": {
            "income_rows": int((d.treatment == "earnings").sum())
        },
        "get_paystub_details": {"pages": len(checks)},
        "get_linked_accounts": {"accounts": int(d.account.nunique())},
        "detect_split_salary": {
            "split_pages": [x["page"] for x in checks if x["status"] == "split"]
        },
        "detect_internal_transfers": {"pairs": len(t["pairs"])},
        "calculate_income_stability": {"cv": t["cv"]},
        "compare_paystub_and_deposits": {
            "outcomes": {x["page"]: x["status"] for x in checks}
        },
        "identify_missing_pay_periods": {
            "missing_deposits": [x["page"] for x in checks if x["status"] == "missing"],
            "irregular_cadence": t["frequency"] in ["unknown", "irregular"],
        },
    }


def client():
    from openai import OpenAI

    return OpenAI(timeout=12, max_retries=0).chat.completions.create


def model():
    return os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def choose(payload, call):
    """Bounded remote planner. No user-provided text or monetary values sent."""
    history = [
        dict(
            role="user",
            content="Investigate these synthetic payroll checks. Pick relevant additional checks, then stop. "
            + json.dumps(payload["compare_paystub_and_deposits"]),
        )
    ]
    seen = []
    while len(seen) < 8:
        tools = [
            dict(
                type="function",
                function=dict(
                    name=k,
                    description=k.replace("_", " "),
                    parameters=dict(
                        type="object", properties={}, additionalProperties=False
                    ),
                ),
            )
            for k in payload
            if k not in seen
        ]
        msg = (
            call(
                model=model(),
                messages=history,
                tools=tools,
                tool_choice="auto" if seen else "required",
                parallel_tool_calls=False,
            )
            .choices[0]
            .message
        )
        if not msg.tool_calls:
            break
        if len(msg.tool_calls) != 1:
            raise ValueError
        tc = msg.tool_calls[0]
        key = tc.function.name
        if key not in payload or key in seen or json.loads(tc.function.arguments) != {}:
            raise ValueError
        seen.append(key)
        history.extend(
            [
                msg.model_dump(exclude_none=True),
                dict(role="tool", tool_call_id=tc.id, content=json.dumps(payload[key])),
            ]
        )
    if not seen:
        raise ValueError
    return seen


def investigate(s):
    p = tools_for(s)
    keys = [
        "get_income_transactions",
        "get_paystub_details",
        "compare_paystub_and_deposits",
    ]
    if p["get_linked_accounts"]["accounts"] > 1 or s["result"]["issues"]:
        keys += [
            "get_linked_accounts",
            "detect_split_salary",
            "detect_internal_transfers",
        ]
    if s["result"]["issues"]:
        keys += ["calculate_income_stability", "identify_missing_pay_periods"]
    events = s["events"].copy()
    remote = s["remote"]
    if remote:
        try:
            keys = choose(p, client())
        except Exception:
            remote = False
            events.append(
                event("Investigation", "Remote planner unavailable", "Local fallback")
            )
    for k in keys:
        events.append(event("Investigation", k, json.dumps(p[k])))
    return dict(events=events, remote=remote)


def findings(s):
    t, r = s["summary"], s["result"]
    facts = {
        "E1": f"{money(t['earned'])} in observed earnings deposits across {len(t['monthly'])} calendar months. These are not gross income."
    }
    for x in r["checks"]:
        if x["status"] not in ["matched", "split"]:
            facts[x["page"]] = (
                f"{x['date']} expected {money(x['expected'])}, observed {money(x['observed'])}. Gap {money(x['expected'] - x['observed'])}. Records {', '.join(x['ids']) or 'none'}."
            )
    splits = [x for x in r["checks"] if x["status"] == "split"]
    if splits:
        facts["E2"] = (
            f"{len(splits)} pay periods matched across accounts. Example {splits[0]['page']} links {', '.join(splits[0]['ids'])}."
        )
    if t["pairs"]:
        facts["E3"] = (
            f"{len(t['pairs'])} internal transfers excluded. Example {', '.join(t['pairs'][0])}."
        )
    for i, issue in enumerate(r["issues"]):
        facts[f"R{i + 1}"] = issue
    if not r["issues"]:
        facts["E4"] = (
            f"All {len(r['checks'])} pay statements match the uploaded deposits."
        )
    return facts


def reporting(s):
    facts = findings(s)
    events = s["events"].copy()
    mode = "Local rules"
    if s["remote"]:
        try:
            call = client()
            context = {
                **tools_for(s),
                "decision": s["result"]["status"],
                "available_evidence": list(facts),
            }
            prompt = (
                'Order the available evidence IDs for a financial analyst. Lead with unresolved pay pages and reviews. Return JSON {"order": [...]} containing all IDs once. '
                + json.dumps(context)
            )
            response = call(
                model=model(),
                messages=[dict(role="user", content=prompt)],
                response_format={"type": "json_object"},
            )
            order = json.loads(response.choices[0].message.content)["order"]
            if sorted(order) != sorted(facts):
                raise ValueError
            facts = {k: facts[k] for k in order}
            mode = "OpenAI assisted"
        except Exception:
            events.append(
                event("Reporting", "Remote ordering unavailable", "Local fallback")
            )
    events.append(event("Reporting", mode, s["result"]["status"]))
    d = s["frame"].copy()
    report = dict(
        run_id=uuid.uuid4().hex,
        time=now(),
        mode=mode,
        **s["result"],
        summary=s["summary"],
        events=events,
        findings=facts,
        stubs=s["stubs"],
        transactions=d.drop(columns="owner").to_dict("records"),
    )
    return dict(report=report)


def route(s):
    if (
        s["result"]["issues"]
        or s["summary"]["pairs"]
        or any(x["status"] == "split" for x in s["result"]["checks"])
    ):
        return "investigate"
    return "reporting"


g = StateGraph(State)
for f in [classify, analyze_income, extract, investigate, reporting]:
    g.add_node(f.__name__, f)
g.add_edge(START, "classify")
g.add_edge("classify", "analyze_income")
g.add_edge("analyze_income", "extract")
g.add_conditional_edges("extract", route, ["investigate", "reporting"])
g.add_edge("investigate", "reporting")
g.add_edge("reporting", END)
graph = g.compile()


def run(raw, pdf=None, remote=False, db=None):
    out = graph.invoke(dict(raw=raw, pdf=pdf, remote=remote))
    r = out["report"]
    if db:
        with sqlite3.connect(db) as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, created TEXT,status TEXT, report TEXT)"
            )
            c.execute(
                "INSERT INTO runs VALUES(?,?,?,?)",
                (r["run_id"], r["time"], r["status"], json.dumps(r)),
            )
    return r
