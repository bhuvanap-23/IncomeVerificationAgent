import io
import json
import textwrap

from reportlab.pdfgen.canvas import Canvas

from finance import money


def render(r):
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(612, 792))
    c.setTitle("IncomeIQ | Verification record")

    def page():
        c.setFillColorRGB(0.045, 0.13, 0.22)
        c.rect(0, 698, 612, 94, fill=1, stroke=0)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(38, 746, "IncomeIQ    /    Evidence report")
        c.setFont("Helvetica", 10)
        c.drawString(
            38, 718, r["time"] + "    |    " + r["mode"] + "    |    " + r["status"]
        )
        c.setFillColorRGB(0.18, 0.3, 0.37)
        c.drawString(
            38,
            26,
            "Synthetic prototype   /   USD   /   Not a credit decision                       "
            + str(c.getPageNumber()),
        )
        return 665

    y = page()

    def line(t, b=False):
        nonlocal y
        for part in textwrap.wrap(t, 82):
            if y < 54:
                c.showPage()
                y = page()
            c.setFont("Helvetica-Bold" if b else "Helvetica", 11)
            c.drawString(38, y, part)
            y -= 17

    line("Annualized gross from statements    " + money(r["annual_gross"]), True)
    line(
        "Estimated annual net payroll deposits    "
        + ("Review" if r["issues"] else money(r["summary"]["annual_net"]))
    )
    y -= 14
    for k, v in r["findings"].items():
        line(f"[{k}]  {v}")
    y -= 14
    line("Deposit checks    /    expected vs observed", True)
    for a in r["checks"]:
        line(
            f"{a['page']}   {a['date']}   {money(a['expected'])}   /   {money(a['observed'])}   {a['status']}   "
            + " ".join(a["ids"])
        )
    line("Workflow", True)
    for e in r["events"]:
        line(e["agent"] + "   /   " + e["action"])
    c.save()
    return buf.getvalue()


if __name__ == "__main__":
    from ml import ROOT
    from samples import CASES, sample
    from workflow import run

    for i, name in enumerate(CASES, 1):
        r = run(*sample(i))
        p = ROOT / "results" / str(i)
        p.with_suffix(".pdf").write_bytes(render(r))
        p.with_suffix(".json").write_text(json.dumps(r, indent=2))
        print(name, r["status"], money(r["summary"]["earned"]))
