from pathlib import Path

import pandas as pd
from reportlab.pdfgen.canvas import Canvas

BASE = Path(__file__).parent / "samples"
CASES = [
    "Regular payroll",
    "Split payroll",
    "Variable gig earnings",
    "Internal transfers",
    "Unresolved mismatch",
]


def make():
    BASE.mkdir(exist_ok=True)
    for n, title in enumerate(CASES, 1):
        rows = []

        def add(date, amount, source, desc, acct="checking", ref=""):
            rows.append([f"T{len(rows) + 1:03}", date, acct, source, desc, amount, ref])

        if n != 3:
            pdf = Canvas(str(BASE / f"{n}.pdf"), invariant=True)
        for m in range(1, 7):
            for d in [1, 15]:
                date = f"2026-{m:02}-{d:02}"
                if n == 3:
                    add(
                        date,
                        [620, 1450, 820, 1930, 990, 1240][m - 1] + d * 8,
                        "Fleet",
                        "Fleet DRIVER PAYOUT",
                    )
                    continue
                add(
                    date,
                    2500 if n == 2 or (n == 5 and m == 6 and d == 15) else 3500,
                    "Orchid",
                    "Orchid PAYROLL ACH",
                )
                if n == 2:
                    add(date, 1000, "Orchid", "Orchid PAYROLL ACH", "savings")
                pdf.setFont("Helvetica-Bold", 18)
                pdf.drawString(55, 775, "Orchid    /    Synthetic pay statement")
                pdf.setFont("Helvetica", 13)
                for i, line in enumerate(
                    [
                        "Employer: Orchid",
                        "Date: " + date,
                        "Frequency: semimonthly",
                        "Gross: 5000.00",
                        "Taxes: 1000.00",
                        "Deductions: 500.00",
                        "Net: 3500.00",
                    ]
                ):
                    pdf.drawString(55, 720 - i * 34, line)
                pdf.showPage()
            day = f"2026-{m:02}-18"
            if n == 4:
                add(day, -2000, "Personal", "OWN XFER", "checking", f"X{m}")
                add(day, 2000, "Personal", "OWN XFER", "savings", f"X{m}")
            add(day, 29 + m, "Store", "Store PURCHASE REFUND")
            add(day, -130 - m, "Shop", "Shop CARD PURCHASE")
        if n != 3:
            pdf.save()
        pd.DataFrame(
            rows, columns="id date account source description amount reference".split()
        ).to_csv(BASE / f"{n}.csv", index=False)


def sample(n):
    p = BASE / f"{n}.pdf"
    return (BASE / f"{n}.csv").read_bytes(), p.read_bytes() if p.exists() else None


if __name__ == "__main__":
    make()
