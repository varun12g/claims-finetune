"""Generate synthetic medical-claim documents with exact JSON ground truth.

Each example is messy text (OCR'd claim form, provider email, superbill, ...)
paired with the structured record a billing system needs.

Splits:
  train / valid : templates T1-T4 only
  test          : half in-distribution (T1-T4, new values),
                  half held-out templates (T5-T6) never seen in training
"""
import json
import random
from datetime import date, timedelta
from pathlib import Path

FIRST = ["James", "Maria", "Robert", "Linda", "Michael", "Priya", "David", "Aisha", "Wei", "Elena",
         "Carlos", "Fatima", "John", "Grace", "Ahmed", "Sofia", "Daniel", "Mei", "Thomas", "Olivia",
         "Raj", "Hannah", "Luis", "Chloe", "Kwame", "Yuki", "Patrick", "Nadia", "Samuel", "Ines"]
LAST = ["Smith", "Garcia", "Johnson", "Nguyen", "Patel", "Brown", "Okafor", "Kim", "Martinez", "Rossi",
        "Hernandez", "Chen", "O'Brien", "Kowalski", "Singh", "Andersson", "Haddad", "Lopez", "Tanaka",
        "Mensah", "Dubois", "Novak", "Fischer", "Murphy", "Ali", "Silva", "Cohen", "Ivanova", "Reyes", "Park"]
PAYERS = ["Aetna", "Cigna", "UnitedHealthcare", "Humana", "Blue Cross Blue Shield", "Kaiser Permanente",
          "Medicare Part B", "Medicaid", "Anthem", "Oscar Health", "Molina Healthcare", "Centene"]
ICD10 = ["E11.9", "I10", "J06.9", "M54.50", "Z00.00", "E78.5", "J45.909", "K21.9", "F41.1", "N39.0",
         "R51.9", "M25.561", "Z23", "E66.9", "G43.909", "J02.9", "L03.115", "S93.401A", "R10.9", "H52.4",
         "E03.9", "M17.11", "J20.9", "R05.9", "Z12.31"]
# procedure code -> (short description, min charge, max charge)
PROCS = {
    "99213": ("office visit est. pt, low", 95, 180), "99214": ("office visit est. pt, moderate", 140, 260),
    "99203": ("office visit new pt", 120, 230), "85025": ("CBC w/ diff", 18, 60),
    "80053": ("comprehensive metabolic panel", 25, 90), "36415": ("venipuncture", 8, 30),
    "93000": ("ECG w/ interpretation", 40, 120), "71046": ("chest x-ray 2 views", 70, 220),
    "90471": ("immunization admin", 20, 45), "97110": ("therapeutic exercise", 45, 110),
    "G0439": ("annual wellness visit, subsequent", 120, 210), "J1100": ("dexamethasone inj", 5, 25),
    "J3420": ("vitamin B12 inj", 10, 40), "A4253": ("glucose test strips", 30, 95),
    "81002": ("urinalysis non-auto", 6, 20), "87880": ("rapid strep test", 15, 45),
}


# ---------- value helpers ----------
def rand_date(rng, start, end):
    return start + timedelta(days=rng.randint(0, (end - start).days))


def fmt_date(rng, d):
    return rng.choice([
        d.strftime("%m/%d/%Y"), d.strftime("%m/%d/%y"), d.strftime("%B %d, %Y"),
        d.strftime("%d-%b-%Y"), d.strftime("%Y.%m.%d"), d.strftime("%b %d %Y"),
        f"{d.month}/{d.day}/{d.year}",
    ])


def fmt_money(rng, x):
    return rng.choice([f"${x:,.2f}", f"{x:.2f}", f"USD {x:,.2f}", f"${x:,.2f}",
                       f"{x:,.2f}" if x != int(x) else f"${int(x)}"])


def fmt_icd(rng, c):
    return c.replace(".", "") if rng.random() < 0.35 else c  # billing systems often drop the dot


def fmt_name(rng, first, last):
    return rng.choice([f"{last.upper()}, {first.upper()}", f"{first} {last}", f"{last}, {first}",
                       f"{first.upper()} {last.upper()}"])


def ocr_noise(rng, text, p=0.02):
    """Corrupt label/filler text only (values are inserted after)."""
    subs = {"O": "0", "l": "1", "I": "l", "S": "5", "e": "c", "a": "o"}
    return "".join(subs[ch] if ch in subs and rng.random() < p else ch for ch in text)


def make_claim(rng):
    first, last = rng.choice(FIRST), rng.choice(LAST)
    dob = rand_date(rng, date(1935, 1, 1), date(2018, 12, 31))
    dos = rand_date(rng, date(2025, 1, 1), date(2026, 10, 31))
    n_dx = rng.randint(1, 4)
    n_lines = rng.randint(1, 4)
    codes = rng.sample(list(PROCS), n_lines)
    lines = []
    for c in codes:
        _, lo, hi = PROCS[c]
        lines.append({"code": c, "charge": round(rng.uniform(lo, hi), rng.choice([0, 2]))})
    gold = {
        "patient_name": f"{first} {last}",
        "patient_dob": dob.isoformat(),
        "member_id": None if rng.random() < 0.12 else
        rng.choice(["W", "XHB", "MBR", "U", "ZGP"]) + "".join(rng.choices("0123456789", k=rng.randint(8, 10))),
        "payer": rng.choice(PAYERS),
        "provider_npi": "1" + "".join(rng.choices("0123456789", k=9)),
        "date_of_service": dos.isoformat(),
        "diagnosis_codes": rng.sample(ICD10, n_dx),
        "service_lines": lines,
        "total_charge": round(sum(l["charge"] for l in lines), 2),
    }
    # distractors that should NOT be extracted
    distract = {
        "referring_npi": "1" + "".join(rng.choices("0123456789", k=9)),
        "group_no": "GRP" + "".join(rng.choices("0123456789", k=6)),
        "phone": f"({rng.randint(200, 989)}) {rng.randint(200, 989)}-{rng.randint(1000, 9999)}",
        "prior_balance": round(rng.uniform(0, 400), 2),
        "copay": rng.choice([0, 10, 20, 25, 30, 40, 50]),
        "received": rand_date(rng, dos, dos + timedelta(days=30)),
        "claim_ref": "CLM-" + "".join(rng.choices("ABCDEFGHJKMNPQRSTUVWXYZ0123456789", k=8)),
    }
    return gold, distract, (first, last, dob, dos)


# ---------- NPI augmentation (v2) ----------
# v1 training data almost always listed the referring NPI before the billing NPI, so the model
# learned "take the last NPI". With NPI_AUG on, training docs vary both the labels and their order.
# "Attending" / "Referral" are deliberately excluded so the held-out fax format stays unseen.
NPI_AUG = False
BILL_LABELS = ["Billing provider NPI", "Rendering NPI", "Performing provider NPI", "Treating provider NPI",
               "Servicing NPI", "Billing NPI", "Provider NPI", "Rendering/billing NPI"]
REF_LABELS = ["Referring provider NPI", "Ordering provider NPI", "Ref MD NPI", "Referred by NPI",
              "Referring physician NPI", "Ordering NPI", "Consulting physician NPI"]


def npi_pair(rng, g, d, sep="\n"):
    pairs = [(rng.choice(BILL_LABELS), g["provider_npi"]), (rng.choice(REF_LABELS), d["referring_npi"])]
    rng.shuffle(pairs)
    return sep.join(f"{lab}{rng.choice([': ', ' ', ' # '])}{v}" for lab, v in pairs)


# ---------- templates ----------
def t1_cms1500(rng, g, d, raw):
    first, last, dob, dos = raw
    lines = "\n".join(
        f"24 {fmt_date(rng, dos)}  {fmt_date(rng, dos)}  11  {l['code']}  {chr(65 + i)}  {fmt_money(rng, l['charge'])}  1"
        for i, l in enumerate(g["service_lines"]))
    dx = "   ".join(f"{chr(65 + i)}. {fmt_icd(rng, c)}" for i, c in enumerate(g["diagnosis_codes"]))
    hdr = ocr_noise(rng, "HEALTH INSURANCE CLAIM FORM\nAPPROVED BY NATIONAL UNIFORM CLAIM COMMITTEE (NUCC) 02/12\n")
    return (hdr +
            f"{ocr_noise(rng, 'CARRIER')}: {g['payer'].upper()}\n"
            f"1a. {ocr_noise(rng, 'INSURED I.D. NUMBER')}: {g['member_id'] or ''}\n"
            f"2. {ocr_noise(rng, 'PATIENT NAME (Last, First, MI)')}: {last.upper()}, {first.upper()}\n"
            f"3. {ocr_noise(rng, 'PATIENT BIRTH DATE')}: {fmt_date(rng, dob)}   SEX [ ]M [ ]F\n"
            f"11. {ocr_noise(rng, 'INSURED GROUP NUMBER')}: {d['group_no']}\n"
            + (npi_pair(rng, g, d) + "\n" if NPI_AUG else
               f"17b. NPI {d['referring_npi']}  ({ocr_noise(rng, 'referring provider')})\n") +
            f"21. {ocr_noise(rng, 'DIAGNOSIS OR NATURE OF ILLNESS')}  ICD Ind. 0\n    {dx}\n"
            f"24A DOS FROM  TO  POS  CPT/HCPCS  DX PTR  CHARGES  UNITS\n{lines}\n"
            f"28. {ocr_noise(rng, 'TOTAL CHARGE')} {fmt_money(rng, g['total_charge'])}   "
            f"29. {ocr_noise(rng, 'AMOUNT PAID')} {fmt_money(rng, d['copay'])}\n"
            + (f"PH {d['phone']}\n" if NPI_AUG else
               f"33a. {ocr_noise(rng, 'BILLING PROVIDER NPI')} {g['provider_npi']}   PH {d['phone']}\n"))


def t2_email(rng, g, d, raw):
    first, last, dob, dos = raw
    items = "\n".join(f"  - {l['code']} ({PROCS[l['code']][0]}): {fmt_money(rng, l['charge'])}"
                      for l in g["service_lines"])
    mid = f"Member ID is {g['member_id']}." if g["member_id"] else "We don't have the member ID on file yet, patient will call in."
    return (f"Subject: Claim submission - {fmt_name(rng, first, last)}\n\n"
            f"Hi billing team,\n\nPlease submit the following to {g['payer']}. Patient {fmt_name(rng, first, last)} "
            f"(DOB {fmt_date(rng, dob)}) was seen on {fmt_date(rng, dos)}. {mid} "
            f"Group number {d['group_no']}.\n\nDx: {', '.join(fmt_icd(rng, c) for c in g['diagnosis_codes'])}\n"
            f"Services:\n{items}\n\nTotal billed {fmt_money(rng, g['total_charge'])}. Patient paid a "
            f"{fmt_money(rng, d['copay'])} copay at check-in and has a prior balance of {fmt_money(rng, d['prior_balance'])}.\n"
            + (npi_pair(rng, g, d, "; ") + ".\n\n" if NPI_AUG else
               f"Rendering/billing NPI {g['provider_npi']}; referred by Dr. {rng.choice(LAST)} (NPI {d['referring_npi']}).\n\n") +
            f"Thanks,\n{rng.choice(FIRST)}\nFront desk | {d['phone']}\n")


def t3_superbill(rng, g, d, raw):
    first, last, dob, dos = raw
    rows = "\n".join(f"[x] {l['code']:<6} {PROCS[l['code']][0]:<36} {fmt_money(rng, l['charge'])}"
                     for l in g["service_lines"])
    return (ocr_noise(rng, "=== ENCOUNTER FORM / SUPERBILL ===\n") +
            f"Pt: {fmt_name(rng, first, last)}    DOB: {fmt_date(rng, dob)}\n"
            f"Ins: {g['payer']}   ID#: {g['member_id'] or 'N/A'}   Grp: {d['group_no']}\n"
            + (f"Visit date: {fmt_date(rng, dos)}\n{npi_pair(rng, g, d)}\n\n" if NPI_AUG else
               f"Visit date: {fmt_date(rng, dos)}   Ref MD NPI: {d['referring_npi']}\n"
               f"{ocr_noise(rng, 'Provider NPI')}: {g['provider_npi']}\n\n") +
            f"PROCEDURES\n{rows}\n\n"
            f"ICD-10: {' / '.join(fmt_icd(rng, c) for c in g['diagnosis_codes'])}\n"
            f"Today's charges: {fmt_money(rng, g['total_charge'])}   Prev bal: {fmt_money(rng, d['prior_balance'])}   "
            f"Copay rec'd: {fmt_money(rng, d['copay'])}\n")


def t4_pipe(rng, g, d, raw):
    first, last, dob, dos = raw
    svc = ";".join(f"{l['code']}@{l['charge']}" for l in g["service_lines"])
    fields = [("REF", d["claim_ref"]), ("PAT", fmt_name(rng, first, last)), ("DOB", fmt_date(rng, dob)),
              ("PAYER", g["payer"]), ("MBR", g["member_id"] or ""), ("GRP", d["group_no"]),
              ("DOS", fmt_date(rng, dos)), ("RCVD", fmt_date(rng, d["received"])),
              (rng.choice(["BILL_NPI", "RENDER_NPI", "PERF_NPI", "PROV_NPI"]) if NPI_AUG else "BILL_NPI", g["provider_npi"]),
              (rng.choice(["REF_NPI", "ORDER_NPI", "REFERRING_NPI"]) if NPI_AUG else "REF_NPI", d["referring_npi"]),
              ("DX", ",".join(fmt_icd(rng, c) for c in g["diagnosis_codes"])), ("SVC", svc),
              ("TOT", f"{g['total_charge']:.2f}"), ("BAL_FWD", f"{d['prior_balance']:.2f}")]
    rng.shuffle(fields)
    return "|".join(f"{k}={v}" for k, v in fields) + "\n"


# ---- held-out templates (test only) ----
def t5_voicemail(rng, g, d, raw):
    first, last, dob, dos = raw
    svc = ", then ".join(f"code {' '.join(l['code'])} at {fmt_money(rng, l['charge'])}" for l in g["service_lines"])
    mid = f"member number {g['member_id']}" if g["member_id"] else "I couldn't find the member number"
    return (f"[Transcribed voicemail, received {fmt_date(rng, d['received'])}]\n"
            f"Yeah hi, this is {rng.choice(FIRST)} from the clinic, calling back at {d['phone']} about a claim for "
            f"{first} {last}, birthday {fmt_date(rng, dob)}, insured through {g['payer']}, {mid}. "
            f"Date of the visit was {fmt_date(rng, dos)}. Diagnoses were "
            f"{' and '.join(fmt_icd(rng, c) for c in g['diagnosis_codes'])}. We billed {svc}, "
            f"so {fmt_money(rng, g['total_charge'])} all together, not counting the old balance of "
            f"{fmt_money(rng, d['prior_balance'])}. Our NPI is {g['provider_npi']}, the referring doc's is "
            f"{d['referring_npi']}. Thanks, bye.\n")


def t6_fax(rng, g, d, raw):
    first, last, dob, dos = raw
    tbl = "\n".join(f"| {fmt_date(rng, dos)} | {l['code']} | {PROCS[l['code']][0]} | {fmt_money(rng, l['charge'])} |"
                    for l in g["service_lines"])
    return (ocr_noise(rng, f"FAX FROM: {d['phone']}  PAGE 1/1  {d['claim_ref']}\n"
                           "CONFIDENTIAL - PROTECTED HEALTH INFORMATION\n", 0.05) +
            f"RE: Reconsideration / corrected claim\n"
            f"Subscriber: {fmt_name(rng, first, last)} | Born {fmt_date(rng, dob)}\n"
            f"Plan: {g['payer']} | Subscriber #: {g['member_id'] or '(pending)'} | Group {d['group_no']}\n"
            f"Attending NPI {g['provider_npi']} | Referral NPI {d['referring_npi']}\n"
            f"Problem list: {'; '.join(fmt_icd(rng, c) for c in g['diagnosis_codes'])}\n"
            f"| DOS | Code | Description | Amount |\n{tbl}\n"
            f"Sum of charges this claim: {fmt_money(rng, g['total_charge'])}\n")


TRAIN_T = [t1_cms1500, t2_email, t3_superbill, t4_pipe]
HELDOUT_T = [t5_voicemail, t6_fax]

SYSTEM = (
    "You extract structured data from medical insurance claim documents. "
    "Return ONLY a JSON object with exactly these keys:\n"
    '{"patient_name": "First Last", "patient_dob": "YYYY-MM-DD", "member_id": string or null, '
    '"payer": string, "provider_npi": "10-digit billing/rendering NPI (not referring)", '
    '"date_of_service": "YYYY-MM-DD", "diagnosis_codes": ["ICD-10 with dot, e.g. E11.9"], '
    '"service_lines": [{"code": "CPT/HCPCS", "charge": number}], '
    '"total_charge": number (sum of this claim\'s service charges only)}\n'
    "Use null for anything not present. Do not include prior balances, copays, or referring-provider NPIs."
)


def make_example(rng, templates, tag):
    gold, distract, raw = make_claim(rng)
    t = rng.choice(templates)
    doc = t(rng, gold, distract, raw)
    return {"template": t.__name__, "split_tag": tag, "document": doc, "gold": gold}


def to_chat(ex):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": ex["document"]},
        {"role": "assistant", "content": json.dumps(ex["gold"])},
    ]}


def main():
    """--npi-aug writes v2 training data to data/sft_v2 and leaves data/test.jsonl untouched,
    so v1 and v2 models are scored on exactly the same test claims."""
    import sys
    global NPI_AUG
    aug = "--npi-aug" in sys.argv
    out = Path("data")
    out.mkdir(exist_ok=True)
    rng = random.Random(42)
    NPI_AUG = aug
    train = [make_example(rng, TRAIN_T, "in_dist") for _ in range(2000)]
    valid = [make_example(rng, TRAIN_T, "in_dist") for _ in range(200)]
    NPI_AUG = False
    sft = out / ("sft_v2" if aug else "sft")
    sft.mkdir(exist_ok=True)
    for name, rows in [("train", train), ("valid", valid)]:
        with open(sft / f"{name}.jsonl", "w") as f:  # mlx-lm chat format
            for ex in rows:
                f.write(json.dumps(to_chat(ex)) + "\n")
    if aug:
        print(f"train={len(train)} valid={len(valid)} -> {sft} (test set unchanged)")
        return
    test = ([make_example(rng, TRAIN_T, "in_dist") for _ in range(150)] +
            [make_example(rng, HELDOUT_T, "held_out") for _ in range(150)])
    with open(out / "test.jsonl", "w") as f:  # raw docs + gold for evaluation
        for ex in test:
            f.write(json.dumps(ex) + "\n")
    print(f"train={len(train)} valid={len(valid)} test={len(test)}")


if __name__ == "__main__":
    main()
