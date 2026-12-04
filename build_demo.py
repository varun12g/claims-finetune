"""Package saved evaluation outputs into demo/demo.json for the interactive demo page.

Uses the "+ retry" runs as each fine-tuned model's final answer; when a claim was retried,
the first (greedy) attempt is kept too so the page can show what went wrong.
No model is run here: every output is exactly what was scored in results/.
"""
import json
from pathlib import Path

from evaluate import FIELDS, SCALARS, norm_scalar, norm_set

RUNS = [  # (key in page, label, results file, first-attempt file or None)
    ("base", "Base model", "baseline", None),
    ("v1", "Fine-tuned v1", "finetuned_fused_retry", "finetuned_fused"),
    ("v2", "Fine-tuned v2", "finetuned_v2_fused_retry", "finetuned_v2_fused"),
]
SUMMARIES = {"base": "baseline", "v1": "finetuned_fused_retry", "v2": "finetuned_v2_fused_retry"}

# Hand-picked claims, each showing one behaviour (verified against the data in check_featured()).
FEATURED = [
    (18, "The core win",
     "The form drops the dots from the ICD-10 codes (R109 for R10.9) and prints the name LAST, FIRST. The base "
     "model copies both as written; both fine-tuned models apply the billing conventions and get every field right."),
    (150, "The v1 regression, fixed in v2",
     "A fax format never seen in training, listing \"Attending NPI\" before \"Referral NPI\". v1 learned a shortcut "
     "(take the last NPI) and picks the referring doctor. v2 was retrained with NPI labels and order varied, "
     "and gets it right."),
    (24, "Stuck in a loop, recovered by retry",
     "v2's first attempt repeats one diagnosis code until it runs out of tokens, so its output is not valid JSON "
     "(open its raw first attempt below). The validation layer retries once with a repetition penalty, and the "
     "second answer is fully correct."),
    (193, "A retry can invent values",
     "v2 looped here too. The retry produced valid JSON, but added two diagnosis codes the caller never said, and "
     "one of them, G0439, is a procedure code. Separately, the base model's total is off by exactly $1. A code-set "
     "lookup and a sum check would flag both."),
    (269, "Where every model still slips",
     "Codes are read out digit by digit. The fine-tuned models turn \"J 1 1 0 0\" into J11100, which is not a valid "
     "code; the base model gets that right but leaves Z1231 without its dot. All three need a human or a "
     "validation check here."),
]


def load(name):
    return [json.loads(l) for l in open(f"results/{name}.jsonl")]


def fmt(field, v):
    if v is None:
        return None
    if field == "diagnosis_codes":
        return ", ".join(map(str, v)) if isinstance(v, list) else str(v)
    if field == "service_lines":
        if not isinstance(v, list):
            return str(v)
        out = []
        for l in v:
            if isinstance(l, dict):
                c = l.get("charge")
                try:
                    c = f"${float(c):,.2f}"
                except (TypeError, ValueError):
                    c = str(c)
                out.append(f"{l.get('code')}\u00a0·\u00a0{c}")
        return "\n".join(out)
    if field == "total_charge":
        try:
            return f"${float(v):,.2f}"
        except (TypeError, ValueError):
            return str(v)
    return str(v)


def status(field, gold, pred):
    if pred is None:
        return "nojson"
    if field in SCALARS:
        g, p = norm_scalar(field, gold.get(field)), norm_scalar(field, pred.get(field))
        if g == p:
            return "ok"
        return "missed" if p is None else ("extra" if g is None else "wrong")
    g, p = norm_set(field, gold.get(field)), norm_set(field, pred.get(field))
    return "ok" if g == p else "wrong"


def main():
    docs = [json.loads(l) for l in open("data/test.jsonl")]
    data = {k: load(f) for k, _, f, _ in RUNS}
    first = {k: load(f) for k, _, _, f in RUNS if f}
    claims = []
    for i, d in enumerate(docs):
        c = {"id": i, "fmt": d["template"].split("_", 1)[1], "seen": d["split_tag"] == "in_dist",
             "doc": d["document"], "gold": {f: fmt(f, d["gold"].get(f)) for f in FIELDS}, "runs": {}}
        for k, _, _, fa in RUNS:
            r = data[k][i]
            run = {"vals": {f: fmt(f, (r["pred"] or {}).get(f)) for f in FIELDS},
                   "st": {f: status(f, d["gold"], r["pred"]) for f in FIELDS},
                   "exact": r["exact"], "sec": round(r["latency_s"], 2), "tok": r["gen_tokens"],
                   "raw": r["raw_output"], "retried": r.get("retried", False)}
            if run["retried"]:
                run["first_raw"] = first[k][i]["raw_output"]
            c["runs"][k] = run
        claims.append(c)

    summ = {}
    for k, f in SUMMARIES.items():
        s = json.load(open(f"results/{f}_summary.json"))
        summ[k] = {m: s["overall"].get(m, 0.0) for m in ("micro_f1", "doc_exact_match", "json_valid_rate",
                                                 "avg_latency_s", "docs_per_minute", "retry_rate")}
        summ[k]["exact_unseen"] = s["held_out"]["doc_exact_match"]
        summ[k]["field_f1"] = s["overall"]["per_field_f1"]

    out = {"runs": [{"key": k, "label": lab} for k, lab, _, _ in RUNS], "fields": FIELDS,
           "summary": summ, "featured": [{"id": i, "title": t, "story": s} for i, t, s in FEATURED],
           "claims": claims}
    Path("demo").mkdir(exist_ok=True)
    Path("demo/demo.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote demo/demo.json ({Path('demo/demo.json').stat().st_size / 1e6:.2f} MB)")
    write_standalone(out)
    check_featured(claims)


def write_standalone(out):
    """demo/standalone.html: index.html with the data embedded, so it opens by double-click (file://),
    where browsers block fetch() of demo.json. Regenerated on every build."""
    page = Path("demo/index.html").read_text()
    blob = json.dumps(out, separators=(",", ":")).replace("</", "<\\/")  # never close the script early
    marker = "<script>\n{"
    assert page.count(marker) == 1, "main script marker not found in demo/index.html"
    page = page.replace(marker, f"<script>window.DEMO_DATA={blob};</script>\n{marker}")
    Path("demo/standalone.html").write_text(page)
    print(f"wrote demo/standalone.html ({Path('demo/standalone.html').stat().st_size / 1e6:.2f} MB)")


def check_featured(claims):
    """Print each featured claim's per-model outcome, to confirm the stories match the data."""
    for i, t, _ in FEATURED:
        c = claims[i]
        row = []
        for k in ("base", "v1", "v2"):
            r = c["runs"][k]
            bad = [f for f, s in r["st"].items() if s != "ok"]
            row.append(f"{k}: {'OK' if not bad else 'wrong ' + ','.join(bad)}{' (retried)' if r['retried'] else ''}")
        print(f"#{i} [{c['fmt']}] {t}\n   " + " | ".join(row))


if __name__ == "__main__":
    main()
