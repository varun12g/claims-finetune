"""Run a model over the test claims and score field-level precision / recall / F1 plus speed.

usage: python evaluate.py --name baseline
       python evaluate.py --name finetuned --adapter adapters
"""
import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors

from gen_data import SYSTEM

MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
SCALARS = ["patient_name", "patient_dob", "member_id", "payer", "provider_npi", "date_of_service", "total_charge"]
FIELDS = SCALARS + ["diagnosis_codes", "service_lines"]


# ---------- parsing & normalisation ----------
def parse_json(text):
    text = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def money(x):
    if x is None or x == "":
        return None
    try:
        return round(float(str(x).replace("$", "").replace(",", "").replace("USD", "").strip()), 2)
    except ValueError:
        return str(x)


def norm_scalar(field, v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a")):
        return None
    if field == "total_charge":
        return money(v)
    s = " ".join(str(v).split())
    return s.upper() if field == "member_id" else s.lower()


def norm_set(field, v):
    if not isinstance(v, list):
        return set()
    if field == "diagnosis_codes":
        return {str(c).strip().upper() for c in v}
    out = set()
    for line in v:
        if isinstance(line, dict):
            out.add((str(line.get("code", "")).strip().upper(), money(line.get("charge"))))
    return out


def score_doc(gold, pred):
    """Return {field: (tp, fp, fn)} for one document."""
    pred = pred or {}
    res = {}
    for f in SCALARS:
        g, p = norm_scalar(f, gold.get(f)), norm_scalar(f, pred.get(f))
        if g is None and p is None:
            res[f] = (0, 0, 0)
        elif g == p:
            res[f] = (1, 0, 0)
        else:
            res[f] = (0, int(p is not None), int(g is not None))
    for f in ["diagnosis_codes", "service_lines"]:
        g, p = norm_set(f, gold.get(f)), norm_set(f, pred.get(f))
        res[f] = (len(g & p), len(p - g), len(g - p))
    return res


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def summarize(rows):
    tot = {f: [0, 0, 0] for f in FIELDS}
    for r in rows:
        for f, (tp, fp, fn) in r["scores"].items():
            tot[f][0] += tp; tot[f][1] += fp; tot[f][2] += fn
    micro = [sum(t[i] for t in tot.values()) for i in range(3)]
    p, r, f1 = prf(*micro)
    n = len(rows)
    return {
        "n_docs": n,
        "micro_precision": p, "micro_recall": r, "micro_f1": f1,
        "doc_exact_match": sum(r_["exact"] for r_ in rows) / n,
        "json_valid_rate": sum(r_["valid_json"] for r_ in rows) / n,
        "per_field_f1": {f: prf(*tot[f])[2] for f in FIELDS},
        "avg_latency_s": sum(r_["latency_s"] for r_ in rows) / n,
        "avg_output_tokens": sum(r_["gen_tokens"] for r_ in rows) / n,
        "avg_gen_tps": sum(r_["gen_tps"] for r_ in rows) / n,
        "docs_per_minute": 60 * n / sum(r_["latency_s"] for r_ in rows),
        "retry_rate": sum(r_.get("retried", False) for r_ in rows) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=MODEL, help="model path or HF id (e.g. a fused model dir)")
    ap.add_argument("--retry-penalty", type=float, default=0.0,
                    help="if > 0: when the output is not valid JSON, regenerate once with this repetition "
                         "penalty (latency and tokens of both attempts are counted)")
    args = ap.parse_args()

    model, tok = load(args.model, adapter_path=args.adapter)
    tests = [json.loads(l) for l in open("data/test.jsonl")][: args.limit]
    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)

    rows = []
    for i, ex in enumerate(tests):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["document"]}],
            add_generation_prompt=True, tokenize=False)
        def run(**kw):
            text, last = "", None
            for resp in stream_generate(model, tok, prompt, max_tokens=600, **kw):
                text += resp.text
                last = resp
            return text, last

        t0 = time.perf_counter()
        text, last = run()
        gen_tokens = last.generation_tokens
        pred = parse_json(text)
        retried = False
        if pred is None and args.retry_penalty > 0:
            retried = True
            lp = make_logits_processors(repetition_penalty=args.retry_penalty, repetition_context_size=20)
            text, last = run(logits_processors=lp)
            gen_tokens += last.generation_tokens
            pred = parse_json(text)
        latency = time.perf_counter() - t0
        scores = score_doc(ex["gold"], pred)
        rows.append({
            "template": ex["template"], "split_tag": ex["split_tag"], "gold": ex["gold"], "raw_output": text,
            "pred": pred, "valid_json": pred is not None, "scores": scores,
            "exact": all(fp == 0 and fn == 0 for _, fp, fn in scores.values()),
            "latency_s": latency, "gen_tokens": gen_tokens, "retried": retried, "gen_tps": last.generation_tps,
        })
        if (i + 1) % 25 == 0:
            s = summarize(rows)
            print(f"[{args.name}] {i + 1}/{len(tests)}  micro-F1={s['micro_f1']:.3f}  "
                  f"exact={s['doc_exact_match']:.2f}  {s['avg_latency_s']:.2f}s/doc", flush=True)

    summary = {"overall": summarize(rows)}
    for tag in ("in_dist", "held_out"):
        sub = [r for r in rows if r["split_tag"] == tag]
        if sub:
            summary[tag] = summarize(sub)
    with open(out_dir / f"{args.name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / f"{args.name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
