"""Compare baseline vs fine-tuned v1 vs v2 (all fused): writes results/comparison.png,
results/training_loss.png and REPORT.md. Runs without v2 results too (two-way comparison)."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# categorical slots 1-3, in fixed order
ALL = [("baseline", "Baseline (base model)", "#257de0"),
       ("finetuned_fused", "v1", "#f47230"),
       ("finetuned_v2_fused", "v2 (NPI fix)", "#00b894"),
       ("finetuned_fused_retry", "v1 + retry", "#f47230"),
       ("finetuned_v2_fused_retry", "v2 + retry", "#00b894")]
ALL = [r for r in ALL if Path(f"results/{r[0]}_summary.json").exists()]
S = {k: json.load(open(f"results/{k}_summary.json")) for k, _, _ in ALL}
# chart: baseline + the latest variant of each model version (retry runs when present)
_has_retry = "finetuned_v2_fused_retry" in S
RUNS = [r for r in ALL if r[0] == "baseline" or r[0].endswith("_retry") == _has_retry]
b = S["baseline"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.5, 1, 1.1]})


def bars(ax, labels, getter, title, fmt="{:.3f}", xmax=None):
    n = len(RUNS)
    h = 0.8 / n
    for j, (key, name, color) in enumerate(RUNS):
        vals = [getter(S[key], lab) for lab in labels]
        ys = [i - 0.4 + h * (j + 0.5) for i in range(len(labels))]
        ax.barh(ys, [v - 0 for v in vals], h - 0.03, color=color, label=name)
        for y, v in zip(ys, vals):
            ax.text(v, y, " " + fmt.format(v), va="center", fontsize=7.5, color=TEXT2 if j < n - 1 else TEXT)
    ax.set_yticks(range(len(labels))); ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if xmax:
        ax.set_xlim(0, xmax)
    return ax


fields = list(b["overall"]["per_field_f1"])
bars(axes[0], fields, lambda s, k: s["overall"]["per_field_f1"][k],
     "F1 by field (all 300 test claims)", xmax=1.15).set_yticklabels(fields)

acc = [("Micro-F1 · overall", "overall", "micro_f1"), ("Micro-F1 · seen formats", "in_dist", "micro_f1"),
       ("Micro-F1 · unseen formats", "held_out", "micro_f1"), ("Exact-match docs · overall", "overall", "doc_exact_match"),
       ("Exact-match · unseen formats", "held_out", "doc_exact_match")]
amap = {a[0]: a[1:] for a in acc}
bars(axes[1], [a[0] for a in acc], lambda s, k: s[amap[k][0]][amap[k][1]],
     "Accuracy", xmax=1.2).set_yticklabels([a[0] for a in acc])

eff = {"Seconds per claim": lambda s: s["overall"]["avg_latency_s"],
       "Output tokens per claim ÷ 100": lambda s: s["overall"]["avg_output_tokens"] / 100}
bars(axes[2], list(eff), lambda s, k: eff[k](s), "Efficiency (lower is better)",
     fmt="{:.2f}").set_yticklabels(list(eff))

hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, loc="upper center", ncol=len(RUNS), frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("results/comparison.png", dpi=150, facecolor="white")


# ---- training curves (validation loss per version) ----
def read_val(path):
    if not Path(path).exists():
        return []
    log = re.sub(r"\x1b\[[0-9;]*m", "", Path(path).read_text())
    return [(int(m[0]), float(m[1])) for m in re.findall(r"^\s+(\d+)\s+val ([\d.]+)", log, re.M)]


fig2, ax = plt.subplots(figsize=(7, 3.6))
for path, name, color in [("results/train.log", "v1 validation loss", "#f47230"),
                          ("results/train_v2.log", "v2 validation loss", "#00b894")]:
    va = read_val(path)
    if va:
        ax.plot(*zip(*va), color=color, lw=2, marker="o", ms=8, label=name)
ax.set_yscale("log"); ax.set_xlabel("Iteration"); ax.set_ylabel("Loss (log scale)")
ax.set_title("LoRA validation loss", loc="left", color=TEXT)
ax.grid(color=GRID, lw=0.8); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig2.tight_layout(); fig2.savefig("results/training_loss.png", dpi=150, facecolor="white")


# ---- markdown report ----
def pct(x): return f"{100 * x:.1f}%"
def num(x): return f"{x:.2f}"


def row(name, key, sub="overall", fmtf=pct):
    vals = [S[k][sub].get(key, 0.0) for k, _, _ in ALL]
    return "| " + " | ".join([name, *map(fmtf, vals)]) + " |"


hdr = ["Metric", *[n for _, n, _ in ALL]]
lines = [
    "# Claim extraction: Qwen3-4B base vs. LoRA fine-tuned", "",
    "Test set: 300 synthetic medical claims (150 in formats seen in training, 150 in two formats never seen). "
    "All fine-tuned models are evaluated with the adapter fused into the weights.", "",
    "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr),
    row("Micro-F1 (all fields)", "micro_f1"), row("Precision", "micro_precision"), row("Recall", "micro_recall"),
    row("Micro-F1 · seen formats", "micro_f1", "in_dist"), row("Micro-F1 · unseen formats", "micro_f1", "held_out"),
    row("Documents 100% correct", "doc_exact_match"),
    row("Documents 100% correct · unseen formats", "doc_exact_match", "held_out"),
    row("Valid JSON", "json_valid_rate"),
    row("Seconds per claim", "avg_latency_s", fmtf=num), row("Output tokens per claim", "avg_output_tokens", fmtf=num),
    row("Claims per minute", "docs_per_minute", fmtf=num), row("Claims retried", "retry_rate"), "",
    "\"+ retry\": when an output is not valid JSON, regenerate once with repetition penalty 1.1 "
    "(time and tokens of both attempts counted). Without retry, decoding is greedy with no penalty.", "",
    "## F1 by field", "", "| Field | " + " | ".join(n for _, n, _ in ALL) + " |", "|---|" + "---|" * len(ALL),
    *["| " + " | ".join([k, *[f"{S[r]['overall']['per_field_f1'][k]:.3f}" for r, _, _ in ALL]]) + " |"
      for k in fields], "",
    "![comparison](results/comparison.png)", "", "![training loss](results/training_loss.png)", "",
]
findings = Path("FINDINGS.md")
if findings.exists():
    lines.append(findings.read_text())
Path("REPORT.md").write_text("\n".join(lines))
print("\n".join(lines[:30]))
