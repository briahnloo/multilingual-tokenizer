"""Paper-style figures from the result files (static PNG, light background).

fig1_init_cost.png   bpb above stock at initialization, best path, by language and output-row rule (E08-E11)
fig2_probe_kl.png    KL from stock after a new token, by arm (E13, E14)
fig3_distill_kl.png  distillation loss per step (E14)
fig4_loss_vs_belebele.png  two-path bpb gap vs answer-letter accuracy, trained arms (E12, E15, E16)
Colors: the first three categorical slots of the dataviz skill's validated default palette.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
PAPER = "--paper" in sys.argv  # column-width versions for the LaTeX paper, no titles (captions carry them)
K = 0.52 if PAPER else 1.0
if PAPER:
    F = F / "paper"
F.mkdir(parents=True, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "font.size": 7 if PAPER else 10, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True})


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def best_gap(d):
    b = d["bpb"]
    return min(b["canonical"], b["original_path"], b["two_path_bound"]) - b["stock"]


# Figure 1
langs = [("hye_Armn", "Armenian"), ("amh_Ethi", "Amharic"), ("tam_Taml", "Tamil"), ("tel_Telu", "Telugu")]
files = {"Tied (repo)": lambda l: "E08_mass_hye_tied_init_v2.json" if l == "hye_Armn" else f"E09_mass_{l}_tied_init.json",
         "Untied, Hewitt": lambda l: f"E10_mass_{l}_untied_init.json",
         "Untied, first piece": lambda l: f"E11_mass_{l}_firstpiece_init.json"}
fig, ax = plt.subplots(figsize=(6.4 * K, 3.2 * K * (1.25 if PAPER else 1)), dpi=200)
w = 0.26
for k, (arm, fn) in enumerate(files.items()):
    vals = [best_gap(load(fn(l))) for l, _ in langs]
    xs = [i + (k - 1) * w for i in range(len(langs))]
    ax.bar(xs, vals, w - 0.03, color=C[k], label=arm)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.01, f"{v:+.2f}" if abs(v) >= 0.005 else "0.00", ha="center", va="bottom", fontsize=6 if PAPER else 7.5, color=TEXT)
ax.set_xticks(range(len(langs)), [n for _, n in langs])
ax.set_ylabel("bits per byte above stock")
PAPER or ax.set_title("Cost of each output-row rule before training (best of two paths)", fontsize=10, color=TEXT, loc="left")
ax.set_ylim(0, 0.8 if PAPER else 0.72)
ax.legend(frameon=False, fontsize=6 if PAPER else 8, loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.2)
fig.tight_layout(); fig.savefig(F / "fig1_init_cost.png"); fig.savefig(F / "fig1_init_cost.pdf"); plt.close(fig)

# Figure 2
arms = [("At initialization", "E13_probe_hye_init.json"), ("Tied, trained", "E13_probe_hye_tied_trained205k.json"),
        ("Untied, trained", "E13_probe_hye_untied_trained205k.json"), ("Distilled input rows", "E14_probe_hye_distilled.json")]
arms = [(n, load(f)) for n, f in arms if load(f)]
fig, ax = plt.subplots(figsize=(6.4 * K, 3.0 * K * (1.25 if PAPER else 1)), dpi=200)
for k, key in enumerate(["after_new", "after_orig"]):
    vals = [d["passage_shared_boundaries"][key]["kl_stock_to_ext_nats"] for _, d in arms]
    xs = [i + (k - 0.5) * 0.36 for i in range(len(arms))]
    ax.bar(xs, vals, 0.33, color=C[k], label="after a new token" if k == 0 else "after an original token")
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6 if PAPER else 7.5, color=TEXT)
ax.set_xticks(range(len(arms)), [n for n, _ in arms])
ax.set_ylabel("KL from stock (nats)")
PAPER or ax.set_title("How differently the extended model reads Armenian text (40 passages)", fontsize=10, color=TEXT, loc="left")
ax.set_ylim(0, max(d["passage_shared_boundaries"]["after_new"]["kl_stock_to_ext_nats"] for _, d in arms) * 1.25)
ax.legend(frameon=False, fontsize=6.5 if PAPER else 8, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig(F / "fig2_probe_kl.png"); fig.savefig(F / "fig2_probe_kl.pdf"); plt.close(fig)

# Figure 3
cfg = load("E14_train_distilled_config.json")
if cfg:
    fig, ax = plt.subplots(figsize=(6.4 * K, 2.6 * K * (1.25 if PAPER else 1)), dpi=200)
    ax.plot(range(len(cfg["losses"])), cfg["losses"], color=C[0], lw=2)
    ax.set_xlabel("step (4 chunks of about 800 characters each)"); ax.set_ylabel("KL to stock (nats)")
    PAPER or ax.set_title("Distilling new input rows (E14)", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout(); fig.savefig(F / "fig3_distill_kl.png"); fig.savefig(F / "fig3_distill_kl.pdf"); plt.close(fig)
print("figures written to", F)

# Figure 4: loss vs comprehension, Armenian. Note: the distilled arm saw 215K distillation tokens plus 205K LM tokens.
pts = [("Stock", None, "E17_letter900_hye_stock.json"),
       ("Tied, trained", "E15_mass_hye_tied_trained205k_120p.json", "E17_letter900_hye_tied_trained205k.json"),
       ("Untied, trained", "E15_mass_hye_untied_trained205k_120p.json", "E17_letter900_hye_untied_trained205k.json"),
       ("Distilled + output", "E16_mass_hye_distilled_then_output_120p.json", "E17_letter900_hye_distilled.json")]
if all(load(l) and (m is None or load(m)) for _, m, l in pts):
    fig, ax = plt.subplots(figsize=(5.6 * K, 3.4 * K * (1.25 if PAPER else 1)), dpi=200)
    ax.grid(True, axis="both")
    for i, (name, m, l) in enumerate(pts):
        x = 0.0 if m is None else load(m)["bpb"]["two_path_bound"] - load(m)["bpb"]["stock"]
        y_raw, y_pc = 100 * load(l)["accuracy"], 100 * load(l)["accuracy_prior_corrected"]
        col = C[0] if m else TEXT2
        ax.plot([x, x], [y_raw, y_pc], color=col, lw=1, zorder=2)
        ax.scatter([x], [y_raw], s=18 if PAPER else 40, facecolor="white", edgecolor=col, linewidth=1.5, zorder=3,
                   label="raw" if i == 1 else None)
        ax.scatter([x], [y_pc], s=18 if PAPER else 40, color=col, edgecolor="white", linewidth=1.5, zorder=4,
                   label="letter-bias corrected" if i == 1 else None)
        dx, dy, ha, yref = [(7, -3, "left", (y_raw + y_pc) / 2), (0, -11, "center", min(y_raw, y_pc)),
                            (0, -11, "center", min(y_raw, y_pc)), (0, 6, "center", max(y_raw, y_pc))][i]
        ax.annotate(name, (x, yref), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=6.5 if PAPER else 8, color=TEXT)
    ax.legend(frameon=False, fontsize=6 if PAPER else 8, loc="lower left")
    ax.axhline(25, color=TEXT2, lw=1, ls=(0, (3, 3)))
    ax.text(0.295, 24.0, "chance", fontsize=6 if PAPER else 7.5, color=TEXT2, ha="right", va="top")
    ax.set_xlim(-0.02, 0.3); ax.set_ylim(18, 35)
    ax.set_xlabel("bits per byte above stock (two-path, 120 passages)")
    ax.set_ylabel("answer-letter Belebele, 900 q. (%)")
    PAPER or ax.set_title("Loss and comprehension after new-row training (Armenian)", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout(); fig.savefig(F / "fig4_loss_vs_belebele.png"); fig.savefig(F / "fig4_loss_vs_belebele.pdf"); plt.close(fig)
