"""kernel_exp_summary.py EVAL_JSON: CuTe variants vs default, median us, paired step-by-step change, status."""
import json, statistics, sys, collections
d = json.load(open(sys.argv[1]))
rows = d["rows"]
st = collections.Counter((r["backend"], r["status"]) for r in rows)
print("status:", dict(st), " max rel err:",
      {b: max(r["rel_err_max"] for r in rows if r["backend"] == b and "rel_err_max" in r) for b in {r["backend"] for r in rows}})
V = ["cute", "cute_cp", "cute_rec", "cute_rec_cp"]
by = {(r["backend"], r["mode"], r["layer"], r["M"]): r for r in rows if r["status"] == "ok"}
for mode in ("independent", "chain"):
    print(f"\n{mode}: median us over 5 layers x 64 steps; [paired change vs cute: median over steps of (v/cute - 1), and layers where faster]")
    print("| M | " + " | ".join(V) + " |")
    print("|---|" + "---|" * len(V))
    Ms = sorted({k[3] for k in by})
    for M in Ms:
        cells = []
        for v in V:
            us = [u for L in (1, 7, 13, 20, 26) for u in by[(v, mode, L, M)]["us"]]
            cell = f"{statistics.median(us):.1f}"
            if v != "cute":
                rat = [a / b - 1 for L in (1, 7, 13, 20, 26)
                       for a, b in zip(by[(v, mode, L, M)]["us"], by[("cute", mode, L, M)]["us"])]
                lw = sum(statistics.median(by[(v, mode, L, M)]["us"]) < statistics.median(by[("cute", mode, L, M)]["us"])
                         for L in (1, 7, 13, 20, 26))
                cell += f" [{100 * statistics.median(rat):+.1f}%, {lw}/5]"
            cells.append(cell)
        print(f"| {M} | " + " | ".join(cells) + " |")
