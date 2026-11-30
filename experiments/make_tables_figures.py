from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coralink.data import load_cora  # noqa: E402

RES, FIG, TAB = ROOT / "results", ROOT / "figures", ROOT / "results" / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True, parents=True)

BASE_ORDER = ["Random", "Popularity", "Text (TF-IDF)"]
WALKS = ["PR", "PPR", "RWR"]
EXP1_ORDER = [(m, "-") for m in BASE_ORDER] + [(m, g) for g in ("directed", "undirected") for m in WALKS]
# One fixed color per method in every figure (validated categorical palette, light mode).
COLOR = {"PPR": "#257de0", "RWR": "#f47230", "Text (TF-IDF)": "#00b894", "PR": "#f2a600",
         "Popularity": "#8c8c8c", "Random": "#c4c4c4"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "savefig.dpi": 200, "savefig.bbox": "tight"})
KEY: list[str] = []  # lines for key_numbers.md


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def pval(p):
    return "n/a (identical)" if not np.isfinite(p) else f"{p:.1e}"


def write_table(df: pd.DataFrame, name: str):
    df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8")
    (TAB / f"{name}.md").write_text(df.to_markdown(index=False), encoding="utf-8")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def rr(rank):
    rank = np.asarray(rank, dtype=float)
    return np.where(np.isfinite(rank), 1.0 / rank, 0.0)


# --------------------------------------------------------------------------- #
# Data description (report section 2)
# --------------------------------------------------------------------------- #
def data_stats():
    cora = load_cora()
    n, e = cora.n, cora.edges
    out = np.bincount(e[:, 0], minlength=n)
    inn = np.bincount(e[:, 1], minlength=n)
    es = set(map(tuple, e.tolist()))
    rows = [
        ("Papers (nodes)", n),
        ("Citations (directed edges, citing -> cited)", len(e)),
        ("Vocabulary (binary word features)", cora.words.shape[1]),
        ("Topics (classes)", len(cora.label_names)),
        ("Max / mean references per paper (inside corpus)", f"{out.max()} / {out.mean():.2f}"),
        ("Max citations received", int(inn.max())),
        ("Dead ends (cite nothing in corpus)", int((out == 0).sum())),
        ("Never cited", int((inn == 0).sum())),
        ("Mutually citing pairs", sum((b, a) in es for a, b in es) // 2),
        ("Edges between papers of the same topic", f"{(cora.labels[e[:, 0]] == cora.labels[e[:, 1]]).mean():.1%}"),
        ("Exp 1 eligible query papers (>= 2 references)", int((out >= 2).sum())),
    ]
    write_table(pd.DataFrame(rows, columns=["Statistic", "Value"]), "data_stats")
    cls = pd.Series(cora.labels).value_counts().sort_index()
    write_table(pd.DataFrame({"Topic": cora.label_names, "Papers": cls.values,
                              "Share": [f"{v / n:.1%}" for v in cls.values]}), "data_class_counts")


# --------------------------------------------------------------------------- #
# Exp 1
# --------------------------------------------------------------------------- #
def exp1():
    p = pd.read_csv(RES / "exp1_test_per_query.csv")
    p["graph"] = p["graph"].fillna("-")
    p["rr"] = rr(p["rank"])
    p["hit10"] = p["rank"] <= 10
    sel = pd.read_csv(RES / "exp1_selected_beta.csv")
    grid = pd.read_csv(RES / "exp1_beta_grid.csv")
    grid["graph"] = grid["graph"].fillna("-")

    def met(d):
        r = d["rank"].to_numpy()
        return pd.Series({"Recall@10": (r <= 10).mean(),
                          "NDCG@10": np.where(r <= 10, 1 / np.log2(r + 1), 0).mean(),
                          "Recall@20": (r <= 20).mean(), "MRR": rr(r).mean()})

    per_rep = p.groupby(["method", "graph", "rep"]).apply(met, include_groups=False).reset_index()
    # Coverage@10 comes from the grid (it is a property of all top-10 lists, not of one query)
    gt = grid[grid.part == "test"]
    cov = pd.concat([gt[gt.method.isin(BASE_ORDER)],
                     gt.merge(sel[["rep", "method", "graph", "beta"]], on=["rep", "method", "graph", "beta"])])
    per_rep = per_rep.merge(cov[["method", "graph", "rep", "Coverage@10"]], on=["method", "graph", "rep"])
    per_rep.to_csv(RES / "exp1_test_per_rep.csv", index=False)

    cols = ["Recall@10", "NDCG@10", "Recall@20", "MRR", "Coverage@10"]
    rows = []
    for m, g in EXP1_ORDER:
        d = per_rep[(per_rep.method == m) & (per_rep.graph == g)]
        b = sel[(sel.method == m) & (sel.graph == g)].beta
        rows.append({"Method": m, "Graph": g, "beta (per repeat)": "-" if b.empty else "/".join(f"{x:g}" for x in b),
                     **{c: fmt(d[c].mean(), d[c].std(ddof=1)) for c in cols}})
    write_table(pd.DataFrame(rows), "exp1_main_results")

    _fig_exp1_main(per_rep)
    _beta_sensitivity(grid)
    _wilcoxon(p)
    _long_tail(p)
    _reachability(p)
    _equivalence()
    _mutual_pairs(p)
    _runtime()


def _fig_exp1_main(per_rep):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, metric in zip(axes, ("Recall@10", "MRR")):
        for i, (m, g) in enumerate(EXP1_ORDER):
            d = per_rep[(per_rep.method == m) & (per_rep.graph == g)][metric]
            ax.bar(i, d.mean(), width=0.7, color=COLOR[m], edgecolor="white", linewidth=2,
                   hatch="////" if g == "directed" else None)
            ax.errorbar(i, d.mean(), yerr=d.std(ddof=1), color=INK2, capsize=2, linewidth=1)
            ax.text(i, d.mean() + d.std(ddof=1) + 0.01, f"{d.mean():.2f}", ha="center", va="bottom",
                    fontsize=7, color=INK)
        short = {"Random": "Random", "Popularity": "Popu-\nlarity", "Text (TF-IDF)": "Text\nTF-IDF"}
        ax.set_xticks(range(len(EXP1_ORDER)),
                      [short[m] if g == "-" else f"{m}\n{'dir.' if g == 'directed' else 'undir.'}"
                       for m, g in EXP1_ORDER], fontsize=7)
        ax.set_title(f"Test {metric} (5 repeats, mean ± std)")
        style(ax)
    fig.text(0.5, -0.04, "Hatched bars = directed citation graph; plain = undirected (or no graph).",
             ha="center", fontsize=7, color=INK2)
    fig.savefig(FIG / "fig_exp1_main.png")
    plt.close(fig)


def _beta_sensitivity(grid):
    v = (grid[(grid.part == "val") & grid.method.isin(WALKS)]
         .groupby(["graph", "method", "beta"])["NDCG@10"].agg(["mean", "std"]).reset_index())
    tab = v.pivot_table(index=["graph", "method"], columns="beta", values="mean").round(3).reset_index()
    tab.columns = [str(c) for c in tab.columns]
    write_table(tab, "exp1_beta_sensitivity_val_ndcg10")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, g in zip(axes, ("directed", "undirected")):
        for m in WALKS:
            d = v[(v.graph == g) & (v.method == m)]
            ax.plot(d.beta, d["mean"], color=COLOR[m], linewidth=2, marker="o", markersize=4, label=m)
        ax.set_title(f"{g.capitalize()} graph" + (" (PPR and RWR overlap)" if g == "directed" else ""))
        ax.set_xlabel("beta (1 - teleport probability)")
        style(ax)
    axes[0].set_ylabel("Validation NDCG@10")
    axes[1].legend(frameon=False, fontsize=7, loc="center right")
    fig.savefig(FIG / "fig_exp1_beta_sensitivity.png")
    plt.close(fig)
    best = v.loc[v.groupby(["graph", "method"])["mean"].idxmax()]
    for _, r in best.iterrows():
        if r.method != "PR":
            KEY.append(f"- Exp1 best mean validation beta: {r.method} {r.graph} = {r.beta:g}")


def _wilcoxon(p):
    w = p.pivot_table(index=["rep", "query"], columns=["method", "graph"], values="rr")
    pairs = [
        (("PPR", "undirected"), ("PPR", "directed"), "Graph view"),
        (("RWR", "undirected"), ("RWR", "directed"), "Graph view"),
        (("PPR", "undirected"), ("RWR", "undirected"), "PPR vs RWR"),
        (("PPR", "directed"), ("RWR", "directed"), "PPR vs RWR"),
        (("PPR", "undirected"), ("Text (TF-IDF)", "-"), "Walk vs text"),
        (("RWR", "undirected"), ("Text (TF-IDF)", "-"), "Walk vs text"),
        (("PPR", "directed"), ("Text (TF-IDF)", "-"), "Walk vs text"),
        (("PPR", "undirected"), ("PR", "undirected"), "Personalised vs global"),
        (("Text (TF-IDF)", "-"), ("Popularity", "-"), "Baselines"),
    ]
    rows = []
    for a, b, kind in pairs:
        x, y = w[a].to_numpy(), w[b].to_numpy()
        d = x - y
        p_ = stats.wilcoxon(x, y).pvalue if (d != 0).any() else np.nan
        rows.append({"Comparison": kind, "A": f"{a[0]} ({a[1]})", "B": f"{b[0]} ({b[1]})", "pairs": len(d),
                     "MRR A": round(x.mean(), 3), "MRR B": round(y.mean(), 3),
                     "A better": int((d > 0).sum()), "B better": int((d < 0).sum()),
                     "tied": int((d == 0).sum()), "p (Wilcoxon)": pval(p_)})
    t = pd.DataFrame(rows)
    write_table(t, "exp1_wilcoxon_mrr")
    for r in t.itertuples():
        KEY.append(f"- Wilcoxon {r.A} vs {r.B}: MRR {r._5:.3f} vs {r._6:.3f}, p = {r._10}")


def _long_tail(p):
    bins, labels = [-1, 1, 4, np.inf], ["0-1", "2-4", "5+"]
    p = p.assign(bucket=pd.cut(p.target_citations, bins, labels=labels))
    cfg = [("Popularity", "-"), ("Text (TF-IDF)", "-"), ("PR", "undirected"),
           ("PPR", "directed"), ("PPR", "undirected"), ("RWR", "undirected")]
    rows = []
    for m, g in cfg:
        d = p[(p.method == m) & (p.graph == g)]
        r = {"Method": m, "Graph": g}
        for b in labels:
            r[f"Recall@10 (cited {b})"] = round(d[d.bucket == b].hit10.mean(), 3)
        rows.append(r)
    n = p[(p.method == "Random")].bucket.value_counts().reindex(labels)
    rows.append({"Method": "test queries", "Graph": "",
                 **{f"Recall@10 (cited {b})": int(n[b]) for b in labels}})
    t = pd.DataFrame(rows)
    write_table(t, "exp1_long_tail_recall10")

    fig, ax = plt.subplots(figsize=(7, 3))
    show = [c for c in cfg if c[1] != "directed"]
    wdt = 0.8 / len(show)
    for i, (m, g) in enumerate(show):
        vals = [t[(t.Method == m) & (t.Graph == g)][f"Recall@10 (cited {b})"].iloc[0] for b in labels]
        xs = np.arange(len(labels)) + (i - (len(show) - 1) / 2) * wdt
        ax.bar(xs, vals, width=wdt, color=COLOR[m], edgecolor="white", linewidth=1.5,
               label=m if g == "-" else f"{m} ({g})")
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(range(len(labels)),
                  [f"hidden paper cited {b} times\n(n = {int(n[b])})" for b in labels])
    ax.set_ylabel("Test Recall@10")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    style(ax)
    fig.savefig(FIG / "fig_exp1_long_tail.png")
    plt.close(fig)
    lt = t.set_index(["Method", "Graph"])["Recall@10 (cited 0-1)"]
    KEY.append("- Long tail (hidden paper cited 0-1 times), Recall@10: "
               + ", ".join(f"{m} {g} {v:.2f}" for (m, g), v in lt.items() if m != "test queries"))


def _reachability(p):
    e = pd.read_csv(RES / "exp1_ppr_rwr_equivalence.csv")
    rows = []
    for g, d in e.groupby("graph"):
        q = p[(p.method == "PPR") & (p.graph == g)].merge(
            d[["rep", "query", "target_reachable"]], on=["rep", "query"])
        rows.append({"Graph": g, "test queries": len(d),
                     "reachable candidates (median)": int(d.reachable_candidates.median()),
                     "< 10 reachable": f"{(d.reachable_candidates < 10).mean():.1%}",
                     "0 reachable": f"{(d.reachable_candidates == 0).mean():.1%}",
                     "hidden paper reachable": f"{d.target_reachable.mean():.1%}",
                     "PPR Recall@10 | reachable": round(q[q.target_reachable].hit10.mean(), 3),
                     "PPR Recall@10 | not reachable": round(q[~q.target_reachable].hit10.mean(), 3)})
    t = pd.DataFrame(rows)
    write_table(t, "exp1_reachability")
    for r in rows:
        KEY.append(f"- Reachability {r['Graph']}: <10 reachable {r['< 10 reachable']}, "
                   f"0 reachable {r['0 reachable']}, hidden paper reachable {r['hidden paper reachable']}")


def _equivalence():
    e = pd.read_csv(RES / "exp1_ppr_rwr_equivalence.csv")
    eq = e.groupby(["graph", "q_has_inlink"]).agg(
        queries=("query", "size"),
        identical_top10=("top10_overlap", lambda s: f"{(s == 1).mean():.1%}"),
        top10_overlap_mean=("top10_overlap", "mean"),
        spearman_mean=("spearman", "mean"),
        max_rel_diff_median=("max_rel_diff", "median"),
        no_reachable=("reachable_candidates", lambda s: int((s == 0).sum())),
    ).reset_index()
    write_table(eq.round(4), "exp1_ppr_rwr_equivalence")
    for r in eq.itertuples():
        KEY.append(f"- PPR vs RWR top-10 ({r.graph}, q cited by others = {r.q_has_inlink}): "
                   f"{r.queries} queries, identical {r.identical_top10}, mean overlap {r.top10_overlap_mean:.2f}")


def _mutual_pairs(p):
    rows = []
    for m, g in [("PPR", "directed"), ("PPR", "undirected"), ("RWR", "undirected"), ("Text (TF-IDF)", "-")]:
        d = p[(p.method == m) & (p.graph == g)]
        rows.append({"Method": m, "Graph": g, "share of test queries": f"{d.target_cites_q.mean():.1%}",
                     "Recall@10 | hidden cites q": round(d[d.target_cites_q].hit10.mean(), 3),
                     "Recall@10 | otherwise": round(d[~d.target_cites_q].hit10.mean(), 3),
                     "Recall@10 | all": round(d.hit10.mean(), 3)})
    write_table(pd.DataFrame(rows), "exp1_mutual_citation_pairs")
    KEY.append(f"- Hidden paper also cites q in {rows[0]['share of test queries']} of test queries")


def _runtime():
    rt = pd.read_csv(RES / "exp1_runtime.csv")
    rt["ms_per_query"] = 1000 * rt.seconds_total / rt.n_queries
    a = rt.groupby(["graph", "method", "beta"]).agg(iterations=("iterations", "mean"),
                                                   seconds_total=("seconds_total", "mean"),
                                                   ms_per_query=("ms_per_query", "mean")).reset_index()
    a.loc[a.method == "PR", "ms_per_query"] = np.nan  # PR = one global vector, not per query
    write_table(a.round(4), "exp1_runtime")
    r = a[(a.beta == 0.85) & (a.method != "PR")]
    KEY.append("- Runtime at beta=0.85 (600 queries as one matrix): "
               + ", ".join(f"{x.method} {x.graph} {x.iterations:.0f} it, {x.ms_per_query:.2f} ms/query"
                           for x in r.itertuples()))


# --------------------------------------------------------------------------- #
# Exp 2
# --------------------------------------------------------------------------- #
def exp2():
    d = pd.read_csv(RES / "exp2_topic_ranking_all.csv")
    d["graph"] = d["graph"].fillna("-")
    metric = "P@50"
    chosen = (d[(d.part == "val") & d.method.isin(WALKS)]
              .groupby(["rep", "method", "graph", "beta"])[metric].mean().reset_index()
              .sort_values([metric, "beta"], ascending=[False, True])
              .groupby(["rep", "method", "graph"]).head(1))
    chosen.to_csv(RES / "exp2_selected_beta.csv", index=False)
    t = d[d.part == "test"]
    keep = t.merge(chosen[["rep", "method", "graph", "beta"]], on=["rep", "method", "graph", "beta"])
    tt = pd.concat([keep, t[t.method.isin(BASE_ORDER)]])
    per_rep = tt.groupby(["method", "graph", "k", "rep"])[["P@10", "P@50", "P@100", "NDCG@50", "AP"]].mean()
    agg = per_rep.groupby(["method", "graph", "k"]).agg(["mean", "std"])
    rows = []
    for (m, g, k), r in agg.iterrows():
        rows.append({"Method": m, "Graph": g, "k seeds": k,
                     **{c: fmt(r[(c, "mean")], r[(c, "std")]) for c in ("P@10", "P@50", "P@100", "NDCG@50", "AP")}})
    write_table(pd.DataFrame(rows), "exp2_all_by_k")

    # compact table: P@50 by number of seeds (walk row = RWR at k=1, PPR at k>=2)
    pm = agg[("P@50", "mean")].reset_index()
    pm.columns = ["method", "graph", "k", "P@50"]
    pm.loc[pm.method.isin(["RWR", "PPR"]), "method"] = "RWR (k=1) / PPR (k>=2)"
    wide = pm.pivot_table(index=["method", "graph"], columns="k", values="P@50").round(3)
    order = [("Random", "-"), ("Popularity", "-"), ("Text (TF-IDF)", "-"), ("PR", "directed"),
             ("PR", "undirected"), ("RWR (k=1) / PPR (k>=2)", "directed"), ("RWR (k=1) / PPR (k>=2)", "undirected")]
    wide = wide.reindex(order).reset_index()
    wide.columns = ["Method", "Graph"] + [f"k={c}" for c in wide.columns[2:]]
    write_table(wide, "exp2_p50_by_k")
    sb = chosen.groupby(["method", "graph"]).beta.agg(lambda b: "/".join(f"{x:g}" for x in b)).reset_index()
    write_table(sb, "exp2_selected_beta")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    ks = sorted(pm.k.unique())
    for ax, g in zip(axes, ("directed", "undirected")):
        for name, gg, color in (("RWR (k=1) / PPR (k>=2)", g, COLOR["PPR"]), ("Text (TF-IDF)", "-", COLOR["Text (TF-IDF)"])):
            s = pm[(pm.method == name) & (pm.graph == gg)].sort_values("k")
            lab = "RWR / PPR" if name.startswith("RWR") else name
            ax.plot(s.k, s["P@50"], color=color, linewidth=2, marker="o", markersize=4, label=lab)
            ax.annotate(f"{s['P@50'].iloc[-1]:.2f}", (s.k.iloc[-1], s["P@50"].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK)
        ref = pm[(pm.method == "PR") & (pm.graph == g)]["P@50"].mean()
        ax.axhline(ref, color=INK2, linestyle="--", linewidth=1)
        ax.text(ks[-1], ref + 0.015, "PR / random = topic share (1/7)", fontsize=7, color=INK2, ha="right")
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("k seed papers (k = 1 is RWR)")
        ax.set_title(f"{g.capitalize()} graph")
        style(ax)
    axes[0].set_ylabel("Test P@50")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(FIG / "fig_exp2_p50_by_k.png")
    plt.close(fig)
    for g in ("directed", "undirected"):
        r = wide[(wide.Method.str.startswith("RWR")) & (wide.Graph == g)].iloc[0]
        KEY.append(f"- Exp2 {g} walk P@50: k=1 {r['k=1']:.3f}, k=5 {r['k=5']:.3f}, k=20 {r['k=20']:.3f}")
    r = wide[wide.Method == "Text (TF-IDF)"].iloc[0]
    KEY.append(f"- Exp2 text P@50: k=1 {r['k=1']:.3f}, k=5 {r['k=5']:.3f}, k=20 {r['k=20']:.3f}")


if __name__ == "__main__":
    data_stats()
    exp1()
    exp2()
    (TAB / "key_numbers.md").write_text("# Key numbers (generated)\n\n" + "\n".join(KEY) + "\n", encoding="utf-8")
    print("\n".join(KEY))
    print(f"\ntables -> {TAB}\nfigures -> {FIG}")
