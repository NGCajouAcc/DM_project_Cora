from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "figures", ROOT / "results" / "tables"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True, parents=True)

COL = {"PR": "#257de0", "PPR": "#f47230", "RWR": "#00b894"}
MK = {"PR": "o", "PPR": "s", "RWR": "^"}
GREY, TEXT, TEXT2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
BASE_ORDER = ["Random", "Popularity", "Text (TF-IDF)"]


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def write_table(df: pd.DataFrame, name: str):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(df.to_markdown(index=False))


# ============================== Experiment 1 ============================== #
def exp1():
    p = pd.read_csv(RES / "exp1_test_per_query.csv")
    p["graph"] = p["graph"].fillna("-")

    def met(d):
        r = d["rank"].to_numpy()
        out = {}
        for k in (5, 10, 20):
            out[f"Recall@{k}"] = (r <= k).mean()
            out[f"NDCG@{k}"] = np.where(r <= k, 1 / np.log2(r + 1), 0).mean()
        out["MRR"] = (1 / r).mean()
        return pd.Series(out)

    per_rep = p.groupby(["method", "graph", "rep"]).apply(met, include_groups=False).reset_index()
    grid = pd.read_csv(RES / "exp1_beta_grid.csv")
    grid["graph"] = grid["graph"].fillna("-")
    sel = pd.read_csv(RES / "exp1_selected_beta.csv")
    # coverage of the selected configurations (test part)
    cov = []
    for _, r in sel.iterrows():
        g = grid[(grid.rep == r.rep) & (grid.method == r.method) & (grid.graph == r.graph)
                 & (grid.beta == r.beta) & (grid.part == "test")]
        cov.append(dict(method=r.method, graph=r.graph, rep=r.rep, cov=g["Coverage@10"].iloc[0]))
    for m in BASE_ORDER:
        g = grid[(grid.method == m) & (grid.part == "test")]
        cov += [dict(method=m, graph="-", rep=r_.rep, cov=r_.cov) for r_ in g.rename(columns={"Coverage@10": "cov"}).itertuples()]
    cov = pd.DataFrame(cov)
    per_rep = per_rep.merge(cov, on=["method", "graph", "rep"])

    order = [(m, "-") for m in BASE_ORDER] + [(m, g) for g in ("directed", "undirected") for m in ("PR", "PPR", "RWR")]
    rows = []
    for m, g in order:
        d = per_rep[(per_rep.method == m) & (per_rep.graph == g)]
        b = sel[(sel.method == m) & (sel.graph == g)].beta
        rows.append({"Method": m, "Graph": g, "β (per split)": "-" if b.empty else "/".join(f"{x:g}" for x in b),
                     **{c: fmt(d[c].mean(), d[c].std(ddof=1)) for c in
                        ("Recall@10", "NDCG@10", "Recall@20", "MRR", "cov")}})
    t = pd.DataFrame(rows).rename(columns={"cov": "Coverage@10"})
    write_table(t, "exp1_main_results")

    # paired Wilcoxon on per-query reciprocal rank (pooled over the 5 test splits)
    def rr(m, g):
        d = p[(p.method == m) & (p.graph == g)].sort_values(["rep", "query"])
        return (1 / d["rank"]).to_numpy()
    pairs = [(("PPR", "undirected"), ("RWR", "undirected")), (("PPR", "undirected"), ("PPR", "directed")),
             (("RWR", "undirected"), ("Text (TF-IDF)", "-")), (("PR", "undirected"), ("Popularity", "-")),
             (("PPR", "directed"), ("RWR", "directed"))]
    w = []
    for a, b in pairs:
        x, y = rr(*a), rr(*b)
        diff = x - y
        test = stats.wilcoxon(x, y, zero_method="zsplit") if np.any(diff != 0) else None
        w.append({"A": f"{a[0]} ({a[1]})", "B": f"{b[0]} ({b[1]})", "mean RR(A)": f"{x.mean():.3f}",
                  "mean RR(B)": f"{y.mean():.3f}", "A better / tie / B better":
                  f"{(diff > 0).sum()} / {(diff == 0).sum()} / {(diff < 0).sum()}",
                  "Wilcoxon p": "identical" if test is None else f"{test.pvalue:.2g}"})
    write_table(pd.DataFrame(w), "exp1_paired_tests")

    # PPR-RWR equivalence
    e = pd.read_csv(RES / "exp1_ppr_rwr_equivalence.csv")
    eq = e.groupby(["graph", "q_has_inlink"]).agg(
        queries=("query", "size"), spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
        top10_overlap_mean=("top10_overlap", "mean"), top10_overlap_min=("top10_overlap", "min"),
        max_rel_diff_max=("max_rel_diff", "max"),
        no_reachable_candidate=("reachable_candidates", lambda s: int((s == 0).sum())),
        under_10_reachable=("reachable_candidates", lambda s: int((s < 10).sum()))).reset_index()
    write_table(eq.round(4), "exp1_ppr_rwr_equivalence")
    same = []
    for g in ("directed", "undirected"):
        a = p[(p.method == "PPR") & (p.graph == g)].sort_values(["rep", "query"])
        b = p[(p.method == "RWR") & (p.graph == g)].sort_values(["rep", "query"])
        same_beta = (a.beta.to_numpy() == b.beta.to_numpy())
        same.append({"graph": g, "test queries": len(a), "same selected β": f"{same_beta.mean():.2f}",
                     "identical target rank": f"{(a['rank'].to_numpy() == b['rank'].to_numpy()).mean():.3f}"})
    write_table(pd.DataFrame(same), "exp1_ppr_rwr_identical_ranks")

    # runtime
    rt = pd.read_csv(RES / "exp1_runtime.csv")
    rt["ms_per_query"] = rt.seconds_total / rt.n_queries * 1000
    r = rt[rt.beta == 0.85].groupby(["method", "graph"]).agg(
        iterations=("iterations", "mean"), seconds_for_all_queries=("seconds_total", "mean"),
        ms_per_query=("ms_per_query", "mean")).reset_index()
    r.loc[r.method == "PR", "ms_per_query"] = np.nan   # PR is computed once, not per query
    write_table(r.round(3), "exp1_runtime_beta085")

    # ---- Figure: beta sensitivity on validation ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.1), sharey=True)
    v = grid[grid.part == "val"]
    base = v[v.method.isin(BASE_ORDER)].groupby("method")["NDCG@10"].mean()
    for ax, g in zip(axes, ("directed", "undirected")):
        for m in ("PR", "PPR", "RWR"):
            d = v[(v.method == m) & (v.graph == g)].groupby("beta")["NDCG@10"].agg(["mean", "std"])
            ax.errorbar(d.index, d["mean"], yerr=d["std"], color=COL[m], marker=MK[m], ms=5, lw=2,
                        capsize=2, label=m)
        for bm, ls in (("Text (TF-IDF)", "--"), ("Popularity", ":")):
            ax.axhline(base[bm], color=GREY, ls=ls, lw=1.2)
            ax.annotate(bm, (0.5, base[bm]), xytext=(0, 3), textcoords="offset points", color=TEXT2, fontsize=7)
        ax.set_title(f"{g} graph", color=TEXT, fontsize=9)
        ax.set_xlabel("β (follow-link probability)")
        ax.set_xlim(0.47, 0.98)
    axes[0].set_ylabel("Validation NDCG@10")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8, bbox_to_anchor=(0, 1.02))
    fig.savefig(FIG / "fig_exp1_beta_sensitivity.png"); plt.close(fig)

    # ---- Figure: main test results (Recall@10) ------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    labels, means, stds, colors = [], [], [], []
    for m, g in order:
        d = per_rep[(per_rep.method == m) & (per_rep.graph == g)]["Recall@10"]
        labels.append(m.replace(" (", "\n(") if g == "-" else f"{m}\n({g[:3]}.)")
        means.append(d.mean()); stds.append(d.std(ddof=1))
        colors.append(GREY if g == "-" else COL[m])
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, color=colors, width=0.62, capsize=2, error_kw=dict(lw=0.8, ecolor=TEXT2))
    for i, mval in enumerate(means):
        ax.annotate(f"{mval:.2f}", (x[i], mval + stds[i]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel("Test Recall@10 (mean ± sd, 5 splits)")
    ax.set_ylim(0, max(means) * 1.2)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "fig_exp1_test_recall10.png"); plt.close(fig)

    # ---- Figure + table: error analysis by popularity of the hidden reference
    bins = [-1, 1, 4, 9, 10_000]
    names = ["0–1", "2–4", "5–9", "≥10"]
    p["target_bucket"] = pd.cut(p.target_citations, bins=bins, labels=names)
    sel_methods = [("Popularity", "-"), ("Text (TF-IDF)", "-"), ("PR", "undirected"),
                   ("PPR", "undirected"), ("RWR", "undirected")]
    rows = []
    for m, g in sel_methods:
        d = p[(p.method == m) & (p.graph == g)]
        for b, dd in d.groupby("target_bucket", observed=True):
            rows.append(dict(method=m, bucket=b, n=len(dd) / 5, recall10=(dd["rank"] <= 10).mean()))
    bt = pd.DataFrame(rows)
    write_table(bt.pivot(index="method", columns="bucket", values="recall10").round(3).reset_index(),
                "exp1_recall10_by_target_citations")
    write_table(bt[bt.method == "PPR"][["bucket", "n"]].rename(columns={"n": "test queries per split"}),
                "exp1_target_bucket_sizes")
    fig, ax = plt.subplots(figsize=(7.2, 2.15))
    w_ = 0.16
    for i, (m, g) in enumerate(sel_methods):
        d = bt[bt.method == m].set_index("bucket").reindex(names)
        c = COL.get(m, GREY)
        hatch = {"Popularity": "///", "Text (TF-IDF)": None}.get(m)
        ax.bar(np.arange(4) + (i - 2) * w_, d.recall10, width=w_ - 0.02, color=c if m in COL else
               ("#bdbdbd" if m == "Popularity" else GREY), hatch=hatch, edgecolor="white", lw=0,
               label=m if g == "-" else f"{m} (undirected)")
    ax.set_xticks(range(4), [f"{b} citations" for b in names])
    ax.set_xlabel("Citations of the hidden reference in the training graph")
    ax.set_ylabel("Test Recall@10")
    ax.legend(ncol=5, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "fig_exp1_by_target_popularity.png"); plt.close(fig)

    # by number of known references (number of seed papers of PPR)
    rows = []
    for m, g in sel_methods:
        d = p[(p.method == m) & (p.graph == g)]
        for k, dd in d.groupby("n_known_refs"):
            rows.append(dict(method=m, known_refs=k, n=len(dd) / 5, recall10=(dd["rank"] <= 10).mean()))
    kt = pd.DataFrame(rows)
    write_table(kt.pivot(index="method", columns="known_refs", values="recall10").round(3).reset_index(),
                "exp1_recall10_by_known_refs")


# ============================== Experiment 2 ============================== #
def exp2():
    d = pd.read_csv(RES / "exp2_topic_ranking_all.csv")
    d["graph"] = d["graph"].fillna("-")
    metric = "P@50"
    # beta per (method, graph, rep) chosen on validation pool, averaged over classes, k, draws
    chosen = (d[(d.part == "val") & d.method.isin(["PR", "PPR", "RWR"])]
              .groupby(["rep", "method", "graph", "beta"])[metric].mean().reset_index()
              .sort_values([metric, "beta"], ascending=[False, True])
              .groupby(["rep", "method", "graph"]).head(1))
    chosen.to_csv(RES / "exp2_selected_beta.csv", index=False)
    t = d[d.part == "test"]
    keep = t.merge(chosen[["rep", "method", "graph", "beta"]], on=["rep", "method", "graph", "beta"])
    base = t[t.method.isin(BASE_ORDER)]
    tt = pd.concat([keep, base])
    agg = (tt.groupby(["method", "graph", "k", "rep"])[["P@10", "P@50", "NDCG@50", "AP"]].mean()
           .groupby(["method", "graph", "k"]).agg(["mean", "std"]))
    rows = []
    for (m, g, k), r in agg.iterrows():
        rows.append({"Method": m, "Graph": g, "k seed papers": k,
                     **{c: fmt(r[(c, "mean")], r[(c, "std")]) for c in ("P@10", "P@50", "NDCG@50", "AP")}})
    full = pd.DataFrame(rows)
    write_table(full, "exp2_all_by_k")
    main = full[full["k seed papers"].isin([1, 5, 20])]
    order_m = {"Random": 0, "Popularity": 1, "Text (TF-IDF)": 2, "PR": 3, "RWR": 4, "PPR": 5}
    main = main.assign(o=main.Method.map(order_m)).sort_values(["Graph", "o", "k seed papers"]).drop(columns="o")
    main = main[~((main.Method.isin(["PR", "Random", "Popularity"])) & (main["k seed papers"] != 5))]
    write_table(main, "exp2_main_results")
    write_table(chosen.groupby(["method", "graph"]).beta.agg(lambda s: "/".join(f"{x:g}" for x in s))
                .reset_index(), "exp2_selected_beta")

    # per-class P@50 at k=5 (undirected PPR vs text)
    pc = (tt[(tt.k == 5) & (tt.graph.isin(["undirected", "-"])) & tt.method.isin(["PPR", "Text (TF-IDF)", "Random"])]
          .groupby(["cls", "method"])["P@50"].mean().unstack().round(3).reset_index())
    write_table(pc, "exp2_per_class_p50_k5")

    # ---- Figure: P@50 vs number of seed papers --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.1), sharey=True)
    ks = sorted(tt.k.unique())
    for ax, g in zip(axes, ("directed", "undirected")):
        pp = tt[(tt.graph == g) & tt.method.isin(["PPR", "RWR"])].groupby(["k", "rep"])[metric].mean().groupby("k").agg(["mean", "std"])
        ax.errorbar(pp.index[1:], pp["mean"].iloc[1:], yerr=pp["std"].iloc[1:], color=COL["PPR"], marker=MK["PPR"],
                    lw=2, ms=5, capsize=2, label="PPR (k ≥ 2 seed papers)")
        ax.errorbar(pp.index[:1], pp["mean"].iloc[:1], yerr=pp["std"].iloc[:1], color=COL["RWR"], marker=MK["RWR"],
                    ms=7, lw=0, elinewidth=1, capsize=2, label="RWR (k = 1 seed paper)")
        pr = tt[(tt.graph == g) & (tt.method == "PR")].groupby("rep")[metric].mean().mean()
        ax.axhline(pr, color=COL["PR"], lw=2, label="PR (global)")
        tx = tt[tt.method == "Text (TF-IDF)"].groupby(["k", "rep"])[metric].mean().groupby("k").mean()
        ax.plot(tx.index, tx.values, color=GREY, ls="--", lw=1.2, marker="o", ms=3, label="Text (TF-IDF)")
        ax.set_xscale("log"); ax.set_xticks(ks, [str(k) for k in ks]); ax.minorticks_off()
        ax.set_title(f"{g} graph", fontsize=9, color=TEXT)
        ax.set_xlabel("number of seed papers k (log scale)")
    axes[0].set_ylabel("Test Precision@50 (topic match)")
    axes[1].legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.08))
    fig.savefig(FIG / "fig_exp2_seed_size.png"); plt.close(fig)


# ============================== Data figure =============================== #
def data_stats():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from coralink.data import load_cora
    c = load_cora()
    n = c.n
    outd = np.bincount(c.edges[:, 0], minlength=n)
    ind = np.bincount(c.edges[:, 1], minlength=n)
    stats_rows = [
        ("papers (nodes)", n), ("citations (directed edges)", len(c.edges)),
        ("vocabulary (binary word features)", c.words.shape[1]),
        ("mean words per paper", round(float(c.words.sum(1).mean()), 2)),
        ("classes", len(c.label_names)),
        ("papers with no out-link in corpus (dead ends)", int((outd == 0).sum())),
        ("papers never cited in corpus", int((ind == 0).sum())),
        ("max out-degree", int(outd.max())), ("max in-degree", int(ind.max())),
        ("mutually citing pairs", int(len(set(map(tuple, c.edges))
                                       & set(map(tuple, c.edges[:, ::-1]))) // 2)),
        ("edges joining same-class papers", f"{(c.labels[c.edges[:, 0]] == c.labels[c.edges[:, 1]]).mean():.3f}"),
        ("papers citing ≥ 2 corpus papers (eligible queries)", int((outd >= 2).sum())),
    ]
    write_table(pd.DataFrame(stats_rows, columns=["statistic", "value"]), "data_statistics")
    cls = pd.Series(c.labels).map(dict(enumerate(c.label_names))).value_counts().rename_axis("class").reset_index()
    write_table(cls, "data_class_distribution")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, deg, name in ((axes[0], outd, "out-degree (references in corpus)"),
                          (axes[1], ind, "in-degree (citations received)")):
        vals, cnts = np.unique(deg, return_counts=True)
        if name.startswith("out"):
            ax.bar(vals, cnts, color=COL["PR"], width=0.7)
            for v_, c_ in zip(vals, cnts):
                ax.annotate(str(c_), (v_, c_), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
            ax.grid(axis="x", visible=False)
        else:
            ax.scatter(vals[vals > 0], cnts[vals > 0], color=COL["PR"], s=12)
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(name); ax.set_ylabel("papers")
    fig.savefig(FIG / "fig_data_degree.png"); plt.close(fig)


if __name__ == "__main__":
    data_stats()
    exp1()
    exp2()
    print("tables ->", TAB, "\nfigures ->", FIG)
