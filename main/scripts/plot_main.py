"""Plot measured recruitment, robustness, privacy and service performance."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .table_ix import DATA

FIELDS=["TaxiBJ","METR-LA"]
ROUTES=["T-Drive","SUMO"]


def read(name):
    return pd.read_csv(DATA/(name+".csv"))


def panel(data, x, y, series, title, ylabel, band=None, log_y=False):
    return (data.copy(), x, y, series, title, ylabel, band, log_y)


def recruitment(fig):
    data=read("figures_06_07")
    if fig==6:
        return [panel(data[(data.dataset==ds)&(data.axis==axis)],"x","mean",["method"],
                      f"{ds} | {axis}","Covered tasks",("ci_low","ci_high"))
                for ds in ROUTES for axis in ["workers","budget","epsilon","tasks","cost_ratio","grid"]]
    top=data[data.axis=="pattern"].copy()
    top["low"]=top["mean"]-top.sd
    top["high"]=top["mean"]+top.sd
    lower=data[data.axis=="distribution"]
    return ([panel(top[top.dataset==ds],"x","mean",["method"],ds+" | task model",
                   "Covered tasks",("low","high")) for ds in ROUTES] +
            [panel(lower[lower.dataset==ds],"x","mean",["shape","budget"],ds+" | cost ratio","Covered tasks")
             for ds in ROUTES])


def robustness(fig):
    if fig==8:
        a=read("figure_08_solver"); a["residual"]=a.residual.clip(lower=1e-16)
        b=read("figure_08_contamination")
        return ([panel(a[a.dataset==ds],"step","residual",["rank","solver"],ds+" | solver",
                       "Relative normal residual",log_y=True) for ds in FIELDS]+
                [panel(b[b.dataset==ds],"fraction_actual","mean",["epsilon"],ds+" | contaminated workers",
                       "Hidden RMSE",("lo","hi")) for ds in FIELDS])
    a=read("figure_10")
    return [panel(a[(a.dataset==ds)&(a.metric==metric)],"fraction_actual","mean",["attack"],
                  ds+" | "+metric,"Mean minus trimmed RMSE" if metric=="gain" else "Change in RMSE",
                  ("lo","hi") if metric=="gain" else None) for metric in ["gain","change"] for ds in FIELDS]


def privacy(fig):
    if fig==11:
        a=read("figure_11")
        return [panel(a[(a.dataset==ds)&(a.metric==metric)],"queries","mean",["method"],ds+" | "+metric,
                      "Recovery (%)",("lo","hi")) for metric in ["binary_success","eight_way_success"] for ds in FIELDS]
    a=read("figure_12")
    return [panel(a[(a.attack==family)&(a.challenge==challenge)],"method","mean",["dataset"],
                  family+" | "+challenge,"Recovery (%)",("lo","hi")) for family in a.attack.unique()
            for challenge in ["binary","route8"]]


def efficiency(fig):
    if fig==13:
        c=read("figure_13_client")
        c["configuration"]=c.method+" ("+c.rounds.astype(str)+")"
        b=c.groupby("configuration",as_index=False)[["recruitment_B","inference_B"]].mean()
        b=b.melt(id_vars="configuration",var_name="stage",value_name="bytes");b["KiB"]=b.bytes/1024
        g=read("figure_13_grid")
        return [panel(b,"configuration","KiB",["stage"],"Numeric payload","Worker upload (KiB)"),
                panel(c,"configuration","median_ms",["dataset"],"Client processing","Time (ms)",("p05_ms","p95_ms")),
                panel(g,"cells","median_ms",["dataset","rank"],"Six clients and solve","Time (ms)",("p05_ms","p95_ms")),
                panel(g[g.dataset==FIELDS[0]],"cells","upload_B",["rank"],"Grid scaling","Worker upload (bytes)")]
    g=read("figure_14_grid")
    whole=g[g.task_fraction==1].copy();whole["packet_KiB"]=whole.packet_B/1024
    local=g[g["rank"]==1].copy();local["p95_us"]=local.p95_ms*1000
    warmcold=whole[whole["rank"].isin([1,4])].copy();warmcold["cold_B"]=warmcold.packet_B+warmcold.model_B
    wc=warmcold.melt(id_vars=["dataset","rank","cells"],value_vars=["packet_B","cold_B"],var_name="transfer",value_name="B")
    s=read("figure_14_service")
    return [panel(whole,"cells","packet_KiB",["dataset","rank"],"Encrypted delivery","Packet (KiB)"),
            panel(local,"cells","p95_us",["dataset","task_fraction"],"Cached readout","95th percentile (µs)"),
            panel(wc,"cells","B",["dataset","rank","transfer"],"Warm and cold transfer","Bytes",log_y=True),
            panel(s,"component","p50_ms",["dataset"],"Service components","Median time (ms)",("p05_ms","p99_ms"),True)]


def operating(fig):
    if fig==15:
        a=read("figure_15_operating");d=read("figure_15_dropout")
        result=[]
        for axis in ["workers","payment","dropout","scenario"]:
            if axis=="dropout":
                result.append(panel(d,"dropout","mean",["dataset"],"Paired dropout gain","Normalized RMSE gain",("q1","q3")))
            else:
                b=a[a.axis==axis].copy()
                if axis!="scenario": b["value"]=pd.to_numeric(b.value)
                result.append(panel(b,"value","mean",["dataset","method"],axis,"Normalized RMSE",("lo","hi")))
        return result
    return [panel(read("figure_16_cached"),"query_count","mean",["dataset","epsilon_total"],"Cached local queries","Iterative / PRIME RMSE"),
            panel(read("figure_16_training"),"inference_KiB","mean",["dataset","method"],"Initial training","Normalized RMSE",("lo","hi")),
            panel(read("figure_16_missing"),"missing","mean",["dataset","epsilon_total"],"Missing-data recovery","Iterative / PRIME RMSE"),
            panel(read("figure_16_coverage"),"fraction","median",["dataset"],"Payment fraction","Acquisition coverage (%)",("q1","q3"))]


def cost():
    a=read("price_channels");a["ranking_pct"]=100*a.rank_error;a["over_pct"]=100*a.over_count/a.n
    return [panel(a[a.dataset==ds],"ratio",col,["method"],ds+" | "+title,unit)
            for col,title,unit in [("ranking_pct","B=500","Pairwise ranking error (%)"),
                                  ("over_pct","B=200","True-cost violation rate (%)")] for ds in ROUTES]


def draw(fig, directory):
    if fig in (6,7): panels=recruitment(fig)
    elif fig in (8,10): panels=robustness(fig)
    elif fig in (11,12): panels=privacy(fig)
    elif fig in (13,14): panels=efficiency(fig)
    elif fig in (15,16): panels=operating(fig)
    else: panels=cost()
    columns=3 if fig==6 else 2
    out, axes=plt.subplots(math.ceil(len(panels)/columns),columns,
                           figsize=(6.4*columns,4.6*math.ceil(len(panels)/columns)),layout="constrained")
    for ax,(frame,x,y,series,title,unit,band,log_y) in zip(axes.flat,panels):
        if frame.empty: raise ValueError(f"Empty panel: {title}")
        categorical=not pd.api.types.is_numeric_dtype(frame[x])
        categories=list(frame[x].drop_duplicates()) if categorical else []
        for key, g in frame.groupby(series, sort=False):
            if not isinstance(key,tuple): key=(key,)
            g=g.copy()
            g["xpos"]=g[x].map(categories.index) if categorical else g[x]
            g=g.sort_values("xpos")
            if g.xpos.duplicated().any(): raise ValueError(f"Ambiguous series: {title}, {key}")
            coords=g.xpos.to_numpy()
            line,=ax.plot(coords,g[y].to_numpy(),marker="o",ms=3,lw=1.2,label=" · ".join(map(str,key)))
            if band: ax.fill_between(coords,g[band[0]].to_numpy(),g[band[1]].to_numpy(),color=line.get_color(),alpha=.12)
        if categorical:
            ax.set_xticks(range(len(categories)),[str(v).replace("_"," ") for v in categories],rotation=22,ha="right")
        if log_y: ax.set_yscale("log")
        ax.set(title=title,xlabel=x.replace("_"," "),ylabel=unit)
        ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2,frameon=False)
    out.suptitle(f"PRIME | Figure {fig}")
    target=directory/f"figure_{fig:02d}.pdf"
    out.savefig(target);plt.close(out)
    print(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure",type=int,choices=[6,7,8,10,11,12,13,14,15,16,17])
    p.add_argument("--output-dir",type=Path,default=Path("build"))
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for fig in ([args.figure] if args.figure else [6,7,8,10,11,12,13,14,15,16,17]):
        draw(fig,args.output_dir)


if __name__=="__main__":
    main()

