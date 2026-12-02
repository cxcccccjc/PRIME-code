"""Summarize privacy allocations, recruitment coverage, field error and payment."""
import argparse
import numpy as np
import pandas as pd
from main.prime.decoder import rho_for_epsilon
from main.prime.privacy import certificates
from main.prime.statistics import effect, holm
from .table_ix import DATA, table_ix


def budgets():
    caps=range(2,9)
    rho=np.array([rho_for_epsilon(cap)[0] for cap in caps])
    return pd.DataFrame(rho[:,None]*[1.,.20,.16,.64],index=pd.Index(caps,name="epsilon"),
                        columns=["rho","Recruit","Coverage","Residual"])


def coverage():
    rows=[]
    for dataset,g in pd.read_csv(DATA/"table_vi.csv").groupby("dataset"):
        v=effect(g["PRIME"],g["BPP-VLR"])
        rows.append(dict(dataset=dataset,PRIME=v["prime"],VLR=v["comparator"],
                         difference=v["difference"],lower=v["ci_low"],upper=v["ci_high"],
                         gain_pct=v["relative_percent"],p=v["p_value"]))
    result=pd.DataFrame(rows).set_index("dataset")
    result["p_Holm"]=holm(result.pop("p"))
    return result


def recovery():
    methods=["PRIME","Iterative-LDP","FLAMF-PA","DP-DMF","DMF","SGD-DMF"]
    data=pd.read_csv(DATA/"table_viii.csv")
    data["upload_KiB"]=np.floor(data.numeric_upload_bytes/1024*100+.5)/100
    measures=["hidden_rmse","inference_call_ms","upload_KiB"]
    return data.groupby(["method","dataset"])[measures].mean().unstack().reindex(
        index=methods,columns=pd.MultiIndex.from_product([measures,["TaxiBJ","METR-LA"]]))


def replacement():
    data=pd.read_csv(DATA/"table_ix_b.csv")
    table=data.pivot(index=["dataset","missing"],columns=["method","stage"],values="all_rmse")
    return table.reindex(["TaxiBJ","METR-LA"],level="dataset").reindex(
        columns=pd.MultiIndex.from_product([["PRIME","Noise removed","DMF"],["Before","After"]]))


def prices():
    data=pd.read_csv(DATA/"price_channels.csv")
    data=data.loc[data.ratio==6].assign(rank_error_pct=lambda x:100*x.rank_error)
    cols=["rank_error_pct","coverage","over_count","n"]
    return data.set_index(["dataset","method"])[cols].reindex(pd.MultiIndex.from_product(
        [["T-Drive","SUMO"],["Continuous","Quantized","Cost-RR","Full"]],names=["dataset","channel"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    tables={"V":(budgets,5),"VI":(coverage,5),"VIII":(recovery,2),
            "IXa":(lambda:table_ix(pd.read_csv(DATA/"table_ix_a.csv")),2),"IXb":(replacement,2),"X":(prices,2)}
    p.add_argument("--table",choices=list(tables))
    args=p.parse_args()
    for name in ([args.table] if args.table else tables):
        compute,precision=tables[name]
        print(f"\nTable {name}\n{compute().to_string(float_format=lambda v:f'{v:.{precision}f}')}")
    if not args.table:
        inference,pure,joint=certificates()
        print(f"\nCondition four: inference {np.ceil(inference*1e5)/1e5:.5f}, whole window {pure:.2f} "
              f"(composition) and {joint:.2f} (joint-channel RDP).")
        print(f"Uplink savings: {100*(1-240/1152):.2f}% for inference; "
              f"{100*(1-47.15/48.18):.2f}% using the reported total RR uplinks.")


if __name__=="__main__":
    main()

