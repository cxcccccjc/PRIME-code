"""Table IX(a). The first row gives hidden RMSE; the other rows give control minus PRIME."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
CONTROLS = ("PRIME", "Fixed public clip", "Simple conversion", "w/o aggregate scale",
            "Public history", "Noise removed")


def table_ix(frame):
    frame=frame.assign(total_error=frame.n*frame.mean_hidden_rmse)
    sums=frame.groupby(["dataset","epsilon","control"])[["total_error","n"]].sum()
    means=(sums.total_error/sums.n).unstack(["dataset","epsilon"])
    cols=pd.MultiIndex.from_product([["TaxiBJ","METR-LA"],[2,4,8]],names=["dataset","epsilon"])
    result=means.reindex(index=CONTROLS,columns=cols)
    result.loc[list(CONTROLS[1:])]=result.loc[list(CONTROLS[1:])].sub(result.loc["PRIME"])
    return result


if __name__=="__main__":
    print(table_ix(pd.read_csv(DATA/"table_ix_a.csv")).to_string(float_format="{:.2f}".format))

