"""Run fixed-cohort field comparisons on a user's local copy of either benchmark."""
import argparse
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from main.prime import core, comparators
from main.prime.decoder import epsilon_for_rho, rho_for_epsilon
from main.prime.fields import SEEDS, RATES, load_field, observations, public_calibration
from main.prime.iterative import iterative_equal
from .run_table_ix import predict

METHODS = ["PRIME", "Iterative-LDP", "FLAMF-PA", "DP-DMF", "DMF", "SGD-DMF", "Noise removed"]
SETTINGS = json.loads((Path(__file__).resolve().parents[1]/"prime/field_settings.json").read_text())


def estimate(method, values, mask, prior, bounds, eps, stream):
    if method in ("PRIME", "Noise removed"):
        return predict(method, values, mask, prior, bounds, eps, stream)
    if method == "Iterative-LDP":
        return iterative_equal(values, mask, prior, bounds, eps, stream+1700, 12, 4.)["prediction"]
    cfg = SETTINGS[method]
    if method == "SGD-DMF":
        return comparators.fit_predict(values, mask, prior, stream+700, cfg)[0]
    if method == "FLAMF-PA":
        charge = eps - epsilon_for_rho(.2*rho_for_epsilon(eps)[0])
        return comparators._flamf(values, mask, prior, charge, 1e-6, stream+700, cfg)["predictions"]
    return comparators._legacy_dmf(values, mask, prior, eps, 1e-6, stream+700, cfg,
                                   noisy=(method=="DP-DMF"))["predictions"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["TaxiBJ","METR-LA"])
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--epsilon", type=int, choices=range(2,9), default=4)
    p.add_argument("--missing", type=float, choices=RATES, default=.20)
    p.add_argument("--days", type=int, choices=range(1,28), default=27)
    args = p.parse_args()
    field = load_field(args.dataset, args.input)
    prior, bounds = public_calibration(field, args.missing)
    prior["shape"] = (32,32) if args.dataset=="TaxiBJ" else (24,207)
    rows = []
    for index in field.test[:args.days]:
        for seed in SEEDS:
            stream = int(index)*1000 + seed
            values, mask, truth = observations(field, index, args.missing, stream)
            visible = mask.any(0)
            for method in args.methods:
                pred = estimate(method, values, mask, prior, bounds, args.epsilon, stream)
                stages = {"Before":pred}
                if method in ("PRIME", "DMF", "Noise removed"):
                    stages["After"] = np.where(visible, truth, pred)
                for stage, prediction in stages.items():
                    metrics = core.measure(prediction, truth, visible, field.scale)
                    rows.append((method, stage, metrics["hidden_rmse"], metrics["all_rmse"]))
    data = pd.DataFrame(rows,columns=["method","stage","hidden_rmse","all_rmse"])
    print(data.groupby(["method","stage"]).mean().round(4).to_string())
    print(f"{args.dataset}: {args.days} dates x 3 seeds, epsilon={args.epsilon}, withholding={args.missing:g}")


if __name__=="__main__":
    main()

