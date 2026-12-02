"""Compute the six Table IX(a) rows from local TaxiBJ and METR-LA inputs."""
import argparse
import os
from collections import defaultdict
from pathlib import Path

# Keep the reference CPU SVD and small solves single-threaded.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

from main.prime import core
from main.prime.decoder import calibrated_quadratic, rho_for_epsilon
from main.prime.fields import EPSILONS, RATES, SEEDS, load_field, observations, public_calibration
from .table_ix import CONTROLS, table_ix


def predict(control, values, mask, prior, bounds, eps, stream):
    if control == "Public history":
        return prior["mu"]
    cal = dict(bounds)
    if control != "Fixed public clip":
        cal["CB"] *= .125
    rho = core.rho_of(eps) if control == "Simple conversion" else rho_for_epsilon(eps)[0]
    report = core.release_inference(values, mask, prior, cal, .16*rho, .64*rho, stream+700)
    if control == "Noise removed":
        a, b = core.stats(values, mask, prior)
        report["za"] = core.clip_rows(core.svec(a - prior["A0"]), cal["CA"])
        report["zb"] = core.clip_rows(b, cal["CB"])
    variant = "no_aggregate_scale" if control == "w/o aggregate scale" else "full"
    return calibrated_quadratic(report, prior, .75, variant=variant)["prediction"]


def run(field):
    rows = []
    errors = defaultdict(list)
    for rate in RATES:
        prior, bounds = public_calibration(field, rate)
        for index in field.test:
            for seed in SEEDS:
                stream = seed + int(index)*1000
                values, mask, truth = observations(field, index, rate, stream)
                for eps in EPSILONS:
                    for control in CONTROLS:
                        prediction = predict(control, values, mask, prior, bounds, eps, stream)
                        error = core.measure(prediction, truth, mask.any(0), field.scale)["hidden_rmse"]
                        errors[eps, control, seed].append(error)
    for (eps, control, seed), group in errors.items():
        rows.append(dict(dataset=field.name, epsilon=eps, seed=seed, control=control,
                         n=len(group), mean_hidden_rmse=np.mean(group)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxibj", required=True, type=Path)
    parser.add_argument("--metr-la", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Optional CSV of seed-level means across dates and withholding rates")
    args = parser.parse_args()
    rows = []
    for name, path in [("TaxiBJ", args.taxibj), ("METR-LA", args.metr_la)]:
        rows.extend(run(load_field(name, path)))
    frame = pd.DataFrame(rows)
    if args.output:
        frame.to_csv(args.output, index=False)
    print(table_ix(frame).to_string(float_format="{:.2f}".format))


if __name__ == "__main__":
    main()

