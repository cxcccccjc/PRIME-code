"""Fixed-cohort inputs from data obtained separately from the data providers."""
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

from . import core

RATES = (0.05, 0.10, 0.20, 0.40)
SEEDS = (1701, 1702, 1703)
EPSILONS = (2, 4, 8)


@dataclass
class Field:
    name: str
    raw: np.ndarray
    train: np.ndarray
    test: np.ndarray
    scale: float
    mu: np.ndarray
    basis: np.ndarray
    variance: np.ndarray
    availability: np.ndarray


def load_field(name, path):
    with h5py.File(path) as source:
        if name == "TaxiBJ":
            raw = source["data"][:, 0].reshape(-1, 1024)
            labels = np.asarray([value.decode("ascii") for value in source["date"][:]])
            train = np.flatnonzero(np.char.startswith(labels, "201403") | np.char.startswith(labels, "201404"))
            rng = np.random.default_rng(2026102805)
            days = sorted({value[:8] for value in labels if value.startswith("201406")})
            test = [rng.choice(np.flatnonzero(np.char.startswith(labels, day))) for day in days]
        elif name == "METR-LA":
            values = source["df/block0_values"][:]
            times = pd.to_datetime(source["df/axis1"][:])
            frame = pd.DataFrame(np.where((values > 0) & np.isfinite(values), values, np.nan), index=times)
            hours = frame.resample("h")
            hourly = hours.mean().where(hours.count() >= 6)
            days = pd.date_range(times.min().normalize(), times.max().normalize(), freq="D")
            raw = np.array([hourly.reindex(pd.date_range(day, periods=24, freq="h")).to_numpy().ravel()
                            for day in days])
            train = np.flatnonzero((days >= "2012-03-01") & (days < "2012-05-01"))
            test = np.flatnonzero(days >= "2012-06-01")
        else:
            raise ValueError(name)
    scale = float(np.nanmax(raw[train])) * 1.1
    public = np.clip(raw[train] / scale, 0, 1)
    mu = np.nanmean(public, axis=0)
    centered = np.where(np.isfinite(public), public - mu, 0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    return Field(name, raw, train, test, scale, mu, vt[:2].T, singular[:2] ** 2 / (len(train) - 1),
                 np.isfinite(public).mean(0))


def observations(field, index, rate, stream):
    truth = field.raw[index] / field.scale
    size = truth.size
    if field.name == "TaxiBJ":
        order = np.random.default_rng(stream).permutation(size)[:round((1-rate)*size)]
    else:
        allowed = np.ones(size, dtype=bool)
        allowed[np.random.default_rng(stream + 104000).choice(size, round(rate*size), replace=False)] = False
        order = np.random.default_rng(stream + 103000).permutation(np.flatnonzero(allowed))
    mask = np.zeros((6, size), dtype=bool)
    for client, part in enumerate(np.array_split(order, 6)):
        mask[client, part] = True
    mask &= np.isfinite(truth)
    values = np.where(mask, np.clip(np.nan_to_num(truth), 0, 1), 0)
    return values, mask, truth


def public_calibration(field, rate):
    size = len(field.mu)
    prior = dict(mu=field.mu, B=field.basis, priorvar=field.variance)
    if field.name == "TaxiBJ":
        prior["A0"] = np.eye(2) * (round((1-rate)*size) / size / 6)
        slots = np.linspace(0, len(field.train)-1, min(256, len(field.train)), dtype=int)
        draws = ((field.train[j], 700000 + int(j)) for j in slots)
    else:
        prior["A0"] = core.public_a0(prior, (size-round(rate*size)) / size / 6 * field.availability)
        draws = ((i, seed + int(i)*1000) for i in field.train for seed in (61001, 61002))
    coverage, residual = [], []
    for i, stream in draws:
        values, mask, _ = observations(field, i, rate, stream)
        a, b = core.stats(values, mask, prior)
        coverage.extend(np.linalg.norm(core.svec(a - prior["A0"]), axis=1))
        residual.extend(np.linalg.norm(b, axis=1))
    return prior, dict(CA=max(float(np.quantile(coverage, .95)), 1e-5),
                       CB=max(float(np.quantile(residual, .95)), 1e-5))

