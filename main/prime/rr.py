"""Joint RR for already aligned cells; readers may supply their own benchmark arrays."""
import numpy as np


def joint_report(visits, costs, low, high, epsilon_location, epsilon_cost, rng):
    visits = np.asarray(visits, dtype=bool)
    costs = np.asarray(costs, dtype=float)
    if visits.shape != costs.shape or visits.ndim != 2:
        raise ValueError("Provide one cost matrix on the same worker-by-cell domain as the visits.")
    if not (0 < low <= high) or not np.isfinite(costs[visits]).all():
        raise ValueError("Visited cells need finite costs and positive ordered endpoints.")
    if ((costs[visits] < low) | (costs[visits] > high)).any():
        raise ValueError("A visited cell's cost is outside the endpoints.")
    p1, p2 = 1 / (1 + np.exp(-np.array([epsilon_location, epsilon_cost])))
    keep = rng.random(visits.shape) < p1
    released = np.where(keep, visits, ~visits)
    if low == high:
        return released, low * released
    upper = rng.random(visits.shape) < np.where(visits,(costs-low)/(high-low),0)
    noisy_upper = np.where(rng.random(visits.shape)<p2, upper, ~upper)
    reported_upper = np.where(visits, noisy_upper, rng.random(visits.shape)<.5)
    return released, np.where(released, low + (high-low)*reported_upper, 0.)


def decoded_quotes(released, endpoints, low, high, epsilon_cost):
    count = released.sum(axis=1)
    if low == high:
        return np.maximum(low, low*count)
    if epsilon_cost <= 0:
        raise ValueError("Price inversion requires a positive cost-channel epsilon.")
    p2 = 1 / (1 + np.exp(-epsilon_cost))
    upper = (released & (endpoints == high)).sum(axis=1)
    return np.maximum(low, low*count + (high-low)*(upper-(1-p2)*count)/(2*p2-1))

