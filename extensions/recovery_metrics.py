"""Candidate-identification and discrimination scores used in the offline evaluation."""
import numpy as np

def softmax(ll):
    ll = np.asarray(ll, float)
    z = np.exp(np.maximum(ll - np.max(ll), -745))
    return z / z.sum()


def exact_accuracy(scores, label):
    scores = np.asarray(scores)
    ties = np.isclose(scores, np.max(scores), rtol=0, atol=1e-12)
    return float(ties[label] / ties.sum())


def auc_score(labels, scores):
    positives = scores[labels]
    negatives = scores[~labels]
    if not len(positives) or not len(negatives):
        return float("nan")
    differences = positives[:, None] - negatives[None, :]
    return float(np.mean((differences > 1e-12) + .5 * (np.abs(differences) <= 1e-12)))
