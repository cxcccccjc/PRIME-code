"""Exercise RR recruitment, one-shot inference and signed requester readout on generated inputs."""
import argparse
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from main.prime import core
from main.prime.decoder import calibrated_quadratic, rho_for_epsilon
from main.prime.delivery import Paillier, pack, unpack
from main.prime.recruitment import cardinality_decoder, posterior, select_probability
from main.prime.rr import joint_report, decoded_quotes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--budget", type=float, default=120.)
    parser.add_argument("--selection", choices=["rr","gaussian"], default="rr")
    parser.add_argument("--input", type=Path, help="Local NPZ on an aligned square grid; see main/README.md")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.input:
        with np.load(args.input, allow_pickle=False) as f:
            visits, costs, task, cardinalities, raw, mu, basis, variance, A0, clips = [
                f[k] for k in ("visits","costs","task","cardinalities","raw","mu","basis","variance","A0","clips")]
            contracts = f["contracts"] if "contracts" in f else None
    else:
        visits = rng.random((12,36)) < .2
        costs = np.where(visits, rng.uniform(1,2,visits.shape), 0)
        task = rng.random(36) < .6
        cardinalities = rng.binomial(36,.2,120)
        raw = np.clip(rng.normal(.5,.12,36),0,1)
        mu = np.full(36,.5)
        basis = np.linalg.qr(rng.normal(size=(36,2)))[0]
        variance = np.asarray([.08,.04])
        A0 = basis.T @ (.2*basis)
        clips = [.12,.08]
        contracts = 12. + np.arange(len(visits)) % 5
    side = int(np.sqrt(len(task)))
    if side*side != len(task):
        raise ValueError("Expected a square-cell domain.")
    prior = dict(mu=mu,B=basis,priorvar=variance,A0=A0)
    rho = rho_for_epsilon(4)[0]
    if args.selection=="rr":
        released, endpoints = joint_report(visits,costs,1.,2.,.9,.5,rng)
        quotes = decoded_quotes(released,endpoints,1.,2.,.5)
        model = cardinality_decoder(cardinalities,.9,side)
        ids, _ = select_probability(posterior(released,model),quotes,args.budget,task,args.seed+800,.5,1.)
        spent=quotes[ids].sum()
    else:
        if contracts is None:
            parser.error("The Gaussian-selection replay needs one public contract per candidate.")
        bids=np.where(visits,costs,0).sum(axis=1)
        cal=dict(CA=clips[0])
        selection_report=core.release_recruitment(visits,bids,contracts,prior,cal,.2*rho,args.seed+21)
        ids, spent=core.recruit(selection_report,contracts,args.budget,prior,cal)
    if not len(ids):
        print("No worker recruited at this budget.")
        return
    print(f"Selected {len(ids)} workers. Payment used for selection: {spent:.3f} of {args.budget:g}.")
    report = core.release_inference(np.broadcast_to(raw,visits[ids].shape),visits[ids],prior,
                                    dict(CA=clips[0],CB=clips[1]),.16*rho,.64*rho,args.seed+700)
    solution = calibrated_quadratic(report,prior,.75)
    key = Paillier(2048)
    signer = Ed25519PrivateKey.generate()
    packet = pack(key,signer,solution["theta"],solution["support_cov"],"window-1","public-model")
    theta, covariance = unpack(key,signer.public_key(),packet,"window-1","public-model")
    readout = np.clip(mu[task]+basis[task]@theta,0,1)
    np.testing.assert_allclose(readout,solution["prediction"][task],atol=1e-9,rtol=0)
    np.testing.assert_allclose(covariance,solution["support_cov"],atol=1e-9,rtol=0)
    print(f"Authenticated {len(packet)} bytes; {len(readout)} requester predictions match server output.")


if __name__ == "__main__":
    main()

