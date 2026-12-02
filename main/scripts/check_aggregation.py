"""Bounded-influence and normal-equation checks on generated cohorts or local reports."""
import argparse
from pathlib import Path

import numpy as np
from main.prime import core
from main.prime.decoder import calibrated_quadratic, rho_for_epsilon


def generated(n, seed):
    rng=np.random.default_rng(seed)
    basis=np.linalg.qr(rng.normal(size=(48,2)))[0]
    mu=np.full(48,.5)
    mask=rng.random((n,48))<.2
    truth=np.clip(mu+basis@rng.normal(size=2),0,1)
    prior=dict(mu=mu,B=basis,priorvar=np.array([.3,.15]),A0=basis.T@(.2*basis))
    rho=rho_for_epsilon(4)[0]
    rep=core.release_inference(np.broadcast_to(truth,mask.shape),mask,prior,dict(CA=.2,CB=.15),
                               .16*rho,.64*rho,seed+700)
    return rep,prior


def check(report, prior, fraction):
    n=len(report["zb"])
    count=int(n*fraction)
    for method in ["mean","trimmed"]:
        clean=calibrated_quadratic(report,prior,.75,method)
        changed=dict(report,za=report["za"].copy(),zb=report["zb"].copy())
        changed["za"][:count]=1e6*report["sa"]
        changed["zb"][:count]=1e6*report["sb"]
        result=calibrated_quadratic(changed,prior,.75,method)
        t=int(.1*n) if method=="trimmed" else 0
        width=report["za"].shape[1]+report["zb"].shape[1]
        bound=2*(np.sqrt(width)+3)*count/(n-2*t)
        shift=np.linalg.norm(result["aggregate"]-clean["aggregate"])
        residual=np.linalg.norm(result["Q"]@result["theta"]-result["rhs"])/max(1e-30,np.linalg.norm(result["rhs"]))
        if shift>bound+1e-10 or residual>1e-8:raise AssertionError("Bound or normal equation failed")
        print(f"n={n}, {method:7s}, t={t}, replacements={count}, shift={shift:.6g}, "
              f"bound={bound:.6g}, relative residual={residual:.2g}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Local NPZ with mu, B, priorvar, A0, za, zb, sa, sb, CA")
    p.add_argument("--fraction",type=float,default=.2)
    args=p.parse_args()
    if not 0<=args.fraction<=1:p.error("--fraction must be in [0,1]")
    if args.input:
        with np.load(args.input,allow_pickle=False) as data:
            prior={k:data[k] for k in ["mu","B","priorvar","A0"]}
            rep={k:data[k] for k in ["A0","za","zb","sa","sb","CA"]}
        check(rep,prior,args.fraction)
    else:
        for n in [6,100]:
            check(*generated(n,1701),args.fraction)


if __name__=="__main__":
    main()

