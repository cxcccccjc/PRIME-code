"""Evaluator-side decomposition on an admissible input, conditional on a fitted public basis."""
import numpy as np
from main.prime import core


def decompose(c, cfg, info, pred):
    pr=info["prior"];rep=info["report"];sol=info["solution"];r=cfg["rank"];q=r*(r+1)//2
    finite=np.isfinite(c['raw_truth']);B=pr['B'];truth=c['raw_truth'];mu=pr['mu']
    # Oracle coefficients are evaluation-only; they never enter a release or fit.
    star=np.linalg.lstsq(B[finite],truth[finite]-mu[finite],rcond=None)[0]
    A,b=core.stats(c['values'],c['mask'],pr);am=A.mean(0);bm=b.mean(0);bc=core.clip_rows(b,rep['CB']).mean(0)
    sanitized=sol['sanitized_reports'][:,q:].mean(0)*rep['sb'];used=sol['aggregate'][q:]*rep['sb']
    terms=dict(model_residual=bm-am@star,coverage=(am-sol['H'])@star,client_clipping=bc-bm,
               gaussian_noise=rep['zb'].mean(0)-bc,server_projection=sanitized-rep['zb'].mean(0),trimming=used-sanitized)
    u=used-sol['H']@star;closure=np.linalg.norm(sum(terms.values())-u);vb=rep['sb']**2/sol['effective_n']
    P=np.diag(1/np.maximum(pr['priorvar'],1e-10));penalty=(sol['coverage_error_penalty']/vb+1e-10)*np.eye(r)+cfg['reg']*P
    gap=sol['theta']-star;identity=np.linalg.norm(sol['Q']@gap-(sol['H'].T@u/vb-penalty@star))
    eig=np.linalg.eigvalsh(sol['Q']);bound=(np.linalg.norm(sol['H'],2)/vb*sum(np.linalg.norm(v) for v in terms.values())+np.linalg.norm(penalty@star))/eig[0]
    hidden=finite & ~c['mask'].any(0);ideal=np.clip(mu+B@star,0,1);n=int(hidden.sum())
    field_bound=c['scale']/np.sqrt(n)*(np.linalg.norm(B[hidden],2)*bound+np.linalg.norm(ideal[hidden]-truth[hidden]))
    rmse=core.measure(pred,truth,c['mask'].any(0),c['scale'])['hidden_rmse']
    return terms, closure, identity, bound, field_bound, rmse
