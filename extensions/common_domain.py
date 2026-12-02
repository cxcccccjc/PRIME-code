"""Shared finite, task and holdout score; benchmark inputs are provided by the internal caller."""
import numpy as np

def score(pred,c,ids):
    raw=c['truth'];scale=c['model']['scale'];result={}
    for key,keep in [('all',c['finite']),('task',c['target']),('holdout',c['holdout']),('own_hidden',c['finite']&(~c['mask'][ids].any(0)))]:
        error=(pred[keep]-raw[keep])*scale;result[key+'_n']=int(keep.sum());result[key+'_rmse']=float(np.sqrt(np.mean(error**2))) if len(error) else float('nan')
    return result
