"""Public-prior regularization as a function of cohort size."""
def effective_reg(old,n,rule):
    if rule['kind']=='original':return float(old)
    if rule['kind']=='unit':return max(float(old),1.)
    if rule['kind']=='tapered':
        if old>=rule['cap'] or n>=rule['end_n']:return float(old)
        weight=min(1.,max(0.,(rule['end_n']-n)/(rule['end_n']-rule['start_n'])))
        return max(float(old),float(rule['cap']*weight))
    neff=max(.8*n,1.)
    return max(float(old),rule['cap']*min(1.,(rule['reference_n']/neff)**2))
