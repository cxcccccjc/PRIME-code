"""Window certificates for the endpoint channel and the Gaussian covariance/residual release."""
import numpy as np
from .decoder import epsilon_for_rho, rho_for_epsilon


def certificates(g=100, location=.9, cost=.5, inference_condition=4, delta=1e-6):
    p1, p2 = 1/(1+np.exp(-np.array([location,cost])))
    matrix = np.array([[p1,(1-p1)/2,(1-p1)/2],
                       [1-p1,p1*p2,p1*(1-p2)],
                       [1-p1,p1*(1-p2),p1*p2]])
    alpha = 1+np.exp(np.linspace(-4,10,20000))
    bounds = []
    for p in np.log(matrix):
        for q in np.log(matrix):
            log_terms = q + alpha[:,None]*(p-q)
            bounds.append(np.logaddexp.reduce(log_terms,axis=1)/(alpha-1))
    rho = .8*rho_for_epsilon(inference_condition,delta)[0]
    inference = epsilon_for_rho(rho,delta)
    conversion = np.log1p(-1/alpha) - np.log(delta*alpha)/(alpha-1)
    joint = np.min(g*np.max(bounds,axis=0)+alpha*rho+conversion)
    return inference, g*(location+cost)+inference, joint

