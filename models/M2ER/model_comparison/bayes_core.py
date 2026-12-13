"""Numerics shared by PMMH and support-corrected THAMES."""
from __future__ import annotations
import math
import numpy as np
from scipy.special import gammaln, logsumexp, ndtri
from scipy.stats import rankdata


def log_prior(z, lower, upper):
    z = np.asarray(z)
    if not np.all(np.isfinite(z)) or np.any(z < lower) or np.any(z > upper):
        return -np.inf
    return float(-np.log(upper - lower).sum())


def regular_cov(cov, floor=1e-5):
    values, vectors = np.linalg.eigh(np.atleast_2d(cov))
    return (vectors * np.maximum(values, floor)) @ vectors.T


def student_logpdf(z, mean, chol, df=7.0):
    x = np.linalg.solve(chol, np.asarray(z) - mean)
    d = len(mean)
    return float(gammaln((df + d)/2) - gammaln(df/2)
                 - 0.5*d*math.log(df*math.pi) - np.log(np.diag(chol)).sum()
                 - 0.5*(df+d)*math.log1p(float(x@x)/df))


def student_draw(rng, mean, chol, df=7.0):
    return mean + chol @ rng.normal(size=len(mean)) / math.sqrt(rng.chisquare(df)/df)


def split_chains(x):
    x = np.asarray(x, float)
    n = x.shape[1]//2
    return np.concatenate((x[:, :n], x[:, -n:]), axis=0)


def basic_rhat(x):
    m,n = x.shape
    within = np.var(x, axis=1, ddof=1).mean()
    if within <= 0:
        return 1.0 if np.ptp(x) == 0 else float('inf')
    between = n*np.var(x.mean(axis=1), ddof=1)
    return float(np.sqrt(((n-1)*within/n + between/n)/within))


def rank_normal(x):
    return ndtri((rankdata(x.ravel(), method='average').reshape(x.shape)-0.375)/(x.size+0.25))


def ess_basic(x):
    """Multichain ESS with initial positive, monotone paired autocorrelations."""
    m,n = x.shape
    if n < 4 or np.ptp(x) == 0:
        return 0.0
    centered=x-x.mean(axis=1,keepdims=True)
    nfft=1 << (2*n-1).bit_length()
    f=np.fft.rfft(centered,n=nfft,axis=1)
    acov=np.fft.irfft(f*np.conjugate(f),n=nfft,axis=1)[:,:n]/n
    within=acov[:,0].mean()*n/(n-1)
    varplus=(n-1)*within/n+np.var(x.mean(axis=1),ddof=1)
    if varplus<=0:return 0.0
    rho=1-(within-acov.mean(axis=0))/varplus
    rho[0]=1.0
    pairs=[]
    for lag in range(0,n-1,2):
        val=rho[lag]+rho[lag+1]
        if val<0:break
        pairs.append(min(val,pairs[-1]) if pairs else val)
    tau=max(1.0,-1+2*sum(pairs))
    return float(min(m*n,m*n/tau))


def diagnostics(chains):
    """Rank/folded split Rhat, bulk and 5/95% tail ESS, one row per parameter."""
    a=np.asarray(chains,float)
    result=[]
    for j in range(a.shape[2]):
        x=split_chains(a[:,:,j]);z=rank_normal(x)
        folded=rank_normal(np.abs(x-np.median(x)))
        qlo,qhi=np.quantile(x,[0.05,0.95])
        result.append({'rhat':max(basic_rhat(z),basic_rhat(folded)),
                       'ess_bulk':ess_basic(z),
                       'ess_tail':min(ess_basic((x<=qlo).astype(float)),
                                      ess_basic((x>=qhi).astype(float)))})
    return result


def ellipse_fit(samples, radius_factor=1.0):
    z=np.asarray(samples,float);d=z.shape[1]
    mean=z.mean(axis=0);cov=regular_cov(np.cov(z,rowvar=False))
    chol=np.linalg.cholesky(cov);radius=math.sqrt(d+1)*radius_factor
    log_volume=(d/2*math.log(math.pi)+d*math.log(radius)
                +np.log(np.diag(chol)).sum()-gammaln(d/2+1))
    return mean,chol,radius,float(log_volume)


def ellipse_draw(rng, mean, chol, radius, number):
    d=len(mean);unit=rng.normal(size=(number,d));unit/=np.linalg.norm(unit,axis=1)[:,None]
    unit*=rng.uniform(size=number)[:,None]**(1/d)*radius
    return mean+unit@chol.T


def ellipse_logh(z, loglik, logprior, mean, chol, radius, logvolume):
    scaled=np.linalg.solve(chol,(np.asarray(z)-mean).T).T
    inside=np.sum(scaled*scaled,axis=1)<radius*radius
    h=np.full(len(z),-np.inf)
    prior = np.asarray(logprior)
    selected_prior = prior if prior.ndim == 0 else prior[inside]
    h[inside]=-logvolume-np.asarray(loglik)[inside]-selected_prior
    return h,inside


def log_mean_mcse(logvalues, chains):
    """Log mean and delta-method MCSE; batches retain all repeated/zero terms."""
    a=np.asarray(logvalues).reshape(chains,-1)
    finite=np.isfinite(a)
    if not finite.any():return {'logmean':float('-inf'),'mcse':float('inf'),'ess':0.0}
    peak=a[finite].max();v=np.exp(a-peak);mean=v.mean()
    # At least eight long batches per chain; increase batch length with n.
    n=a.shape[1];batch=max(10,int(math.sqrt(n)));count=n//batch
    means=v[:,:count*batch].reshape(chains,count,batch).mean(axis=2)
    within=(np.var(means,axis=1,ddof=1)/count).sum()/chains**2
    between=np.var(v.mean(axis=1),ddof=1)/chains if chains>1 else 0.0
    se=math.sqrt(max(within,between))/mean
    return {'logmean':float(peak+math.log(mean)),'mcse':float(se),
            'ess':ess_basic(split_chains(v)),
            'max_normalized_term':float(v.max()/v.sum())}
