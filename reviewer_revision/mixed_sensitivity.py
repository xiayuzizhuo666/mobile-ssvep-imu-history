"""REML random-intercept sensitivity for paired RLS minus OLS accuracy, in points."""
import csv
from pathlib import Path

import numpy as np
from scipy import linalg, optimize

DEST = Path(__file__).resolve().parent


def fit(rows, alternate_duplicate=False):
    subjects = [r["subject"] for r in rows]
    if alternate_duplicate:
        index = next(i for i,r in enumerate(rows) if r["session"]=="ses-05" and r["subject"]=="sub-05")
        subjects[index] = "sub-18"
    speed = np.array([r["session"] for r in rows])
    x = (speed[:,None] == np.unique(speed)).astype(float)
    y = np.array([float(r["rls_pct"])-float(r["ols_pct"]) for r in rows])
    same_subject = np.equal.outer(subjects, subjects).astype(float)
    df = len(y)-x.shape[1]

    def profile(ratio):
        cov = np.eye(len(y))+ratio*same_subject
        factor = linalg.cho_factor(cov, lower=True)
        weighted_x = linalg.cho_solve(factor,x)
        information = weighted_x.T@x
        beta = linalg.solve(information,weighted_x.T@y,assume_a="pos")
        residual = y-x@beta
        variance = residual@linalg.cho_solve(factor,residual)/df
        criterion = (2*np.log(np.diag(factor[0])).sum()
                     +np.linalg.slogdet(information)[1]+df*np.log(variance))
        return criterion, beta, variance

    result = optimize.minimize_scalar(lambda r:profile(r)[0],bounds=(0,10000),method="bounded",
                                      options={"xatol":1e-10})
    assert result.success and result.x < 9900
    ratio = min((0, result.x),key=lambda r:profile(r)[0])
    _, beta, residual_var = profile(ratio)
    # Independent check via the within-subject covariance square root and QR.
    whiten = linalg.cholesky(np.eye(len(y))+ratio*same_subject,lower=True)
    beta_check = linalg.lstsq(linalg.solve_triangular(whiten,x,lower=True),
                              linalg.solve_triangular(whiten,y,lower=True))[0]
    np.testing.assert_allclose(beta,beta_check,atol=1e-9)
    return [dict(linked_running_id="sub-18" if alternate_duplicate else "sub-05",
                 session=s, participants=len(set(subjects)),observed_sessions=len(y),
                 estimate_rls_minus_ols_pp=b,random_intercept_variance=ratio*residual_var,
                 residual_variance=residual_var) for s,b in zip(np.unique(speed),beta)]


if __name__ == "__main__":
    with (DEST.parent/"all_speeds/participant_accuracy.csv").open() as stream:
        data=[r for r in csv.DictReader(stream) if r["primary"]=="True"]
    assert len(data)==83
    output=fit(data)+fit(data,True)
    with (DEST/"mixed_sensitivity.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
