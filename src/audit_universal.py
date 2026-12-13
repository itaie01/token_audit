import glob
import os
import pickle
import re
from math import lgamma as gammaln, log as ln, pi, sqrt

import numpy as np

#Resolve the data relative to the repository, so that loading does not depend on the working directory
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "audit_faithful")
HEURISTIC_DIR = os.path.join(os.path.dirname(OUTPUTS_DIR), "audit_heuristic")


def load_faithful(model, temperature, outputs_dir=OUTPUTS_DIR, poisson_param=7.0):
    """Loads the faithful audit data of a model, in the order of the job ids."""

    pattern = f"{outputs_dir}/audit_faithful_{model}_temp_{temperature}_poi_{poisson_param}_geo_None_id_*.pkl"
    paths = sorted(glob.glob(pattern), key=lambda p: int(re.search(r"_id_(\d+)\.pkl$", p).group(1)))
    assert len(paths) > 0, f"No files match {pattern}"

    data = []
    for path in paths:
        with open(path, "rb") as f:
            data += pickle.load(f)
    return data


def load_difs(model, temperature, outputs_dir=OUTPUTS_DIR, poisson_param=7.0):
    """
    Loads the faithful audit data of a model and returns the misreporting evidence E = len(t) - mu
    of an honest provider, in the order of the job ids.
    """

    data = load_faithful(model, temperature, outputs_dir, poisson_param)
    return np.asarray([len(d["original"]["tokens"]) - d["unbiased_length"] for d in data])


def load_difs_heuristic(model, temperature, iters, top_p=0.999, outputs_dir=OUTPUTS_DIR, heuristic_dir=HEURISTIC_DIR, poisson_param=7.0):
    """
    Loads the honest evidence together with the misreporting of the heuristic policy on the same outputs.
    Outputs without heuristic data are dropped.

    Returns:
        difs: honest evidence E = len(t) - mu
        increments: dict iter -> array of the additional tokens len(t_misreported) - len(t) reported by the
            heuristic policy with iter splitting iterations, aligned with difs
    """

    data = load_faithful(model, temperature, outputs_dir, poisson_param)
    keys = [(d["prompt"], tuple(d["original"]["tokens"])) for d in data]

    increments = {}
    for it in iters:
        path = f"{heuristic_dir}/audit_heuristic_{model}_temp_{temperature}_iter_{it}_p_{top_p}_id_1.pkl"
        assert os.path.exists(path), f"No heuristic data {path}"
        with open(path, "rb") as f:
            heuristic = pickle.load(f)
        added = {(h["prompt"], tuple(h["original"]["tokens"])): len(h["misreported_tokens"]) - len(h["original"]["tokens"])
                 for h in heuristic}
        increments[it] = [added.get(key) for key in keys]

    #Keep the outputs that have heuristic data for every number of iterations
    keep = [i for i in range(len(data)) if all(increments[it][i] is not None for it in iters)]

    difs = np.asarray([len(data[i]["original"]["tokens"]) - data[i]["unbiased_length"] for i in keep])
    increments = {it: np.asarray([increments[it][i] for i in keep], dtype=float) for it in iters}
    return difs, increments


def calibrate_bounds(difs, holdout_frac=0.3, seed=0, increments=None):
    """
    Splits the honest evidence into a held-out calibration set and an audit set.
    The bounds (B_-, B_+) are the 1% and 99% percentiles of the calibration set (Assumption 1),
    and audit values outside of them are trimmed, as in the original audit.

    Args:
        increments: if not None, dict of arrays aligned with difs (heuristic policy), shuffled and trimmed like difs

    Returns:
        audit_difs: shuffled honest evidence used to run the audits
        B_minus, B_plus: bounds on E
        B: normalization constant, chosen so that e = E/B >= -1 and every bet lambda in [0, 1] is valid
        audit_increments: only if increments is not None, the increments aligned with audit_difs
    """

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(difs))
    difs = np.asarray(difs)[order]

    n_holdout = int(holdout_frac * len(difs))
    calibration, audit_difs = difs[:n_holdout], difs[n_holdout:]

    B_minus, B_plus = np.percentile(calibration, [1, 99])
    in_bounds = (audit_difs >= B_minus) & (audit_difs <= B_plus)
    audit_difs = audit_difs[in_bounds]
    B = max(abs(B_minus), abs(B_plus))

    if increments is None:
        return audit_difs, B_minus, B_plus, B

    audit_increments = {it: np.asarray(inc)[order][n_holdout:][in_bounds] for it, inc in increments.items()}
    return audit_difs, B_minus, B_plus, B, audit_increments


# Time-varying providers. A policy maps the time step t (starting at 1) and the auditor's current wealth W_{t-1}
# to the intensity I(pi_t) of the random policy, which increases E by the number of random tokens split.

def honest_then_misreport(k, intensity):
    """Honest for the first k steps, then misreports at every step."""
    return lambda t, W: intensity if t > k else 0


def periodic(period, duty, intensity):
    """Misreports during the first duty * period steps of every period and is honest for the rest."""
    return lambda t, W: intensity if (t - 1) % period < duty * period else 0


def random_fraction(p, intensity, length, seed=0):
    """Misreports on a random fraction p of the steps, drawn independently at every step."""
    misreport = np.random.default_rng(seed).random(length) < p
    return lambda t, W: intensity if misreport[t - 1] else 0


def adaptive(w_max, intensity):
    """Observes the auditor's wealth and misreports only while it is below w_max."""
    return lambda t, W: intensity if W < w_max else 0


def occasional_underreport(q, intensity, length, seed=0):
    """
    Misreports at every step, except on a random fraction q of the steps where it under-reports as much as
    Assumption 1 allows (E_t = B_-), which requires running the audit with E_min = B_-.
    The provider is in H_1 as long as its average intensity stays positive.
    """
    underreport = np.random.default_rng(seed).random(length) < q
    return lambda t, W: -np.inf if underreport[t - 1] else intensity


class UniversalPortfolioBettor:
    """
    Online lambda update of the universal portfolio with a Beta(1/2, 1/2) prior (Cover & Ordentlich, 1996),
    the betting strategy underlying PRECiSE-CO96, restricted to one-sided bets lambda in [0, 1] (Eq. 5).

    The integrals over lambda are computed with the substitution lambda = sin^2(theta), under which
    the Beta(1/2, 1/2) prior becomes uniform on theta in [0, pi/2], so a midpoint grid in theta is an
    equal-weight quadrature for the prior.
    """

    def __init__(self, grid_size=1000):
        theta = (np.arange(grid_size) + 0.5) * (pi / 2) / grid_size
        self.lambdas = np.sin(theta) ** 2
        # log W_t(lambda) for every constant bet lambda of the grid
        self.log_wealths = np.zeros(grid_size)
        self.t = 0

    def bet(self):
        """lambda_hat_t = int lambda W_{t-1}(lambda) dF / int W_{t-1}(lambda) dF, with lambda_hat_1 = 1/2."""
        weights = np.exp(self.log_wealths - self.log_wealths.max())
        return np.sum(self.lambdas * weights) / np.sum(weights)

    def update(self, e):
        self.log_wealths += np.log1p(self.lambdas * e)
        self.t += 1

    def log_wealth(self):
        """log W_t = log int W_t(lambda) dF."""
        max_log = self.log_wealths.max()
        return max_log + ln(np.mean(np.exp(self.log_wealths - max_log)))

    def regret(self):
        """R_t = max_lambda log W_t(lambda) - log W_t (Definition 1)."""
        return self.log_wealths.max() - self.log_wealth()


class ONSBettor:
    """
    Online Newton Step bets (Cutkosky & Orabona, 2018), as used by Chugg et al. (2025),
    restricted to lambda in [0, 1/2] since e >= -1.
    """

    def __init__(self):
        self.lamb = 0.0
        self.A = 1.0

    def bet(self):
        return self.lamb

    def update(self, e):
        z = e / (1 + self.lamb * e)
        self.A += z ** 2
        self.lamb = min(max(self.lamb + 2 / (2 - ln(3)) * z / self.A, 0.0), 0.5)


def regret_bound(t):
    """Worst-case regret of the Beta(1/2, 1/2) universal portfolio, log(sqrt(pi) Gamma(t+1) / Gamma(t+1/2)), as in PRECiSE-CO96."""
    return ln(sqrt(pi)) + gammaln(t + 1) - gammaln(t + 0.5)


def undetected_misreporting_bound(t, regret, B, alpha=0.05, beta=0.05):
    """Theorem 2: bound on the total misreporting intensity sum_{i<=t} I(pi_i) of a provider that is not detected by time t."""
    return B * (2 * np.sqrt(t * ln(1 / alpha) + regret) + np.sqrt(8 * t * np.log(t * (t + 1) / beta)))


def audit(difs, B, alpha=0.05, lamb=None, policy=None, E_min=None, increments=None, grid_size=1000, stop=True):
    """
    Betting audit of Algorithm 1 on the misreporting evidence difs.

    Args:
        difs: sequence of misreporting evidence E_t of an honest provider
        B: normalization bound, e_t = E_t / B
        alpha: level of the test, the provider is flagged when W_t >= 1/alpha
        lamb: if None, lambda_t is given by the universal portfolio, if "ons" by the Online Newton Step (baseline),
            otherwise the constant bet lamb is used (baseline)
        policy: if not None, function (t, W_{t-1}) -> I(pi_t) whose intensity is added to E_t (time-varying provider)
        E_min: if not None, the misreported evidence is kept above E_min (Assumption 1), so that a policy
            can under-report as much as allowed by returning -inf
        increments: if not None, dict iter -> array aligned with difs of the tokens added by the heuristic policy.
            A positive intensity I returned by the policy is then the number of heuristic iterations, and the
            provider adds increments[I][t] tokens instead of I
        stop: if True, the audit stops at the detection time

    Returns:
        dict with the wealth process W (W_0 = 1), the bets lambdas, the regret R_t, the intensities I(pi_t)
        and the detection time tau (None if not flagged)
    """

    if lamb is None:
        bettor = UniversalPortfolioBettor(grid_size)
    elif lamb == "ons":
        bettor = ONSBettor()
    else:
        bettor = None
    W = [1.0]
    lambdas = []
    regrets = []
    intensities = []
    tau = None

    for t, E in enumerate(difs, start=1):
        intensity = 0 if policy is None else policy(t, W[-1])
        if increments is not None and 0 < intensity < np.inf:
            intensity = increments[intensity][t - 1]
        if E_min is not None:
            intensity = max(intensity, E_min - E)
        intensities.append(intensity)
        e = (E + intensity) / B
        lamb_t = lamb if bettor is None else bettor.bet()
        W.append(W[-1] * (1 + lamb_t * e))
        lambdas.append(lamb_t)

        if bettor is not None:
            bettor.update(e)
        if isinstance(bettor, UniversalPortfolioBettor):
            regrets.append(bettor.regret())

        if tau is None and W[-1] >= 1 / alpha:
            tau = t
            if stop:
                break

    return {"W": np.asarray(W), "lambdas": np.asarray(lambdas), "regrets": np.asarray(regrets),
            "intensities": np.asarray(intensities), "tau": tau}


def run_audits(difs, B, make_policy, proc_length, alpha=0.05, lamb=None, E_min=None, increments=None, stop=True):
    """
    Splits the honest evidence (and the heuristic increments, if any) into consecutive audits of length proc_length.

    Args:
        make_policy: function process -> policy, so that random policies can be seeded per audit

    Returns:
        list with the result of audit for each audit
    """

    num_process = len(difs) // proc_length
    results = []
    for process in range(num_process):
        window = slice(process * proc_length, (process + 1) * proc_length)
        window_increments = None if increments is None else {it: inc[window] for it, inc in increments.items()}
        results.append(audit(difs[window], B, alpha=alpha, lamb=lamb, policy=make_policy(process), E_min=E_min,
                             increments=window_increments, stop=stop))
    return results
