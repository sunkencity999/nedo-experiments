"""Experiment 005 — steppers for the hybrid solver.

Three ways to advance one implicit time step on the SAME incremental potential
(IP = inertia + elastic + gravity + bond + contact), all branching through the
identical `solver.prepare` / `solver.finish` host path (cuda_graph off):

  * learned_step  — the pretrained NeDO optimizer, fixed iteration count
                    (004's learned path, unchanged).
  * gd_step       — gradient descent + backtracking line search, ADAPTIVE:
                    iterates until the free-vertex RMS residual of the IP
                    gradient drops below `tol` or `iter_cap` is hit. This is
                    004's gd_step upgraded from fixed-budget to
                    converge-this-step (the "polish" semantics).
  * lbfgs_step    — custom two-loop L-BFGS (history m) with Armijo
                    backtracking on the same IP; analytic Warp gradients are
                    fed in manually (no autodiff). Falls back to steepest
                    descent when the L-BFGS direction is not a descent
                    direction or its line search fails.

fp32 plateau handling (the expensive lesson from the smoke probe): the IP
energy is a Warp fp32 sum (magnitude ~1-10 J), so its ulp is ~1e-7..1e-6 —
line searches that compare only energies go blind long before statics-grade
residuals are reached (GD stalls at ~7e-4 N RMS with "equal" energies; Armijo
can never certify sufficient decrease: 16 backtracks to alpha=1.5e-9, sy=0,
frozen). Both polishers therefore use a plateau-aware acceptance rule:
    accept iff  E_trial < E - tolE                     (real descent), or
                E_trial <= E + tolE and res_trial < res (residual tiebreak
                                                         inside the plateau)
with tolE = 2e-7 * |E| (one fp32 ulp). Gradient evaluations for the tiebreak
are only spent when the energy test is inconclusive.

Residual convention used throughout 005:
  grad_rms = ||g_free||_2 / sqrt(N_free)   [Newtons per vertex, RMS]
evaluated at the accepted candidate of the step, with that step's inertial
state — at rest (v = 0) this equals the static force residual
||M g_gravity + grad E_elastic||_RMS, so it is a genuine statics-grade metric.
"""
from collections import deque
import math

import torch

from probe_convergence import total_energy, gradient_norms


def free_rms(solver, g):
    gf = g[~solver.model.pinned]
    return float(gf.norm()) / math.sqrt(gf.shape[0])


def residual_at(solver, state, x):
    """IP gradient residual (free-vertex RMS) at candidate x for the prepared step."""
    g, _, _ = gradient_norms(solver, state, x)
    return free_rms(solver, g)


@torch.no_grad()
def learned_step(solver, state, control, iters, compute_energy, measure_residual=False):
    """Plain (no cuda graph) learned step with an explicit iteration count.

    Identical to 004's learned_step, plus optional residual measurement at the
    accepted candidate before finish."""
    solver.prepare(state, control)
    terms = {}
    result = None
    for it in range(iters):
        last = it == iters - 1
        result = solver.iterate(state, control, compute_energy=last and compute_energy)
        solver.accept(state, result)
    if compute_energy and result is not None and result.terms is not None:
        terms = {k: float(v) for k, v in result.terms.items()}
    res = residual_at(solver, state, state.candidate) if measure_residual else None
    solver.finish(state)
    return terms, {"residual_rms": res, "inner_iters": iters}


def _free_grad(solver, state, x, pinned, nfree):
    g, _, _ = gradient_norms(solver, state, x)
    g = g.clone()
    g[pinned] = 0.0
    return g, float(g.norm()) / math.sqrt(nfree)


def _plateau_ls(solver, state, x, energy, terms, g, res, d, alpha, pinned, nfree,
                max_backtracks=40):
    """Backtracking line search along d with plateau-aware acceptance.

    Returns (accepted, x, energy, terms, g, res, alpha, backtracks, gevals).
    On acceptance g/res are those of the new point (gradient reused from the
    tiebreak when it was computed, else evaluated fresh once)."""
    tolE = 2e-7 * abs(energy) + 1e-12
    backtracks = 0
    gevals = 0
    for _ in range(max_backtracks):
        trial = x + alpha * d
        te, tt = total_energy(solver, state, trial)
        if te < energy - tolE:
            gn, resn = _free_grad(solver, state, trial, pinned, nfree)
            gevals += 1
            return True, trial, te, tt, gn, resn, alpha, backtracks, gevals
        if te <= energy + tolE:
            gn, resn = _free_grad(solver, state, trial, pinned, nfree)
            gevals += 1
            if resn < res:
                return True, trial, te, tt, gn, resn, alpha, backtracks, gevals
        alpha *= 0.5
        backtracks += 1
    return False, x, energy, terms, g, res, alpha, backtracks, gevals


@torch.no_grad()
def gd_step(solver, state, control, iter_cap, tol, compute_energy, ls_state,
            measure_residual=False):
    """One time step solved by adaptive GD + plateau-aware backtracking line
    search. Candidate initialized by solver.prepare exactly as the learned
    path; alpha warm-starts across steps via ls_state dict. Stops early when
    the free-vertex RMS IP residual <= tol."""
    solver.prepare(state, control)
    pinned = solver.model.pinned
    nfree = int((~pinned).sum())
    x = state.candidate.detach().clone()
    energy, terms = total_energy(solver, state, x)
    g, res = _free_grad(solver, state, x, pinned, nfree)
    alpha = ls_state.get("alpha", 1e-4)
    backtracks = 0
    fails = 0
    used = 0
    for _ in range(iter_cap):
        if res <= tol:
            break
        used += 1
        alpha = min(alpha * 2.0, 1.0)
        ok, x, energy, terms, g, res, alpha, bt, _ = _plateau_ls(
            solver, state, x, energy, terms, g, res, -g, alpha, pinned, nfree)
        backtracks += bt
        if not ok:
            fails += 1
            break  # alpha exhausted: converged to line-search precision
    ls_state["alpha"] = max(alpha, 1e-10)
    state.candidate = x
    solver.finish(state)
    extra = {"residual_rms": res, "inner_iters": used, "gd_alpha": alpha,
             "gd_backtracks": backtracks, "gd_ls_fail": fails}
    return (terms if compute_energy else {}), extra


def _two_loop(g, S, Y, rho):
    """Standard L-BFGS two-loop recursion; returns the descent direction -H g."""
    q = g.clone()
    alphas = []
    for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
        a = r * (s * q).sum()
        alphas.append(a)
        q -= a * y
    if S:
        s, y = S[-1], Y[-1]
        gamma = (s * y).sum() / (y * y).sum().clamp_min(1e-30)
        q *= gamma
    for (s, y, r), a in zip(zip(S, Y, rho), reversed(alphas)):
        b = r * (y * q).sum()
        q += (a - b) * s
    return -q


@torch.no_grad()
def lbfgs_step(solver, state, control, iter_cap, tol, compute_energy, ls_state,
               measure_residual=False, history=8):
    """One time step solved by two-loop L-BFGS with plateau-aware backtracking.

    Analytic Warp gradients (pinned rows zeroed) are supplied manually; the
    curvature history is rebuilt fresh each step (the IP changes with the
    inertial target, so cross-step history is stale). Falls back to steepest
    descent when the L-BFGS direction is not a descent direction or its line
    search fails."""
    solver.prepare(state, control)
    pinned = solver.model.pinned
    nfree = int((~pinned).sum())
    x = state.candidate.detach().clone()
    energy, terms = total_energy(solver, state, x)
    g, res = _free_grad(solver, state, x, pinned, nfree)
    S, Y, rho = deque(maxlen=history), deque(maxlen=history), deque(maxlen=history)
    used = 0
    backtracks = 0
    fails = 0
    alpha0 = ls_state.get("alpha", 1e-4)
    for _ in range(iter_cap):
        if res <= tol:
            break
        used += 1
        d = _two_loop(g, S, Y, rho)
        if float((g * d).sum()) >= 0.0:  # not a descent direction
            d = -g
        x_old, g_old = x, g
        alpha = 1.0 if S else min(alpha0 * 2.0, 1.0)
        ok, x, energy, terms, g, res, alpha, bt, _ = _plateau_ls(
            solver, state, x, energy, terms, g, res, d, alpha, pinned, nfree)
        backtracks += bt
        if not ok and S:
            # retry as pure steepest descent with the warm-started small alpha
            S.clear(); Y.clear(); rho.clear()
            ok, x, energy, terms, g, res, alpha, bt, _ = _plateau_ls(
                solver, state, x, energy, terms, g, res, -g, alpha0, pinned, nfree)
            backtracks += bt
        if not ok:
            fails += 1
            break  # converged to line-search precision
        if not S:
            ls_state["alpha"] = max(alpha, 1e-10)  # warm-start the first-iter alpha
        s_vec = x - x_old
        y_vec = g - g_old
        sy = float((s_vec * y_vec).sum())
        if sy > 1e-12:
            S.append(s_vec)
            Y.append(y_vec)
            rho.append(1.0 / sy)
    state.candidate = x
    solver.finish(state)
    extra = {"residual_rms": res, "inner_iters": used,
             "lbfgs_backtracks": backtracks, "lbfgs_ls_fail": fails}
    return (terms if compute_energy else {}), extra


STEPPERS = {"learned": None, "gd": gd_step, "lbfgs": lbfgs_step}
