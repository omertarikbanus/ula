/*
 * The quadratic program of whole-body control: a diagonal cost, the base's
 * equations of motion as equalities and the friction limits as inequalities.
 *
 * The active-set part is a fixed-size port of QuadProg++ (File $Id:
 * QuadProg++.cc 232 2007-06-21), the dual method of Goldfarb and Idnani:
 *   Author: Luca Di Gaspero
 *   DIEGM - University of Udine, Italy
 *   luca.digaspero@uniud.it
 *   http://www.diegm.uniud.it/digaspero/
 * It may be modified and distributed under the terms of the MIT license, see
 * third-party/Goldfarb_Optimizer/LICENSE.txt.
 */

#ifndef ULA_CONTROL_CORE_FRICTION_QP_HH
#define ULA_CONTROL_CORE_FRICTION_QP_HH

#include <limits>

#include "control/core/dynamics.hh"

namespace ula::core {

constexpr int kQpVars = 18;         // base acceleration, 3 per stance foot
constexpr int kQpEqualities = 6;    // always all six
constexpr int kQpInequalities = 24;  // 6 per stance foot

// minimise   1/2 sum_i cost[i] x[i]^2
// subject to eq x + eq0 = 0,  ineq x + ineq0 >= 0
template <class S>
struct FrictionQp {
  int vars, inequalities;
  S cost[kQpVars];
  S eq[kQpEqualities][kQpVars], eq0[kQpEqualities];
  S ineq[kQpInequalities][kQpVars], ineq0[kQpInequalities];
};

namespace detail {

template <class S>
struct ActiveSet {
  static constexpr int kMax = kQpEqualities + kQpInequalities;
  S R[kQpVars][kQpVars], J[kQpVars][kQpVars];
  S d[kQpVars], z[kQpVars], r[kMax], u[kMax];
  int A[kMax];  // active constraints, the equalities first
  int iq;       // how many
  S R_norm;
};

template <class S>
ULA_HD S dotProduct(int n, const S* a, const S* b) {
  S sum = 0;
  for (int i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

template <class S>
ULA_HD S hypotenuse(S a, S b) {
  a = a < 0 ? -a : a;
  b = b < 0 ? -b : b;
  if (a > b) return a * std::sqrt(S(1) + (b / a) * (b / a));
  if (b > a) return b * std::sqrt(S(1) + (a / b) * (a / b));
  return a * std::sqrt(S(2));
}

// Step directions for the constraint normal np: z in x, -r in the multipliers.
template <class S>
ULA_HD void stepDirections(ActiveSet<S>& w, int n, const S* np) {
  for (int i = 0; i < n; ++i) {
    w.d[i] = 0;
    for (int j = 0; j < n; ++j) w.d[i] += w.J[j][i] * np[j];
  }
  for (int i = 0; i < n; ++i) {
    w.z[i] = 0;
    for (int j = w.iq; j < n; ++j) w.z[i] += w.J[i][j] * w.d[j];
  }
  for (int i = w.iq - 1; i >= 0; --i) {
    S sum = 0;
    for (int j = i + 1; j < w.iq; ++j) sum += w.R[i][j] * w.r[j];
    w.r[i] = (w.d[i] - sum) / w.R[i][i];
  }
}

// Returns false if the constraint depends on the active ones.
template <class S>
ULA_HD bool addConstraint(ActiveSet<S>& w, int n) {
  constexpr S eps = std::numeric_limits<S>::epsilon();
  for (int j = n - 1; j >= w.iq + 1; --j) {
    S cc = w.d[j - 1], ss = w.d[j];
    const S h = hypotenuse(cc, ss);
    if (h < eps) continue;
    w.d[j] = 0;
    ss /= h;
    cc /= h;
    if (cc < 0) {
      cc = -cc;
      ss = -ss;
      w.d[j - 1] = -h;
    } else {
      w.d[j - 1] = h;
    }
    const S xny = ss / (S(1) + cc);
    for (int k = 0; k < n; ++k) {
      const S t1 = w.J[k][j - 1], t2 = w.J[k][j];
      w.J[k][j - 1] = t1 * cc + t2 * ss;
      w.J[k][j] = xny * (t1 + w.J[k][j - 1]) - t2;
    }
  }
  ++w.iq;
  for (int i = 0; i < w.iq; ++i) w.R[i][w.iq - 1] = w.d[i];
  const S last = w.d[w.iq - 1] < 0 ? -w.d[w.iq - 1] : w.d[w.iq - 1];
  if (last <= eps * w.R_norm) return false;
  if (last > w.R_norm) w.R_norm = last;
  return true;
}

// Removes inequality l from the active set.
template <class S>
ULA_HD void deleteConstraint(ActiveSet<S>& w, int n, int l) {
  constexpr S eps = std::numeric_limits<S>::epsilon();
  int first = kQpEqualities;
  while (first < w.iq && w.A[first] != l) ++first;
  if (first == w.iq) return;
  for (int i = first; i < w.iq - 1; ++i) {
    w.A[i] = w.A[i + 1];
    w.u[i] = w.u[i + 1];
    for (int j = 0; j < n; ++j) w.R[j][i] = w.R[j][i + 1];
  }
  // Entry iq is the constraint being added.
  w.A[w.iq - 1] = w.A[w.iq];
  w.u[w.iq - 1] = w.u[w.iq];
  w.A[w.iq] = 0;
  w.u[w.iq] = 0;
  for (int j = 0; j < w.iq; ++j) w.R[j][w.iq - 1] = 0;
  --w.iq;

  for (int j = first; j < w.iq; ++j) {
    S cc = w.R[j][j], ss = w.R[j + 1][j];
    const S h = hypotenuse(cc, ss);
    if (h < eps) continue;
    cc /= h;
    ss /= h;
    w.R[j + 1][j] = 0;
    if (cc < 0) {
      w.R[j][j] = -h;
      cc = -cc;
      ss = -ss;
    } else {
      w.R[j][j] = h;
    }
    const S xny = ss / (S(1) + cc);
    for (int k = j + 1; k < w.iq; ++k) {
      const S t1 = w.R[j][k], t2 = w.R[j + 1][k];
      w.R[j][k] = t1 * cc + t2 * ss;
      w.R[j + 1][k] = xny * (t1 + w.R[j][k]) - t2;
    }
    for (int k = 0; k < n; ++k) {
      const S t1 = w.J[k][j], t2 = w.J[k][j + 1];
      w.J[k][j] = t1 * cc + t2 * ss;
      w.J[k][j + 1] = xny * (w.J[k][j] + t1) - t2;
    }
  }
}

// Differs from QuadProg++ in that the number of steps is bounded, a constraint
// that turned out dependent is not picked again at once, and in `float` the
// test for remaining violations is tighter. If no further step is possible, x
// keeps the last iterate, which satisfies the equalities. Returns false if the
// equalities are dependent.
template <class S>
ULA_HD bool solveActiveSet(const FrictionQp<S>& qp, S (&x)[kQpVars]) {
  constexpr S eps = std::numeric_limits<S>::epsilon();
  constexpr S inf = std::numeric_limits<S>::infinity();
  constexpr S violation_eps = eps < S(1e-9) ? eps : S(1e-9);
  constexpr int kMaxSteps = 400;
  const int n = qp.vars, m = qp.inequalities, p = kQpEqualities;

  ActiveSet<S> w;
  w.iq = 0;
  w.R_norm = 1;
  S trace = 0, inverse_trace = 0;  // of the cost and its inverse root
  for (int i = 0; i < n; ++i) {
    const S root = S(1) / std::sqrt(qp.cost[i]);
    trace += qp.cost[i];
    inverse_trace += root;
    x[i] = 0;
    for (int j = 0; j < n; ++j) {
      w.J[i][j] = i == j ? root : S(0);
      w.R[i][j] = 0;
    }
  }

  for (int i = 0; i < p; ++i) {
    const S* np = qp.eq[i];
    stepDirections(w, n, np);
    S t = 0;
    if (dotProduct(n, w.z, w.z) > eps) {
      t = (-dotProduct(n, np, x) - qp.eq0[i]) / dotProduct(n, w.z, np);
    }
    for (int k = 0; k < n; ++k) x[k] += t * w.z[k];
    w.u[w.iq] = t;
    for (int k = 0; k < w.iq; ++k) w.u[k] -= t * w.r[k];
    w.A[i] = -i - 1;
    if (!addConstraint(w, n)) return false;
  }

  bool active[kQpInequalities], excluded[kQpInequalities];
  S s[kQpInequalities], x_old[kQpVars], u_old[ActiveSet<S>::kMax];
  int A_old[ActiveSet<S>::kMax];
  for (int i = 0; i < m; ++i) active[i] = false;

  int steps = 0;
  for (;;) {
    // Step 1: how far each inequality is violated.
    S violation = 0;
    for (int i = 0; i < m; ++i) {
      excluded[i] = false;
      s[i] = dotProduct(n, qp.ineq[i], x) + qp.ineq0[i];
      if (s[i] < 0) violation -= s[i];
    }
    if (violation <= m * violation_eps * trace * inverse_trace * S(100)) {
      return true;
    }
    for (int i = 0; i < w.iq; ++i) {
      u_old[i] = w.u[i];
      A_old[i] = w.A[i];
    }
    for (int i = 0; i < n; ++i) x_old[i] = x[i];

    for (bool added = false; !added;) {
      // Step 2: add the most violated one.
      int ip = -1;
      for (int i = 0; i < m; ++i) {
        if (s[i] < (ip < 0 ? S(0) : s[ip]) && !active[i] && !excluded[i]) {
          ip = i;
        }
      }
      if (ip < 0) return true;
      const S* np = qp.ineq[ip];
      w.u[w.iq] = 0;
      w.A[w.iq] = ip;

      for (bool full_step = false; !full_step;) {
        if (++steps > kMaxSteps) return true;
        // Step 2a: directions. Step 2b: the length t is the smaller of t1,
        // where a multiplier reaches zero, and t2, where ip is satisfied.
        stepDirections(w, n, np);
        int l = 0;
        S t1 = inf, t2 = inf;
        for (int k = p; k < w.iq; ++k) {
          if (w.r[k] > 0 && w.u[k] / w.r[k] < t1) {
            t1 = w.u[k] / w.r[k];
            l = w.A[k];
          }
        }
        if (dotProduct(n, w.z, w.z) > eps) {
          t2 = -s[ip] / dotProduct(n, w.z, np);
          if (t2 < 0) t2 = inf;
        }
        const S t = t2 < t1 ? t2 : t1;
        if (t >= inf) return true;

        // Step 2c: take the step.
        for (int k = 0; k < w.iq; ++k) w.u[k] -= t * w.r[k];
        w.u[w.iq] += t;
        if (t2 < inf) {
          for (int k = 0; k < n; ++k) x[k] += t * w.z[k];
          full_step = t2 - t < eps;
        }
        if (!full_step) {
          active[l] = false;
          deleteConstraint(w, n, l);
          s[ip] = dotProduct(n, np, x) + qp.ineq0[ip];
        }
      }

      added = addConstraint(w, n);
      if (added) {
        active[ip] = true;
      } else {
        excluded[ip] = true;
        deleteConstraint(w, n, ip);
        for (int i = 0; i < m; ++i) active[i] = false;
        for (int i = p; i < w.iq; ++i) {
          w.A[i] = A_old[i];
          w.u[i] = u_old[i];
          active[w.A[i]] = true;
        }
        for (int i = 0; i < n; ++i) x[i] = x_old[i];
      }
    }
  }
}

}  // namespace detail

// Solves the problem directly without the inequalities, which is the solution
// if none of them is broken, and with the active-set method otherwise. Returns
// false if there is no solution.
template <class S>
ULA_HD bool solveFrictionQp(const FrictionQp<S>& qp, S (&x)[kQpVars]) {
  constexpr S kTolerance = S(1e-5);  // N
  S g[kQpEqualities][kQpEqualities], y[kQpEqualities][1];
  S weight[kQpVars];
  for (int k = 0; k < qp.vars; ++k) weight[k] = S(1) / qp.cost[k];
  for (int i = 0; i < kQpEqualities; ++i) {
    y[i][0] = -qp.eq0[i];
    for (int j = 0; j <= i; ++j) {
      S sum = 0;
      for (int k = 0; k < qp.vars; ++k) {
        sum += qp.eq[i][k] * qp.eq[j][k] * weight[k];
      }
      g[i][j] = g[j][i] = sum;
    }
  }
  if (!(detail::choleskySolve(kQpEqualities, g, y) > 0)) return false;
  for (int k = 0; k < qp.vars; ++k) {
    S sum = 0;
    for (int i = 0; i < kQpEqualities; ++i) sum += qp.eq[i][k] * y[i][0];
    x[k] = sum * weight[k];
  }
  for (int i = 0; i < qp.inequalities; ++i) {
    if (detail::dotProduct(qp.vars, qp.ineq[i], x) + qp.ineq0[i] <
        -kTolerance) {
      return detail::solveActiveSet(qp, x);
    }
  }
  return true;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_FRICTION_QP_HH
