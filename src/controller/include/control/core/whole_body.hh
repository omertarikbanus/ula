/*
 * Whole-body control: joint targets and torques for any set of stance feet.
 * From KinWBC, WBIC, the task and contact classes, LocomotionCtrl and
 * WBC_Ctrl of MIT Cheetah-Software.
 *
 * The stance feet come first, then the trunk orientation, the trunk position
 * and each swing foot in the null space of everything before it. This is done
 * once for the joint targets and once, weighted by the inverse mass matrix, for
 * the accelerations. A quadratic program then trades the trunk acceleration
 * against the commanded foot forces.
 */

#ifndef ULA_CONTROL_CORE_WHOLE_BODY_HH
#define ULA_CONTROL_CORE_WHOLE_BODY_HH

#include <limits>

#include "control/LocomotionCtrlData.hh"
#include "control/core/dynamics.hh"
#include "control/core/friction_qp.hh"

namespace ula::core {

template <class T>
struct WholeBodyConfig {
  Vec3<T> kp_ori, kd_ori, kp_body, kd_body, kp_foot, kd_foot;
  T contact_mu;
  T base_weight;  // cost of the trunk acceleration, against 1 for foot forces
  T max_normal_force = 650;  // N per foot
  T knee_lower_limit;        // rad, for applyKneeFloor()
};

template <class T>
struct WholeBodyOutput {
  Vec12<T> q_des, qd_des, tau_ff;
  Vec18<T> qdd;
  Vec3<T> foot_force[kLegs];  // of the ground on the foot, zero in swing
};

namespace detail {

template <class T>
struct StanceFeet {
  int count;
  int leg[kLegs];
  T jacobian[12][18];  // 3 rows per foot
};

// A trunk or swing-foot task. Its Jacobian is zero outside columns `col`.
template <class T>
struct BodyTask {
  int cols, col[9];
  T jacobian[3][9];
};

// inverse = J W and g = J W J^T, with W the identity if `metric` is null. Row i
// of J is zero outside the base and leg[i / 3], or full if `leg` is null.
template <class S, class T>
ULA_HD void weightRows(int rows, const int* leg, const T (*jacobian)[18],
                       const Mat18<T>* metric, S (&g)[12][12],
                       S (&inverse)[12][18]) {
  for (int i = 0; i < rows; ++i) {
    const int begin = leg ? 6 + 3 * leg[i / 3] : 6;
    const int end = leg ? begin + 3 : 18;
    if (metric) {
      for (int j = 0; j < 18; ++j) inverse[i][j] = 0;
      for (int c = 0; c < end; c = c == 5 ? begin : c + 1) {
        const S a = S(jacobian[i][c]);
        for (int j = 0; j < 18; ++j) inverse[i][j] += a * S((*metric)(j, c));
      }
    } else {
      for (int j = 0; j < 18; ++j) inverse[i][j] = S(jacobian[i][j]);
    }
    for (int j = 0; j <= i; ++j) {
      const int first = leg ? 6 + 3 * leg[j / 3] : 6;
      const int last = leg ? first + 3 : 18;
      S sum = 0;
      for (int c = 0; c < 6; ++c) sum += inverse[i][c] * S(jacobian[j][c]);
      for (int c = first; c < last; ++c) {
        sum += inverse[i][c] * S(jacobian[j][c]);
      }
      g[i][j] = g[j][i] = sum;
    }
  }
}

// Eigenvalues (the diagonal of a) and eigenvectors (the columns of v) of a
// symmetric matrix of size n, by Jacobi rotations.
template <class S>
ULA_HD void symmetricEigen(int n, S (&a)[12][12], S (&v)[12][12]) {
  constexpr S eps = std::numeric_limits<S>::epsilon();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) v[i][j] = i == j ? S(1) : S(0);
  }
  for (int sweep = 0; sweep < 20; ++sweep) {
    S off = 0, diagonal = 0;
    for (int i = 0; i < n; ++i) {
      diagonal += a[i][i] * a[i][i];
      for (int j = 0; j < i; ++j) off += a[i][j] * a[i][j];
    }
    if (!(off > eps * eps * diagonal)) return;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        if (a[p][q] == 0) continue;
        const S theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const S root = std::sqrt(theta * theta + 1);
        const S t = theta < 0 ? S(1) / (theta - root) : S(1) / (theta + root);
        const S c = S(1) / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          const S x = a[k][p], y = a[k][q];
          a[k][p] = c * x - s * y;
          a[k][q] = s * x + c * y;
        }
        for (int k = 0; k < n; ++k) {
          const S x = a[p][k], y = a[q][k];
          a[p][k] = c * x - s * y;
          a[q][k] = s * x + c * y;
        }
        a[p][q] = a[q][p] = 0;
        for (int k = 0; k < n; ++k) {
          const S x = v[k][p], y = v[k][q];
          v[k][p] = c * x - s * y;
          v[k][q] = s * x + c * y;
        }
      }
    }
  }
}

// inverse^T = W J^T (J W J^T)^+, for the arguments of weightRows(). Eigenvalues
// of J W J^T up to `cutoff` count as zero. Those are the squared singular
// values of J if W is the identity.
template <class T, class Tqp>
ULA_HD void taskInverse(int rows, const int* leg, const T (*jacobian)[18],
                        const Mat18<T>* metric, double cutoff,
                        T (&inverse)[12][18]) {
  T g[12][12];
  weightRows<T>(rows, leg, jacobian, metric, g, inverse);
  if (choleskySolve(rows, g, inverse) >= T(10 * cutoff)) return;

  Tqp a[12][12], v[12][12], weighted[12][18];
  weightRows<Tqp>(rows, leg, jacobian, metric, a, weighted);
  symmetricEigen(rows, a, v);
  Tqp sum[12][18];
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < 18; ++j) sum[i][j] = 0;
  }
  for (int e = 0; e < rows; ++e) {
    if (a[e][e] <= Tqp(cutoff)) continue;
    for (int j = 0; j < 18; ++j) {
      Tqp projection = 0;
      for (int i = 0; i < rows; ++i) projection += v[i][e] * weighted[i][j];
      projection /= a[e][e];
      for (int i = 0; i < rows; ++i) sum[i][j] += v[i][e] * projection;
    }
  }
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < 18; ++j) inverse[i][j] = T(sum[i][j]);
  }
}

// Solves the task hierarchy for K right-hand sides at once. x[k] holds the
// solution of the k-th.
template <class T, class Tqp, int K>
ULA_HD void solveHierarchy(const StanceFeet<T>& stance,
                           const T (&stance_target)[12][K], int tasks,
                           const BodyTask<T> (&task)[6],
                           const T (&target)[6][3][K], const Mat18<T>* metric,
                           double cutoff, T (&x)[K][18]) {
  T null_space[18][18], inverse[12][18];
  for (int i = 0; i < 18; ++i) {
    for (int k = 0; k < K; ++k) x[k][i] = 0;
    for (int j = 0; j < 18; ++j) null_space[i][j] = i == j ? T(1) : T(0);
  }

  // Stage -1 is the stance feet, then one stage per task.
  for (int stage = stance.count > 0 ? -1 : 0; stage < tasks; ++stage) {
    T projected[3][18], residual[12][K];
    const T(*jacobian)[18] = projected;
    int rows = 3;
    if (stage < 0) {
      rows = 3 * stance.count;
      jacobian = stance.jacobian;
      for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < K; ++k) residual[i][k] = stance_target[i][k];
      }
    } else {
      const BodyTask<T>& now = task[stage];
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 18; ++j) projected[i][j] = 0;
        for (int k = 0; k < K; ++k) residual[i][k] = target[stage][i][k];
        for (int c = 0; c < now.cols; ++c) {
          const T a = now.jacobian[i][c];
          const int col = now.col[c];
          for (int j = 0; j < 18; ++j) {
            projected[i][j] += a * null_space[col][j];
          }
          for (int k = 0; k < K; ++k) residual[i][k] -= a * x[k][col];
        }
      }
    }
    taskInverse<T, Tqp>(rows, stage < 0 ? stance.leg : nullptr, jacobian,
                        metric, cutoff, inverse);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < K; ++k) {
        for (int i = 0; i < 18; ++i) x[k][i] += inverse[r][i] * residual[r][k];
      }
    }
    if (stage == tasks - 1) break;
    for (int i = 0; i < 18; ++i) {
      for (int r = 0; r < rows; ++r) {
        const T a = inverse[r][i];
        for (int j = 0; j < 18; ++j) null_space[i][j] -= a * jacobian[r][j];
      }
    }
  }
}

// Rotation vector, in the world frame, from the orientation to the desired
// roll, pitch and yaw.
template <class T>
ULA_HD Vec3<T> orientationError(const Vec3<T>& rpy_des,
                                const Quat<T>& orientation) {
  const Vec3<T> half = rpy_des * T(0.5);
  const T sr = std::sin(half[0]), cr = std::cos(half[0]);
  const T sp = std::sin(half[1]), cp = std::cos(half[1]);
  const T sy = std::sin(half[2]), cy = std::cos(half[2]);
  const T w_des = cr * cp * cy + sr * sp * sy;
  const Vec3<T> v_des(sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                      cr * cp * sy - sr * sp * cy);
  // desired times inverse of current
  const T w = orientation[0];
  const Vec3<T> v = -orientation.template tail<3>();
  const T w_error = w_des * w - v_des.dot(v);
  Vec3<T> error = w_des * v + w * v_des + v_des.cross(v);
  if (w_error < 0) error = -error;

  const T sine = std::sqrt(error.dot(error));  // of half the angle
  const T angle = T(2) * std::asin(sine);
  if (angle < T(1e-7)) return Vec3<T>::Zero();
  return error * (angle / std::sin(angle / T(2)));
}

}  // namespace detail

// Joint targets, torques, accelerations and foot forces for the commands in
// `data`. Feet with contact_state > 0 are in stance. Tqp is the number type of
// the quadratic program and of the near-singular case; a base weight of 10,000
// needs double. Returns false if a result is not finite; `out` must not be used
// then. The knee floor is separate, see applyKneeFloor().
template <class T, class Tqp = double>
ULA_HD bool solveWholeBody(const WholeBodyConfig<T>& config,
                           const RobotState<T>& state,
                           const Dynamics<T>& dynamics,
                           const LocomotionCtrlData<T>& data,
                           WholeBodyOutput<T>& out) {
  const Mat3<T> to_world =
      rotationFromQuat<T>(state.orientation).transpose();

  detail::StanceFeet<T> stance;
  detail::BodyTask<T> task[6];
  // Joint targets: position error and velocity. Then accelerations.
  T stance_motion[12][2], motion[6][3][2];
  T stance_acc[12][1], acc[6][3][1];
  stance.count = 0;
  int tasks = 0;

  const auto addTask = [&](const Vec3<T>& error, const Vec3<T>& velocity,
                           const Vec3<T>& acceleration) {
    for (int i = 0; i < 3; ++i) {
      motion[tasks][i][0] = error[i];
      motion[tasks][i][1] = velocity[i];
      acc[tasks][i][0] = acceleration[i];
    }
    ++tasks;
  };

  for (int t = 0; t < 2; ++t) {
    task[t].cols = 3;
    for (int c = 0; c < 3; ++c) {
      task[t].col[c] = 3 * t + c;
      for (int i = 0; i < 3; ++i) task[t].jacobian[i][c] = to_world(i, c);
    }
  }
  {
    const Vec3<T> error =
        detail::orientationError<T>(data.pBody_RPY_des, state.orientation);
    const Vec3<T> velocity_error =
        to_world * (data.vBody_Ori_des - state.omega_body);
    addTask(error, data.vBody_Ori_des,
            config.kp_ori.cwiseProduct(error) +
                config.kd_ori.cwiseProduct(velocity_error));
  }
  {
    const Vec3<T> error = data.pBody_des - state.position;
    const Vec3<T> velocity_error = data.vBody_des - to_world * state.v_body;
    addTask(error, data.vBody_des,
            config.kp_body.cwiseProduct(error) +
                config.kd_body.cwiseProduct(velocity_error) + data.aBody_des);
  }
  for (int leg = 0; leg < kLegs; ++leg) {
    const Eigen::Matrix<T, 3, 18>& jacobian = dynamics.foot_jacobian[leg];
    if (data.contact_state[leg] > 0) {
      const int row = 3 * stance.count;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 18; ++j) {
          stance.jacobian[row + i][j] = jacobian(i, j);
        }
        stance_motion[row + i][0] = stance_motion[row + i][1] = 0;
        stance_acc[row + i][0] = -dynamics.foot_bias[leg][i];
      }
      stance.leg[stance.count++] = leg;
    } else {
      task[tasks].cols = 9;
      for (int c = 0; c < 9; ++c) {
        const int col = c < 6 ? c : 3 * leg + c;
        task[tasks].col[c] = col;
        for (int i = 0; i < 3; ++i) {
          task[tasks].jacobian[i][c] = jacobian(i, col);
        }
      }
      const Vec3<T> error = data.pFoot_des[leg] - dynamics.foot_position[leg];
      const Vec3<T> velocity_error =
          data.vFoot_des[leg] - dynamics.foot_velocity[leg];
      addTask(error, data.vFoot_des[leg],
              config.kp_foot.cwiseProduct(error) +
                  config.kd_foot.cwiseProduct(velocity_error) +
                  data.aFoot_des[leg] - dynamics.foot_bias[leg]);
    }
  }

  T joint_motion[2][18], qdd[1][18];
  detail::solveHierarchy<T, Tqp, 2>(stance, stance_motion, tasks, task, motion,
                                    nullptr, 1e-6, joint_motion);
  detail::solveHierarchy<T, Tqp, 1>(stance, stance_acc, tasks, task, acc,
                                    &dynamics.mass_inverse, 1e-4, qdd);
  for (int j = 0; j < 12; ++j) {
    out.q_des[j] = state.q[j] + joint_motion[0][6 + j];
    out.qd_des[j] = joint_motion[1][6 + j];
  }

  // Change of the trunk acceleration and of the foot forces that satisfies the
  // trunk's equations of motion and the friction limits.
  FrictionQp<Tqp> qp;
  qp.vars = 6 + 3 * stance.count;
  qp.inequalities = 6 * stance.count;
  for (int i = 0; i < qp.vars; ++i) {
    qp.cost[i] = i < 6 ? Tqp(config.base_weight) : Tqp(1);
  }
  for (int i = 0; i < 6; ++i) {
    Tqp sum = Tqp(dynamics.coriolis[i]) + Tqp(dynamics.gravity[i]);
    for (int j = 0; j < 18; ++j) {
      sum += Tqp(dynamics.mass(i, j)) * Tqp(qdd[0][j]);
    }
    for (int j = 0; j < 6; ++j) qp.eq[i][j] = Tqp(dynamics.mass(i, j));
    for (int j = 0; j < 3 * stance.count; ++j) {
      qp.eq[i][6 + j] = -Tqp(stance.jacobian[j][i]);
      sum -= Tqp(stance.jacobian[j][i]) *
             Tqp(data.Fr_des[stance.leg[j / 3]][j % 3]);
    }
    qp.eq0[i] = sum;
  }
  for (int foot = 0; foot < stance.count; ++foot) {
    const Vec3<T>& force = data.Fr_des[stance.leg[foot]];
    const Tqp mu = Tqp(config.contact_mu), fz = Tqp(force[2]);
    const int row = 6 * foot, col = 6 + 3 * foot;
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < qp.vars; ++j) qp.ineq[row + i][j] = 0;
    }
    // fz >= 0, |fx| <= mu fz, |fy| <= mu fz, fz <= max_normal_force
    qp.ineq[row][col + 2] = 1;
    qp.ineq0[row] = fz;
    for (int i = 0; i < 4; ++i) {
      const int axis = i / 2;
      const Tqp sign = i % 2 == 0 ? Tqp(1) : Tqp(-1);
      qp.ineq[row + 1 + i][col + axis] = sign;
      qp.ineq[row + 1 + i][col + 2] = mu;
      qp.ineq0[row + 1 + i] = sign * Tqp(force[axis]) + mu * fz;
    }
    qp.ineq[row + 5][col + 2] = -1;
    qp.ineq0[row + 5] = Tqp(config.max_normal_force) - fz;
  }
  Tqp change[kQpVars];
  if (!solveFrictionQp(qp, change)) return false;

  for (int i = 0; i < 18; ++i) {
    out.qdd[i] = i < 6 ? T(qdd[0][i] + change[i]) : qdd[0][i];
  }
  for (int leg = 0; leg < kLegs; ++leg) out.foot_force[leg].setZero();
  for (int j = 0; j < 3 * stance.count; ++j) {
    const int leg = stance.leg[j / 3];
    out.foot_force[leg][j % 3] = T(data.Fr_des[leg][j % 3] + change[6 + j]);
  }

  // Joint rows of the equations of motion; legs only couple to the trunk.
  for (int j = 0; j < 12; ++j) {
    const int leg = j / 3, row = 6 + j;
    T sum = dynamics.coriolis[row] + dynamics.gravity[row];
    for (int i = 0; i < 6; ++i) sum += dynamics.mass(row, i) * out.qdd[i];
    for (int i = 0; i < 3; ++i) {
      const int col = 6 + 3 * leg + i;
      sum += dynamics.mass(row, col) * out.qdd[col];
      sum -= dynamics.foot_jacobian[leg](i, row) * out.foot_force[leg][i];
    }
    out.tau_ff[j] = sum;
  }
  return detail::isFinite(out.q_des) && detail::isFinite(out.qd_des) &&
         detail::isFinite(out.tau_ff) && detail::isFinite(out.qdd);
}

// Knee floor 0.05 rad above the robot's knee limit. Below it a one-sided
// spring is added to the torque, which carries the stance load (about -3 Nm at
// the floor) and must not be replaced. 100 Nm/rad adds 5 Nm at the limit, about
// that load. The joint targets may not push further in: with qd_des >= 0, the
// joint damping brakes the knee. Call it once per solution.
template <class T>
ULA_HD void applyKneeFloor(T knee_lower_limit, const Vec12<T>& q,
                           WholeBodyOutput<T>& out) {
  constexpr T kStiffness = 100;  // Nm/rad
  const T floor = knee_lower_limit + T(0.05);
  for (int leg = 0; leg < kLegs; ++leg) {
    const int knee = 3 * leg + 2;
    if (out.q_des[knee] < floor || q[knee] < floor) {
      if (out.q_des[knee] < floor) out.q_des[knee] = floor;
      if (out.qd_des[knee] < 0) out.qd_des[knee] = 0;
    }
    if (q[knee] < floor) {
      out.tau_ff[knee] += kStiffness * (floor - q[knee]);
    }
  }
}

// A foot that has just left the ground is told to stay where it is for this
// tick. previous_contact starts at one and is updated here.
template <class T>
ULA_HD void alignSwingStart(Vec4<T>& previous_contact,
                            const Vec3<T> foot_world[4],
                            LocomotionCtrlData<T>& data) {
  for (int leg = 0; leg < kLegs; ++leg) {
    const bool was_contact = previous_contact[leg] > T(0.5);
    const bool now_contact = data.contact_state[leg] > T(0.5);
    if (!was_contact || now_contact) continue;
    data.pFoot_des[leg] = foot_world[leg];
    data.vFoot_des[leg].setZero();
    data.aFoot_des[leg].setZero();
  }
  previous_contact = data.contact_state;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_WHOLE_BODY_HH
