/*
 * Rigid-body dynamics of the quadruped: a floating base and four legs of three
 * joints, each joint with a rotor. From FloatingBaseModel.h/.cpp of MIT
 * Cheetah-Software, which follows Featherstone, "Rigid Body Dynamics
 * Algorithms", and for the rotors Jain, "Robot and Multibody Dynamics".
 * C^T v follows FloatingBaseModel::getCoriolisMatrix, which was ported from
 * demir-locomotion-sofware (acf2456).
 *
 * The generalised velocity v is the base's angular and linear velocity in body
 * coordinates, then the joint rates in the order FR, FL, HR, HL and ab/ad, hip,
 * knee. Spatial vectors have the angular part first.
 */

#ifndef ULA_CONTROL_CORE_DYNAMICS_HH
#define ULA_CONTROL_CORE_DYNAMICS_HH

#include "control/core/common.hh"

namespace ula::core {

// Robot constants. Filled once by Quadruped::robotModel().
template <class T>
struct RobotModel {
  Mat6<T> base_inertia;
  Mat6<T> link_inertia[kLegs][3], rotor_inertia[kLegs][3];
  Vec3<T> joint_position[kLegs][3], rotor_position[kLegs][3];  // in the parent
  Mat3<T> joint_rotation[3];  // parent to link and to rotor at zero angle
  T gear_ratio[3];
  Vec3<T> foot_point;  // in the calf frame
  T foot_radius;       // of a sphere around foot_point, 0 for a point foot
  Vec3<T> gravity;     // world frame
};

template <class T>
struct RobotState {
  Quat<T> orientation;  // (w, x, y, z)
  Vec3<T> position, omega_body, v_body;
  Vec12<T> q, qd;
};

template <class T>
struct Dynamics {
  // mass * v_dot + coriolis + gravity = joint torque + sum foot_jacobian^T f
  Mat18<T> mass, mass_inverse;
  Vec18<T> gravity, coriolis;
  Vec18<T> coriolis_t_v;  // C^T v; rotors only count through the inertias
  // World frame. foot_bias is the foot acceleration at v_dot = 0. The contact
  // of a sphere foot is its material point at the sphere's lowest point.
  Vec3<T> foot_position[kLegs], foot_velocity[kLegs], foot_bias[kLegs];
  Eigen::Matrix<T, 3, 18> foot_jacobian[kLegs];
};

namespace detail {

// Child frame in its parent: r rotates parent to child coordinates, p is the
// child's origin in the parent.
template <class T>
struct FrameTransform {
  Mat3<T> r;
  Vec3<T> p;
};

// One link. The sums run over the link and everything it carries.
template <class T>
struct LinkState {
  FrameTransform<T> up, rotor;  // from the parent
  Mat3<T> r;                    // world to link
  Vec3<T> origin;               // from the base origin, world axes
  SVec<T> v, bias;              // velocity, acceleration at v_dot = 0
  SVec<T> force, rotor_force;   // needed for `bias`
  Mat6<T> inertia_sum;          // of I
  Mat6<T> rate_sum;             // of B = v x* I
  SVec<T> child_momentum;       // of I_sum S qd, link itself not included
  SVec<T> child_rate;           // of B_sum^T S qd, link itself not included
};

ULA_HD inline int jointAxis(int joint) { return joint == 0 ? 0 : 1; }

// Coordinate rotation about x (axis 0) or y (axis 1).
template <class T>
ULA_HD Mat3<T> jointRotation(int axis, T angle) {
  const T s = std::sin(angle), c = std::cos(angle);
  Mat3<T> r = Mat3<T>::Identity();
  if (axis == 0) {
    r(1, 1) = c;
    r(1, 2) = s;
    r(2, 1) = -s;
    r(2, 2) = c;
  } else {
    r(0, 0) = c;
    r(0, 2) = -s;
    r(2, 0) = s;
    r(2, 2) = c;
  }
  return r;
}

template <class T>
ULA_HD SVec<T> stack(const Vec3<T>& angular, const Vec3<T>& linear) {
  SVec<T> v;
  v.template head<3>() = angular;
  v.template tail<3>() = linear;
  return v;
}

template <class T>
ULA_HD SVec<T> motionToChild(const FrameTransform<T>& x, const SVec<T>& v) {
  const Vec3<T> w = v.template head<3>(), l = v.template tail<3>();
  return stack<T>(x.r * w, x.r * (l - x.p.cross(w)));
}

template <class T>
ULA_HD SVec<T> forceToParent(const FrameTransform<T>& x, const SVec<T>& f) {
  const Vec3<T> n = f.template head<3>(), l = f.template tail<3>();
  const Vec3<T> linear = x.r.transpose() * l;
  return stack<T>(x.r.transpose() * n + x.p.cross(linear), linear);
}

// X^T m X, with X the motion transform of x: m seen from the parent.
template <class T>
ULA_HD Mat6<T> matrixToParent(const FrameTransform<T>& x, const Mat6<T>& m) {
  const Mat3<T> p = crossMatrix<T>(x.p), rt = x.r.transpose();
  const Mat3<T> a = rt * m.template block<3, 3>(0, 0) * x.r;
  const Mat3<T> b = rt * m.template block<3, 3>(0, 3) * x.r;
  const Mat3<T> c = rt * m.template block<3, 3>(3, 0) * x.r;
  const Mat3<T> d = rt * m.template block<3, 3>(3, 3) * x.r;
  const Mat3<T> top_right = b + p * d;
  Mat6<T> out;
  out.template block<3, 3>(0, 0) = a + p * c - top_right * p;
  out.template block<3, 3>(0, 3) = top_right;
  out.template block<3, 3>(3, 0) = c - d * p;
  out.template block<3, 3>(3, 3) = d;
  return out;
}

template <class T>
ULA_HD SVec<T> crossMotion(const SVec<T>& a, const SVec<T>& b) {
  const Vec3<T> aw = a.template head<3>(), al = a.template tail<3>();
  const Vec3<T> bw = b.template head<3>(), bl = b.template tail<3>();
  return stack<T>(aw.cross(bw), aw.cross(bl) + al.cross(bw));
}

template <class T>
ULA_HD SVec<T> crossForce(const SVec<T>& v, const SVec<T>& f) {
  const Vec3<T> w = v.template head<3>(), l = v.template tail<3>();
  const Vec3<T> fn = f.template head<3>(), fl = f.template tail<3>();
  return stack<T>(w.cross(fn) + l.cross(fl), w.cross(fl));
}

// The matrix v x* m.
template <class T>
ULA_HD Mat6<T> crossForceMatrix(const SVec<T>& v, const Mat6<T>& m) {
  Mat6<T> out;
  for (int i = 0; i < 6; ++i) {
    const SVec<T> column = m.col(i);
    out.col(i) = crossForce<T>(v, column);
  }
  return out;
}

// Entries of C^T v at a link (all six for the base, the joint axis otherwise).
template <class T>
ULA_HD SVec<T> coriolisTransposeForce(const LinkState<T>& link) {
  const SVec<T> momentum = link.inertia_sum * link.v + link.child_momentum;
  return link.rate_sum.transpose() * link.v + link.child_rate -
         crossForce<T>(link.v, momentum);
}

// Solves G X = B in place for a symmetric positive definite G of size n,
// taking the largest remaining pivot first. Returns the smallest pivot, or 0
// if G is not positive definite.
template <class T, int N, int M>
ULA_HD T choleskySolve(int n, T (&g)[N][N], T (&b)[N][M]) {
  int order[N];
  T inv[N], pivot = 0;
  for (int i = 0; i < n; ++i) order[i] = i;
  for (int k = 0; k < n; ++k) {
    int best = k;
    for (int i = k + 1; i < n; ++i) {
      if (g[order[i]][order[i]] > g[order[best]][order[best]]) best = i;
    }
    const int c = order[best];
    order[best] = order[k];
    order[k] = c;
    pivot = g[c][c];
    if (!(pivot > 0)) return T(0);
    inv[c] = T(1) / std::sqrt(pivot);
    for (int i = k + 1; i < n; ++i) g[order[i]][c] *= inv[c];
    for (int i = k + 1; i < n; ++i) {
      const int r = order[i];
      for (int j = k + 1; j <= i; ++j) {
        const int s = order[j];
        g[r][s] -= g[r][c] * g[s][c];
        g[s][r] = g[r][s];
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    const int r = order[i];
    for (int k = 0; k < i; ++k) {
      const T l = g[r][order[k]];
      for (int m = 0; m < M; ++m) b[r][m] -= l * b[order[k]][m];
    }
    for (int m = 0; m < M; ++m) b[r][m] *= inv[r];
  }
  for (int i = n - 1; i >= 0; --i) {
    const int r = order[i];
    for (int k = i + 1; k < n; ++k) {
      const T l = g[order[k]][r];
      for (int m = 0; m < M; ++m) b[r][m] -= l * b[order[k]][m];
    }
    for (int m = 0; m < M; ++m) b[r][m] *= inv[r];
  }
  return pivot;
}

// Inverse of the mass matrix. The joints of different legs do not couple, so
// the legs are eliminated first, which leaves a 6x6 system for the base.
template <class T>
ULA_HD bool invertMass(const Mat18<T>& mass, Mat18<T>& inverse) {
  Mat3<T> leg_inverse[kLegs];
  Eigen::Matrix<T, 6, 3> coupling[kLegs];  // M_base,leg M_leg^-1
  Mat6<T> base = mass.template block<6, 6>(0, 0);
  for (int leg = 0; leg < kLegs; ++leg) {
    const int o = 6 + 3 * leg;
    const Mat3<T> leg_mass = mass.template block<3, 3>(o, o);
    const Eigen::Matrix<T, 6, 3> cross = mass.template block<6, 3>(0, o);
    leg_inverse[leg] = leg_mass.inverse();
    coupling[leg] = cross * leg_inverse[leg];
    base -= coupling[leg] * cross.transpose();
  }
  T g[6][6], b[6][6];
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      g[i][j] = base(i, j);
      b[i][j] = i == j ? T(1) : T(0);
    }
  }
  if (!(choleskySolve(6, g, b) > 0)) return false;
  Mat6<T> base_inverse;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) base_inverse(i, j) = b[i][j];
  }
  inverse.template block<6, 6>(0, 0) = base_inverse;
  for (int leg = 0; leg < kLegs; ++leg) {
    const int o = 6 + 3 * leg;
    const Eigen::Matrix<T, 6, 3> cross = -(base_inverse * coupling[leg]);
    inverse.template block<6, 3>(0, o) = cross;
    inverse.template block<3, 6>(o, 0) = cross.transpose();
    for (int other = 0; other <= leg; ++other) {
      const int p = 6 + 3 * other;
      Mat3<T> block = -(cross.transpose() * coupling[other]);
      if (other == leg) block += leg_inverse[leg];
      inverse.template block<3, 3>(o, p) = block;
      inverse.template block<3, 3>(p, o) = block.transpose();
    }
  }
  return true;
}

template <class Derived>
ULA_HD bool isFinite(const Eigen::MatrixBase<Derived>& m) {
  for (int i = 0; i < m.size(); ++i) {
    if (!std::isfinite(m.derived().coeff(i))) return false;
  }
  return true;
}

}  // namespace detail

// Returns false if a result is not finite.
template <class T>
ULA_HD bool computeDynamics(const RobotModel<T>& model,
                            const RobotState<T>& state, Dynamics<T>& out) {
  using namespace detail;
  LinkState<T> link[4];  // the base and the three links of the current leg
  LinkState<T>& base = link[0];
  base.r = rotationFromQuat<T>(state.orientation);
  base.origin.setZero();
  base.v = stack<T>(state.omega_body, state.v_body);
  base.bias.setZero();
  base.force = crossForce<T>(base.v, model.base_inertia * base.v);
  base.inertia_sum = model.base_inertia;
  base.rate_sum = crossForceMatrix<T>(base.v, model.base_inertia);
  base.child_momentum.setZero();
  base.child_rate.setZero();
  const Mat3<T> base_to_world = base.r.transpose();

  out.mass.setZero();
  for (int leg = 0; leg < kLegs; ++leg) {
    // From the base to the foot: velocities, accelerations and forces.
    for (int j = 1; j <= 3; ++j) {
      const LinkState<T>& parent = link[j - 1];
      LinkState<T>& body = link[j];
      const int joint = j - 1, axis = jointAxis(joint);
      const T q = state.q[3 * leg + joint], qd = state.qd[3 * leg + joint];
      const T gear = model.gear_ratio[joint];
      const Mat6<T>& inertia = model.link_inertia[leg][joint];
      const Mat6<T>& rotor_inertia = model.rotor_inertia[leg][joint];

      body.up.r = jointRotation<T>(axis, q) * model.joint_rotation[joint];
      body.up.p = model.joint_position[leg][joint];
      body.r = body.up.r * parent.r;
      body.origin = parent.origin + parent.r.transpose() * body.up.p;
      SVec<T> joint_v = SVec<T>::Zero();
      joint_v[axis] = qd;
      body.v = motionToChild<T>(body.up, parent.v) + joint_v;
      body.bias = motionToChild<T>(body.up, parent.bias) +
                  crossMotion<T>(body.v, joint_v);
      body.force = inertia * body.bias +
                   crossForce<T>(body.v, inertia * body.v);

      body.rotor.r =
          jointRotation<T>(axis, q * gear) * model.joint_rotation[joint];
      body.rotor.p = model.rotor_position[leg][joint];
      joint_v[axis] = gear * qd;
      const SVec<T> rotor_v = motionToChild<T>(body.rotor, parent.v) + joint_v;
      const SVec<T> rotor_bias = motionToChild<T>(body.rotor, parent.bias) +
                                 crossMotion<T>(rotor_v, joint_v);
      body.rotor_force = rotor_inertia * rotor_bias +
                         crossForce<T>(rotor_v, rotor_inertia * rotor_v);

      body.inertia_sum = inertia;
      body.rate_sum = crossForceMatrix<T>(body.v, inertia);
      body.child_momentum.setZero();
      body.child_rate.setZero();
    }

    const LinkState<T>& calf = link[3];
    const Mat3<T> calf_to_world = calf.r.transpose();
    const Vec3<T> up_in_calf = calf.r.col(2);
    const Vec3<T> point = model.foot_point - model.foot_radius * up_in_calf;
    const Vec3<T> arm = calf.origin + calf_to_world * point;  // from the base
    const Vec3<T> w = calf.v.template head<3>();
    const Vec3<T> w_dot = calf.bias.template head<3>();
    const Vec3<T> point_v = calf.v.template tail<3>() + w.cross(point);
    const Vec3<T> point_bias = calf.bias.template tail<3>() +
                               w_dot.cross(point) + w.cross(point_v);
    out.foot_position[leg] = state.position + arm;
    out.foot_velocity[leg] = calf_to_world * point_v;
    out.foot_bias[leg] = calf_to_world * point_bias;

    Eigen::Matrix<T, 3, 18>& jacobian = out.foot_jacobian[leg];
    const Vec3<T> arm_in_base = base.r * arm;
    jacobian.setZero();
    jacobian.template block<3, 3>(0, 0) =
        -(base_to_world * crossMatrix<T>(arm_in_base));
    jacobian.template block<3, 3>(0, 3) = base_to_world;
    for (int j = 1; j <= 3; ++j) {
      const Vec3<T> axis = link[j].r.row(jointAxis(j - 1)).transpose();
      const Vec3<T> from_joint = arm - link[j].origin;
      jacobian.col(6 + 3 * leg + j - 1) = axis.cross(from_joint);
    }

    // From the foot to the base: joint rows, and sums into the parent.
    for (int j = 3; j >= 1; --j) {
      LinkState<T>& parent = link[j - 1];
      const LinkState<T>& body = link[j];
      const int joint = j - 1, axis = jointAxis(joint);
      const int dof = 6 + 3 * leg + joint;
      const T qd = state.qd[3 * leg + joint];
      const T gear = model.gear_ratio[joint];
      const Mat6<T>& rotor_inertia = model.rotor_inertia[leg][joint];
      const SVec<T> momentum = body.inertia_sum.col(axis);  // for unit rate
      const SVec<T> rotor_momentum = gear * rotor_inertia.col(axis);
      const Vec3<T> parent_gravity = parent.r * model.gravity;
      const Vec3<T> link_gravity = body.up.r * parent_gravity;
      const Vec3<T> rotor_gravity = body.rotor.r * parent_gravity;

      out.gravity[dof] = -momentum.template tail<3>().dot(link_gravity) -
                         rotor_momentum.template tail<3>().dot(rotor_gravity);
      out.coriolis[dof] = body.force[axis] + gear * body.rotor_force[axis];
      out.coriolis_t_v[dof] = coriolisTransposeForce<T>(body)[axis];

      out.mass(dof, dof) = momentum[axis] + gear * rotor_momentum[axis];
      SVec<T> f = forceToParent<T>(body.up, momentum) +
                  forceToParent<T>(body.rotor, rotor_momentum);
      for (int k = j - 1; k >= 1; --k) {
        const int row = 6 + 3 * leg + k - 1;
        out.mass(row, dof) = out.mass(dof, row) = f[jointAxis(k - 1)];
        f = forceToParent<T>(link[k].up, f);
      }
      for (int i = 0; i < 6; ++i) {
        out.mass(i, dof) = out.mass(dof, i) = f[i];
      }

      const SVec<T> rate = body.rate_sum.row(axis).transpose();
      parent.force += forceToParent<T>(body.up, body.force) +
                      forceToParent<T>(body.rotor, body.rotor_force);
      parent.child_momentum +=
          forceToParent<T>(body.up, body.child_momentum + momentum * qd);
      parent.child_rate +=
          forceToParent<T>(body.up, body.child_rate + rate * qd);
      parent.inertia_sum += matrixToParent<T>(body.up, body.inertia_sum) +
                            matrixToParent<T>(body.rotor, rotor_inertia);
      parent.rate_sum += matrixToParent<T>(body.up, body.rate_sum);
    }
  }

  const Vec3<T> base_gravity = base.r * model.gravity;
  out.gravity.template head<6>() =
      -(base.inertia_sum.template block<6, 3>(0, 3) * base_gravity);
  out.coriolis.template head<6>() = base.force;
  out.coriolis_t_v.template head<6>() = coriolisTransposeForce<T>(base);
  out.mass.template block<6, 6>(0, 0) = base.inertia_sum;

  // Every number of the state reaches one of these vectors.
  bool ok = invertMass<T>(out.mass, out.mass_inverse) &&
            isFinite(out.gravity) && isFinite(out.coriolis) &&
            isFinite(out.coriolis_t_v);
  for (int leg = 0; leg < kLegs; ++leg) {
    ok = ok && isFinite(out.foot_position[leg]) &&
         isFinite(out.foot_velocity[leg]) && isFinite(out.foot_bias[leg]);
  }
  return ok;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_DYNAMICS_HH
