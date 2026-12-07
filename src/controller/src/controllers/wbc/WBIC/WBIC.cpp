#include "controllers/wbc/WBIC/WBIC.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

#include "math/orientation_tools.h"

  template <typename T>
WBIC<T>::WBIC(size_t num_qdot, const std::vector<ContactSpec<T>*>* contact_list,
    const std::vector<Task<T>*>* task_list)
  : WBC<T>(num_qdot), _dim_floating(6) {
    _contact_list = contact_list;
    _task_list = task_list;

    _eye = DMat<T>::Identity(WB::num_qdot_, WB::num_qdot_);
    _eye_floating = DMat<T>::Identity(_dim_floating, _dim_floating);

    P_old = DVec<T>::Zero(18);
    tau_del_old = DVec<T>::Zero(18);
    Est_qddot_old = DVec<T>::Zero(18);
    F_final_old = DVec<T>::Zero(30);
    Est_on_Body_array = DMat<T>::Zero(3, window_size);
    currentIndex = 0;
  }

template <typename T>
void WBIC<T>::MakeTorque(DVec<T>& cmd, void* extra_input) {
  if (!WB::b_updatesetting_) {
    printf("[Wanning] WBIC setting is not done\n");
  }
  if (extra_input) _data = static_cast<WBIC_ExtraData<T>*>(extra_input);

  // resize G, g0, CE, ce0, CI, ci0
  _SetOptimizationSize();
  _SetCost();

  DVec<T> qddot_pre;
  DMat<T> JcBar;
  DMat<T> Npre;

  if (_dim_rf > 0) {
    // Contact Setting
    _ContactBuilding();

    // Set inequality constraints
    _SetInEqualityConstraint();
    WB::_WeightedInverse(_Jc, WB::Ainv_, JcBar);
    qddot_pre = JcBar * (-_JcDotQdot);
    Npre = _eye - JcBar * _Jc;
    // pretty_print(JcBar, std::cout, "JcBar");
    // pretty_print(_JcDotQdot, std::cout, "JcDotQdot");
    // pretty_print(qddot_pre, std::cout, "qddot 1");
  } else {
    qddot_pre = DVec<T>::Zero(WB::num_qdot_);
    Npre = _eye;
  }

  // Task
  Task<T>* task;
  DMat<T> Jt, JtBar, JtPre;
  DVec<T> JtDotQdot, xddot;

  for (size_t i(0); i < (*_task_list).size(); ++i) {
    task = (*_task_list)[i];

    task->getTaskJacobian(Jt);
    task->getTaskJacobianDotQdot(JtDotQdot);
    task->getCommand(xddot);

    JtPre = Jt * Npre;
    WB::_WeightedInverse(JtPre, WB::Ainv_, JtBar);

    qddot_pre += JtBar * (xddot - JtDotQdot - Jt * qddot_pre);
    Npre = Npre * (_eye - JtBar * JtPre);

    // pretty_print(xddot, std::cout, "xddot");
    // pretty_print(JtDotQdot, std::cout, "JtDotQdot");
    // pretty_print(qddot_pre, std::cout, "qddot 2");
    // pretty_print(Jt, std::cout, "Jt");
    // pretty_print(JtPre, std::cout, "JtPre");
    // pretty_print(JtBar, std::cout, "JtBar");
  }

  // Set equality constraints
  _SetEqualityConstraint(qddot_pre);

  // printf("G:\n");
  // std::cout<<G<<std::endl;
  // printf("g0:\n");
  // std::cout<<g0<<std::endl;

  // Optimization
  // Timer timer;
  T f = solve_quadprog(G, g0, CE, ce0, CI, ci0, z);
  // std::cout<<"\n wbic old time: "<<timer.getMs()<<std::endl;
  // bool z_finite = true;
  // for (size_t i = 0; i < _dim_opt; ++i) {
  //   if (!std::isfinite(z[i])) {
  //     z_finite = false;
  //     break;
  //   }
  // }
  // if (!std::isfinite(static_cast<double>(f)) || !z_finite) {
  //   static int warn_count = 0;
  //   if (warn_count++ < 5) {
  //     printf("[WBIC][WARN] QP failed (f=%g, z_finite=%d). Zeroing torques.\n",
  //            static_cast<double>(f), z_finite ? 1 : 0);
  //   }
  //   cmd.setZero();
  //   if (_data) {
  //     _data->_Fr = DVec<T>::Zero(12);
  //     _data->_qddot = DVec<T>::Zero(WB::num_qdot_);
  //     _data->_opt_result = DVec<T>::Zero(_dim_opt);
  //   }
  //   return;
  // }

  // pretty_print(qddot_pre, std::cout, "qddot_cmd");
  for (size_t i(0); i < _dim_floating; ++i) qddot_pre[i] += z[i];
  _GetSolution(qddot_pre, cmd);

  // Sanity: prevent huge/invalid torques from propagating downstream.
  // {
  //   static constexpr double kTauAbsMax = 125.0;
  //   bool bad = false;
  //   bool clamped = false;
  //   for (int i = 0; i < cmd.size(); ++i) {
  //     const double v = static_cast<double>(cmd[i]);
  //     if (!std::isfinite(v)) {
  //       bad = true;
  //       break;
  //     }
  //     if (v > kTauAbsMax) {
  //       cmd[i] = static_cast<T>(kTauAbsMax);
  //       clamped = true;
  //     } else if (v < -kTauAbsMax) {
  //       cmd[i] = static_cast<T>(-kTauAbsMax);
  //       clamped = true;
  //     }
  //   }

  //   static int torque_warn_count = 0;
  //   if (bad) {
  //     if (torque_warn_count++ < 5) {
  //       printf("[WBIC][WARN] Non-finite torque command. Zeroing torques.\n");
  //     }
  //     cmd.setZero();
  //     if (_data) {
  //       _data->_Fr = DVec<T>::Zero(12);
  //       _data->_qddot = DVec<T>::Zero(WB::num_qdot_);
  //       _data->_opt_result = DVec<T>::Zero(_dim_opt);
  //     }
  //     return;
  //   }
  //   if (clamped && torque_warn_count++ < 5) {
  //     printf("[WBIC][WARN] Clamped torque command to +/-%.1f.\n", kTauAbsMax);
  //   }
  // }

  _data->_opt_result = DVec<T>(_dim_opt);
  for (size_t i(0); i < _dim_opt; ++i) {
    _data->_opt_result[i] = z[i];
  }

  // std::cout << "f: " << f << std::endl;
  //std::cout << "x: " << z << std::endl;

  // DVec<T> check_eq = _dyn_CE * _data->_opt_result + _dyn_ce0;
  // pretty_print(check_eq, std::cout, "equality constr");
  // std::cout << "cmd: "<<cmd<<std::endl;
  // pretty_print(qddot_pre, std::cout, "qddot_pre");
  // pretty_print(JcN, std::cout, "JcN");
  // pretty_print(Nci_, std::cout, "Nci");
  // DVec<T> eq_check = dyn_CE * data_->opt_result_;
  // pretty_print(dyn_ce0, std::cout, "dyn ce0");
  // pretty_print(eq_check, std::cout, "eq_check");

  // pretty_print(Jt, std::cout, "Jt");
  // pretty_print(JtDotQdot, std::cout, "Jtdotqdot");
  // pretty_print(xddot, std::cout, "xddot");

  // printf("CE:\n");
  // std::cout<<CE<<std::endl;
  // printf("ce0:\n");
  // std::cout<<ce0<<std::endl;

  // printf("CI:\n");
  // std::cout<<CI<<std::endl;
  // printf("ci0:\n");
  // std::cout<<ci0<<std::endl;
}

template <typename T>
void WBIC<T>::_SetEqualityConstraint(const DVec<T>& qddot) {
  if (_dim_rf > 0) {
    _dyn_CE.block(0, 0, _dim_eq_cstr, _dim_floating) =
      WB::A_.block(0, 0, _dim_floating, _dim_floating);
    _dyn_CE.block(0, _dim_floating, _dim_eq_cstr, _dim_rf) =
      -WB::Sv_ * _Jc.transpose();
    _dyn_ce0 = -WB::Sv_ * (WB::A_ * qddot + WB::cori_ + WB::grav_ -
        _Jc.transpose() * _Fr_des);
  } else {
    _dyn_CE.block(0, 0, _dim_eq_cstr, _dim_floating) =
      WB::A_.block(0, 0, _dim_floating, _dim_floating);
    _dyn_ce0 = -WB::Sv_ * (WB::A_ * qddot + WB::cori_ + WB::grav_);
  }

  for (size_t i(0); i < _dim_eq_cstr; ++i) {
    for (size_t j(0); j < _dim_opt; ++j) {
      CE[j][i] = _dyn_CE(i, j);
    }
    ce0[i] = -_dyn_ce0[i];
  }
  // pretty_print(_dyn_CE, std::cout, "WBIC: CE");
  // pretty_print(_dyn_ce0, std::cout, "WBIC: ce0");
}

template <typename T>
void WBIC<T>::_SetInEqualityConstraint() {
  _dyn_CI.block(0, _dim_floating, _dim_Uf, _dim_rf) = _Uf;
  _dyn_ci0 = _Uf_ieq_vec - _Uf * _Fr_des;

  for (size_t i(0); i < _dim_Uf; ++i) {
    for (size_t j(0); j < _dim_opt; ++j) {
      CI[j][i] = _dyn_CI(i, j);
    }
    ci0[i] = -_dyn_ci0[i];
  }
  // pretty_print(_dyn_CI, std::cout, "WBIC: CI");
  // pretty_print(_dyn_ci0, std::cout, "WBIC: ci0");
}

template <typename T>
void WBIC<T>::_ContactBuilding() {
  DMat<T> Uf;
  DVec<T> Uf_ieq_vec;
  // Initial
  DMat<T> Jc;
  DVec<T> JcDotQdot;
  size_t dim_accumul_rf, dim_accumul_uf;
  (*_contact_list)[0]->getContactJacobian(Jc);
  (*_contact_list)[0]->getJcDotQdot(JcDotQdot);
  (*_contact_list)[0]->getRFConstraintMtx(Uf);
  (*_contact_list)[0]->getRFConstraintVec(Uf_ieq_vec);

  dim_accumul_rf = (*_contact_list)[0]->getDim();
  dim_accumul_uf = (*_contact_list)[0]->getDimRFConstraint();

  _Jc.block(0, 0, dim_accumul_rf, WB::num_qdot_) = Jc;
  _JcDotQdot.head(dim_accumul_rf) = JcDotQdot;
  _Uf.block(0, 0, dim_accumul_uf, dim_accumul_rf) = Uf;
  _Uf_ieq_vec.head(dim_accumul_uf) = Uf_ieq_vec;
  _Fr_des.head(dim_accumul_rf) = (*_contact_list)[0]->getRFDesired();

  size_t dim_new_rf, dim_new_uf;

  for (size_t i(1); i < (*_contact_list).size(); ++i) {
    (*_contact_list)[i]->getContactJacobian(Jc);
    (*_contact_list)[i]->getJcDotQdot(JcDotQdot);

    dim_new_rf = (*_contact_list)[i]->getDim();
    dim_new_uf = (*_contact_list)[i]->getDimRFConstraint();

    // Jc append
    _Jc.block(dim_accumul_rf, 0, dim_new_rf, WB::num_qdot_) = Jc;

    // JcDotQdot append
    _JcDotQdot.segment(dim_accumul_rf, dim_new_rf) = JcDotQdot;

    // Uf
    (*_contact_list)[i]->getRFConstraintMtx(Uf);
    _Uf.block(dim_accumul_uf, dim_accumul_rf, dim_new_uf, dim_new_rf) = Uf;

    // Uf inequality vector
    (*_contact_list)[i]->getRFConstraintVec(Uf_ieq_vec);
    _Uf_ieq_vec.segment(dim_accumul_uf, dim_new_uf) = Uf_ieq_vec;

    // Fr desired
    _Fr_des.segment(dim_accumul_rf, dim_new_rf) =
      (*_contact_list)[i]->getRFDesired();
    dim_accumul_rf += dim_new_rf;
    dim_accumul_uf += dim_new_uf;
  }
  //pretty_print(_Fr_des, std::cout, "[WBIC] Fr des");
  // pretty_print(_Jc, std::cout, "[WBIC] Jc");
  // pretty_print(_JcDotQdot, std::cout, "[WBIC] JcDot Qdot");
  // pretty_print(_Uf, std::cout, "[WBIC] Uf");
}

template <typename T>
void WBIC<T>::_GetSolution(const DVec<T>& qddot, DVec<T>& cmd) {
  DVec<T> tot_tau;
  if (_dim_rf > 0) {
    _data->_Fr = DVec<T>(_dim_rf);
    // get Reaction forces
    for (size_t i(0); i < _dim_rf; ++i)
      _data->_Fr[i] = z[i + _dim_floating] + _Fr_des[i];
    tot_tau =
      WB::A_ * qddot + WB::cori_ + WB::grav_ - _Jc.transpose() * _data->_Fr;

  } else {
    tot_tau = WB::A_ * qddot + WB::cori_ + WB::grav_;
  }
  _data->_qddot = qddot;
  cmd = tot_tau.tail(WB::num_act_joint_);

  // Torque check
  // DVec<T> delta_tau = DVec<T>::Zero(WB::num_qdot_);
  // for(size_t i(0); i<_dim_floating; ++i) delta_tau[i] = z[i];
  // pretty_print(tot_tau, std::cout, "tot tau original");
  // tot_tau += delta_tau;
  // pretty_print(tot_tau, std::cout, "tot tau result");
  // pretty_print(qddot, std::cout, "qddot");
  // pretty_print(_data->_Fr, std::cout, "Fr");
  // pretty_print(_Fr_des, std::cout, "Fr des");
}

template <typename T>
void WBIC<T>::_SetCost() {
  // Set Cost
  size_t idx_offset(0);
  for (size_t i(0); i < _dim_floating; ++i) {
    G[i + idx_offset][i + idx_offset] = _data->_W_floating[i];
  }
  idx_offset += _dim_floating;
  for (size_t i(0); i < _dim_rf; ++i) {
    G[i + idx_offset][i + idx_offset] = _data->_W_rf[i];
  }
  // pretty_print(_data->_W_floating, std::cout, "W floating");
  // pretty_print(_data->_W_rf, std::cout, "W rf");
}

template <typename T>
void WBIC<T>::UpdateSetting(const DMat<T>& A, const DMat<T>& Ainv,
    const DVec<T>& cori, const DVec<T>& grav,
    void* extra_setting) {
  WB::A_ = A;
  WB::Ainv_ = Ainv;
  WB::cori_ = cori;
  WB::grav_ = grav;
  WB::b_updatesetting_ = true;

  (void)extra_setting;
}

template <typename T>
void WBIC<T>::_SetOptimizationSize() {
  // Dimension
  _dim_rf = 0;
  _dim_Uf = 0;  // Dimension of inequality constraint
  for (size_t i(0); i < (*_contact_list).size(); ++i) {
    _dim_rf += (*_contact_list)[i]->getDim();
    _dim_Uf += (*_contact_list)[i]->getDimRFConstraint();
  }

  _dim_opt = _dim_floating + _dim_rf;
  _dim_eq_cstr = _dim_floating;

  // Matrix Setting
  G.resize(0., _dim_opt, _dim_opt);
  g0.resize(0., _dim_opt);
  CE.resize(0., _dim_opt, _dim_eq_cstr);
  ce0.resize(0., _dim_eq_cstr);

  // Eigen Matrix Setting
  _dyn_CE = DMat<T>::Zero(_dim_eq_cstr, _dim_opt);
  _dyn_ce0 = DVec<T>(_dim_eq_cstr);
  if (_dim_rf > 0) {
    CI.resize(0., _dim_opt, _dim_Uf);
    ci0.resize(0., _dim_Uf);
    _dyn_CI = DMat<T>::Zero(_dim_Uf, _dim_opt);
    _dyn_ci0 = DVec<T>(_dim_Uf);

    _Jc = DMat<T>(_dim_rf, WB::num_qdot_);
    _JcDotQdot = DVec<T>(_dim_rf);
    _Fr_des = DVec<T>(_dim_rf);

    _Uf = DMat<T>(_dim_Uf, _dim_rf);
    _Uf.setZero();
    _Uf_ieq_vec = DVec<T>(_dim_Uf);
  } else {
    CI.resize(0., _dim_opt, 1);
    ci0.resize(0., 1);
  }
}

// Minimum-norm least-squares solve A^+ b matching pseudoInverse.h's strict
// singular-value cutoff (> 0.001). Normal equations M = A^T A (30x30) are
// formed and eigendecomposed in double so the squared cutoff (1e-6) stays well
// above double precision (~1e-16).
template <typename T>
DVec<T> WBIC<T>::solveDisturbanceSystem(const DMat<T>& A, const DVec<T>& b) {
  constexpr double kSigmaThreshSq = 0.001 * 0.001;
  const Eigen::Matrix<double, Eigen::Dynamic, 30> Ad = A.template cast<double>();
  const Eigen::VectorXd bd = b.template cast<double>();
  Eigen::Matrix<double, 30, 30> M;
  M.setZero();
  M.selfadjointView<Eigen::Lower>().rankUpdate(Ad.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 30, 30>> eig(M);
  const Eigen::Matrix<double, 30, 1>& evals = eig.eigenvalues();
  const Eigen::Matrix<double, 30, 30>& V = eig.eigenvectors();
  Eigen::Matrix<double, 30, 1> inv_evals;
  for (int i = 0; i < 30; ++i) {
    inv_evals(i) = evals(i) > kSigmaThreshSq ? 1.0 / evals(i) : 0.0;
  }
  const Eigen::Matrix<double, 30, 1> x =
      V * (inv_evals.asDiagonal() * (V.transpose() * (Ad.transpose() * bd)));
  return x.template cast<T>();
}

/**
 * @brief estimates ground reaction forces on feet and external forces on body.
 * See Ozden et al's "Contact Consistent Disturbance Estimation for Quadruped
 * Robots" (CASE 2024). Ported from demir-locomotion-sofware (acf2456); the
 * changes are: dt is the controller period instead of a fixed 0.001 s, and
 * the body-centre contact Jacobian (model._Jc[7] in the original model) is
 * built here, since this model has no contact point at the body origin.
 * The original also took the accelerometer reading, but since c0ba30c it fed
 * only a vector (JC_hyb) that the solve no longer reads: the body rows T_b
 * use the base acceleration estimated by the momentum observer. That unused
 * input and its computation are left out.
 *
 * @param Est_tau joint torques (12)
 * @param model floating base model at the current state, _C filled
 * @param dt controller period [s]
 * @return DVec<T> 15x1 Vector 0-11: foot reactions, 12-14 forces on body.
 */
template <typename T>
DVec<T> WBIC<T>::_GetDisturbance(const DVec<T>& Est_tau,
                                 const FloatingBaseModel<T>& model, T dt,
                                 bool solve_stacked) {
  DVec<T> Qdot_full(18);
  Qdot_full << model._state.bodyVelocity, model._state.qd;

  gamma = 1 - std::exp(-(freq) * dt);
  beta = (1 - gamma) * (1 / gamma) / dt;

  P = WB::A_ * Qdot_full;

  DVec<T> est_tau = DVec<T>::Zero(WB::num_qdot_);
  for (size_t i(0); i < WB::num_qdot_; ++i) {
    if (i > _dim_floating - 1) est_tau[i] = Est_tau[i - _dim_floating];
  }

  // Generalized-momentum disturbance observer, paper eq. (6)
  tau_del = gamma * tau_del_old + beta * P - gamma * beta * P_old -
            (1 - gamma) * (beta * P + est_tau +
                           model._C.transpose() * Qdot_full - WB::grav_);
  tau_del_old = tau_del;
  P_old = P;

  if (!solve_stacked) {
    return DVec<T>::Zero(15);
  }

  // Estimate qdd: A^-1 (tau_d + tau - g - b), paper eq. (19)
  DVec<T> Est_qddot =
      WB::Ainv_ * ((tau_del + est_tau) - WB::grav_ - WB::cori_);
  // First-order filter
  Est_qddot = Est_qddot_old * 0.6 + 0.4 * Est_qddot;
  Est_qddot_old = Est_qddot;

  // Body-centre point Jacobian (world linear velocity of the base origin):
  // [0, R, 0], R body to world.
  D3Mat<T> Jc_centre = D3Mat<T>::Zero(3, 18);
  Jc_centre.block(0, 3, 3, 3) =
      ori::quaternionToRotationMatrix(model._state.bodyOrientation)
          .transpose();

  // define body jacobian
  DMat<T> Jc_body = DMat<T>::Zero(6, 18);
  Jc_body.block(0, 0, 3, 3) = Jc_centre.block(0, 3, 3, 3);
  Jc_body.block(3, 0, 3, 18) = Jc_centre;

  DMat<T> JC_bar(18, 18);
  JC_bar << Jc_body, model._Jc[model._footIndicesGC[0]],
      model._Jc[model._footIndicesGC[1]], model._Jc[model._footIndicesGC[2]],
      model._Jc[model._footIndicesGC[3]];

  DMat<T> A_sub = DMat<T>::Zero((*_contact_list).size() * 3, 18);
  DVec<T> Tau_sub = DVec<T>::Zero((*_contact_list).size() * 3);

  // use contact information for constraint consistent dynamics, eq. (11)-(15)
  int contact_counter = 0;
  for (int j = 0; j < 4; j++) {
    int isContact = -1;
    for (size_t i(0); i < (*_contact_list).size(); ++i)
      if ((*_contact_list)[i]->foot_id == j) isContact = i;
    if (isContact > -1) {
      const D3Mat<T>& Jc_foot = model._Jc[model._footIndicesGC[j]];
      DVec<T> Jc_temp;
      (*_contact_list)[isContact]->getJcDotQdot(Jc_temp);

      A_sub.block(contact_counter * 3, 0, 3, 18) =
          Jc_foot * WB::Ainv_ * JC_bar.transpose();
      Tau_sub.block(contact_counter * 3, 0, 3, 1) =
          -Jc_foot * WB::Ainv_ * (est_tau - WB::cori_ - WB::grav_) - Jc_temp;
      contact_counter++;
    }
  }

  // [Augmented A Matrix], eq. (21)
  // A_con = [Jf, 0; Asub_i, 0; ... ; -Jf, M_j; 0, I_12x12]
  DMat<T> A_con =
      DMat<T>::Zero(JC_bar.rows() + A_sub.rows() + 18 + 12, 18 + 12);
  A_con.block(0, 0, JC_bar.cols(), 18) = JC_bar.transpose();
  A_con.block(JC_bar.cols(), 0, A_sub.rows(), 18) = A_sub;
  A_con.block(JC_bar.cols() + A_sub.rows(), 0, 18, 18) = -JC_bar.transpose();
  A_con.block(JC_bar.cols() + A_sub.rows(), 18, 18, 12) =
      WB::A_.block(0, 6, 18, 12);  // M_j
  A_con.block(JC_bar.cols() + A_sub.rows() + 18, 18, 12, 12).setIdentity();

  // Tau_con = [Tau_Del, T_i, ... , T_b, qdd_j_bar]
  DVec<T> Tau_con = DVec<T>::Zero(JC_bar.rows() + A_sub.rows() + 18 + 12);
  Tau_con.block(0, 0, 18, 1) = tau_del;
  Tau_con.block(18, 0, Tau_sub.rows(), 1) = Tau_sub;
  Tau_con.block(18 + Tau_sub.rows(), 0, 18, 1) =
      est_tau - WB::cori_ - WB::grav_ -
      (WB::A_.block(0, 0, 18, 6) * Est_qddot.block(0, 0, 6, 1));
  Tau_con.block(18 + Tau_sub.rows() + 18, 0, 12, 1) =
      Est_qddot.block(6, 0, 12, 1);

  DVec<T> F_final = solveDisturbanceSystem(A_con, Tau_con);  // [f_f; qdd_j]
  // First-order filter
  F_final = F_final_old * 0.85 + F_final * 0.15;
  F_final_old = F_final;

  // once again filter the forces acting on the body
  Est_on_Body_array.block(0, currentIndex, 3, 1) = F_final.block(3, 0, 3, 1);
  currentIndex = (currentIndex + 1) % window_size;

  DVec<T> est_Fr = DVec<T>::Zero(15);  // 0-11: foot reactions, 12-14 body
  est_Fr.block(0, 0, 12, 1) = F_final.block(6, 0, 12, 1);
  est_Fr.block(12, 0, 3, 1) =
      Est_on_Body_array.rowwise().sum() / window_size;
  return est_Fr;
}

template class WBIC<double>;
template class WBIC<float>;
