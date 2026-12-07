#ifndef WHOLE_BODY_IMPULSE_CONTROL_H
#define WHOLE_BODY_IMPULSE_CONTROL_H

#include <utilities/Utilities_print.h>
#include <Goldfarb_Optimizer/QuadProg++.hh>
#include <controllers/wbc/ContactSpec.hpp>
#include <controllers/wbc/Task.hpp>
#include <controllers/wbc/WBC.hpp>
#include <dynamics/FloatingBaseModel.h>

template <typename T>
class WBIC_ExtraData {
 public:
  // Output
  DVec<T> _opt_result;
  DVec<T> _qddot;
  DVec<T> _Fr;

  // Input
  DVec<T> _W_floating;
  DVec<T> _W_rf;

  WBIC_ExtraData() {}
  ~WBIC_ExtraData() {}
};

template <typename T>
class WBIC : public WBC<T> {
 public:
  WBIC(size_t num_qdot, const std::vector<ContactSpec<T>*>* contact_list,
       const std::vector<Task<T>*>* task_list);
  virtual ~WBIC() {}

  virtual void UpdateSetting(const DMat<T>& A, const DMat<T>& Ainv,
                             const DVec<T>& cori, const DVec<T>& grav,
                             void* extra_setting = NULL);

  virtual void MakeTorque(DVec<T>& cmd, void* extra_input = NULL);

  /**
   * Contact-consistent disturbance estimation (Ozden et al., "Contact
   * Consistent Disturbance Estimation for Quadruped Robots", CASE 2024).
   * Ported from demir-locomotion-sofware (acf2456, WBIC::_GetDisturbance).
   * Call after MakeTorque in the same tick, with model._C filled by
   * getCoriolisMatrix(). Est_tau: 12 joint torques; dt: controller period
   * [s]; solve_stacked: when false, updates only the momentum observer
   * (tau_del), returns zeros, and leaves Est_qddot_old, F_final_old and
   * Est_on_Body_array untouched. The original's accelerometer input was
   * unused and is left out.
   * @return 15x1: 0-11 foot forces (world), 12-14 force on the body.
   */
  DVec<T> _GetDisturbance(const DVec<T>& Est_tau,
                          const FloatingBaseModel<T>& model, T dt,
                          bool solve_stacked = true);
  /// Minimum-norm least-squares solve used by _GetDisturbance (sigma > 0.001).
  static DVec<T> solveDisturbanceSystem(const DMat<T>& A, const DVec<T>& b);
  /// Joint accelerations of the last _GetDisturbance solve (12x1).
  DVec<T> disturbanceJointAcc() const { return F_final_old.tail(12); }
  /// Generalized disturbance force tau_d (18x1) of the last _GetDisturbance
  /// solve: rows 0-5 base, 6-17 joints. Empty before the first solve.
  const DVec<T>& disturbanceTorque() const { return tau_del; }
  /// Momentum-observer cut-off [rad/s] (cut_off_freq in the original config).
  T freq = 500;

 private:
  const std::vector<ContactSpec<T>*>* _contact_list;
  const std::vector<Task<T>*>* _task_list;

  void _SetEqualityConstraint(const DVec<T>& qddot);
  void _SetInEqualityConstraint();
  void _ContactBuilding();

  void _GetSolution(const DVec<T>& qddot, DVec<T>& cmd);
  void _SetCost();
  void _SetOptimizationSize();

  size_t _dim_opt;      // Contact pt delta, First task delta, reaction force
  size_t _dim_eq_cstr;  // equality constraints

  size_t _dim_rf;  // inequality constraints
  size_t _dim_Uf;

  size_t _dim_floating;

  WBIC_ExtraData<T>* _data;

  GolDIdnani::GVect<double> z;
  // Cost
  GolDIdnani::GMatr<double> G;
  GolDIdnani::GVect<double> g0;

  // Equality
  GolDIdnani::GMatr<double> CE;
  GolDIdnani::GVect<double> ce0;

  // Inequality
  GolDIdnani::GMatr<double> CI;
  GolDIdnani::GVect<double> ci0;

  DMat<T> _dyn_CE;
  DVec<T> _dyn_ce0;
  DMat<T> _dyn_CI;
  DVec<T> _dyn_ci0;

  DMat<T> _eye;
  DMat<T> _eye_floating;

  DMat<T> _S_delta;
  DMat<T> _Uf;
  DVec<T> _Uf_ieq_vec;

  DMat<T> _Jc;
  DVec<T> _JcDotQdot;
  DVec<T> _Fr_des;

  DMat<T> _B;
  DVec<T> _c;
  DVec<T> task_cmd_;

  // Disturbance estimation state (_GetDisturbance)
  DVec<T> tau_del;
  DVec<T> tau_del_old;
  DVec<T> Est_qddot_old, F_final_old;
  T gamma = 0;
  T beta = 0;
  DVec<T> P;
  DVec<T> P_old;
  DMat<T> Est_on_Body_array;
  int currentIndex = 0;
  int window_size = 150;
};

#endif
