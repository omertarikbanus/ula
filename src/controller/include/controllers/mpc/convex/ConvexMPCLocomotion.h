#ifndef CHEETAH_SOFTWARE_CONVEXMPCLOCOMOTION_H
#define CHEETAH_SOFTWARE_CONVEXMPCLOCOMOTION_H

#include <controllers/FootSwingTrajectory.h>
#include <controllers/mpc/sparse/SparseCMPC.h>
#include "control/ControlMessages.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "controllers/LegController.h"
#include "dynamics/Quadruped.h"
#include "parameters/MIT_UserParameters.h"
#include "types/cppTypes.h"
#include "controllers/mpc/convex/Gait.h"

#include <cstdio>

using Eigen::Array4f;
using Eigen::Array4i;


template<typename T>
struct CMPC_Result {
  LegControllerCommand<T> commands[4];
  Vec4<T> contactPhase;
};

struct CMPC_Jump {
  static constexpr int START_SEG = 6;
  static constexpr int END_SEG = 0;
  static constexpr int END_COUNT = 2;
  bool jump_pending = false;
  bool jump_in_progress = false;
  bool pressed = false;
  int seen_end_count = 0;
  int last_seg_seen = 0;
  int jump_wait_counter = 0;

  void debug(int seg) {
    (void)seg;
    //printf("[%d] pending %d running %d\n", seg, jump_pending, jump_in_progress);
  }

  void trigger_pressed(int seg, bool trigger) {
    (void)seg;
    if(!pressed && trigger) {
      if(!jump_pending && !jump_in_progress) {
        jump_pending = true;
        //printf("jump pending @ %d\n", seg);
      }
    }
    pressed = trigger;
  }

  bool should_jump(int seg) {
    debug(seg);

    if(jump_pending && seg == START_SEG) {
      jump_pending = false;
      jump_in_progress = true;
      //printf("jump begin @ %d\n", seg);
      seen_end_count = 0;
      last_seg_seen = seg;
      return true;
    }

    if(jump_in_progress) {
      if(seg == END_SEG && seg != last_seg_seen) {
        seen_end_count++;
        if(seen_end_count == END_COUNT) {
          seen_end_count = 0;
          jump_in_progress = false;
          //printf("jump end @ %d\n", seg);
          last_seg_seen = seg;
          return false;
        }
      }
      last_seg_seen = seg;
      return true;
    }

    last_seg_seen = seg;
    return false;
  }
};


class ConvexMPCLocomotion {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ConvexMPCLocomotion(float _dt, int _iterations_between_mpc,
                      quadruped::MIT_UserParameters* parameters);
  void initialize();

  template<typename T>
  void run(const quadruped::StateEstimate<T>& state_est,
           ::LegController<T>* leg_controller,
           ::Quadruped<T>* quadruped,
           const quadruped::RobotControlParameters* control_params,
           quadruped::MIT_UserParameters* user_params,
           const quadruped::DesiredCommand* desired);
  bool currently_jumping = false;

  Vec3<float> pBody_des;
  Vec3<float> vBody_des;
  Vec3<float> aBody_des;

  Vec3<float> pBody_RPY_des;
  Vec3<float> vBody_Ori_des;

  Vec3<float> pFoot_des[4];
  Vec3<float> vFoot_des[4];
  Vec3<float> aFoot_des[4];
  Vec3<float> pFoot_final[4];

  Vec3<float> Fr_des[4];

  Vec4<float> contact_state;
  // Full-cycle phase of the active gait, used to place the external-force
  // onset. `contact_state` above is the hard 0/1 flag WBIC consumes.
  float gait_phase = 0.f;

private:
  void _SetupCommand(::Quadruped<float>* quadruped,
                     const quadruped::RobotControlParameters* control_params,
                     quadruped::MIT_UserParameters* user_params,
                     const quadruped::DesiredCommand* desired);
  void _updateRobotParams(::Quadruped<float>* quad);

  float _yaw_turn_rate;
  float _yaw_des;

  float _roll_des;
  float _pitch_des;

  float _x_vel_des = 0.;
  float _y_vel_des = 0.;

  bool _sparse_params_set = false;

  // High speed running
  // Overwritten from _parameters->body_height on every run(); this default is
  // only used before the first update.
  float _body_height = 0.32;

  float _body_height_running = 0.32;
  float _body_height_jumping = 0.36;

  void recompute_timing(int iterations_per_mpc);
  void updateMPCIfNeeded(int* mpcTable, const quadruped::StateEstimate<float>& state_est,
                         bool omniMode);
  void solveDenseMPC(int* mpcTable, const quadruped::StateEstimate<float>& state_est);
  void solveSparseMPC(int* mpcTable, const quadruped::StateEstimate<float>& state_est);
  void initSparseMPC();
  int iterationsBetweenMPC;
  int horizonLength;
  int default_iterations_between_mpc;
  float dt;
  float dtMPC;
  int iterationCounter = 0;
  Vec3<float> f_ff[4];
  Vec4<float> swingTimes;
  FootSwingTrajectory<float> footSwingTrajectories[4];
  OffsetDurationGait trotting, bounding, pronking, jumping, galloping, standing, trotRunning, walking, walking2, pacing;
  MixedFrequncyGait random, random2;
  Mat3<float> Kp, Kd, Kp_stance, Kd_stance;
  bool firstRun = true;
  bool firstSwing[4];
  float swingTimeRemaining[4];
  float stand_traj[6];
  int current_gait;
  int gaitNumber;

  Vec3<float> world_position_desired;
  Vec3<float> rpy_int;
  Vec3<float> rpy_comp;
  float x_comp_integral = 0;
  Vec3<float> pFoot[4];
  CMPC_Result<float> result;
  float trajAll[12*36];

  quadruped::MIT_UserParameters* _parameters = nullptr;
  CMPC_Jump jump_state;

  vectorAligned<Vec12<double>> _sparseTrajectory;

  SparseCMPC _sparseCMPC;

};


#endif //CHEETAH_SOFTWARE_CONVEXMPCLOCOMOTION_H
