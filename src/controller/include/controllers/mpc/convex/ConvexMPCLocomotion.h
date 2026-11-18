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

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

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
  ~ConvexMPCLocomotion();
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

  // Dense-solve diagnostics for logging (thread-safe, lock-free reads).
  // lastDenseSolveMs: wall time of the most recent dense QP solve.
  // denseSolutionAgeMs: time since that solve ran (async mode: since the
  // worker published it; grows if the worker falls behind).
  float lastDenseSolveMs() const {
    return _diag_solve_ms.load(std::memory_order_relaxed);
  }
  float denseSolutionAgeMs() const;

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
  void solveSparseMPC(int* mpcTable, const quadruped::StateEstimate<float>& state_est);
  void initSparseMPC();

  // ---- dense ConvexMPC solve: staged input, shared solver, async worker ----
  // The condensed QP used to run synchronously inside the 500 Hz control
  // tick and, at 8-35 ms per solve, stalled the loop long enough to topple
  // the robot in loopback (docs/GO2_HARDWARE_READINESS_AUDIT.md, stage-4
  // diagnosis). With cmpc_async_solve the control thread only stages the
  // problem (plain-data copies -- never the reused mpcTable/trajAll buffers)
  // and kicks this worker; every tick it applies the freshest published
  // solution, which arrives at most one control tick later than the
  // synchronous result would -- negligible against the dtMPC-long hold
  // between solves. cmpc_async_solve = 0 keeps the legacy synchronous path
  // (same shared solver function, same outputs). The solver globals in
  // SolverMPC.cpp / convexMPC_interface.cpp may only ever be touched by one
  // thread at a time, so the mode is latched for the object's lifetime:
  // the control thread in synchronous mode, the worker here in async mode.
  struct DenseSolveInput {
    float p[3], v[3], q[4], w[3], r[12];
    float yaw;
    float weights[12];
    float traj[12 * 36];  // fixed capacity; horizonLength rows used
    float alpha;
    int gait[4 * 36];
    float x_drag;
    float dt_mpc;  // dtMPC snapshot; the worker never reads shared members
    Mat3<float> rBody;  // body<-world rotation snapshot for force conversion
    // Robot parameters travel with the problem (race-free snapshot; the
    // RobotState statics are written by the control thread).
    float mass;
    float inertia_diag[3];
    // Episode stamp: initialize() bumps _async_generation; the worker
    // discards problems staged for an episode that ended.
    uint32_t generation = 0;
    double contact_mu;
    double use_jcqp, jcqp_max_iter, jcqp_rho, jcqp_sigma, jcqp_alpha,
        jcqp_terminate;
  };

  // Runs the real solve (setup_problem ... get_solution) into the caller's
  // force buffers. Thread-confined: called from the control thread in
  // synchronous mode, from the worker in async mode -- never both.
  void _solveDenseInto(const DenseSolveInput& in, Vec3<float> f_out[4],
                       Vec3<float> fr_out[4]);
  // Snapshots everything a solve needs (also advances the x-drag integral
  // accumulator exactly where the old inline solve did).
  void _buildDenseInput(DenseSolveInput& in, int* mpcTable,
                        const quadruped::StateEstimate<float>& state_est);
  void _postDenseAsync(const DenseSolveInput& in);  // stage + kick worker
  void _pollDenseAsync();  // apply the freshest published solution, if any
  void _asyncWorkerMain();
  // Zero the per-foot output buffers (constructor and initialize()).
  void _zeroFootTargets();
  // initialize()'s async episode discard: staged input, in-flight solve
  // (via the generation counter) and published result.
  void _resetAsyncEpisode();
  // Degrade to synchronous solves when the worker stops producing.
  void _checkAsyncWatchdog();

  bool _async_dense = false;  // latched at construction from cmpc_async_solve
  std::atomic<bool> _async_error{false};  // worker died -> sync fallback
  std::atomic<bool> _async_run{false};
  std::thread _async_thread;
  std::mutex _async_in_mtx;
  std::condition_variable _async_kick;
  bool _async_input_ready = false;  // guarded by _async_in_mtx
  DenseSolveInput _async_in{};      // guarded by _async_in_mtx
  std::mutex _async_out_mtx;
  struct DenseSolveOutput {
    Vec3<float> f_ff[4];
    Vec3<float> fr_des[4];
    uint64_t seq = 0;
  } _async_out;                      // guarded by _async_out_mtx
  uint64_t _async_consumed_seq = 0;  // control thread only
  // Release/acquire pair with the worker's post-solve store: lets
  // _pollDenseAsync skip the mutex when nothing new was published.
  std::atomic<uint64_t> _async_published_seq{0};
  std::atomic<uint32_t> _async_generation{0};  // bumped by initialize()
  // Robot-parameter snapshot for DenseSolveInput (control thread only).
  float _dense_mass = 0.f;
  float _dense_inertia[3] = {0.f, 0.f, 0.f};
  std::atomic<float> _diag_solve_ms{0.f};
  std::atomic<int64_t> _diag_solution_stamp_us{0};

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
