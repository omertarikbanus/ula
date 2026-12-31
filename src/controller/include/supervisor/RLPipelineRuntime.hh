#ifndef QUADRUPED_RLPIPELINERUNTIME_HH
#define QUADRUPED_RLPIPELINERUNTIME_HH

#include <array>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>

#include <mujoco/mujoco.h>

#include "controllers/LegController.h"
#include "control/ControlMessages.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "hardware/SimHW.hh"
#include "modules/MdlWBIC.hh"
#include "rtcore/ModuleManager.hh"
#include "types/cppTypes.h"

class MdlSimDriver;
class IMUHW;
class MotorHW;

namespace rtclient {
class LogClient;
class LogTask;
class WriteCSV;
}  // namespace rtclient

namespace rtcore {
class ClockHW;
class LogServer;
}  // namespace rtcore

namespace quadruped {
class MdlControlParams;
class MdlCtGaitScheduler;
class MdlFootstepPlanner;
class MdlLegController;
class MdlRLCommandSource;
class MdlRLJointPD;
class MdlRLLocomotionState;
class MdlStateEstimator;
}  // namespace quadruped

namespace quadruped {

class RLPipelineRuntime {
 public:
  enum class Pipeline {
    kWbic,
    kJointPD,
  };

  struct EnvDebugFrame {
    static constexpr std::size_t kActionDim = 25;
    static constexpr std::size_t kObsDim = 54;
    static constexpr std::size_t kRewardTermDim = 9;

    int env_id = 0;
    int step = 0;
    int done = 0;
    int done_reason = 0;
    int is_healthy = 1;
    float reward_total = 0.0f;
    float ctrl_cost = 0.0f;
    float healthy_reward = 0.0f;
    std::array<float, kActionDim> action{};
    std::array<float, kObsDim> observation{};
    std::array<float, kRewardTermDim> reward_terms{};
    std::array<float, kRewardTermDim> reward_penalties{};
    std::array<float, 3> base_pos{};
    std::array<float, 3> base_vel_world{};
  };

  struct Options {
    int env_id = 0;
    // The run's seed; keys the simulator and estimator noise and, unless
    // policy_random_seed is set, the commands.
    unsigned int run_seed = 0;
    Pipeline pipeline = Pipeline::kWbic;
    std::string sim_config_path = "/app/src/controller/config/robots/sim/envpool.toml";
    // TOML text layered OVER sim_config_path, applied between appendConfigFile
    // and finalizeConfig so it wins (the config database is last-one-wins).
    // Lets a caller override force parameters without writing a temporary
    // config file, which had to live beside the sim configs -- envpool.toml
    // does a RELATIVE %include -- and whose fixed name made two evaluation
    // processes overwrite each other's settings. Empty = no overlay.
    std::string sim_config_overlay;
    bool enable_local_log_for_env0 = true;
  };

  RLPipelineRuntime();
  explicit RLPipelineRuntime(const Options& opts);
  ~RLPipelineRuntime();

  bool initialize();
  void shutdown();

  bool initialized() const { return initialized_; }

  // Starts a new episode. `change` may alter the robot's start state; it is
  // called before the controller first reads the robot.
  void resetEpisode(const std::function<void(SimRobotState&)>& change = {});
  void stepFrame();

  // Commanded base velocity the policy residual rides on. Set per env by
  // the evaluation harness so one vectorised pool samples several limit
  // cycles instead of replaying one; a no-op when left alone.
  void setPolicyBaseVelocity(const quadruped::RlDesiredVelocity& base);
  quadruped::RlDesiredVelocity baseVelocity() const;
  void setPolicyAction(const mjtNum* action, std::size_t action_count);
  void setEnvDebugFrame(const EnvDebugFrame& frame);

  double computeControlCost(double weight) const;

  // The one stance-height reference in the system: user_parameters.body_height,
  // the same knob the convex-MPC baseline reads. The RL reward tracks this
  // NOMINAL value, not the value after the policy's height residual.
  float nominalBodyHeight() const;
  SimForceState forceState() const;
  std::array<float, 4> footContactState(float min_normal_force = 0.0f) const;
  // The floor's force on each foot, world frame, N; legs FR, FL, HR, HL.
  std::array<float, 12> footContactForces() const;
  int penalizedCollisionCount() const;
  // Ground-truth simulator access for the end-to-end joint-PD task, which
  // reproduces legged_gym's semantics directly on simulator state (as Isaac
  // Gym's root/DOF-state tensors do) rather than through the estimator.
  SimRobotState robotState() const;
  void setRobotState(const SimRobotState& state);
  void addBaseLinearVelocityXY(double vx, double vy);
  void setFriction(double mu);
  double groundFriction() const;
  // Bump height (m) of the ground drawn at every later resetEpisode().
  void setTerrainHeight(double height);
  // Obstacle course of every later resetEpisode(), see SimHW.hh.
  void setCourse(const std::array<double, kNumCourseKinds>& difficulty);
  std::vector<SimCourseObstacle> course() const;
  // Simulator truth: height of the ground at each world (x, y).
  std::vector<double> groundHeights(
      const std::vector<std::array<double, 2>>& xy) const;
  double baseContactForceNorm() const;
  // Seconds per control tick (one stepFrame()).
  double stepPeriodSeconds() const;

  // The footstep planner's foot targets, with its estimate of the ground and the
  // last bump.
  quadruped::FootstepTargets footstepTargets() const;

  const quadruped::StateEstimate<float>& stateEstimate() const {
    return last_state_est_;
  }

  const quadruped::GaitSchedule& gaitSchedule() const { return last_gait_schedule_; }

  LegController<float>* legController() const;
  std::array<float, 12> jointDefaultPosition() const;
  quadruped::MdlWBIC* wbic() const { return wbic_; }

 private:
  struct HardwareThreadGuard {
    HardwareThreadGuard(MotorHW* motor, IMUHW* imu, rtcore::ClockHW* clock);
    ~HardwareThreadGuard();

    MotorHW* prev_motor_{nullptr};
    IMUHW* prev_imu_{nullptr};
    rtcore::ClockHW* prev_clock_{nullptr};
  };

  void initializeQuadcontrol();
  void createPipelineModules_();
  void destroyPipelineModules_();
  void resetModules();
  void resetSimulation();
  void cacheModuleState();
  void registerEnvDebugLogs_();
  void unregisterEnvDebugLogs_();

  void maybeInitLocalLogging();
  void drainLocalLogging();
  void shutdownLocalLogging();

  Options options_;
  bool initialized_{false};
  unsigned int episode_{0};  // pipeline builds so far, keys the estimator noise
  bool disabled_{false};

  rtcore::ModuleManager module_manager_;
  double step_period_s_{0.0};

  MdlSimDriver* sim_driver_{nullptr};
  quadruped::MdlControlParams* control_params_{nullptr};
  quadruped::MdlStateEstimator* state_estimator_{nullptr};
  quadruped::MdlLegController* leg_controller_module_{nullptr};
  quadruped::MdlRLCommandSource* rl_command_source_{nullptr};
  quadruped::MdlCtGaitScheduler* ct_gait_scheduler_{nullptr};
  quadruped::MdlFootstepPlanner* footstep_planner_{nullptr};
  quadruped::MdlRLLocomotionState* rl_state_module_{nullptr};
  quadruped::MdlRLJointPD* rl_joint_pd_{nullptr};
  quadruped::MdlWBIC* wbic_{nullptr};

  rtcore::LogServer* logserver_{nullptr};
  bool owns_logserver_{false};
  bool local_logging_enabled_{false};
  bool local_logging_initialized_{false};
  rtclient::LogClient* logclient_{nullptr};
  rtclient::LogTask* logtask_{nullptr};
  std::unique_ptr<rtclient::WriteCSV> logwriter_;
  std::array<uintptr_t, 14> env_dbg_log_ids_{};
  bool env_dbg_logs_registered_{false};

  int env_dbg_env_id_{0};
  int env_dbg_step_{0};
  int env_dbg_done_{0};
  int env_dbg_done_reason_{0};
  int env_dbg_is_healthy_{1};
  float env_dbg_reward_total_{0.0f};
  float env_dbg_ctrl_cost_{0.0f};
  float env_dbg_healthy_reward_{0.0f};
  std::array<float, EnvDebugFrame::kActionDim> env_dbg_action_{};
  std::array<float, EnvDebugFrame::kObsDim> env_dbg_obs_{};
  std::array<float, EnvDebugFrame::kRewardTermDim> env_dbg_reward_terms_{};
  std::array<float, EnvDebugFrame::kRewardTermDim> env_dbg_reward_penalties_{};
  std::array<float, 3> env_dbg_base_pos_{};
  std::array<float, 3> env_dbg_base_vel_world_{};

  MotorHW* motor_hw_{nullptr};
  IMUHW* imu_hw_{nullptr};
  rtcore::ClockHW* clock_hw_{nullptr};

  quadruped::GaitSchedule last_gait_schedule_{};
  quadruped::StateEstimate<float> last_state_est_{};
  std::uint64_t command_episode_{0};
};

}  // namespace quadruped

#endif  // QUADRUPED_RLPIPELINERUNTIME_HH
