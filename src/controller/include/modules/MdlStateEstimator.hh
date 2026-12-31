/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLSTATEESTIMATOR_HH
#define QUADRUPED_MDLSTATEESTIMATOR_HH

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <memory>
#include <cstdint>

#include "hardware/IMUHW.hh"
#include "hardware/MotorHW.hh"
#include "hardware/SimStateProvider.hh"
#include "control/core/base_state.hh"
#include "dynamics/ParseURDFtoQuadruped.h"
#include "estimators/MomentumContactObserver.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "rtcore/Module.hh"

namespace rtcore {
class LogServer;
}

namespace quadruped {

#define STATEESTIMATOR_NAME "MdlStateEstimator"

/**
 * @brief Module wrapper for the quadruped state estimator.
 *
 * It periodically consumes IMU and joint data, computes the leg kinematics
 * and runs the estimator of control/core/base_state.hh (orientation from the
 * IMU, position and velocity from a Kalman filter). The resulting body state
 * can be queried by other modules.
 */
class MdlStateEstimator : public rtcore::Module {
 public:
  MdlStateEstimator();
  ~MdlStateEstimator() override;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  // Keys the noisy_truth noise on (truth_noise_seed, run seed, env id,
  // episode). Call before the module is activated; without it the key is
  // (truth_noise_seed, 0, 0, 0).
  void setNoiseStream(unsigned int run_seed, unsigned int env_id,
                      unsigned int episode) {
    _noise_stream = {run_seed, env_id, episode};
  }

  const StateEstimate<float>& getCheetahStateEstimate() const { return _cheetahEstimate; }
  StateEstimate<float>* getCheetahStateEstimateHandle() { return &_cheetahEstimate; }
  // False until the first update() with a sensor reading.
  bool hasEstimate() const { return !_needsInitialization; }
  // Height of the trunk over its lowest foot in m, from the joint angles and the
  // IMU alone, so it does not drift. Not finite if one of these is not.
  float heightOverFeet() const {
    float lowest = 0.0f;
    for (const Vec3<float>& foot : _footBody) {
      const float z = _estimate.rBody.col(2).dot(foot);  // col(2) is world up
      if (!std::isfinite(z)) return z;
      lowest = std::min(lowest, z);
    }
    return -lowest;
  }
  void setContactOverride(const Vec4<float>& contact);
  void clearContactOverride();
  void resetEstimatorState();

 private:
  void _loadConfig();
  void _updateImuMeasurement();
  void _updateLegKinematics();
  void _updateContactObserver();
  void _updateCheetahEstimate();
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers();
  void _applyCheaterState();
  // Uniform half-width noise for the kNoisyTruth state source.
  double _truthNoise(double half_width);
  // Puts the filter at rest at the origin with its initial covariance.
  void _clearFilter();
  // Finds the sim driver's SimStateProvider interface, once.
  bool _resolveSimStateProvider();
  // Seeds the estimate and the filter from the information available right now:
  // the current IMU orientation and leg kinematics, plus the simulator's
  // base state when running against MdlSimDriver.
  void _initializeEstimateFromCurrentState();

  MotorHW* _motorhw = nullptr;
  IMUHW* _imuhw = nullptr;
  SimStateProvider* _sim_state_provider = nullptr;
  std::mt19937 _truth_noise_rng{1001};
  std::array<unsigned int, 3> _noise_stream{};
  rtcore::LogServer* _logserver = nullptr;
  Quadruped<float>* _quadruped = nullptr;
  std::unique_ptr<Quadruped<float>> _quadruped_storage;

  RobotControlParameters _params;

  // The estimator's own state, and the copy the other modules read.
  StateEstimate<float> _estimate;
  StateEstimate<float> _cheetahEstimate;
  ula::core::BaseFilterState<float> _filter;
  Quat<double> _imuOrientation{1, 0, 0, 0};  // (w, x, y, z), unit
  Vec3<float> _gyro = Vec3<float>::Zero();
  Vec3<float> _accelerometer = Vec3<float>::Zero();
  Vec3<float> _footBody[4];      // feet from the trunk's origin
  Vec3<float> _footVelocity[4];  // and their velocities, body frame
  Vec4<float> _contactPhase = Vec4<float>::Ones();
  Vec4<float> _cheetahContactOverride = Vec4<float>::Zero();
  bool _has_contact_override = false;

  // Null unless [state_estimator] contact_observer_enable. Gives the filter its
  // trust in the feet while a policy walks.
  std::unique_ptr<MomentumContactObserver> _contactObserver;
  Vec4<float> _contactProb = Vec4<float>::Zero();  // from the observer's Fz
  bool _useContactProbability = false;  // [state_estimator] kf_use_contact_probability
  // True until the estimate has been seeded from live sensor data; set by
  // init() and resetEstimatorState(), cleared on the first update() that has
  // a valid IMU reading.
  bool _needsInitialization = true;

  MotorHW::state_t _jointState[12];
  bool _haveImuData = false;

  uintptr_t _logIds[11] = {0};
  bool _logsRegistered = false;
  float _logPosition[3] = {0.f, 0.f, 0.f};
  float _logVelWorld[3] = {0.f, 0.f, 0.f};
  float _logVelBody[3] = {0.f, 0.f, 0.f};
  float _logRpy[3] = {0.f, 0.f, 0.f};
  float _logOmegaBody[3] = {0.f, 0.f, 0.f};
  // IMU specific force. Not overwritten by cheater mode, and the only
  // signal that shows an external push without integration lag.
  float _logABody[3] = {0.f, 0.f, 0.f};
  float _logOmegaWorld[3] = {0.f, 0.f, 0.f};
  float _logQuat[4] = {1.f, 0.f, 0.f, 0.f};
  float _logContact[4] = {0.f, 0.f, 0.f, 0.f};
  float _logFootForceEst[12] = {};  // ground on foot, N, world frame
  float _logContactProb[4] = {};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLSTATEESTIMATOR_HH
