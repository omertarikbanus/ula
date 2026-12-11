/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLSTATEESTIMATOR_HH
#define QUADRUPED_MDLSTATEESTIMATOR_HH

#include <array>
#include <random>
#include <memory>
#include <cstdint>

#include "hardware/IMUHW.hh"
#include "hardware/MotorHW.hh"
#include "hardware/SimStateProvider.hh"
#include "dynamics/ParseURDFtoQuadruped.h"
#include "estimators/MomentumContactObserver.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "estimators/StateEstimators.hh"
#include "rtcore/Module.hh"

namespace rtcore {
class LogServer;
}

namespace quadruped {

#define STATEESTIMATOR_NAME "MdlStateEstimator"

/**
 * @brief Module wrapper for the quadruped state estimator.
 *
 * The module ports the Mini Cheetah/MIT quadruped estimator math into the
 * quadcontrol framework. It periodically consumes IMU and joint data,
 * computes the leg kinematics, and runs the staged estimators (contact,
 * orientation, position/velocity). The resulting body state can be queried by
 * other modules.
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

  const StateEstimate<double>& getStateEstimate() const { return _stateEstimate; }
  const StateEstimate<float>& getCheetahStateEstimate() const { return _cheetahEstimate; }
  StateEstimate<float>* getCheetahStateEstimateHandle() { return &_cheetahEstimate; }
  void setContactOverride(const Vec4<float>& contact);
  void clearContactOverride();
  void resetEstimatorState();

 private:
  void _loadConfig();
  void _initializeModel();
  void _updateImuMeasurement();
  void _updateLegKinematics();
  void _estimateContactPhase();
  void _updateContactObserver();
  void _updateCheetahEstimate();
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers();
  void _applyCheaterState();
  // Uniform half-width noise for the kNoisyTruth state source.
  double _truthNoise(double half_width);
  // (Re)builds the staged estimator container and caches the KF handle.
  void _buildEstimatorStack();
  // Finds the sim driver's SimStateProvider interface, once.
  bool _resolveSimStateProvider();
  // Seeds the estimate and the KF from the information available right now:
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

  RobotModel _model;
  RobotControlParameters _params;

  StateEstimate<double> _stateEstimate;
  ImuMeasurement _imuMeasurement;
  LegEstimate<double> _legData[kNumLegs];
  Vec4<double> _contactPhase = Vec4<double>::Ones();
  StateEstimate<float> _cheetahEstimate;
  Vec4<float> _cheetahContactPhase = Vec4<float>::Ones();
  Vec4<float> _cheetahContactOverride = Vec4<float>::Zero();
  bool _has_contact_override = false;

  StateEstimatorData<double> _stateData;
  std::unique_ptr<StateEstimatorContainer<double>> _container;
  LinearKFPositionVelocityEstimator<double>* _kfEstimator = nullptr;
  // Null unless [state_estimator] contact_observer_enable; log-only.
  std::unique_ptr<MomentumContactObserver> _contactObserver;
  Vec4<double> _contactProb = Vec4<double>::Zero();  // from the observer's Fz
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
