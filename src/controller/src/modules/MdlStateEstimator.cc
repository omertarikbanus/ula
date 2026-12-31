/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include <random>
#include "modules/MdlStateEstimator.hh"

#include <algorithm>
#include <cmath>

#include "modules/LoadRobotModel.hh"
#include "modules/MdlControlParams.hh"
#include "control/ControlMessages.hh"
#include "core/LogVars.hh"
#include "rtcore/ClockHW.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/LogMsg.hh"

#define DBGPRINT(...) printf(__VA_ARGS__);

using namespace rtcore;

namespace quadruped {

namespace {
constexpr const char* kSimDriverModule = "MdlSimDriver";
// Contact probability from the estimated normal force, Phi((Fz - mean) / std).
// Tuned in simulation (trot, default sensor noise, random pushes) against
// MuJoCo contact truth.
constexpr double kContactForceMean = 20.0;  // N
constexpr double kContactForceStd = 8.0;    // N
}

MdlStateEstimator::MdlStateEstimator()
    : Module(STATEESTIMATOR_NAME, 0, MULTI_USER) {
}

MdlStateEstimator::~MdlStateEstimator() = default;

void MdlStateEstimator::init() {
  _motorhw = MotorHW::instance();
  _imuhw = IMUHW::instance();

  _quadruped_storage = loadRobotModel<float>(_mgr, STATEESTIMATOR_NAME);
  if (!_quadruped_storage) return;
  _quadruped = _quadruped_storage.get();

  _loadConfig();

  ConfigTable se_config;
  if (_mgr->getConfigTable("state_estimator", se_config) &&
      se_config.getBool("contact_observer_enable", false)) {
    const auto quad = loadRobotModel<double>(_mgr, STATEESTIMATOR_NAME);
    if (!quad) return;
    _contactObserver =
        std::make_unique<MomentumContactObserver>(quad->robotModel());
    _useContactProbability =
        se_config.getBool("kf_use_contact_probability", false);
  }

  _logserver = dynamic_cast<LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();

  _estimate.orientation << 1.f, 0.f, 0.f, 0.f;
  _estimate.rBody.setIdentity();
  _cheetahEstimate.orientation << 1.f, 0.f, 0.f, 0.f;
  _cheetahEstimate.rBody.setIdentity();

  for (int leg = 0; leg < ula::core::kLegs; ++leg) {
    _footBody[leg].setZero();
    _footVelocity[leg].setZero();
  }
  _clearFilter();
  // The estimate is seeded on the first update() that sees live sensors,
  // not here: at init() time the sensor caches may still be empty.
  _needsInitialization = true;
}

void MdlStateEstimator::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _quadruped = nullptr;
  _quadruped_storage.reset();
}

void MdlStateEstimator::activate() {
  if (!_motorhw || !_imuhw) {
    DBGPRINT("MdlStateEstimator cannot activate without motor and IMU hardware\n");
    return;
  }
  if (!_logserver) {
    _logserver = dynamic_cast<LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
  _loadConfig();
  // Nothing to grab; module produces data for others.
}

void MdlStateEstimator::deactivate() {
  // Nothing to release.
}

void MdlStateEstimator::update() {
  _updateImuMeasurement();
  _updateLegKinematics();
  if (_needsInitialization && _haveImuData) {
    // First cycle with live sensors after init/reset: seed the estimate from
    // the robot's actual state instead of the origin/identity defaults, so a
    // robot that starts (or is reset) away from the origin with a
    // non-identity heading does not begin on a wrong initial condition.
    _initializeEstimateFromCurrentState();
    // A seed that is not finite would stay in the filter: seed again next tick.
    _needsInitialization = !std::all_of(
        std::begin(_filter.foot), std::end(_filter.foot),
        [](const Vec3<float>& foot) { return foot.allFinite(); });
  }
  if (_has_contact_override) {
    // The KF trust logic expects phase in [0,1] with maximum trust near 0.5.
    // MPC/WBIC contact override is binary (0/1), so map stance(1)->0.5.
    _contactPhase = 0.5f * _cheetahContactOverride.cwiseMax(0.f).cwiseMin(1.f);
  } else {
    auto* control_params = _mgr
                                ? dynamic_cast<MdlControlParams*>(
                                      _mgr->findModule(CONTROL_PARAMS_NAME, 0))
                                : nullptr;
    if (control_params) {
      const auto* params = control_params->controlParams();
      if (params) {
        const auto mode = toControlMode(params->control_mode);
        if (mode == ControlMode::kPassive) {
          _contactPhase = Vec4<float>::Constant(0.5f);
        } else if (mode == ControlMode::kRlLocomotion) {
          // No gait schedule tells which feet stand. Trust each foot by its
          // contact probability, or none without the observer. The filter's
          // trust is phase / 0.2 there.
          _contactPhase = _contactObserver ? Vec4<float>(0.2f * _contactProb)
                                           : Vec4<float>::Ones();
        }
      }
    }
  }
  if (_quadruped) {
    ula::core::setOrientation<float>(_estimate, _imuOrientation.cast<float>(),
                                     _gyro, _accelerometer);
    const ula::core::BaseFilterConfig<float> config{
        static_cast<float>(_params.controller_dt),
        static_cast<float>(_params.imu_process_noise_position),
        static_cast<float>(_params.imu_process_noise_velocity),
        static_cast<float>(_params.foot_process_noise_position),
        static_cast<float>(_params.foot_sensor_noise_position),
        static_cast<float>(_params.foot_sensor_noise_velocity),
        static_cast<float>(_params.foot_height_sensor_noise)};
    ula::core::stepBaseFilter<float>(
        config, _filter, _estimate, _footBody, _footVelocity, _contactPhase,
        _useContactProbability ? &_contactProb : nullptr);
  }
  // Before the truth override: the observer sees the estimator's own state.
  if (_contactObserver) _updateContactObserver();
  _applyCheaterState();
  _updateCheetahEstimate();
  _updateLogBuffers();
}

void MdlStateEstimator::_registerLogs() {
  if (!_logserver) return;
  // Explicit flag, not "_logIds[0] != 0": a failed first registration would
  // otherwise make every retry re-register duplicates.
  if (_logsRegistered) return;

  _updateLogBuffers();
  const char* module_name = STATEESTIMATOR_NAME;
  _logIds[0] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "p",
                                       reinterpret_cast<unsigned char*>(_logPosition));
  _logIds[1] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "vWorld",
                                       reinterpret_cast<unsigned char*>(_logVelWorld));
  _logIds[2] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "vBody",
                                       reinterpret_cast<unsigned char*>(_logVelBody));
  _logIds[3] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "rpy",
                                       reinterpret_cast<unsigned char*>(_logRpy));
  _logIds[4] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "omegaBody",
                                       reinterpret_cast<unsigned char*>(_logOmegaBody));
  _logIds[5] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "omegaWorld",
                                       reinterpret_cast<unsigned char*>(_logOmegaWorld));
  _logIds[6] = _logserver->registerVar(LOG_FLOAT, 4, module_name, "quat",
                                       reinterpret_cast<unsigned char*>(_logQuat));
  _logIds[7] = _logserver->registerVar(LOG_FLOAT, 4, module_name, "contact",
                                       reinterpret_cast<unsigned char*>(_logContact));
  _logIds[8] = _logserver->registerVar(LOG_FLOAT, 3, module_name, "aBody",
                                       reinterpret_cast<unsigned char*>(_logABody));
  if (_contactObserver) {
    _logIds[9] = _logserver->registerVar(
        LOG_FLOAT, 12, module_name, "foot_force_est",
        reinterpret_cast<unsigned char*>(_logFootForceEst));
    _logIds[10] = _logserver->registerVar(
        LOG_FLOAT, 4, module_name, "contact_prob",
        reinterpret_cast<unsigned char*>(_logContactProb));
  }
  _logsRegistered = true;
}

void MdlStateEstimator::_unregisterLogs() {
  // Shared teardown: revalidates the LogServer pointer before use.
  quadruped::unregisterLogVars(_mgr, _logserver, _logIds,
                               sizeof(_logIds) / sizeof(_logIds[0]));
  _logsRegistered = false;
}

void MdlStateEstimator::_updateLogBuffers() {
  _logPosition[0] = _estimate.position(0);
  _logPosition[1] = _estimate.position(1);
  _logPosition[2] = _estimate.position(2);

  _logVelWorld[0] = _estimate.vWorld(0);
  _logVelWorld[1] = _estimate.vWorld(1);
  _logVelWorld[2] = _estimate.vWorld(2);

  _logVelBody[0] = _estimate.vBody(0);
  _logVelBody[1] = _estimate.vBody(1);
  _logVelBody[2] = _estimate.vBody(2);

  _logRpy[0] = _estimate.rpy(0);
  _logRpy[1] = _estimate.rpy(1);
  _logRpy[2] = _estimate.rpy(2);

  _logABody[0] = _estimate.aBody(0);
  _logABody[1] = _estimate.aBody(1);
  _logABody[2] = _estimate.aBody(2);
  _logOmegaBody[0] = _estimate.omegaBody(0);
  _logOmegaBody[1] = _estimate.omegaBody(1);
  _logOmegaBody[2] = _estimate.omegaBody(2);

  _logOmegaWorld[0] = _estimate.omegaWorld(0);
  _logOmegaWorld[1] = _estimate.omegaWorld(1);
  _logOmegaWorld[2] = _estimate.omegaWorld(2);

  _logQuat[0] = _estimate.orientation(0);
  _logQuat[1] = _estimate.orientation(1);
  _logQuat[2] = _estimate.orientation(2);
  _logQuat[3] = _estimate.orientation(3);
  for (int i = 0; i < 4; ++i) {
    _logContact[i] = _cheetahEstimate.contactEstimate(i);
  }
}

double MdlStateEstimator::_truthNoise(double half_width) {
  if (!(half_width > 0.0)) return 0.0;
  return std::uniform_real_distribution<double>(-half_width, half_width)(
      _truth_noise_rng);
}

void MdlStateEstimator::_clearFilter() {
  ula::core::resetBaseFilter<float>(_filter, Vec3<float>::Zero(),
                                    Vec3<float>::Zero(),
                                    Mat3<float>::Identity(), _footBody);
}

bool MdlStateEstimator::_resolveSimStateProvider() {
  if (_sim_state_provider) return true;
  if (!_mgr) return false;
  auto* module = _mgr->findModule(kSimDriverModule, 0);
  _sim_state_provider = dynamic_cast<SimStateProvider*>(module);
  return _sim_state_provider != nullptr;
}

void MdlStateEstimator::_initializeEstimateFromCurrentState() {
  // Orientation: the current IMU reading defines the world frame.
  ula::core::setOrientation<float>(_estimate, _imuOrientation.cast<float>(),
                                   _gyro, _accelerometer);

  // Base position/velocity: in simulation the reset state is known exactly,
  // so the filter starts from the robot's actual pose. On hardware there is
  // no absolute position reference; the estimate then starts from rest at
  // the origin, which is the proprioceptive-only behavior.
  Vec3<float> position = Vec3<float>::Zero();
  Vec3<float> velocity = Vec3<float>::Zero();
  SimBaseState sim_state;
  if (_resolveSimStateProvider() &&
      _sim_state_provider->getSimBaseState(sim_state)) {
    for (int i = 0; i < 3; ++i) {
      position[i] = static_cast<float>(sim_state.position[i]);
      velocity[i] = static_cast<float>(sim_state.v_world[i]);
    }
  }

  _estimate.position = position;
  _estimate.vWorld = velocity;
  _estimate.vBody = _estimate.rBody * velocity;

  // The foot states must match the stance measurement model, so this relies on
  // rBody and the leg kinematics being current (both refreshed above and in
  // update()).
  ula::core::resetBaseFilter<float>(_filter, position, velocity,
                                    _estimate.rBody, _footBody);
}

void MdlStateEstimator::_applyCheaterState() {
  using StateSource = RobotControlParameters::StateSource;
  // kEstimator leaves whatever the KF produced from the real sensor path.
  if (_params.state_source == StateSource::kEstimator) return;
  if (!_resolveSimStateProvider()) return;

  SimBaseState sim_state;
  if (!_sim_state_provider->getSimBaseState(sim_state)) return;

  const bool noisy = (_params.state_source == StateSource::kNoisyTruth);
  // Position, orientation (roll-pitch-yaw), velocity, angular velocity.
  const double half_width[4] = {
      noisy ? _params.truth_noise_position : 0.0,
      noisy ? _params.truth_noise_orientation : 0.0,
      noisy ? _params.truth_noise_velocity : 0.0,
      noisy ? _params.truth_noise_angular_velocity : 0.0};
  // Drawn in this order; a zero half-width takes nothing from the stream.
  float noise[12];
  for (int i = 0; i < 12; ++i) {
    noise[i] = static_cast<float>(_truthNoise(half_width[i / 3]));
  }

  Vec3<float> position, v_world, omega_body;
  Quat<float> orientation;
  for (int i = 0; i < 3; ++i) {
    position[i] = static_cast<float>(sim_state.position[i]);
    v_world[i] = static_cast<float>(sim_state.v_world[i]);
    omega_body[i] = static_cast<float>(sim_state.omega_body[i]);
  }
  for (int i = 0; i < 4; ++i) {
    orientation[i] = static_cast<float>(sim_state.orientation[i]);
  }
  ula::core::setTruth<float>(_estimate, position, orientation, v_world,
                             omega_body, noise);
}

void MdlStateEstimator::_loadConfig() {
  _params.controller_dt = CLOCK_TO_SEC(_mgr->getStepPeriod());

  ConfigTable config;
  if (_mgr->getConfigTable("state_estimator", config)) {
    _params.controller_dt = config.getDouble("controller_dt", _params.controller_dt);
    _params.imu_process_noise_position =
        config.getDouble("imu_process_noise_position",
                         _params.imu_process_noise_position);
    _params.imu_process_noise_velocity =
        config.getDouble("imu_process_noise_velocity",
                         _params.imu_process_noise_velocity);
    _params.foot_process_noise_position =
        config.getDouble("foot_process_noise_position",
                         _params.foot_process_noise_position);
    _params.foot_sensor_noise_position =
        config.getDouble("foot_sensor_noise_position",
                         _params.foot_sensor_noise_position);
    _params.foot_sensor_noise_velocity =
        config.getDouble("foot_sensor_noise_velocity",
                         _params.foot_sensor_noise_velocity);
    _params.foot_height_sensor_noise =
        config.getDouble("foot_height_sensor_noise",
                         _params.foot_height_sensor_noise);
    // `state_source` is authoritative. `cheater_mode` is still read first so
    // existing configs keep working: true -> kTruth, false -> kEstimator. A
    // state_source key present in the config overrides whatever it implied.
    using StateSource = RobotControlParameters::StateSource;
    const bool cheater = config.getBool("cheater_mode", false);
    _params.state_source = cheater ? StateSource::kTruth : StateSource::kEstimator;
    const std::string source = config.getString("state_source", "");
    if (!source.empty()) {
      if (source == "estimator") {
        _params.state_source = StateSource::kEstimator;
      } else if (source == "noisy_truth") {
        _params.state_source = StateSource::kNoisyTruth;
      } else if (source == "truth") {
        _params.state_source = StateSource::kTruth;
      } else {
        const std::string msg = "unknown state_source '" + source +
                                "'; expected estimator, noisy_truth or truth. "
                                "Falling back to estimator.";
        _mgr->warning("MdlStateEstimator", msg.c_str());
        _params.state_source = StateSource::kEstimator;
      }
    }
    _params.truth_noise_position =
        config.getDouble("truth_noise_position", _params.truth_noise_position);
    _params.truth_noise_orientation =
        config.getDouble("truth_noise_orientation", _params.truth_noise_orientation);
    _params.truth_noise_velocity =
        config.getDouble("truth_noise_velocity", _params.truth_noise_velocity);
    _params.truth_noise_angular_velocity =
        config.getDouble("truth_noise_angular_velocity",
                         _params.truth_noise_angular_velocity);
    _params.truth_noise_seed = static_cast<unsigned int>(config.getInt(
        "truth_noise_seed", static_cast<int64_t>(_params.truth_noise_seed)));
    std::seed_seq seq{_params.truth_noise_seed, _noise_stream[0],
                      _noise_stream[1], _noise_stream[2]};
    _truth_noise_rng.seed(seq);
  }
}

void MdlStateEstimator::_updateImuMeasurement() {
  if (!_imuhw) return;

  IMUHW::imudata_t reading;
  if (_imuhw->getLastReading(0, reading)) {
    for (int i = 0; i < 3; ++i) {
      _accelerometer[i] = static_cast<float>(reading.acc.v[i]);
      _gyro[i] = static_cast<float>(reading.gyro.v[i]);
    }
    _imuOrientation = Quat<double>(reading.q.v[0], reading.q.v[1],
                                   reading.q.v[2], reading.q.v[3])
                          .normalized();
    _haveImuData = true;
  } else if (!_haveImuData) {
    // Ensure estimator starts with a valid orientation even if the first read fails.
    _imuOrientation = Quat<double>(1, 0, 0, 0);
  }
}

void MdlStateEstimator::_updateLegKinematics() {
  if (!_motorhw){
    printf("ERROR: No motorhw\n");
    return;
  }
  if (!_quadruped) {
    if (_mgr) {
      _mgr->warning("MdlStateEstimator", "Quadruped model unavailable; skipping leg kinematics");
    }
    return;
  }

  // World down in body coordinates, only used when sphere_foot is on.
  Vec3<float> down(0.f, 0.f, -1.f);
  if (_quadruped->_sphereFoot) {
    down = (ula::core::rotationFromQuat<double>(_imuOrientation) *
            Vec3<double>(0, 0, -1))
               .cast<float>();
  }
  const auto geometry = _quadruped->legGeometry();
  for (int leg = 0; leg < ula::core::kLegs; ++leg) {
    Eigen::Vector3d q = Eigen::Vector3d::Zero();
    Eigen::Vector3d qd = Eigen::Vector3d::Zero();

    for (int j = 0; j < 3; ++j) {
      int axis = 3 * leg + j;
      _motorhw->getState(axis, _jointState[axis]);
      q[j] = _jointState[axis].pos;
      qd[j] = _jointState[axis].vel;
    }

    Vec3<float> qf = q.cast<float>();
    Vec3<float> qdf = qd.cast<float>();
    Vec3<float> footpos = Vec3<float>::Zero();
    Mat3<float> J = Mat3<float>::Zero();
    ula::core::legKinematics<float>(geometry, leg, qf, down, footpos, J);
    _footBody[leg] = geometry.hip[leg] + footpos;
    _footVelocity[leg] = J * qdf;
  }
}

void MdlStateEstimator::_updateContactObserver() {
  MomentumContactObserver::Input in;
  in.orientation = _estimate.orientation.cast<double>();
  in.omegaBody = _estimate.omegaBody.cast<double>();
  in.vBody = _estimate.vBody.cast<double>();
  for (int axis = 0; axis < 3 * ula::core::kLegs; ++axis) {
    in.q(axis) = _jointState[axis].pos;
    in.qd(axis) = _jointState[axis].vel;
    in.tau(axis) = _jointState[axis].tau;
  }
  _contactObserver->update(in, _params.controller_dt);
  for (int leg = 0; leg < ula::core::kLegs; ++leg) {
    const Eigen::Vector3d& f = _contactObserver->footForceWorld(leg);
    _contactProb(leg) = static_cast<float>(
        0.5 * std::erfc(-(f(2) - kContactForceMean) / (kContactForceStd * std::sqrt(2.0))));
    _logContactProb[leg] = _contactProb(leg);
    for (int i = 0; i < 3; ++i) {
      _logFootForceEst[3 * leg + i] = static_cast<float>(f(i));
    }
  }
}

void MdlStateEstimator::_updateCheetahEstimate() {
  _cheetahEstimate = _estimate;
  // The filter is given half the override; the others read it as it was set.
  _cheetahEstimate.contactEstimate =
      _has_contact_override ? _cheetahContactOverride : _contactPhase;
}

void MdlStateEstimator::setContactOverride(const Vec4<float>& contact) {
  _cheetahContactOverride = contact;
  _has_contact_override = true;
}

void MdlStateEstimator::clearContactOverride() {
  _has_contact_override = false;
}

void MdlStateEstimator::resetEstimatorState() {
  _has_contact_override = false;
  _cheetahContactOverride.setZero();
  _haveImuData = false;

  _estimate = StateEstimate<float>{};
  _estimate.orientation << 1.f, 0.f, 0.f, 0.f;

  _imuOrientation = Quat<double>(1, 0, 0, 0);
  _gyro.setZero();
  _accelerometer.setZero();

  for (int leg = 0; leg < ula::core::kLegs; ++leg) {
    _footBody[leg].setZero();
    _footVelocity[leg].setZero();
  }
  _contactPhase = Vec4<float>::Ones();
  _contactProb.setZero();
  _cheetahEstimate = StateEstimate<float>{};

  _clearFilter();
  if (_contactObserver) _contactObserver->reset();
  // Re-seed from the (post-reset) robot state on the next update() with
  // live sensors.
  _needsInitialization = true;

  _applyCheaterState();
  _updateCheetahEstimate();
  _updateLogBuffers();
}

}  // namespace quadruped
