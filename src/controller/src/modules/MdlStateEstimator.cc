/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include <random>
#include "modules/MdlStateEstimator.hh"

#include <algorithm>
#include <cmath>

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

  std::string urdf_path = "/app/src/controller/models/go2/go2.urdf";
  bool sphere_foot = false;
  rtcore::ConfigTable simConfig;
  if (_mgr && _mgr->getConfigTable("simulation", simConfig)) {
    std::string config_path = simConfig.getString("urdf_path");
    if (!config_path.empty()) {
      urdf_path = config_path;
    }
    sphere_foot = simConfig.getBool("sphere_foot", false);
  }
  // B4: a failed URDF parse is fatal. The parser's fallback model is empty
  // (and uninitialized) -- continuing would mean controlling the robot with
  // garbage kinematics, which is exactly how the 2026-10-21 loopback runs
  // "passed" with the URDF silently missing.
  bool urdf_ok = false;
  try {
    _quadruped_storage = std::make_unique<Quadruped<float>>(
        ParseURDFtoQuadruped<float>(urdf_path, RobotType::MINI_CHEETAH,
                                    &urdf_ok, sphere_foot));
  } catch ( const std::exception& e ) {
    // The parser's number reads throw on unparsable values; fail cleanly
    // like every other parse error instead of terminating during init.
    _mgr->fatalError(STATEESTIMATOR_NAME,
                     "URDF parse threw for '%s': %s",
                     urdf_path.c_str(), e.what());
    return;
  }
  if (!urdf_ok) {
    _mgr->fatalError(STATEESTIMATOR_NAME,
                     "URDF parse failed for '%s' -- refusing to run with an "
                     "empty robot model",
                     urdf_path.c_str());
    return;
  }
  _quadruped = _quadruped_storage.get();

  _initializeModel();
  _loadConfig();

  ConfigTable se_config;
  if (_mgr->getConfigTable("state_estimator", se_config) &&
      se_config.getBool("contact_observer_enable", false)) {
    bool ok = false;
    Quadruped<double> quad =
        ParseURDFtoQuadruped<double>(urdf_path, RobotType::MINI_CHEETAH, &ok,
                                     sphere_foot);
    if (!ok) {
      _mgr->fatalError(STATEESTIMATOR_NAME,
                       "URDF parse failed for the contact observer: '%s'",
                       urdf_path.c_str());
      return;
    }
    _contactObserver = std::make_unique<MomentumContactObserver>(quad.buildModel());
    if (se_config.getBool("kf_use_contact_probability", false)) {
      _stateData.contactProbability = &_contactProb;
    }
  }

  _logserver = dynamic_cast<LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();

  // Initialize estimator data structures
  _stateEstimate.orientation << 1.0, 0.0, 0.0, 0.0;
  _stateEstimate.rBody.setIdentity();
  _cheetahEstimate.orientation << 1.f, 0.f, 0.f, 0.f;
  _cheetahEstimate.rBody.setIdentity();

  _stateData.result = &_stateEstimate;
  _stateData.imuMeasurement = &_imuMeasurement;
  _stateData.legData = _legData;
  _stateData.contactPhase = &_contactPhase;
  _stateData.parameters = &_params;
  _stateData.model = &_model;

  _buildEstimatorStack();
  // The estimate is seeded on the first update() that sees live sensors,
  // not here: at init() time the sensor caches may still be empty.
  _needsInitialization = true;
}

void MdlStateEstimator::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _container.reset();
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
    _needsInitialization = false;
  }
  if (_has_contact_override) {
    // The KF trust logic expects phase in [0,1] with maximum trust near 0.5.
    // MPC/WBIC contact override is binary (0/1), so map stance(1)->0.5.
    _contactPhase =
        (static_cast<double>(0.5) *
         _cheetahContactOverride.cast<double>()
             .cwiseMax(0.0)
             .cwiseMin(1.0));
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
          _contactPhase = Vec4<double>::Constant(0.5);
        }
      }
    }
  }
  if (_container) _container->run();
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
  _logPosition[0] = static_cast<float>(_stateEstimate.position(0));
  _logPosition[1] = static_cast<float>(_stateEstimate.position(1));
  _logPosition[2] = static_cast<float>(_stateEstimate.position(2));

  _logVelWorld[0] = static_cast<float>(_stateEstimate.vWorld(0));
  _logVelWorld[1] = static_cast<float>(_stateEstimate.vWorld(1));
  _logVelWorld[2] = static_cast<float>(_stateEstimate.vWorld(2));

  _logVelBody[0] = static_cast<float>(_stateEstimate.vBody(0));
  _logVelBody[1] = static_cast<float>(_stateEstimate.vBody(1));
  _logVelBody[2] = static_cast<float>(_stateEstimate.vBody(2));

  _logRpy[0] = static_cast<float>(_stateEstimate.rpy(0));
  _logRpy[1] = static_cast<float>(_stateEstimate.rpy(1));
  _logRpy[2] = static_cast<float>(_stateEstimate.rpy(2));

  _logABody[0] = static_cast<float>(_stateEstimate.aBody(0));
  _logABody[1] = static_cast<float>(_stateEstimate.aBody(1));
  _logABody[2] = static_cast<float>(_stateEstimate.aBody(2));
  _logOmegaBody[0] = static_cast<float>(_stateEstimate.omegaBody(0));
  _logOmegaBody[1] = static_cast<float>(_stateEstimate.omegaBody(1));
  _logOmegaBody[2] = static_cast<float>(_stateEstimate.omegaBody(2));

  _logOmegaWorld[0] = static_cast<float>(_stateEstimate.omegaWorld(0));
  _logOmegaWorld[1] = static_cast<float>(_stateEstimate.omegaWorld(1));
  _logOmegaWorld[2] = static_cast<float>(_stateEstimate.omegaWorld(2));

  _logQuat[0] = static_cast<float>(_stateEstimate.orientation(0));
  _logQuat[1] = static_cast<float>(_stateEstimate.orientation(1));
  _logQuat[2] = static_cast<float>(_stateEstimate.orientation(2));
  _logQuat[3] = static_cast<float>(_stateEstimate.orientation(3));
  for (int i = 0; i < 4; ++i) {
    _logContact[i] = static_cast<float>(_cheetahContactPhase(i));
  }
}

double MdlStateEstimator::_truthNoise(double half_width) {
  if (!(half_width > 0.0)) return 0.0;
  return std::uniform_real_distribution<double>(-half_width, half_width)(
      _truth_noise_rng);
}

void MdlStateEstimator::_buildEstimatorStack() {
  _container = std::make_unique<StateEstimatorContainer<double>>(_stateData);
  _container->addEstimator<ContactEstimator<double>>();
  _container->addEstimator<ImuOrientationEstimator<double>>();
  _kfEstimator = _container->addEstimator<LinearKFPositionVelocityEstimator<double>>();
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
  _stateEstimate.orientation = ori::quaternionToVector(_imuMeasurement.orientation);
  _stateEstimate.rBody = ori::quaternionToRotationMatrix(_stateEstimate.orientation);
  _stateEstimate.rpy = ori::quatToRPY(_stateEstimate.orientation);

  // Base position/velocity: in simulation the reset state is known exactly,
  // so the filter starts from the robot's actual pose. On hardware there is
  // no absolute position reference; the estimate then starts from rest at
  // the origin, which is the proprioceptive-only behavior.
  Vec3<double> position = Vec3<double>::Zero();
  Vec3<double> velocity = Vec3<double>::Zero();
  SimBaseState sim_state;
  if (_resolveSimStateProvider() &&
      _sim_state_provider->getSimBaseState(sim_state)) {
    position << sim_state.position[0], sim_state.position[1],
        sim_state.position[2];
    velocity << sim_state.v_world[0], sim_state.v_world[1],
        sim_state.v_world[2];
  }

  _stateEstimate.position = position;
  _stateEstimate.vWorld = velocity;
  _stateEstimate.vBody = _stateEstimate.rBody * velocity;
  _stateEstimate.omegaBody = _imuMeasurement.gyro;
  _stateEstimate.omegaWorld =
      _stateEstimate.rBody.transpose() * _stateEstimate.omegaBody;

  // Seed the Kalman filter's base state and per-foot world positions. The
  // foot states must match the stance measurement model, so this relies on
  // rBody and the leg kinematics being current (both refreshed above and in
  // update()).
  if (_kfEstimator) {
    _kfEstimator->initialize(position, velocity);
  }
}

void MdlStateEstimator::_applyCheaterState() {
  using StateSource = RobotControlParameters::StateSource;
  // kEstimator leaves whatever the KF produced from the real sensor path.
  if (_params.state_source == StateSource::kEstimator) return;
  if (!_resolveSimStateProvider()) return;

  SimBaseState sim_state;
  if (!_sim_state_provider->getSimBaseState(sim_state)) return;

  const bool noisy = (_params.state_source == StateSource::kNoisyTruth);
  const double np = noisy ? _params.truth_noise_position : 0.0;
  const double no = noisy ? _params.truth_noise_orientation : 0.0;
  const double nv = noisy ? _params.truth_noise_velocity : 0.0;
  const double nw = noisy ? _params.truth_noise_angular_velocity : 0.0;

  _stateEstimate.position << sim_state.position[0] + _truthNoise(np),
      sim_state.position[1] + _truthNoise(np),
      sim_state.position[2] + _truthNoise(np);
  _stateEstimate.orientation << sim_state.orientation[0], sim_state.orientation[1],
      sim_state.orientation[2], sim_state.orientation[3];

  // Orientation noise is applied in RPY and the quaternion rebuilt from it, so
  // the perturbation is a bounded rotation rather than an off-manifold nudge of
  // the quaternion components.
  _stateEstimate.rpy = ori::quatToRPY(_stateEstimate.orientation);
  if (noisy && no > 0.0) {
    for (int i = 0; i < 3; ++i) _stateEstimate.rpy[i] += _truthNoise(no);
    _stateEstimate.orientation = ori::rpyToQuat(_stateEstimate.rpy);
  }
  _stateEstimate.rBody = ori::quaternionToRotationMatrix(_stateEstimate.orientation);

  _stateEstimate.vWorld << sim_state.v_world[0] + _truthNoise(nv),
      sim_state.v_world[1] + _truthNoise(nv),
      sim_state.v_world[2] + _truthNoise(nv);
  _stateEstimate.vBody = _stateEstimate.rBody * _stateEstimate.vWorld;

  _stateEstimate.omegaBody << sim_state.omega_body[0] + _truthNoise(nw),
      sim_state.omega_body[1] + _truthNoise(nw),
      sim_state.omega_body[2] + _truthNoise(nw);
  _stateEstimate.omegaWorld = _stateEstimate.rBody.transpose() * _stateEstimate.omegaBody;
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

void MdlStateEstimator::_initializeModel() {
  if (_quadruped) {
    for (int i = 0; i < kNumLegs; ++i) {
      const auto hip = _quadruped->getHipLocation(i);
      _model.hipLocations[i] = Eigen::Vector3d(hip[0], hip[1], hip[2]);
    }
  } else if (_mgr) {
    _mgr->warning("MdlStateEstimator", "Quadruped model unavailable; hip locations remain zero");
  }
}

void MdlStateEstimator::_updateImuMeasurement() {
  if (!_imuhw) return;

  IMUHW::imudata_t reading;
  if (_imuhw->getLastReading(0, reading)) {
    _imuMeasurement.accelerometer << reading.acc.v[0], reading.acc.v[1],
        reading.acc.v[2];
    _imuMeasurement.gyro << reading.gyro.v[0], reading.gyro.v[1], reading.gyro.v[2];
    _imuMeasurement.orientation =
        Eigen::Quaterniond(reading.q.v[0], reading.q.v[1], reading.q.v[2],
                           reading.q.v[3])
            .normalized();
    _haveImuData = true;
  } else if (!_haveImuData) {
    // Ensure estimator starts with a valid orientation even if the first read fails.
    _imuMeasurement.orientation = Eigen::Quaterniond::Identity();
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
    down = (ori::quaternionToRotationMatrix(
                ori::quaternionToVector(_imuMeasurement.orientation)) *
            Eigen::Vector3d(0, 0, -1))
               .cast<float>();
  }
  for (int leg = 0; leg < kNumLegs; ++leg) {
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
    computeLegJacobianAndPosition<float>(*_quadruped, qf, &J, &footpos, leg, down);
    _legData[leg].p = footpos.cast<double>();
    _legData[leg].v = (J * qdf).cast<double>();
  }
}

void MdlStateEstimator::_estimateContactPhase() {
  // z_touchdown should be slightly less than standing height
  // z_lift should be when foot starts lifting
  const double z_touchdown = 0.30;  // foot considered in contact when z > this
  const double z_lift = 0.15;       // foot considered lifting when z < this

  for (int leg = 0; leg < kNumLegs; ++leg) {
    double z = -_legData[leg].p(2);  // positive when foot is below hip
    // Compute phase: 0.5 when in stable contact (z > z_touchdown)
    // Goes to 0 when z approaches z_lift
    double phase;
    if (z > z_touchdown) {
      phase = 0.5;  // Stable contact - middle of swing phase = full trust
    } else if (z < z_lift) {
      phase = 0.0;  // Foot is lifted
    } else {
      // Linear interpolation between z_lift and z_touchdown
      phase = 0.5 * (z - z_lift) / (z_touchdown - z_lift);
    }
    // Blend with velocity magnitude to soften trust near liftoff
    double vel = _legData[leg].v.norm();
    if (vel > 1.0) {
      phase *= std::exp(-(vel - 1.0));
    }
    _contactPhase(leg) = phase;
  }
}

void MdlStateEstimator::_updateContactObserver() {
  MomentumContactObserver::Input in;
  in.orientation = _stateEstimate.orientation;
  in.omegaBody = _stateEstimate.omegaBody;
  in.vBody = _stateEstimate.vBody;
  for (int axis = 0; axis < 3 * kNumLegs; ++axis) {
    in.q(axis) = _jointState[axis].pos;
    in.qd(axis) = _jointState[axis].vel;
    in.tau(axis) = _jointState[axis].tau;
  }
  _contactObserver->update(in, _params.controller_dt);
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const Eigen::Vector3d& f = _contactObserver->footForceWorld(leg);
    _contactProb(leg) =
        0.5 * std::erfc(-(f(2) - kContactForceMean) / (kContactForceStd * std::sqrt(2.0)));
    _logContactProb[leg] = static_cast<float>(_contactProb(leg));
    for (int i = 0; i < 3; ++i) {
      _logFootForceEst[3 * leg + i] = static_cast<float>(f(i));
    }
  }
}

void MdlStateEstimator::_updateCheetahEstimate() {
  if (_has_contact_override) {
    _cheetahContactPhase = _cheetahContactOverride;
  } else {
    _cheetahContactPhase = _contactPhase.cast<float>();
  }
  _cheetahEstimate.contactEstimate = _cheetahContactPhase;
  _cheetahEstimate.position = _stateEstimate.position.cast<float>();
  _cheetahEstimate.vBody = _stateEstimate.vBody.cast<float>();
  _cheetahEstimate.orientation = _stateEstimate.orientation.cast<float>();
  _cheetahEstimate.omegaBody = _stateEstimate.omegaBody.cast<float>();
  _cheetahEstimate.rBody = _stateEstimate.rBody.cast<float>();
  _cheetahEstimate.rpy = _stateEstimate.rpy.cast<float>();
  _cheetahEstimate.omegaWorld = _stateEstimate.omegaWorld.cast<float>();
  _cheetahEstimate.vWorld = _stateEstimate.vWorld.cast<float>();
  _cheetahEstimate.aBody = _stateEstimate.aBody.cast<float>();
  _cheetahEstimate.aWorld = _stateEstimate.aWorld.cast<float>();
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

  _stateEstimate = StateEstimate<double>{};
  _stateEstimate.position.setZero();
  _stateEstimate.vWorld.setZero();
  _stateEstimate.vBody.setZero();
  _stateEstimate.aWorld.setZero();
  _stateEstimate.aBody.setZero();
  _stateEstimate.omegaBody.setZero();
  _stateEstimate.omegaWorld.setZero();
  _stateEstimate.rpy.setZero();
  _stateEstimate.orientation << 1.0, 0.0, 0.0, 0.0;
  _stateEstimate.rBody.setIdentity();

  _imuMeasurement = ImuMeasurement{};
  _imuMeasurement.orientation = Eigen::Quaterniond::Identity();

  for (int leg = 0; leg < kNumLegs; ++leg) {
    _legData[leg] = LegEstimate<double>{};
  }
  _contactPhase = Vec4<double>::Ones();
  _cheetahContactPhase = Vec4<float>::Ones();
  _cheetahEstimate = StateEstimate<float>{};

  _stateData.result = &_stateEstimate;
  _stateData.imuMeasurement = &_imuMeasurement;
  _stateData.legData = _legData;
  _stateData.contactPhase = &_contactPhase;
  _stateData.parameters = &_params;
  _stateData.model = &_model;

  _buildEstimatorStack();
  if (_contactObserver) _contactObserver->reset();
  // Re-seed from the (post-reset) robot state on the next update() with
  // live sensors.
  _needsInitialization = true;

  _applyCheaterState();
  _updateCheetahEstimate();
  _updateLogBuffers();
}

}  // namespace quadruped
