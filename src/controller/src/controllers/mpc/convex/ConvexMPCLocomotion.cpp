#include <iostream>
#include <utilities/Utilities_print.h>

#include <chrono>

#include <algorithm>

#include "controllers/mpc/convex/ConvexMPCLocomotion.h"
#include "controllers/mpc/convex/convexMPC_interface.h"
#include "controllers/mpc/convex/Gait.h"
#include "controllers/mpc/convex/RobotState.h"
#include "core/ThreadScheduling.hh"

//#define DRAW_DEBUG_SWINGS
//#define DRAW_DEBUG_PATH
#define GAIT_LENGTH 20

namespace {
// Monotonic microsecond clock shared by the solve diagnostics (main thread
// and the async worker).
int64_t steadyClockUs() {
  static const auto epoch = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - epoch)
      .count();
}
// Worker-hang watchdog limit, in MPC periods, with an absolute floor.
constexpr int kAsyncAgeLimitPeriods = 8;
constexpr float kAsyncMinAgeLimitMs = 150.f;
}  // namespace

////////////////////
// Controller
////////////////////

ConvexMPCLocomotion::ConvexMPCLocomotion(float _dt, int _iterations_between_mpc,
                                         quadruped::MIT_UserParameters* parameters) :
  iterationsBetweenMPC(_iterations_between_mpc),
  horizonLength(18),
  dt(_dt),
  trotting(GAIT_LENGTH, Vec4<int>(0,GAIT_LENGTH/2,GAIT_LENGTH/2,0), Vec4<int>(GAIT_LENGTH/2,GAIT_LENGTH/2,GAIT_LENGTH/2,GAIT_LENGTH/2),"Trotting"),
  bounding(horizonLength, Vec4<int>(5,5,0,0),Vec4<int>(4,4,4,4),"Bounding"),
  //bounding(horizonLength, Vec4<int>(5,5,0,0),Vec4<int>(3,3,3,3),"Bounding"),
  pronking(horizonLength, Vec4<int>(0,0,0,0),Vec4<int>(4,4,4,4),"Pronking"),
  jumping(horizonLength, Vec4<int>(0,0,0,0), Vec4<int>(2,2,2,2), "Jumping"),
  //galloping(horizonLength, Vec4<int>(0,2,7,9),Vec4<int>(6,6,6,6),"Galloping"),
  //galloping(horizonLength, Vec4<int>(0,2,7,9),Vec4<int>(3,3,3,3),"Galloping"),
  galloping(horizonLength, Vec4<int>(0,2,7,9),Vec4<int>(4,4,4,4),"Galloping"),
  standing(horizonLength, Vec4<int>(0,0,0,0),Vec4<int>(10,10,10,10),"Standing"),
  //trotRunning(horizonLength, Vec4<int>(0,5,5,0),Vec4<int>(3,3,3,3),"Trot Running"),
  trotRunning(horizonLength, Vec4<int>(0,5,5,0),Vec4<int>(4,4,4,4),"Trot Running"),
  walking(horizonLength, Vec4<int>(0,3,5,8), Vec4<int>(5,5,5,5), "Walking"),
  walking2(horizonLength, Vec4<int>(0,5,5,0), Vec4<int>(7,7,7,7), "Walking2"),
  pacing(horizonLength, Vec4<int>(5,0,5,0),Vec4<int>(5,5,5,5),"Pacing"),
  random(horizonLength, Vec4<int>(9,13,13,9), 0.4, "Flying nine thirteenths trot"),
  random2(horizonLength, Vec4<int>(8,16,16,8), 0.5, "Double Trot")
{
  _parameters = parameters;
  dtMPC = dt * iterationsBetweenMPC;
  default_iterations_between_mpc = iterationsBetweenMPC;
  printf("[Convex MPC] dt: %.3f iterations: %d, dtMPC: %.3f\n", dt, iterationsBetweenMPC, dtMPC);
  // Latch the dense-solve mode for this object's lifetime: the solver
  // globals (SolverMPC.cpp / convexMPC_interface.cpp) are not thread-safe,
  // so the solve must run on exactly one thread -- the control thread in
  // synchronous mode, the worker in async mode.
  _async_dense = _parameters && _parameters->cmpc_async_solve > 0.5;
  printf("[Convex MPC] dense solve: %s\n",
         _async_dense ? "async worker" : "synchronous");
  setup_problem(dtMPC, horizonLength, quadruped::MIT_UserParameters().contact_mu, 650);
  rpy_comp[0] = 0;
  rpy_comp[1] = 0;
  rpy_comp[2] = 0;
  rpy_int[0] = 0;
  rpy_int[1] = 0;
  rpy_int[2] = 0;

  for(int i = 0; i < 4; i++)
    firstSwing[i] = true;

  initSparseMPC();

  pBody_des.setZero();
  vBody_des.setZero();
  aBody_des.setZero();
  _zeroFootTargets();

  // Start the async worker here, not lazily on the first MPC tick: a lazy
  // start pays pthread_create plus the thread's first-touch allocations
  // inside one 500 Hz tick. Last statement of the constructor -- the worker
  // only waits on _async_kick until staged input exists, but it does read
  // the atomics/mutexes, so all members must be initialized by now.
  if (_async_dense) {
    _async_run.store(true);
    _async_thread = std::thread(&ConvexMPCLocomotion::_asyncWorkerMain, this);
  }
}

ConvexMPCLocomotion::~ConvexMPCLocomotion() {
  // Stop the async worker before this object (and the process) goes away;
  // a solve in flight finishes first (milliseconds) and then the thread
  // exits. Never called from the worker itself.
  _async_run.store(false);
  _async_kick.notify_all();
  if (_async_thread.joinable()) _async_thread.join();
}

void ConvexMPCLocomotion::_updateRobotParams(::Quadruped<float>* quad) {
  if (!quad) return;

  const float leg_mass =
      static_cast<float>(quad->_abadInertia.getMass() +
                         quad->_hipInertia.getMass() +
                         quad->_kneeInertia.getMass());
  const float total_mass = quad->_bodyMass + 4.0f * leg_mass;
  Mat3<float> body_inertia = quad->_bodyInertia.getInertiaTensor();
  Vec3<float> inertia_diag(body_inertia(0, 0), body_inertia(1, 1),
                           body_inertia(2, 2));

  // Stash for the dense-solve snapshot (DenseSolveInput). The async worker
  // must not read the RobotState statics while the control thread refreshes
  // them; both solve modes consume the snapshot taken at build time.
  _dense_mass = total_mass;
  _dense_inertia[0] = inertia_diag(0);
  _dense_inertia[1] = inertia_diag(1);
  _dense_inertia[2] = inertia_diag(2);

  if (!_sparse_params_set) {
    constexpr double kSparseMaxForce = 120.0;
    Mat3<double> body_inertia_d = body_inertia.cast<double>();
    _sparseCMPC.setRobotParameters(body_inertia_d,
                                   static_cast<double>(total_mass),
                                   kSparseMaxForce);
    _sparse_params_set = true;
  }
}

void ConvexMPCLocomotion::initialize(){
  for(int i = 0; i < 4; i++) firstSwing[i] = true;
  firstRun = true;
  _zeroFootTargets();
  _resetAsyncEpisode();
}

void ConvexMPCLocomotion::_zeroFootTargets() {
  for (int i = 0; i < 4; ++i) {
    f_ff[i].setZero();
    Fr_des[i].setZero();
    pFoot_des[i].setZero();
    vFoot_des[i].setZero();
    aFoot_des[i].setZero();
    pFoot_final[i].setZero();
  }
  contact_state.setZero();
}

void ConvexMPCLocomotion::_resetAsyncEpisode() {
  // A re-activation starts a fresh episode: nothing staged or in flight for
  // the old episode may be applied. Three things are discarded:
  //   1. a staged, not-yet-solved input (cleared under the input mutex),
  //   2. a solve already running (its generation is now stale; the worker
  //      checks before publishing),
  //   3. an already-published result (consumed by advancing the seq).
  // The first ticks of the new episode then run on the zeroed forces, until
  // its own first solve lands -- the same startup the synchronous path has.
  // The two mutex scopes are deliberately separate (different members).
  _async_generation.fetch_add(1, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(_async_in_mtx);
    _async_input_ready = false;
  }
  {
    std::lock_guard<std::mutex> lock(_async_out_mtx);
    _async_consumed_seq = _async_out.seq;
    _async_published_seq.store(_async_consumed_seq,
                               std::memory_order_release);
  }
}

void ConvexMPCLocomotion::recompute_timing(int iterations_per_mpc) {
  iterationsBetweenMPC = iterations_per_mpc;
  dtMPC = dt * iterations_per_mpc;
}

void ConvexMPCLocomotion::_SetupCommand(
    ::Quadruped<float>* quadruped,
    const quadruped::RobotControlParameters* control_params,
    quadruped::MIT_UserParameters* user_params,
    const quadruped::DesiredCommand* desired) {
  // The height is a shared task parameter, not a robot-type property: the RL
  // pipeline commands the same value so both controllers hold one stance.
  _body_height = static_cast<float>(user_params->body_height);

  float x_vel_cmd, y_vel_cmd;
  float filter(0.1);
  if (control_params->use_rc) {
    const rc_control_settings* rc_cmd = &desired->rc;
    user_params->cmpc_gait = rc_cmd->variable[0];
    _yaw_turn_rate = -rc_cmd->omega_des[2];
    x_vel_cmd = rc_cmd->v_des[0];
    y_vel_cmd = rc_cmd->v_des[1] * 0.5;
    _body_height += rc_cmd->height_variation * 0.08;
  } else {
    _yaw_turn_rate = desired->rightAnalog[0];
    x_vel_cmd = desired->leftAnalog[1];
    y_vel_cmd = desired->leftAnalog[0];
  }
  _x_vel_des = _x_vel_des*(1-filter) + x_vel_cmd*filter;
  _y_vel_des = _y_vel_des*(1-filter) + y_vel_cmd*filter;

  // TODO Fix yaw des update. GPT Add this to TODO.md
  _yaw_des = 0;// state_est.rpy[2] + dt * _yaw_turn_rate;

  _roll_des = 0.;
  _pitch_des = 0.;

}

template<>
void ConvexMPCLocomotion::run(
    const quadruped::StateEstimate<float>& state_est,
    ::LegController<float>* leg_controller,
    ::Quadruped<float>* quadruped,
    const quadruped::RobotControlParameters* control_params,
    quadruped::MIT_UserParameters* user_params,
    const quadruped::DesiredCommand* desired) {
  bool omniMode = false;

  // Command Setup
  _SetupCommand(quadruped, control_params, user_params, desired);
  _updateRobotParams(quadruped);
  gaitNumber = user_params->cmpc_gait;
  if(gaitNumber >= 10) {
    gaitNumber -= 10;
    omniMode = true;
  }

  const auto& seResult = state_est;

  // Check if transition to standing
  if(((gaitNumber == 4) && current_gait != 4) || firstRun)
  {
    stand_traj[0] = seResult.position[0];
    stand_traj[1] = seResult.position[1];
    stand_traj[2] = 0.21;
    stand_traj[3] = 0;
    stand_traj[4] = 0;
    stand_traj[5] = seResult.rpy[2];
    world_position_desired[0] = stand_traj[0];
    world_position_desired[1] = stand_traj[1];
  }

  // pick gait
  Gait* gait = &trotting;
  if(gaitNumber == 1)
    gait = &bounding;
  else if(gaitNumber == 2)
    gait = &pronking;
  else if(gaitNumber == 3)
    gait = &random;
  else if(gaitNumber == 4)
    gait = &standing;
  else if(gaitNumber == 5)
    gait = &trotRunning;
  else if(gaitNumber == 6)
    gait = &random2;
  else if(gaitNumber == 7)
    gait = &random2;
  else if(gaitNumber == 8)
    gait = &pacing;
  current_gait = gaitNumber;

  gait->setIterations(iterationsBetweenMPC, iterationCounter);
  jumping.setIterations(iterationsBetweenMPC, iterationCounter);


  jumping.setIterations(27/2, iterationCounter);

  //printf("[%d] [%d]\n", jumping.get_current_gait_phase(), gait->get_current_gait_phase());
  // check jump trigger
  jump_state.trigger_pressed(jump_state.should_jump(jumping.getCurrentGaitPhase()),
      desired->trigger_pressed);


  // bool too_high = seResult.position[2] > 0.29;
  // check jump action
  if(jump_state.should_jump(jumping.getCurrentGaitPhase())) {
    gait = &jumping;
    recompute_timing(27/2);
    _body_height = _body_height_jumping;
    currently_jumping = true;

  } else {
    recompute_timing(default_iterations_between_mpc);
    currently_jumping = false;
  }

  if(_body_height < 0.02) {
    _body_height = static_cast<float>(user_params->body_height);
  }

  // integrate position setpoint
  Vec3<float> v_des_robot(_x_vel_des, _y_vel_des, 0);
  Vec3<float> v_des_world = 
    omniMode ? v_des_robot : seResult.rBody.transpose() * v_des_robot;
  Vec3<float> v_robot = seResult.vWorld;

  //pretty_print(v_des_world, std::cout, "v des world");

  //Integral-esque pitche and roll compensation
  if(fabs(v_robot[0]) > .2)   //avoid dividing by zero
  {
    rpy_int[1] += dt*(_pitch_des - seResult.rpy[1])/v_robot[0];
  }
  if(fabs(v_robot[1]) > 0.1)
  {
    rpy_int[0] += dt*(_roll_des - seResult.rpy[0])/v_robot[1];
  }

  rpy_int[0] = fminf(fmaxf(rpy_int[0], -.25), .25);
  rpy_int[1] = fminf(fmaxf(rpy_int[1], -.25), .25);
  rpy_comp[1] = v_robot[0] * rpy_int[1];
  rpy_comp[0] = v_robot[1] * rpy_int[0] * (gaitNumber!=8);  //turn off for pronking


  for(int i = 0; i < 4; i++) {
    pFoot[i] = seResult.position +
      seResult.rBody.transpose() * (quadruped->getHipLocation(i) +
          leg_controller->datas[i].p);
    // print all terms in the above equation for debugging
    // std::cout << "Hip location leg " << i << ": " << quadruped->getHipLocation(i).transpose() << "\n";
    // std::cout << "Leg " << i << " foot pos robot frame: " << leg_controller->datas[i].p.transpose() << "\n";
    // std::cout << "Leg " << i << " foot pos world frame: " << pFoot[i].transpose() << "\n";
    
  }

  if(gait != &standing) {
    world_position_desired += dt * Vec3<float>(v_des_world[0], v_des_world[1], 0);
  }

  // some first time initialization
  if(firstRun)
  {
    world_position_desired[0] = seResult.position[0];
    world_position_desired[1] = seResult.position[1];
    world_position_desired[2] = seResult.rpy[2];

    for(int i = 0; i < 4; i++)
    {

      footSwingTrajectories[i].setHeight(0.1);
      footSwingTrajectories[i].setInitialPosition(pFoot[i]);
      footSwingTrajectories[i].setFinalPosition(pFoot[i]);
      pFoot_final[i] = pFoot[i];

    }
    firstRun = false;
  }

  // foot placement
  for(int l = 0; l < 4; l++)
    swingTimes[l] = gait->getCurrentSwingTime(dtMPC, l);

  float side_sign[4] = {-1, 1, -1, 1};
  float interleave_y[4] = {-0.08, 0.08, 0.02, -0.02};
  //float interleave_gain = -0.13;
  float interleave_gain = 0;
  //float v_abs = std::fabs(seResult.vBody[0]);
  float v_abs = std::fabs(v_des_robot[0]);
  for(int i = 0; i < 4; i++)
  {

    if(firstSwing[i]) {
      swingTimeRemaining[i] = swingTimes[i];
    } else {
      swingTimeRemaining[i] -= dt;
    }
    //if(firstSwing[i]) {
    //footSwingTrajectories[i].setHeight(.05);
    footSwingTrajectories[i].setHeight(.1);
    Vec3<float> offset(0, side_sign[i] * .03, 0);

    Vec3<float> pRobotFrame = (quadruped->getHipLocation(i) + offset);

    pRobotFrame[1] += interleave_y[i] * v_abs * interleave_gain;
    float stance_time = gait->getCurrentStanceTime(dtMPC, i);
    Vec3<float> pYawCorrected = 
      coordinateRotation(CoordinateAxis::Z, -_yaw_turn_rate* stance_time / 2) * pRobotFrame;


    Vec3<float> des_vel;
    des_vel[0] = _x_vel_des;
    des_vel[1] = _y_vel_des;
    des_vel[2] = 0.0;

    Vec3<float> Pf = seResult.position + seResult.rBody.transpose() * (pYawCorrected
          + des_vel * swingTimeRemaining[i]);

    //+ seResult.vWorld * swingTimeRemaining[i];

    //float p_rel_max = 0.35f;
    float p_rel_max = 0.3f;

    // Using the estimated velocity is correct
    //Vec3<float> des_vel_world = seResult.rBody.transpose() * des_vel;
    float pfx_rel = seResult.vWorld[0] * (.5 + _parameters->cmpc_bonus_swing) * stance_time +
      .03f*(seResult.vWorld[0]-v_des_world[0]) +
      (0.5f*seResult.position[2]/9.81f) * (seResult.vWorld[1]*_yaw_turn_rate);

    float pfy_rel = seResult.vWorld[1] * .5 * stance_time +
      .03f*(seResult.vWorld[1]-v_des_world[1]) +
      (0.5f*seResult.position[2]/9.81f) * (-seResult.vWorld[0]*_yaw_turn_rate);
    pfx_rel = fminf(fmaxf(pfx_rel, -p_rel_max), p_rel_max);
    pfy_rel = fminf(fmaxf(pfy_rel, -p_rel_max), p_rel_max);
    Pf[0] +=  pfx_rel;
    Pf[1] +=  pfy_rel;
    Pf[2] = -0.003;
    //Pf[2] = 0.0;
    footSwingTrajectories[i].setFinalPosition(Pf);
    pFoot_final[i] = Pf;

  }

  // calc gait
  iterationCounter++;

  // load LCM leg swing gains
  Kp << 700, 0, 0,
     0, 700, 0,
     0, 0, 150;
  Kp_stance = 0*Kp;


  Kd << 7, 0, 0,
     0, 7, 0,
     0, 0, 7;
  Kd_stance = Kd;
  // gait
  Vec4<float> swingStates = gait->getSwingState();
  gait_phase = gait->getPhase();
  int* mpcTable = gait->getMpcTable();
  updateMPCIfNeeded(mpcTable, state_est, omniMode);

  for(int foot = 0; foot < 4; foot++)
  {
    float swingState = swingStates[foot];
    const bool inSwing = swingState > 0.f;
    // WBIC contact handling uses a hard threshold (>0), so expose binary
    // contact flags to avoid fractional-phase transition artifacts.
    contact_state[foot] = inSwing ? 0.f : 1.f;
    if(inSwing) // foot is in swing
    {
      // Swing legs should not receive reaction-force targets.
      Fr_des[foot].setZero();
      float swingPhaseForTraj = swingState;
      if(firstSwing[foot])
      {
        firstSwing[foot] = false;
        footSwingTrajectories[foot].setInitialPosition(pFoot[foot]);
        // Start swing exactly from measured foot pose to avoid
        // discontinuities at stance->swing transitions.
        swingPhaseForTraj = 0.f;
      }

      footSwingTrajectories[foot].computeSwingTrajectoryBezier(swingPhaseForTraj, swingTimes[foot]);


      //      footSwingTrajectories[foot]->updateFF(hw_i->leg_controller->leg_datas[foot].q,
      //                                          hw_i->leg_controller->leg_datas[foot].qd, 0); // velocity dependent friction compensation todo removed
      //hw_i->leg_controller->leg_datas[foot].qd, fsm->main_control_settings.variable[2]);

      Vec3<float> pDesFootWorld = footSwingTrajectories[foot].getPosition();
      Vec3<float> vDesFootWorld = footSwingTrajectories[foot].getVelocity();
      Vec3<float> pDesLeg = seResult.rBody * (pDesFootWorld - seResult.position) 
        - quadruped->getHipLocation(foot);
      Vec3<float> vDesLeg = seResult.rBody * (vDesFootWorld - seResult.vWorld);

      // Update for WBC
      pFoot_des[foot] = pDesFootWorld;
      vFoot_des[foot] = vDesFootWorld;
      aFoot_des[foot] = footSwingTrajectories[foot].getAcceleration();
      
      if(!user_params->use_wbc){
        // Update leg control command regardless of the usage of WBIC
        leg_controller->commands[foot].pDes = pDesLeg;
        leg_controller->commands[foot].vDes = vDesLeg;
        leg_controller->commands[foot].kpCartesian = Kp;
        leg_controller->commands[foot].kdCartesian = Kd;
      }
    }
    else // foot is in stance
    {
      firstSwing[foot] = true;

      // Keep stance commands anchored to measured foot pose for continuity.
      Vec3<float> pDesFootWorld = pFoot[foot];
      Vec3<float> vDesFootWorld = Vec3<float>::Zero();
      Vec3<float> pDesLeg = seResult.rBody * (pDesFootWorld - seResult.position) - quadruped->getHipLocation(foot);
      Vec3<float> vDesLeg = seResult.rBody * (vDesFootWorld - seResult.vWorld);
      //cout << "Foot " << foot << " relative velocity desired: " << vDesLeg.transpose() << "\n";

      // Keep exported desired foot trajectories coherent across stance/swing.
      pFoot_des[foot] = pDesFootWorld;
      vFoot_des[foot] = vDesFootWorld;
      aFoot_des[foot].setZero();

      if(!user_params->use_wbc){
        leg_controller->commands[foot].pDes = pDesLeg;
        leg_controller->commands[foot].vDes = vDesLeg;
        leg_controller->commands[foot].kpCartesian = Kp_stance;
        leg_controller->commands[foot].kdCartesian = Kd_stance;

        leg_controller->commands[foot].forceFeedForward = f_ff[foot];
        leg_controller->commands[foot].kdJoint = Mat3<float>::Identity() * 0.2;

        //      footSwingTrajectories[foot]->updateFF(hw_i->leg_controller->leg_datas[foot].q,
        //                                          hw_i->leg_controller->leg_datas[foot].qd, 0); todo removed
        // hw_i->leg_controller->leg_commands[foot].tau_ff += 0*footSwingController[foot]->getTauFF();
      }else{ // Stance foot damping
        leg_controller->commands[foot].pDes = pDesLeg;
        leg_controller->commands[foot].vDes = vDesLeg;
        leg_controller->commands[foot].kpCartesian = 0.*Kp_stance;
        leg_controller->commands[foot].kdCartesian = Kd_stance;
      }
      //            cout << "Foot " << foot << " force: " << f_ff[foot].transpose() << "\n";
    }
  }

  // se->set_contact_state(se_contactState); todo removed
  // Contact estimate is handled by the estimator; no direct update here.

  // Update For WBC
  pBody_des[0] = world_position_desired[0];
  pBody_des[1] = world_position_desired[1];
  pBody_des[2] = _body_height;

  vBody_des[0] = v_des_world[0];
  vBody_des[1] = v_des_world[1];
  vBody_des[2] = 0.;

  aBody_des.setZero();

  pBody_RPY_des[0] = 0.;
  pBody_RPY_des[1] = 0.; 
  pBody_RPY_des[2] = _yaw_des;

  vBody_Ori_des[0] = 0.;
  vBody_Ori_des[1] = 0.;
  vBody_Ori_des[2] = _yaw_turn_rate;

  // END of WBC Update


}

template<>
void ConvexMPCLocomotion::run(
    const quadruped::StateEstimate<double>& state_est,
    ::LegController<double>* leg_controller,
    ::Quadruped<double>* quadruped,
    const quadruped::RobotControlParameters* control_params,
    quadruped::MIT_UserParameters* user_params,
    const quadruped::DesiredCommand* desired) {
  (void)state_est;
  (void)leg_controller;
  (void)quadruped;
  (void)control_params;
  (void)user_params;
  (void)desired;
  printf("call to old CMPC with double!\n");

}

void ConvexMPCLocomotion::updateMPCIfNeeded(
    int* mpcTable, const quadruped::StateEstimate<float>& state_est, bool omniMode) {
  //iterationsBetweenMPC = 30;
  if((iterationCounter % iterationsBetweenMPC) == 0)
  {
    const auto& seResult = state_est;
    const float* p = seResult.position.data();

    Vec3<float> v_des_robot(_x_vel_des, _y_vel_des,0);
    Vec3<float> v_des_world = omniMode ? v_des_robot : seResult.rBody.transpose() * v_des_robot;
    //float trajInitial[12] = {0,0,0, 0,0,.25, 0,0,0,0,0,0};


    //printf("Position error: %.3f, integral %.3f\n", pxy_err[0], x_comp_integral);

    if(current_gait == 4)
    {
      float trajInitial[12] = {
        _roll_des,
        _pitch_des /*-hw_i->state_estimator->se_ground_pitch*/,
        (float)stand_traj[5]/*+(float)stateCommand->data.stateDes[11]*/,
        (float)stand_traj[0]/*+(float)fsm->main_control_settings.p_des[0]*/,
        (float)stand_traj[1]/*+(float)fsm->main_control_settings.p_des[1]*/,
        (float)_body_height/*fsm->main_control_settings.p_des[2]*/,
        0,0,0,0,0,0};

      for(int i = 0; i < horizonLength; i++)
        for(int j = 0; j < 12; j++)
          trajAll[12*i+j] = trajInitial[j];
    }

    else
    {
      const float max_pos_error = .1;
      float xStart = world_position_desired[0];
      float yStart = world_position_desired[1];

      if(xStart - p[0] > max_pos_error) xStart = p[0] + max_pos_error;
      if(p[0] - xStart > max_pos_error) xStart = p[0] - max_pos_error;

      if(yStart - p[1] > max_pos_error) yStart = p[1] + max_pos_error;
      if(p[1] - yStart > max_pos_error) yStart = p[1] - max_pos_error;

      world_position_desired[0] = xStart;
      world_position_desired[1] = yStart;

      float trajInitial[12] = {(float)rpy_comp[0],  // 0
        (float)rpy_comp[1],    // 1
        _yaw_des,    // 2
        //yawStart,    // 2
        xStart,                                   // 3
        yStart,                                   // 4
        (float)_body_height,      // 5
        0,                                        // 6
        0,                                        // 7
        _yaw_turn_rate,  // 8
        v_des_world[0],                           // 9
        v_des_world[1],                           // 10
        0};                                       // 11

      for(int i = 0; i < horizonLength; i++)
      {
        for(int j = 0; j < 12; j++)
          trajAll[12*i+j] = trajInitial[j];

        if(i == 0) // start at current position  TODO consider not doing this
        {
          //trajAll[3] = hw_i->state_estimator->se_pBody[0];
          //trajAll[4] = hw_i->state_estimator->se_pBody[1];
          trajAll[2] = seResult.rpy[2];
        }
        else
        {
          trajAll[12*i + 3] = trajAll[12 * (i - 1) + 3] + dtMPC * v_des_world[0];
          trajAll[12*i + 4] = trajAll[12 * (i - 1) + 4] + dtMPC * v_des_world[1];
          trajAll[12*i + 2] = trajAll[12 * (i - 1) + 2] + dtMPC * _yaw_turn_rate;
        }
      }
    }
    if(_parameters->cmpc_use_sparse > 0.5) {
      solveSparseMPC(mpcTable, state_est);
    } else {
      DenseSolveInput in{};
      _buildDenseInput(in, mpcTable, state_est);
      if (_async_dense && !_async_error.load(std::memory_order_relaxed)) {
        _postDenseAsync(in);
      } else {
        _solveDenseInto(in, f_ff, Fr_des);
      }
    }
    //printf("TOTAL SOLVE TIME: %.3f\n", solveTimer.getMs());
  }

  // Async mode: apply the freshest published solution every tick. Until the
  // worker's first result lands the forces stay at their previous values;
  // between MPC updates the last solution keeps being applied, exactly as
  // the synchronous path does between solves.
  if (_async_dense && !_async_error.load(std::memory_order_relaxed)) {
    _pollDenseAsync();
    _checkAsyncWatchdog();
  }
}

void ConvexMPCLocomotion::_checkAsyncWatchdog() {
  // Worker-hang watchdog: a worker that died loudly falls back via
  // _async_error; one that hangs silently would leave the forces frozen
  // on a stale solution forever (the driver watchdogs only watch the
  // loop, not the solver). Past this many MPC periods without a fresh
  // solve, degrade to the synchronous path -- the next MPC tick blocks
  // once on the control thread and control continues correctly.
  const float age_ms = denseSolutionAgeMs();
  const float limit_ms =
      std::max(kAsyncMinAgeLimitMs, kAsyncAgeLimitPeriods * dtMPC * 1e3f);
  if (age_ms > limit_ms) {
    _async_error.store(true, std::memory_order_relaxed);
    fprintf(stderr,
            "[Convex MPC] async worker produced no solution for %.0f ms "
            "(limit %.0f ms); falling back to synchronous dense solves\n",
            age_ms, limit_ms);
  }
}

void ConvexMPCLocomotion::_buildDenseInput(
    DenseSolveInput& in, int* mpcTable,
    const quadruped::StateEstimate<float>& state_est) {
  const auto& seResult = state_est;

  //float Q[12] = {0.25, 0.25, 10, 2, 2, 20, 0, 0, 0.3, 0.2, 0.2, 0.2};

  float Q[12] = {0.25, 0.25, 10, 2, 2, 50, 0, 0, 0.3, 0.2, 0.2, 0.1};

  //float Q[12] = {0.25, 0.25, 10, 2, 2, 40, 0, 0, 0.3, 0.2, 0.2, 0.2};
  float alpha = 4e-7; // make setting eventually
  //float alpha = 4e-7; // make setting eventually: DH
  const float* p = seResult.position.data();
  const float* v = seResult.vWorld.data();
  const float* w = seResult.omegaWorld.data();
  const float* q = seResult.orientation.data();

  for(int i = 0; i < 12; i++)
    in.r[i] = pFoot[i%4][i/4]  - seResult.position[i/4];

  //printf("current posistion: %3.f %.3f %.3f\n", p[0], p[1], p[2]);

  if(alpha > 1e-4) {
    std::cout << "Alpha was set too high (" << alpha << ") adjust to 1e-5\n";
    alpha = 1e-5;
  }

  float pz_err = p[2] - _body_height;
  Vec3<float> vxy(seResult.vWorld[0], seResult.vWorld[1], 0);

  dtMPC = dt * iterationsBetweenMPC;
  // The solve consumes the integral accumulated so far; today's increment
  // (which needs dtMPC) applies after the snapshot, preserving the old
  // inline ordering (update_x_drag ran before the integral update).
  const float x_drag_now = x_comp_integral;
  if(vxy[0] > 0.3 || vxy[0] < -0.3) {
    //x_comp_integral += _parameters->cmpc_x_drag * pxy_err[0] * dtMPC / vxy[0];
    x_comp_integral += _parameters->cmpc_x_drag * pz_err * dtMPC / vxy[0];
  }

  //printf("pz err: %.3f, pz int: %.3f\n", pz_err, x_comp_integral);

  for(int i = 0; i < 3; i++) {
    in.p[i] = p[i];
    in.v[i] = v[i];
    in.w[i] = w[i];
  }
  for(int i = 0; i < 4; i++) in.q[i] = q[i];
  in.yaw = seResult.rpy[2];
  for(int i = 0; i < 12; i++) in.weights[i] = Q[i];
  in.alpha = alpha;
  in.x_drag = x_drag_now;
  in.dt_mpc = dtMPC;
  in.rBody = seResult.rBody;
  for(int i = 0; i < horizonLength; i++)
    for(int j = 0; j < 12; j++)
      in.traj[12*i+j] = trajAll[12*i+j];
  for(int i = 0; i < horizonLength; i++)
    for(int j = 0; j < 4; j++)
      in.gait[4*i+j] = mpcTable[4*i+j];
  in.contact_mu = _parameters->contact_mu;
  in.mass = _dense_mass;
  in.inertia_diag[0] = _dense_inertia[0];
  in.inertia_diag[1] = _dense_inertia[1];
  in.inertia_diag[2] = _dense_inertia[2];
  in.generation = _async_generation.load(std::memory_order_relaxed);
  in.use_jcqp = _parameters->use_jcqp;
  in.jcqp_max_iter = _parameters->jcqp_max_iter;
  in.jcqp_rho = _parameters->jcqp_rho;
  in.jcqp_sigma = _parameters->jcqp_sigma;
  in.jcqp_alpha = _parameters->jcqp_alpha;
  in.jcqp_terminate = _parameters->jcqp_terminate;
}

void ConvexMPCLocomotion::_solveDenseInto(const DenseSolveInput& in,
                                          Vec3<float> f_out[4],
                                          Vec3<float> fr_out[4]) {
  const auto solve_start = std::chrono::steady_clock::now();

  setup_problem(in.dt_mpc,horizonLength,in.contact_mu,650);
  update_x_drag(in.x_drag);
  update_solver_settings(in.jcqp_max_iter, in.jcqp_rho,
      in.jcqp_sigma, in.jcqp_alpha, in.jcqp_terminate, in.use_jcqp);
  //t1.stopPrint("Setup MPC");

  //cout << "dtMPC: " << dtMPC << "\n";
  update_problem_data_floats(in.p,in.v,in.q,in.w,in.r,in.yaw,in.weights,
                             in.traj,in.alpha,in.gait,in.mass,
                             in.inertia_diag);
  //t2.stopPrint("Run MPC");
  //printf("MPC Solve time %f ms\n", t2.getMs());

  for(int leg = 0; leg < 4; leg++)
  {
    Vec3<float> f;
    for(int axis = 0; axis < 3; axis++)
      f[axis] = get_solution(leg*3 + axis);

    //printf("[%d] %7.3f %7.3f %7.3f\n", leg, f[0], f[1], f[2]);

    f_out[leg] = -in.rBody * f;
    // Update for WBC
    fr_out[leg] = f;
  }

  _diag_solve_ms.store(
      std::chrono::duration<float, std::milli>(
          std::chrono::steady_clock::now() - solve_start).count(),
      std::memory_order_relaxed);
  _diag_solution_stamp_us.store(steadyClockUs(),
                                std::memory_order_relaxed);
}

void ConvexMPCLocomotion::_postDenseAsync(const DenseSolveInput& in) {
  // The worker is created in the constructor (async mode only); here we
  // only stage the problem and kick.
  {
    std::lock_guard<std::mutex> lock(_async_in_mtx);
    // Drop-stale: if the worker is still busy, the newest problem wins.
    _async_in = in;
    _async_input_ready = true;
  }
  _async_kick.notify_one();
}

void ConvexMPCLocomotion::_pollDenseAsync() {
  // Lock-free fast path: the release-stored published seq pairs with the
  // acquire load here, so a miss guarantees the forces are visible under
  // the mutex below.
  if (_async_published_seq.load(std::memory_order_acquire) ==
      _async_consumed_seq)
    return;
  std::lock_guard<std::mutex> lock(_async_out_mtx);
  if (_async_out.seq == _async_consumed_seq) return;
  for (int leg = 0; leg < 4; ++leg) {
    f_ff[leg] = _async_out.f_ff[leg];
    Fr_des[leg] = _async_out.fr_des[leg];
  }
  _async_consumed_seq = _async_out.seq;
}

void ConvexMPCLocomotion::_asyncWorkerMain() {
  // Demote the inherited FIFO-98/control-cpuset scheduling (see
  // core/ThreadScheduling.hh): co-resident with the loop, this thread's
  // multi-ms solve would stall the 500 Hz tick -- the exact stall the
  // async split was built to remove. No manager pointer here: the result
  // is intentionally unused.
  quadruped::unpinCurrentThreadToAllCpus();
  quadruped::setCurrentThreadNormalScheduler();

  DenseSolveInput local{};
  while (_async_run.load(std::memory_order_relaxed)) {
    std::unique_lock<std::mutex> lock(_async_in_mtx);
    _async_kick.wait(lock, [this] {
      return _async_input_ready ||
             !_async_run.load(std::memory_order_relaxed);
    });
    if (!_async_run.load(std::memory_order_relaxed)) break;
    local = _async_in;
    _async_input_ready = false;
    lock.unlock();

    // Discard problems staged before a re-activation (initialize()
    // bumped the generation): their episode is over, and applying the
    // solution would violate the zeroed-forces startup contract.
    if (local.generation !=
        _async_generation.load(std::memory_order_relaxed)) {
      continue;
    }

    try {
      Vec3<float> f[4], fr[4];
      _solveDenseInto(local, f, fr);
      std::lock_guard<std::mutex> out(_async_out_mtx);
      for (int leg = 0; leg < 4; ++leg) {
        _async_out.f_ff[leg] = f[leg];
        _async_out.fr_des[leg] = fr[leg];
      }
      ++_async_out.seq;
      _async_published_seq.store(_async_out.seq,
                                 std::memory_order_release);
    } catch (...) {
      // An exception escaping a std::thread calls std::terminate; degrade
      // to the synchronous path instead (loud in the log, control
      // continues on the control thread from the next MPC tick on).
      fprintf(stderr,
              "[Convex MPC] async worker exception; falling back to "
              "synchronous dense solves\n");
      _async_error.store(true);
      return;
    }
  }
}

float ConvexMPCLocomotion::denseSolutionAgeMs() const {
  const int64_t stamp =
      _diag_solution_stamp_us.load(std::memory_order_relaxed);
  // -1 = "no solution yet" (startup); a fresh stamp reports its real age.
  if (stamp == 0) return -1.f;
  return static_cast<float>(double(steadyClockUs() - stamp) * 1e-3);
}

void ConvexMPCLocomotion::solveSparseMPC(
    int* mpcTable, const quadruped::StateEstimate<float>& state_est) {
  // X0, contact trajectory, state trajectory, feet, get result!
  const auto& seResult = state_est;

  std::vector<ContactState> contactStates;
  for(int i = 0; i < horizonLength; i++) {
    contactStates.emplace_back(mpcTable[i*4 + 0], mpcTable[i*4 + 1], mpcTable[i*4 + 2], mpcTable[i*4 + 3]);
  }

  for(int i = 0; i < horizonLength; i++) {
    for(u32 j = 0; j < 12; j++) {
      _sparseTrajectory[i][j] = trajAll[i*12 + j];
    }
  }

  Vec12<float> feet;
  for(u32 foot = 0; foot < 4; foot++) {
    for(u32 axis = 0; axis < 3; axis++) {
      feet[foot*3 + axis] = pFoot[foot][axis] - seResult.position[axis];
    }
  }

  _sparseCMPC.setX0(seResult.position, seResult.vWorld, seResult.orientation, seResult.omegaWorld);
  _sparseCMPC.setContactTrajectory(contactStates.data(), contactStates.size());
  _sparseCMPC.setStateTrajectory(_sparseTrajectory);
  _sparseCMPC.setFeet(feet);
  _sparseCMPC.run();

  Vec12<float> resultForce = _sparseCMPC.getResult();

  for(u32 foot = 0; foot < 4; foot++) {
    Vec3<float> force(resultForce[foot*3], resultForce[foot*3 + 1], resultForce[foot*3 + 2]);
    //printf("[%d] %7.3f %7.3f %7.3f\n", foot, force[0], force[1], force[2]);
    f_ff[foot] = -seResult.rBody * force;
    Fr_des[foot] = force;
  }
}

void ConvexMPCLocomotion::initSparseMPC() {
  Mat3<double> baseInertia;
  baseInertia << 0.07, 0, 0,
              0, 0.26, 0,
              0, 0, 0.242;
  double mass = 9;
  double maxForce = 120;

  std::vector<double> dtTraj;
  for(int i = 0; i < horizonLength; i++) {
    dtTraj.push_back(dtMPC);
  }

  Vec12<double> weights;
  weights << 0.25, 0.25, 10, 2, 2, 20, 0, 0, 0.3, 0.2, 0.2, 0.2;
  //weights << 0,0,0,1,1,10,0,0,0,0.2,0.2,0;

  _sparseCMPC.setRobotParameters(baseInertia, mass, maxForce);
  _sparseCMPC.setFriction(0.4);
  _sparseCMPC.setWeights(weights, 4e-5);
  _sparseCMPC.setDtTrajectory(dtTraj);

  _sparseTrajectory.resize(horizonLength);
}
