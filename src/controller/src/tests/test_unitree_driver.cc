/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// The Go2 driver drops a LowState frame with a number that is not finite as a
// whole. Runs without DDS: the test calls the driver's receive function.

#include <cmath>
#include <cstdio>

#include "MdlUnitreeDriver.hh"

using unitree_go::msg::dds_::LowState_;

struct UnitreeDriverTest {
  MdlUnitreeDriver driver;

  // True if the driver took the frame. All its joints are at `angle`.
  bool receive( const LowState_& frame, float angle ) {
    driver.lowStateHandler_( &frame );
    IMUHW::imudata_t imu;
    MotorHW::state_t joint;
    driver.getIMUData( imu );
    driver.getJointState( 0, joint );
    return joint.pos == angle && imu.q.v[0] == 1;
  }
};

int main() {
  UnitreeDriverTest robot;
  int failures = 0;
  const auto check = [&failures]( bool ok, const char* what ) {
    printf( "%s %s\n", ok ? "ok  " : "FAIL", what );
    failures += !ok;
  };
  const auto frame = []( float angle ) {
    LowState_ state{};
    for ( auto& motor : state.motor_state() ) motor.q( angle );
    state.imu_state().quaternion()[0] = 1;
    return state;
  };

  check( robot.receive( frame( 1 ), 1 ), "driver: takes a good frame" );
  LowState_ bad[6];
  for ( LowState_& state : bad ) state = frame( 2 );
  bad[0].motor_state()[11].q( NAN );
  bad[1].motor_state()[4].dq( INFINITY );
  bad[2].motor_state()[7].tau_est( NAN );
  bad[3].imu_state().quaternion()[3] = NAN;
  bad[4].imu_state().gyroscope()[2] = NAN;
  bad[5].imu_state().accelerometer()[1] = -INFINITY;
  bool taken = false;
  for ( const LowState_& state : bad ) taken = robot.receive( state, 2 ) || taken;
  check( !taken && robot.receive( bad[0], 1 ),
         "driver: a frame with a number that is not finite changes nothing" );
  LowState_ unused = frame( 3 );
  unused.motor_state()[12].q( NAN );  // the Go2 has motors 0 to 11
  check( robot.receive( unused, 3 ), "driver: ignores the unused motor slots" );
  return failures == 0 ? 0 : 1;
}
