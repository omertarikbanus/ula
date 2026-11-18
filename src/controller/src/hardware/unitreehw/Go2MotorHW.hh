/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef GO2MOTORHW_HH
#define GO2MOTORHW_HH

#include "hardware/MotorHW.hh"

class MdlUnitreeDriver;

/** \brief MotorHW over the Go2 LowCmd/LowState DDS stream.
 *
 * Thin forwarder to MdlUnitreeDriver (the CANMotorHW pattern with the
 * bounds checks done correctly). Axis = leg * 3 + joint, legs FR, FL, RR,
 * RL; the Unitree motor index is the identity map, and sign/offset/limit
 * handling lives in UnitreeJointMap.hh, applied by the driver.
 */
class Go2MotorHW : public MotorHW {
 public:
  explicit Go2MotorHW( MdlUnitreeDriver* driver );
  ~Go2MotorHW() override = default;

  void enable( unsigned int ind ) override;
  void disable( unsigned int ind ) override;
  bool isenabled( unsigned int ind ) override;

  void setCommand( unsigned int ind, cmd_t& cmd ) override;
  void getCommand( unsigned int ind, cmd_t& cmd ) override;
  void getState( unsigned int ind, state_t& state ) override;

  void calibrate( unsigned int ind, double absAngle ) override;
  bool isCalibrated( unsigned int ind ) override;
  status_t getStatus( unsigned int ind ) override;

  // At most one user per joint axis.
  unsigned int max_users( unsigned int index = 0 ) override {
    (void)index;
    return 1;
  }

  // 12 motors, 3 for each of the 4 legs.
  unsigned int max_index( void ) override { return 12; }

 private:
  MdlUnitreeDriver* _driver = nullptr;
};

#endif  // GO2MOTORHW_HH
