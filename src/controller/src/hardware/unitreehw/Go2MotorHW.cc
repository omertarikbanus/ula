/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#include "Go2MotorHW.hh"

#include "MdlUnitreeDriver.hh"

Go2MotorHW::Go2MotorHW( MdlUnitreeDriver* driver ) : _driver( driver ) {}

void Go2MotorHW::enable( unsigned int ind ) {
  if ( ind >= max_index() || _driver == nullptr ) return;
  _driver->setAxisEnabled( ind, true );
}

void Go2MotorHW::disable( unsigned int ind ) {
  if ( ind >= max_index() || _driver == nullptr ) return;
  _driver->setAxisEnabled( ind, false );
}

bool Go2MotorHW::isenabled( unsigned int ind ) {
  if ( ind >= max_index() || _driver == nullptr ) return false;
  return _driver->axisEnabled( ind );
}

void Go2MotorHW::setCommand( unsigned int ind, cmd_t& cmd ) {
  if ( ind >= max_index() || _driver == nullptr ) return;
  _driver->setJointCommand( ind, cmd );
}

void Go2MotorHW::getCommand( unsigned int ind, cmd_t& cmd ) {
  if ( ind >= max_index() || _driver == nullptr ) return;
  _driver->getJointCommand( ind, cmd );
}

void Go2MotorHW::getState( unsigned int ind, state_t& state ) {
  if ( ind >= max_index() || _driver == nullptr ) return;
  _driver->getJointState( ind, state );
}

void Go2MotorHW::calibrate( unsigned int ind, double absAngle ) {
  if ( ind >= max_index() || _driver == nullptr ) return;
  _driver->calibrateAxis( ind, absAngle );
}

bool Go2MotorHW::isCalibrated( unsigned int ind ) {
  (void)ind;
  // Go2 motors report calibrated absolute joint angles; per-axis offsets
  // default to zero and are adjusted only through calibration_params.toml.
  return true;
}

MotorHW::status_t Go2MotorHW::getStatus( unsigned int ind ) {
  if ( ind >= max_index() || _driver == nullptr ) return STATUS_ERROR;
  return _driver->axisStatus( ind );
}
