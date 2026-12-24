#include "rtcore/ModuleManager.hh"
#include "SimMotorHW.hh"
#include "MdlSimDriver.hh"

SimMotorHW::SimMotorHW( MdlSimDriver *d ) {
  _simdriver = d;
}

void SimMotorHW::enable(unsigned int ind) {
  if (ind > max_index()) return;

  _simdriver->setJointEnabled( ind, true );
}

void SimMotorHW::disable(unsigned int ind){
  if (ind > max_index()) return;

  _simdriver->setJointEnabled( ind, false );
}

bool SimMotorHW::isenabled(unsigned int ind) { 
  if (ind > max_index()) return false;
  return _simdriver->getJointEnabled( ind );
}

void SimMotorHW::setCommand( unsigned int ind, cmd_t &cmd ){
  if (ind > max_index()) return;

  _simdriver->setJointCommand( ind, cmd );
}

void SimMotorHW::getCommand( unsigned int ind, cmd_t &cmd ) {
  if (ind > max_index()) cmd =_cmd_zero;

  _simdriver->getJointCommand( ind, cmd );
}

void SimMotorHW::getState( unsigned int ind, state_t &state ) {
  if (ind > max_index()) state = _state_zero;

  _simdriver->getJointState( ind, state );
}
