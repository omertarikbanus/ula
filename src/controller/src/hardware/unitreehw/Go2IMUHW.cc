/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "Go2IMUHW.hh"

#include "MdlUnitreeDriver.hh"

Go2IMUHW::Go2IMUHW( MdlUnitreeDriver* driver ) : _driver( driver ) {}

bool Go2IMUHW::getLastReading( unsigned int ind, imudata_t& data ) {
  if ( ind >= max_index() || _driver == nullptr ) return false;
  return _driver->getIMUData( data );
}

IMUHW::status_t Go2IMUHW::getStatus( unsigned int ind ) {
  if ( ind >= max_index() ) return STATUS_ERROR;
  return ( _driver != nullptr && _driver->imuFresh() ) ? STATUS_READY
                                                       : STATUS_STARTUP;
}
