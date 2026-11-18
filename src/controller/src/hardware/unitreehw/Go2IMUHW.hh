/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef GO2IMUHW_HH
#define GO2IMUHW_HH

#include "hardware/IMUHW.hh"

class MdlUnitreeDriver;

/** \brief IMUHW over the Go2 LowState DDS stream.
 *
 * The Go2 IMU already matches the IMUHW contract: quaternion (w,x,y,z)
 * body->world, body-frame gyro in rad/s, body-frame proper (gravity
 * inclusive) acceleration in m/s^2. The driver performs the copy and
 * timestamping; this class is the thin Hardware wrapper.
 */
class Go2IMUHW : public IMUHW {
 public:
  explicit Go2IMUHW( MdlUnitreeDriver* driver );
  ~Go2IMUHW() override = default;

  bool getLastReading( unsigned int ind, imudata_t& data ) override;
  status_t getStatus( unsigned int ind ) override;

  unsigned int max_index( void ) override { return 1; }

 private:
  MdlUnitreeDriver* _driver = nullptr;
};

#endif  // GO2IMUHW_HH
