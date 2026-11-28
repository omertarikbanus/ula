/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

/** \file MdlRLPolicyTorch.cc
 *
 * LibTorch inference backend for MdlRLPolicy. Built as the separate
 * rlpolicy_torch library and linked into the go2 executables only, so the
 * torch dependency never leaks into the simulation/robot binaries. Registers itself with MdlRLPolicy via the backend factory at
 * static-initialization time (the unconditional link guarantees the registrar
 * runs).
 */

#include <memory>
#include <string>

#include <torch/script.h>

#include <ATen/Parallel.h>

#include "modules/MdlRLPolicy.hh"

namespace quadruped {
namespace {

class TorchPolicyBackend : public RLPolicyBackend {
 public:
  explicit TorchPolicyBackend( torch::jit::Module module )
      : _module( std::move( module ) ) {}

  bool forward( const float* obs, std::size_t obs_dim, float* action,
                std::size_t action_dim ) override {
    try {
      torch::Tensor input =
          torch::from_blob( const_cast<float*>( obs ),
                            {static_cast<int64_t>( obs_dim ) },
                            torch::kFloat )
              .clone();  // clone: from_blob does not own the memory
      torch::Tensor output = _module.forward( {input} ).toTensor();
      if ( output.numel() != static_cast<int64_t>( action_dim ) ) return false;
      // CPU contiguous float tensor: safe to copy out directly.
      const float* data = output.data_ptr<float>();
      for ( std::size_t i = 0; i < action_dim; ++i ) action[i] = data[i];
      return true;
    } catch ( const c10::Error& ) {
      return false;
    }
  }

 private:
  torch::jit::Module _module;
};

std::unique_ptr<RLPolicyBackend> makeTorchBackend( const std::string& path ) {
  // Pin torch's thread pools to one thread BEFORE any forward: the pools
  // are created lazily on first use and inherit the creating thread's
  // scheduler policy and CPU affinity. Without this, the warmup forward
  // (run from the FIFO-98 control thread) spawns intra-op workers that
  // stay resident at RT priority on the control CPUs, and every 50 Hz
  // inference competes with the 500 Hz loop. A single-threaded pool also
  // avoids oversubscription on the robot's small CPU count.
  // set_num_interop_threads throws if torch already ran parallel work --
  // tolerate that (we are first in practice) and keep going.
  try { at::set_num_interop_threads( 1 ); } catch ( const c10::Error& ) {}
  at::set_num_threads( 1 );
  try {
    torch::jit::Module module = torch::jit::load( path );
    module.eval();
    return std::make_unique<TorchPolicyBackend>( std::move( module ) );
  } catch ( const c10::Error& ) {
    return nullptr;
  }
}

// Linking rlpolicy_torch unconditionally into the go2 executables guarantees this registrar
// runs before main(); nothing else references these symbols.
struct TorchBackendRegistrar {
  TorchBackendRegistrar() {
    registerRLPolicyBackendFactory( &makeTorchBackend );
  }
};

const TorchBackendRegistrar k_registrar;

}  // namespace
}  // namespace quadruped
