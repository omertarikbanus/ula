/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#include "supervisor/OperatorSnapshot.hh"

#include <cerrno>
#include <cmath>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace quadruped {

namespace {

bool levelsSane(const OperatorSnapshotWire& w) {
  if (!std::isfinite(w.t) || !std::isfinite(w.lx) || !std::isfinite(w.ly) ||
      !std::isfinite(w.rx) || !std::isfinite(w.ry) || !std::isfinite(w.l2) ||
      !std::isfinite(w.r2)) {
    return false;
  }
  const float sticks[] = {w.lx, w.ly, w.rx, w.ry};
  for (float v : sticks) {
    if (v < -1.0f || v > 1.0f) return false;
  }
  return w.l2 >= 0.0f && w.l2 <= 1.0f && w.r2 >= 0.0f && w.r2 <= 1.0f;
}

}  // namespace

bool isValidOperatorSnapshotName(const std::string& name) {
  if (name.empty() || name.size() > 200 || name[0] == '/') return false;
  for (char c : name) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
    if (!ok) return false;
  }
  return true;
}

OperatorSnapshotReader::~OperatorSnapshotReader() { close(); }

bool OperatorSnapshotReader::attach(const std::string& name,
                                    std::string* error) {
  close();
  if (!isValidOperatorSnapshotName(name)) {
    if (error) *error = "invalid operator snapshot name '" + name + "'";
    return false;
  }
  const std::string path = "/" + name;
  const int fd = ::shm_open(path.c_str(), O_RDONLY, 0);
  if (fd < 0) {
    if (error) {
      *error = "shm_open(" + path + "): " + std::strerror(errno);
    }
    return false;
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    if (error) *error = "fstat(" + path + "): " + std::strerror(errno);
    ::close(fd);
    return false;
  }
  if (static_cast<std::size_t>(st.st_size) < sizeof(OperatorSnapshotWire)) {
    if (error) {
      *error = "operator snapshot " + path + " is " +
               std::to_string(st.st_size) + " bytes, need " +
               std::to_string(sizeof(OperatorSnapshotWire));
    }
    ::close(fd);
    return false;
  }

  void* map = ::mmap(nullptr, sizeof(OperatorSnapshotWire), PROT_READ,
                     MAP_SHARED, fd, 0);
  ::close(fd);  // the mapping keeps the object alive
  if (map == MAP_FAILED) {
    if (error) *error = "mmap(" + path + "): " + std::strerror(errno);
    return false;
  }
  _map = map;
  _size = sizeof(OperatorSnapshotWire);
  return true;
}

bool OperatorSnapshotReader::read(OperatorSnapshotRead& out) {
  out = OperatorSnapshotRead{};
  if (!_map) return false;

  const auto* w = static_cast<const OperatorSnapshotWire*>(_map);
  ++_reads;

  for (int attempt = 0; attempt < 2; ++attempt) {
    const std::uint64_t s1 = __atomic_load_n(&w->seq, __ATOMIC_ACQUIRE);
    if (s1 & 1u) {
      ++_torn_reads;
      continue;
    }

    OperatorSnapshotWire copy;
    std::memcpy(&copy, w, sizeof(copy));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const std::uint64_t s2 = __atomic_load_n(&w->seq, __ATOMIC_ACQUIRE);
    if (s1 != s2 || (s2 & 1u)) {
      ++_torn_reads;
      continue;
    }

    out.readable = copy.magic == kOperatorSnapshotMagic &&
                   copy.version == kOperatorSnapshotVersion;
    if (!out.readable) return true;

    out.present = (copy.flags & kSnapshotPresent) != 0;
    out.reader_alive = (copy.flags & kSnapshotReaderAlive) != 0;
    out.state_fresh = (copy.flags & kSnapshotStateFresh) != 0;
    out.session = copy.session;
    out.sequence = copy.sequence;
    out.t = copy.t;
    out.lx = copy.lx;
    out.ly = copy.ly;
    out.rx = copy.rx;
    out.ry = copy.ry;
    out.l2 = copy.l2;
    out.r2 = copy.r2;
    out.buttons = copy.buttons;
    // A record can be structurally readable and still unusable (writer
    // disconnect, dead reader, stale levels, malformed level values).  The
    // caller still sees its sequence, so an explicit invalid frame is not
    // mistaken for a missing one.
    out.valid = (copy.flags & kSnapshotValidMask) == kSnapshotValidMask &&
                levelsSane(copy);
    return true;
  }
  return false;
}

void OperatorSnapshotReader::close() {
  if (_map) {
    ::munmap(_map, _size);
    _map = nullptr;
    _size = 0;
  }
}

}  // namespace quadruped
