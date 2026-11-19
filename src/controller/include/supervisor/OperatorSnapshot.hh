/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef OPERATOR_SNAPSHOT_HH
#define OPERATOR_SNAPSHOT_HH

#include <cstddef>
#include <cstdint>
#include <string>

namespace quadruped {

/** \brief Wire layout of the single operator snapshot.
 *
 * The simulator-side replay feeder (evaluation/hardware/operator_snapshot.py)
 * writes this fixed-layout record into a POSIX shared-memory object under
 * /dev/shm; the controller maps it read-only.  It is a *single latest
 * sample*, never a queue: the C++ adapter detects a newly received sample
 * from `session`/`sequence`, so repeating the same record at control rate
 * cannot extend input validity.
 *
 * The seqlock is a plain 64-bit counter written by the feeder:
 *   - odd  : a write is in progress, the record is not readable;
 *   - even : stable; the reader copies the record and re-reads `seq`.
 * The Python writer and the C++ reader only share this local-memory object;
 * there is no socket, network interface or device access in this transport.
 *
 * Field offsets are asserted below and mirrored by
 * evaluation/hardware/operator_snapshot.py.  Change both together.
 */
struct OperatorSnapshotWire {
  std::uint64_t seq;      // seqlock counter (writer owned)
  std::uint32_t magic;    // kOperatorSnapshotMagic
  std::uint16_t version;  // kOperatorSnapshotVersion
  std::uint16_t flags;    // kSnapshotFlag* bits
  std::uint64_t session;  // decoder source session
  std::uint64_t sequence; // decoder sample sequence (strictly increasing)
  double t;               // decoder monotonic source time (seconds)
  float lx;               // left stick x, [-1, 1]
  float ly;               // left stick y, [-1, 1], up positive
  float rx;               // right stick x, [-1, 1]
  float ry;               // right stick y, [-1, 1], up positive
  float l2;               // left trigger, [0, 1]
  float r2;               // right trigger, [0, 1]
  std::uint16_t buttons;  // Unitree wireless-remote button bits
  std::uint16_t reserved0;
  std::uint32_t reserved1;
  std::uint64_t reserved2;
};

constexpr std::uint32_t kOperatorSnapshotMagic = 0x4f505331u;  // "OPS1"
constexpr std::uint16_t kOperatorSnapshotVersion = 1u;
constexpr std::uint16_t kSnapshotPresent = 1u << 0;
constexpr std::uint16_t kSnapshotReaderAlive = 1u << 1;
constexpr std::uint16_t kSnapshotStateFresh = 1u << 2;
constexpr std::uint16_t kSnapshotValidMask =
    kSnapshotPresent | kSnapshotReaderAlive | kSnapshotStateFresh;

static_assert(sizeof(OperatorSnapshotWire) == 80,
              "operator snapshot wire layout changed");
static_assert(offsetof(OperatorSnapshotWire, seq) == 0, "layout");
static_assert(offsetof(OperatorSnapshotWire, magic) == 8, "layout");
static_assert(offsetof(OperatorSnapshotWire, version) == 12, "layout");
static_assert(offsetof(OperatorSnapshotWire, flags) == 14, "layout");
static_assert(offsetof(OperatorSnapshotWire, session) == 16, "layout");
static_assert(offsetof(OperatorSnapshotWire, sequence) == 24, "layout");
static_assert(offsetof(OperatorSnapshotWire, t) == 32, "layout");
static_assert(offsetof(OperatorSnapshotWire, lx) == 40, "layout");
static_assert(offsetof(OperatorSnapshotWire, ly) == 44, "layout");
static_assert(offsetof(OperatorSnapshotWire, rx) == 48, "layout");
static_assert(offsetof(OperatorSnapshotWire, ry) == 52, "layout");
static_assert(offsetof(OperatorSnapshotWire, l2) == 56, "layout");
static_assert(offsetof(OperatorSnapshotWire, r2) == 60, "layout");
static_assert(offsetof(OperatorSnapshotWire, buttons) == 64, "layout");

/** \brief One consistent snapshot read. */
struct OperatorSnapshotRead {
  bool readable = false;  // seqlock consistent and header valid
  bool valid = false;     // readable, all liveness flags set, levels sane
  bool present = false;
  bool reader_alive = false;
  bool state_fresh = false;
  std::uint64_t session = 0;
  std::uint64_t sequence = 0;
  double t = 0.0;
  float lx = 0.0f;
  float ly = 0.0f;
  float rx = 0.0f;
  float ry = 0.0f;
  float l2 = 0.0f;
  float r2 = 0.0f;
  std::uint16_t buttons = 0;
};

/** \brief Read-only mapping of the operator snapshot.
 *
 * `attach()` only opens an existing object (the feeder owns creation); the
 * controller never creates, writes or unlinks it.  A missing, short or
 * malformed object reads as "no snapshot" and the arbiter fails closed.
 */
class OperatorSnapshotReader {
 public:
  OperatorSnapshotReader() = default;
  ~OperatorSnapshotReader();

  OperatorSnapshotReader(const OperatorSnapshotReader&) = delete;
  OperatorSnapshotReader& operator=(const OperatorSnapshotReader&) = delete;

  /** \brief Map `name` (the part after /dev/shm/). False on error. */
  bool attach(const std::string& name, std::string* error);

  /** \brief Read one consistent record.
   * \return true when a record was copied; out.readable distinguishes a
   *         malformed record from a torn (writer-in-progress) read.
   */
  bool read(OperatorSnapshotRead& out);

  bool attached() const { return _map != nullptr; }
  void close();

  std::uint64_t tornReads() const { return _torn_reads; }
  std::uint64_t reads() const { return _reads; }

 private:
  void* _map = nullptr;
  std::size_t _size = 0;
  std::uint64_t _torn_reads = 0;
  std::uint64_t _reads = 0;
};

/** \brief True when `name` is a plain POSIX shm object name.
 *
 * The transport is deliberately restricted to a single local name: no path
 * separators, no leading slash, no traversal.  The name is prefixed with '/'
 * for shm_open(), which resolves it as /dev/shm/<name> in the container.
 */
bool isValidOperatorSnapshotName(const std::string& name);

}  // namespace quadruped

#endif  // OPERATOR_SNAPSHOT_HH
