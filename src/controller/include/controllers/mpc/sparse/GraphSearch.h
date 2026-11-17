#ifndef CHEETAH_SOFTWARE_GRAPHSEARCH_H
#define CHEETAH_SOFTWARE_GRAPHSEARCH_H

#include <vector>
#include "types/cppTypes.h"


struct ContactState {
  bool contact[4]{};

  ContactState(bool _fr, bool _fl, bool _rr, bool _rl) {
    contact[0] = _fr;
    contact[1] = _fl;
    contact[2] = _rr;
    contact[3] = _rl;
  }

  ContactState() = default;

  bool& fr() { return contact[0]; }
  bool& fl() { return contact[1]; }
  bool& rr() { return contact[2]; }
  bool& rl() { return contact[3]; }

  const bool& fr() const { return contact[0]; }
  const bool& fl() const { return contact[1]; }
  const bool& rr() const { return contact[2]; }
  const bool& rl() const { return contact[3]; }
};

struct DefaultGaits {
  std::vector<ContactState> trotting, standing;
};

struct InputTrajectoryState {
  Vec2<float> p;
  Vec2<float> v;
  float theta;
};


struct FootplanFootState {
  Vec2<float> p;
  bool contact;
  float stateTime;
};

struct FootplanState {
  float t;
  Vec2<float> pBase;
  FootplanFootState feet[4];
};

struct FootplanStats {
  u64 nodesVisited;
  u64 maxMemory;

  FootplanStats() {
    reset();
  }

  void reset() {
    nodesVisited = 0;
    maxMemory = 0;
  }
};

struct FootplanGoal {
  Vec2<float> goalPos;
};

using FootplanStateCost = float (*)(FootplanState&, FootplanGoal&);
using FootplanTransitionCost = float (*)(FootplanState&, FootplanState&, FootplanGoal&);

namespace FootplanCosts {
  float distanceToGoal(FootplanState& state, FootplanGoal& goal);
}

//  cheetah._bodyLength = 0.19 * 2;
//  cheetah._bodyWidth = 0.049 * 2;

class FootstepPlanner {
public:
  FootstepPlanner(bool verbose);
  void reset();
  void buildInputTrajectory(float duration, float dt, InputTrajectoryState x0, float omega);
  void planFixedEvenGait(std::vector<ContactState>& gait, float gait_period);
  std::vector<InputTrajectoryState>& getInitialTrajectory() {
    return _inputTrajectory;
  }

  void addCost(FootplanStateCost cost) {
    _stateCosts.push_back(cost);
  }

  void addCost(FootplanTransitionCost cost) {
    _transitionCosts.push_back(cost);
  }

  FootplanGoal& getGoal() {
    return _goal;
  }

  DefaultGaits defaults;
private:
  bool _verbose;
  FootplanStats _stats;
  FootplanGoal _goal;

  std::vector<FootplanStateCost> _stateCosts;
  std::vector<FootplanTransitionCost> _transitionCosts;
  std::vector<InputTrajectoryState> _inputTrajectory;
};


#endif //CHEETAH_SOFTWARE_GRAPHSEARCH_H
