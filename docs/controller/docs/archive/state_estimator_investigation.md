> **ARCHIVED — 2026-08-25.** Historical: a resolved 2026-01 investigation on robot demir_1 (root cause was a simulated joint-polarity mismatch). Current work is on go2.
> Kept for provenance. Not current guidance; see `docs/RL_ONLY_BASELINE_PLAN.md` and `docs/OPEN_ITEMS.md`.

# State Estimator Investigation Report

**Date:** January 2026  
**Robot:** demir_1  
**Issue:** State estimator producing garbage position values causing robot instability in BalanceStand

---

## Root Cause: Simulated Joint Polarity Mismatch (Left Abduction)

**CRITICAL FINDING:** `MdlSimDriver` flips the sign of the left abduction joints
(indices 3 and 9). MuJoCo/URDF already match controller conventions, so this
extra flip corrupts left-leg kinematics and drives the KF drift.

**Evidence:**
- In BalanceStand logs, `MdlSimDriver_qpos` vs `MdlWBIC_wbc_jpos` shows sign
  inversion only on joints 3 and 9.
- Forward kinematics from raw MuJoCo joint angles matches foot positions; applying
  the left-abduction flip introduces ~0.17–0.23 m Y error on left feet.

**SOLUTION:** 
Set simulation joint polarity to +1 for all joints in `MdlSimDriver` so the
controller/estimator see the same joint signs as MuJoCo.

---

## Root Causes Identified (UPDATED)

1. **Sim joint polarity mismatch** (left abduction joints 3 & 9) → wrong left-leg FK → KF drift ✅ FIXED
2. **Contact phase thresholds** - z_touchdown=0.18m assumed, but demir_1 foot is at z≈0.35-0.45m when standing ✅ FIXED
3. **Parameter sources** - QuadrupedKinematics vs URDF checked and aligned; not the drift source

---

## Checks Performed

### 1. Robot Model Parameters

#### MuJoCo Model (robot.xml)
| Parameter | Value | Notes |
|-----------|-------|-------|
| Abad positions | x=±0.223895, y=±0.0655252 | Hip attachment to body |
| Hip offset | y=±0.025 | From abad to hip joint |
| Knee offset | y=±0.07885, z=-0.27 | Thigh length = 0.27m |
| Foot offset | z=-0.288398 | Calf length = 0.288398m |
| Standing height | ~0.35-0.45m | Thigh + calf projection |

#### URDF Model (demir_1.urdf)
| Parameter | Value | Source |
|-----------|-------|--------|
| Body mass | 14.2 kg | base_link_inertia |
| Abad joint origin | (0.224, 0.066, 0) | abad_2_joint |
| Hip joint origin | (0.065, 0.025, 0) | hip_2_joint relative to abad |
| Knee joint origin | (0, -0.07885, -0.27) | knee_2_joint relative to hip |
| Foot joint origin | (0, 0, -0.288398) | foot_2_joint relative to knee |
| Gear ratios | 1:1:1 | Custom attributes |

#### QuadrupedParams.cc (Updated) ✅
```cpp
params.hip_positions <<  0.223895, -0.0655252, 0.0,  // FR
                         0.223895,  0.0655252, 0.0,  // FL
                        -0.223895, -0.0655252, 0.0,  // HR
                        -0.223895,  0.0655252, 0.0;  // HL

params.link_lengths << 0.27, 0.288398,  // thigh, calf for each leg
                       0.27, 0.288398,
                       0.27, 0.288398,
                       0.27, 0.288398;

params.hip_flexion_offset << -0.07885,  // FR (negative for right legs)
                              0.07885,  // FL
                             -0.07885,  // HR
                              0.07885;  // HL
```

**Status:** ✅ Fixed - Parameters now match demir_1 model

---

### 2. State Estimator Contact Phase

The Kalman filter uses contact phase to determine how much to trust leg position measurements vs IMU integration.

#### Original Implementation (WRONG)
```cpp
const double z_touchdown = 0.18;  // Too low for demir_1
const double z_lift = 0.05;
```

When foot z > z_touchdown, phase was set to 1.0, giving trust = 0.0 (no leg correction).
For demir_1, foot z ≈ 0.35-0.45m, so phase was always 1.0 → trust = 0.0.

#### Fixed Implementation ✅
```cpp
const double z_touchdown = 0.30;  // Adjusted for demir_1
const double z_lift = 0.15;

if (z > z_touchdown) {
  phase = 0.5;  // Stable contact → full trust
} else if (z < z_lift) {
  phase = 0.0;  // Foot lifted
} else {
  phase = 0.5 * (z - z_lift) / (z_touchdown - z_lift);
}
```

**Status:** ✅ Fixed - KF now trusts leg position measurements

---

### 3. State Estimator Data Flow

```
IMU → aBody, gyro, quat
       ↓
     aWorld = R * aBody
       ↓
     KF predict: vel += aWorld*dt, pos += vel*dt
       ↓
Legs → q, qd → FK → footpos in body frame
       ↓
     p_f = Rbod * footpos (foot in world)
       ↓
     body_pos = foot_world - hip_world - foot_body
       ↓
     KF update (weighted by trust)
       ↓
     _xhat = [pos, vel, foot_pos×4]
```

**Key Finding:** During standup, IMU acceleration causes position drift because:
1. Contact phase was wrong → trust = 0
2. KF accumulated IMU velocity without correction

---

### 4. WBIC and Quadruped Object

#### Quadruped Creation Chain
```
QuadrupedSingleton::get()
  → ParseURDFtoQuadruped<float>("../models/demir_1/demir_1.urdf")
    → Parses URDF for:
       - _abadLocation (hip positions)
       - _hipLinkLength (thigh = 0.27m)
       - _kneeLinkLength (calf = 0.288398m)
       - _bodyMass (14.2 kg)
       - Inertias for all links
    → quadruped.buildModel()
       → Creates FloatingBaseModel with spatial transforms
```

#### WBIC Initialization
```cpp
// MdlWBIC.cc (ensureWbc)
_wbcCtrl = std::make_unique<LocomotionCtrl<float>>(quad->buildModel());
```

#### Data Flow to WBC
```cpp
wbic->setState(_data._quadruped, _data._stateEstimator,
               _data._legController, _data->userParameters,
               _data->visualizationData);
```

**Status:** ✅ Wiring is correct - same pattern as Cheetah-Software

---

### 5. Parameters Comparison

| Parameter | QuadrupedParams (State Est.) | URDF (WBC) | Match? |
|-----------|------------------------------|------------|--------|
| Hip X | ±0.223895 | ±0.224 | ✅ |
| Hip Y | ±0.0655252 | ±0.066 | ✅ |
| Thigh | 0.27 | 0.27 | ✅ |
| Calf | 0.288398 | 0.288398 | ✅ |
| Hip offset | ±0.07885 | ±0.07885 | ✅ |

**Status:** ✅ Parameters are consistent between state estimator and WBC

---

### 6. Unused Code Added

During debugging, resetPosition methods were added but never wired up:

| Location | Method | Used? |
|----------|--------|-------|
| StateEstimatorTypes.hh | GenericEstimator::resetPosition() | ❌ Virtual, unused |
| StateEstimatorTypes.hh | StateEstimatorContainer::resetPosition() | ❌ Never called |
| StateEstimators.hh | LinearKFPositionVelocityEstimator::resetPosition() | ❌ Never called |
| MdlStateEstimator.hh/cc | MdlStateEstimator::resetPosition() | ❌ Never called |

**Status:** ⚠️ These should be removed or the WBIC should call them

---

## WBIC + Estimator Stability (After Polarity Fix)

The instability and drift at BalanceStand were driven by the left-abduction
polarity flip in the sim driver. With polarity corrected (all +1), WBIC and the
estimator are stable in a 10 s headless run.

### Result
- `MdlStateEstimator_p` max abs ~1.53; final y ~0.034 (no runaway drift)
- `MdlWBIC_wbc_Fr` max ~94 (<= 200 target)
- `MdlSimDriver_ctrl` max ~24.8
- No NaN/Inf warnings; BalanceStand completes the full 10 s run

### Remaining Risks
- Balance gains may still need retuning for rough terrain or aggressive commands
- Estimator orientation/velocity logs are missing from the log server output

### Parameter Sources (Updated)
There are still two kinematics sources, but MdlStateEstimator now uses the URDF
Quadruped model for FK to match WBC:
- **QuadrupedKinematics** (manual params)
  - Used by: MdlLegControl, MdlDrawSquare
- **Quadruped<float>** (URDF via QuadrupedSingleton)
  - Used by: MdlLegController, MdlWBIC, MdlStateEstimator

### Investigation In Progress
- [x] Fix sim joint polarity mismatch (left abduction joints)
- [ ] Re-enable/verify estimator orientation/velocity logs
- [ ] Retune balance gains (Kp/Kd body/ori) for stand stability
- [ ] Add torque saturation in MdlLegController as a safety net

---

## Files Modified

| File | Change |
|------|--------|
| `QuadrupedParams.cc` | Updated with demir_1 dimensions |
| `MdlStateEstimator.cc` | Use URDF Quadruped model for estimator FK + hip locations |
| `MdlStateEstimator.hh` | Track Quadruped pointer for estimator FK |
| `MdlSimDriver.hh` | Fix joint polarity so sim matches controller conventions |

---

## Recommendations

1. **Remove unused resetPosition methods** - Or wire them up properly in MdlWBIC
2. **Add torque saturation** - Prevent NaN from propagating to simulation
3. **Verify URDF mass/inertia** - Compare with MuJoCo model
4. **Add state estimator diagnostics** - Log position/velocity over time to catch drift
