#ifndef _RobotState
#define _RobotState

#include <Eigen/Dense>
#include "controllers/mpc/convex/common_types.h"

using Eigen::Matrix;
using Eigen::Quaternionf;

#include "controllers/mpc/convex/common_types.h"
class RobotState
{
    public:
        static void setRobotParameters(fpt mass,
                                       const Matrix<fpt,3,1>& inertia_diag);
        static fpt robotMass() { return _mass; }
        static Matrix<fpt,3,1> robotInertiaDiag() { return _inertia_diag; }
        // Explicit-parameter variant: the async MPC worker solves a snapshot
        // and must not read the static parameters the control thread
        // refreshes (race on _mass/_inertia_diag).
        void set(flt* p, flt* v, flt* q, flt* w, flt* r, flt yaw,
                 fpt mass, const fpt* inertia_diag);
        // Uses the last setRobotParameters() values; synchronous callers
        // only (control thread).
        void set(flt* p, flt* v, flt* q, flt* w, flt* r, flt yaw);
        //void compute_rotations();
        void print();
        Matrix<fpt,3,1> p,v,w;
        Matrix<fpt,3,4> r_feet;
        Matrix<fpt,3,3> R;
        Matrix<fpt,3,3> R_yaw;
        Matrix<fpt,3,3> I_body;
        Quaternionf q;
        fpt yaw;
        fpt m = 14.236; //DH
        //fpt m = 50.236; //DH
    //private:
    private:
        static fpt _mass;
        static Matrix<fpt,3,1> _inertia_diag;
};
#endif
