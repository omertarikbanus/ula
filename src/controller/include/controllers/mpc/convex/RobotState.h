#ifndef _RobotState
#define _RobotState

#include <Eigen/Dense>
#include "controllers/mpc/convex/common_types.h"

using Eigen::Matrix;
using Eigen::Quaternionf;

class RobotState
{
    public:
        void set(flt* p, flt* v, flt* q, flt* w, flt* r, flt yaw,
                 fpt mass, const fpt* inertia_diag);
        Matrix<fpt,3,1> p,v,w;
        Matrix<fpt,3,4> r_feet;
        Matrix<fpt,3,3> R;
        Matrix<fpt,3,3> R_yaw;
        Matrix<fpt,3,3> I_body;
        Quaternionf q;
        fpt yaw;
        fpt m = 14.236; //DH
};
#endif
