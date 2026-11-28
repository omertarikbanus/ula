#include "controllers/mpc/convex/RobotState.h"
#include <Eigen/Dense>
#include <iostream>
#include <math.h>

using std::cout;
using std::endl;

fpt RobotState::_mass = 14.236f; //DH
Matrix<fpt,3,1> RobotState::_inertia_diag =
    (Matrix<fpt,3,1>() << 0.12f, 0.26f, 0.292f).finished();

void RobotState::setRobotParameters(fpt mass,
                                    const Matrix<fpt,3,1>& inertia_diag) {
    _mass = mass;
    _inertia_diag = inertia_diag;
}

void RobotState::set(flt* p_, flt* v_, flt* q_, flt* w_, flt* r_,flt yaw_,
                     fpt mass, const fpt* inertia_diag)
{
    set(p_, v_, q_, w_, r_, yaw_);
    // Override the globals-fed values with the caller's snapshot.
    I_body.diagonal() << inertia_diag[0], inertia_diag[1], inertia_diag[2];
    m = mass;
}

void RobotState::set(flt* p_, flt* v_, flt* q_, flt* w_, flt* r_,flt yaw_)
{
    for(u8 i = 0; i < 3; i++)
    {
        this->p(i) = p_[i];
        this->v(i) = v_[i];
        this->w(i) = w_[i];
    }
    this->q.w() = q_[0];
    this->q.x() = q_[1];
    this->q.y() = q_[2];
    this->q.z() = q_[3];
    this->yaw = yaw_;

    //for(u8 i = 0; i < 12; i++)
    //    this->r_feet(i) = r[i];
    for(u8 rs = 0; rs < 3; rs++)
        for(u8 c = 0; c < 4; c++)
            this->r_feet(rs,c) = r_[rs*4 + c];

    R = this->q.toRotationMatrix();
    fpt yc = cos(yaw_);
    fpt ys = sin(yaw_);

    R_yaw <<  yc,  -ys,   0,
             ys,  yc,   0,
               0,   0,   1;

    I_body.diagonal() = _inertia_diag;
    m = _mass;

    //TODO: Consider normalizing quaternion??
}

void RobotState::print()
{
   cout<<"Robot State:"<<endl<<"Position\n"<<p.transpose()
       <<"\nVelocity\n"<<v.transpose()<<"\nAngular Veloctiy\n"
       <<w.transpose()<<"\nRotation\n"<<R<<"\nYaw Rotation\n"
       <<R_yaw<<"\nFoot Locations\n"<<r_feet<<"\nInertia\n"<<I_body<<endl;
}



