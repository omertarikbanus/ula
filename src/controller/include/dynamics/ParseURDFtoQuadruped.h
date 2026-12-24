/*! @file ParseURDFtoQuadruped.h
 *  @brief Utility function to build a Quadruped object by oarsıng the template URDF.
 *
 *  This file uses tinyxml library to parse the URDF and set the related attributes to a Quadruped object. Only works with the given Xacro-URDF template. 
 * 
 * #TODO move this to Utilities?
 * 
 */

#ifndef PARSEURDFTOQUADRUPED_H
#define PARSEURDFTOQUADRUPED_H

#include <dynamics/FloatingBaseModel.h>
#include <dynamics/Quadruped.h>
#include <math.h>

#include <array>
#include <sstream>
#include <string>

#include <tinyxml2.h>
// #include <glog/logging.h>
using namespace std;

// Reads the xyz of the element's <origin>. False if it is missing; throws, like
// std::stof, if it does not hold three numbers.
inline bool readOriginXyz(const tinyxml2::XMLElement *element, std::array<float, 3> &xyz)
{
    const tinyxml2::XMLElement *origin = element->FirstChildElement("origin");
    const char *text = origin ? origin->Attribute("xyz") : nullptr;
    if (!text) return false;
    std::stringstream ss(text);
    for (float &value : xyz)
    {
        std::string token;
        ss >> token;
        value = std::stof(token);
    }
    return true;
}

template <typename T>
Quadruped<T> ParseURDFtoQuadruped(std::string fname, RobotType robotType,
                                  bool* ok = nullptr,
                                  bool sphere_foot = false)
{

    // Create quadruped object
    Quadruped<T> quadruped;

    // Pessimistic: every early return below is a malformed/missing URDF and
    // leaves the flag false -- only a complete parse reports success. The
    // returned fallback model must NOT be controlled with (it carries
    // uninitialized members); callers check this flag and refuse to run.
    if (ok) *ok = false;

    quadruped._robotType = robotType;

    // uncomment to override filename param

    // char fname[100];
    // strcpy(fname, "../resource/");
    // strcat(fname, ROBOT_MODEL);
    // strcat(fname, "/comar.urdf");

    // initiate xml object
    tinyxml2::XMLDocument doc;
    doc.LoadFile(fname.c_str());
    tinyxml2::XMLElement *robot = doc.FirstChildElement("robot");
    if (!robot) {
        std::cout << "[URDF Parser] Unable to find robot element. Make sure your urdf is properly formed" << std::endl;
        return quadruped;
    }

    double rotorRadius = 0.0;
    double rotorHeight = 0.0;
    double rotorMass = 0.0;

    // Get robot name
    const char *robot_name = robot->Attribute("name");
    if (!robot_name) {
         std::cout << "[URDF Parser] Unable to find robot name element. Make sure your urdf is properly formed";
         return quadruped;
    }

    tinyxml2::XMLElement *custom_attributes = robot->FirstChildElement("custom");
    if (!custom_attributes)
    {
         // The dynamics parameters below are required: without <custom>
         // they would stay uninitialized and the model would still be
         // reported as parsed. Fail like every other missing element.
         std::cout << "[URDF Parser] Could not find the 'custom' element. Make sure your urdf is properly formed";
         return quadruped;
    }
    else
    {
        quadruped._bodyHeight = stof(custom_attributes->Attribute("body_height"));

        quadruped._abadGearRatio = stof(custom_attributes->Attribute("abadGearRatio"));

        quadruped._hipGearRatio = stof(custom_attributes->Attribute("hipGearRatio"));

        quadruped._kneeGearRatio = stof(custom_attributes->Attribute("kneeGearRatio"));

        rotorRadius = stof(custom_attributes->Attribute("rotorRadius"));

        rotorHeight = stof(custom_attributes->Attribute("rotorHeight"));

        rotorMass = stof(custom_attributes->Attribute("rotorMass")) * 0;
    }

    //create joint objects and initiate
    // create blank link objects
    tinyxml2::XMLElement *bodyLink = nullptr;
    tinyxml2::XMLElement *abadLink = nullptr;
    tinyxml2::XMLElement *hipLink = nullptr;
    tinyxml2::XMLElement *kneeLink = nullptr;
    tinyxml2::XMLElement *footLink = nullptr;
    
    // cursor
    tinyxml2::XMLElement *link = robot->FirstChildElement("link");
    for (int i = 0; i < 18; i++)
    {
        // Fewer links than the walk expects: stop and let the required-
        // element checks below produce the failure.
        if (!link) break;
        if (link->Attribute("name", (std::string(robot_name) + std::string("/base_link_inertia")).c_str()))
        {
            bodyLink = link;
        }
        if (link->Attribute("name", (std::string(robot_name) + std::string("/abad_2")).c_str()))
        {
            abadLink = link;
        }
        if (link->Attribute("name", (std::string(robot_name) + std::string("/hip_2")).c_str()))
        {
            hipLink = link;
        }
        if (link->Attribute("name", (std::string(robot_name) + std::string("/knee_2")).c_str()))
        {
            kneeLink = link;
        }
        if (link->Attribute("name", (std::string(robot_name) + std::string("/foot_2")).c_str()))
        {
            footLink = link;
        }

        link = link->NextSiblingElement("link");
    };

    if ((!abadLink) || (!hipLink) || (!kneeLink) || (!footLink)) {
        std::cout << "[URDF Parser] Cannot find one of the main links. Make sure your URDF is formed right and you follow the needed name convention.";
        return quadruped;
    }

    tinyxml2::XMLElement *base_joint = nullptr;
    tinyxml2::XMLElement *abad_2_joint = nullptr;
    tinyxml2::XMLElement *hip_2_joint = nullptr;
    tinyxml2::XMLElement *knee_2_joint = nullptr;
    tinyxml2::XMLElement *foot_2_joint = nullptr;
    tinyxml2::XMLElement *joint = robot->FirstChildElement("joint");
    for (int i = 0; i < 17; i++)
    {
        if (!joint) break;  // same exhausted-walk guard as the link loop
        if (joint->Attribute("name", (std::string(robot_name) + std::string("/base_joint")).c_str()))
        {
            base_joint = joint;
        };

        if (joint->Attribute("name", (std::string(robot_name) + std::string("/abad_2_joint")).c_str()))
        {
            abad_2_joint = joint;
        };

        if (joint->Attribute("name", (std::string(robot_name) + std::string("/hip_2_joint")).c_str()))
        {
            hip_2_joint = joint;
        };

        if (joint->Attribute("name", (std::string(robot_name) + std::string("/knee_2_joint")).c_str()))
        {
            knee_2_joint = joint;
        };

        if (joint->Attribute("name", (std::string(robot_name) + std::string("/foot_2_joint")).c_str()))
        {
            foot_2_joint = joint;
        }

        joint = joint->NextSiblingElement("joint");
    }

    if ((!abad_2_joint) || (!hip_2_joint) || (!knee_2_joint) || (!foot_2_joint)) {
         std::cout << "[URDF Parser] Cannot find one of the main joints. Make sure your URDF is formed right and you follow the needed name convention.";
         return quadruped;
    }

    // set quadruped prooerties from urdf link properties
    if (bodyLink && bodyLink->FirstChildElement("inertial") &&
        bodyLink->FirstChildElement("inertial")->FirstChildElement("mass") &&
        bodyLink->FirstChildElement("inertial")->FirstChildElement("mass")->Attribute("value")) {
        quadruped._bodyMass = stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("mass")->Attribute("value"));
    } else {
        std::cout << "[URDF Parser] Cannot find base link inertial. Make sure your URDF is formed right and you follow the needed name convention.";
        return quadruped;
    }

    std::array<float, 3> abad_2_joint_origin;
    if (!readOriginXyz(abad_2_joint, abad_2_joint_origin)) {
        std::cout << "[URDF Parser] Missing abad joint origin.";
        return quadruped;
    }

    std::array<float, 3> hip_2_joint_origin;
    if (!readOriginXyz(hip_2_joint, hip_2_joint_origin)) {
        std::cout << "[URDF Parser] Missing hip joint origin.";
        return quadruped;
    }

    std::array<float, 3> knee_2_joint_origin;
    if (!readOriginXyz(knee_2_joint, knee_2_joint_origin)) {
        std::cout << "[URDF Parser] Missing knee joint origin.";
        return quadruped;
    }

    std::array<float, 3> foot_2_joint_origin;
    if (!readOriginXyz(foot_2_joint, foot_2_joint_origin)) {
        std::cout << "[URDF Parser] Missing foot joint origin.";
        return quadruped;
    }

    if (!footLink || !footLink->FirstChildElement("collision") ||
        !footLink->FirstChildElement("collision")->FirstChildElement("geometry") ||
        !footLink->FirstChildElement("collision")->FirstChildElement("geometry")->FirstChildElement("sphere") ||
        !footLink->FirstChildElement("collision")->FirstChildElement("geometry")->FirstChildElement("sphere")->Attribute("radius")) {
        std::cout << "[URDF Parser] Missing foot collision sphere radius.";
        return quadruped;
    }
    quadruped._footRadius = stof(std::string(footLink->FirstChildElement("collision")->FirstChildElement("geometry")->FirstChildElement("sphere")->Attribute("radius")));

    // Joint lengths for the jacobian
    quadruped._abadLinkLength = hip_2_joint_origin[1];
    quadruped._abadXOffset = hip_2_joint_origin[0];
    quadruped._hipLinkLength = -1 * knee_2_joint_origin[2];
    // sphere_foot: the foot point is the sphere's lowest point, reached from
    // the sphere's centre (the URDF foot joint) along world down. Off: the
    // point sits _footRadius further along the shank, as before.
    quadruped._sphereFoot = sphere_foot;
    quadruped._kneeLinkLength =
        -1 * foot_2_joint_origin[2] +
        (sphere_foot ? 0 : quadruped._footRadius);
    // quadruped._kneeLinkLength = std::sqrt( std::pow(foot_2_joint_origin[2],2) + std::pow( quadruped._footRadius,2)+ 2*(foot_2_joint_origin[2])*quadruped._footRadius*cos(145*M_PI/180));
    // TODO @tarik this is defined to be?

    // Match the existing leg-frame convention (per robot model calibration).
    // TODO Check this.
    quadruped._kneeLinkY_offset = -1 * knee_2_joint_origin[1];

    quadruped._kneeLowerLimit = stof(knee_2_joint->FirstChildElement("limit")->Attribute("lower"));
    quadruped._kneeUpperLimit = stof(knee_2_joint->FirstChildElement("limit")->Attribute("upper"));

    quadruped._bodyLength = abad_2_joint_origin[0] * 2 ;
    quadruped._bodyWidth = abad_2_joint_origin[1] * 2; //  + hip_2_joint_origin[1]*2;
    // TODO @tarik this is defined to be?

    // spatial inertias
    Mat3<T> abadRotationalInertia;

    abadRotationalInertia << stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixx")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyy")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(abadLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("izz"));
    std::array<float, 3> abad_2_com_origin;
    if (!readOriginXyz(abadLink->FirstChildElement("inertial"), abad_2_com_origin)) {
        std::cout << "[URDF Parser] Missing abad link COM origin.";
        return quadruped;
    }

    Vec3<T> abadCOM(abad_2_com_origin[0], abad_2_com_origin[1], abad_2_com_origin[2]); // LEFT

    SpatialInertia<T> abadInertia(stof(abadLink->FirstChildElement("inertial")->FirstChildElement("mass")->Attribute("value")), abadCOM, abadRotationalInertia);

    Mat3<T> hipRotationalInertia;

    hipRotationalInertia << stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixx")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyy")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(hipLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("izz"));

    std::array<float, 3> hip_2_com_origin;
    if (!readOriginXyz(hipLink->FirstChildElement("inertial"), hip_2_com_origin)) {
        std::cout << "[URDF Parser] Missing hip link COM origin.";
        return quadruped;
    }

    Vec3<T> hipCOM(hip_2_com_origin[0], hip_2_com_origin[1], hip_2_com_origin[2]); // LEFT

    SpatialInertia<T> hipInertia(stof(hipLink->FirstChildElement("inertial")->FirstChildElement("mass")->Attribute("value")), hipCOM, hipRotationalInertia);

    Mat3<T> kneeRotationalInertia;

    kneeRotationalInertia << stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixx")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyy")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("izz"));

    std::array<float, 3> knee_2_com_origin;
    if (!readOriginXyz(kneeLink->FirstChildElement("inertial"), knee_2_com_origin)) {
        std::cout << "[URDF Parser] Missing knee link COM origin.";
        return quadruped;
    }

    Vec3<T> kneeCOM(knee_2_com_origin[0], knee_2_com_origin[1], knee_2_com_origin[2]); // LEFT

    SpatialInertia<T> kneeInertia(stof(kneeLink->FirstChildElement("inertial")->FirstChildElement("mass")->Attribute("value")), kneeCOM, kneeRotationalInertia);

    // // rotor inertia if the rotor is oriented so it spins around the z-axis
    Mat3<T> rotorRotationalInertiaZ;

    rotorRotationalInertiaZ << (3 * rotorRadius * rotorRadius + rotorHeight * rotorHeight) / 12, 0, 0, 0, (3 * rotorRadius * rotorRadius + rotorHeight * rotorHeight) / 12, 0, 0, 0, 0.5 * rotorRadius * rotorRadius;
    rotorRotationalInertiaZ = rotorMass * rotorRotationalInertiaZ;
    Mat3<T> RY = coordinateRotation<T>(CoordinateAxis::Y, M_PI / 2);
    Mat3<T> RX = coordinateRotation<T>(CoordinateAxis::X, M_PI / 2);
    Mat3<T> rotorRotationalInertiaX =
        RY * rotorRotationalInertiaZ * RY.transpose();
    Mat3<T> rotorRotationalInertiaY =
        RX * rotorRotationalInertiaZ * RX.transpose();
    Vec3<T> rotorCOM(0, 0, 0);
    SpatialInertia<T> rotorInertiaX(rotorMass, rotorCOM, rotorRotationalInertiaX);
    SpatialInertia<T> rotorInertiaY(rotorMass, rotorCOM, rotorRotationalInertiaY);

    // body spatial inertias

    Mat3<T> bodyRotationalInertia;

    bodyRotationalInertia << stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixx")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixy")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyy")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("ixz")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("iyz")),
        stof(bodyLink->FirstChildElement("inertial")->FirstChildElement("inertia")->Attribute("izz"));

    std::array<float, 3> body_com_origin;
    if (!readOriginXyz(bodyLink->FirstChildElement("inertial"), body_com_origin)) {
        std::cout << "[URDF Parser] Missing body link COM origin.";
        return quadruped;
    }

    Vec3<T> bodyCOM(body_com_origin[0], body_com_origin[1], body_com_origin[2]); // LEFT

    SpatialInertia<T> bodyInertia(quadruped._bodyMass, bodyCOM, bodyRotationalInertia);

    // set properties from dummy variavles
    quadruped._abadInertia = abadInertia;
    quadruped._hipInertia = hipInertia;
    quadruped._kneeInertia = kneeInertia;
    quadruped._abadRotorInertia = rotorInertiaX;
    quadruped._hipRotorInertia = rotorInertiaY;
    quadruped._kneeRotorInertia = rotorInertiaY;
    quadruped._bodyInertia = bodyInertia;

    // locations
    quadruped._abadLocation = Vec3<T>(abad_2_joint_origin[0], abad_2_joint_origin[1], abad_2_joint_origin[2]);
    quadruped._hipLocation = Vec3<T>(hip_2_joint_origin[0] , hip_2_joint_origin[1], hip_2_joint_origin[2]);
    // TODO @tarik this is defined to be?
    quadruped._kneeLocation = Vec3<T>(-knee_2_joint_origin[0],knee_2_joint_origin[1],knee_2_joint_origin[2]);

    quadruped._abadRotorLocation = Vec3<T>(quadruped._bodyLength, quadruped._bodyWidth, 0) * 0.5;
    quadruped._hipRotorLocation = Vec3<T>(quadruped._abadXOffset, quadruped._abadLinkLength, 0);
    quadruped._kneeRotorLocation = Vec3<T>(0, quadruped._kneeLinkY_offset, 0);

    if (ok) *ok = true;
    return quadruped;
}

#endif // PARSEURDFTOQUADRUPED_H
