#ifndef _convexmpc_interface
#define _convexmpc_interface
#define K_MAX_GAIT_SEGMENTS 36

#ifdef __cplusplus
#define EXTERNC extern "C"
#else
#define EXTERNC
#endif

struct problem_setup
{
  float dt;
  float mu;
  float f_max;
  int horizon;
};

struct update_data_t
{
  float p[3];
  float v[3];
  float q[4];
  float w[3];
  float r[12];
  float yaw;
  float weights[12];
  float traj[12*K_MAX_GAIT_SEGMENTS];
  float alpha;
  unsigned char gait[4 * K_MAX_GAIT_SEGMENTS];
  float x_drag;
  // Robot parameters travel with the update, so the async worker solves one
  // consistent snapshot.
  float mass;
  float inertia_diag[3];
};

EXTERNC void setup_problem(double dt, int horizon, double mu, double f_max);
EXTERNC double get_solution(int index);
EXTERNC void update_problem_data_floats(const float* p, const float* v,
                                        const float* q, const float* w,
                                        const float* r, float yaw,
                                        const float* weights,
                                        const float* state_trajectory,
                                        float alpha, const int* gait,
                                        float mass,
                                        const float* inertia_diag);

void update_x_drag(float x_drag);
#endif
