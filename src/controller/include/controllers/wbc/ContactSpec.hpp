#ifndef CONTACT_SPEC
#define CONTACT_SPEC

#include <types/cppTypes.h>

#define Contact ContactSpec<T>

template <typename T>
class ContactSpec {
 public:
  ContactSpec(size_t dim) : dim_contact_(dim) {
    Fr_des_ = DVec<T>::Zero(dim);
  }
  virtual ~ContactSpec() {}

  size_t getDim() const { return dim_contact_; }
  size_t getDimRFConstraint() const { return Uf_.rows(); }

  void getContactJacobian(DMat<T>& Jc) { Jc = Jc_; }
  void getJcDotQdot(DVec<T>& JcDotQdot) { JcDotQdot = JcDotQdot_; }

  void getRFConstraintMtx(DMat<T>& Uf) { Uf = Uf_; }
  void getRFConstraintVec(DVec<T>& ieq_vec) { ieq_vec = ieq_vec_; }
  const DVec<T>& getRFDesired() { return Fr_des_; }
  void setRFDesired(const DVec<T>& Fr_des) { Fr_des_ = Fr_des; }

  // Leg index (0..3) of a foot contact; read by WBIC::_GetDisturbance.
  int foot_id = -1;

  bool UpdateContactSpec() {
    _UpdateJc();
    _UpdateJcDotQdot();
    _UpdateUf();
    _UpdateInequalityVector();
    return true;
  }

 protected:
  virtual bool _UpdateJc() = 0;
  virtual bool _UpdateJcDotQdot() = 0;
  virtual bool _UpdateUf() = 0;
  virtual bool _UpdateInequalityVector() = 0;

  DMat<T> Uf_;
  DVec<T> ieq_vec_;
  DVec<T> Fr_des_;

  DMat<T> Jc_;
  DVec<T> JcDotQdot_;
  size_t dim_contact_;
};
#endif
