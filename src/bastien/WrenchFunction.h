// Ported from bastien-muraccioli/mc_rtc master (c319c1faf, 2026-12-04) for the WrenchTask vs StaticWrenchTask
// comparison (2026-12-07). Renamed namespaces (bmc_tvm, bmc_tasks) so it links next to the installed mc_rtc, whose
// own mc_tasks::WrenchTask / mc_tvm::WrenchFunction differ. MetaTaskLoader registrations removed.
/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tvm/api.h>
#include <mc_tvm/fwd.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

#include <RBDyn/Jacobian.h>

#include <SpaceVecAlg/SpaceVecAlg>

namespace bmc_tvm
{
using namespace ::mc_tvm;

/** Dynamically consistent wrench function of a frame (Khatib 1987):
 *
 *   f(tau) = Jbar^T tau - F_target,   Jbar^T = Lambda J M^{-1},   Lambda = (J M^{-1} J^T + lambda^2 I)^{-1}
 *
 * With lambda = 0 (default), Lambda is the exact operational space inertia, which goes to infinity in the singular
 * directions near a kinematic singularity. A positive lambda (damping()) caps the eigenvalues of Lambda at
 * 1 / lambda^2, as the damped pseudo-inverse of StaticWrenchFunction. lambda^2 is added to Lambda^{-1}, whose
 * eigenvalues are in 1/kg (translation) and 1/(kg m^2) (rotation).
 */
class WrenchFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(WrenchFunction, B, Jacobian)

  /** Constructor
   *
   * Set the objective to the current frame wrench
   *
   */
  WrenchFunction(const mc_rbdyn::RobotFrame & frame);

  /** Set the target wrench to the current frame wrench */
  void reset();

  /** Get the current wrench estimated */
  sva::ForceVecd currentWrench();

  /** Get the current objective */
  sva::ForceVecd targetWrench() const { return wrench_; }

  /** Set the objective */
  void targetWrench(const sva::ForceVecd & wrench) noexcept
  {
    wrench_ = wrench;
    hasTorqueTarget_ = false;
  }

  /** Set the objective as a joint torque: the target wrench is \f$\bar{J}^T \tau\f$, computed at every update with the
   * same Jacobian as the function (no delay). \p tau is a full dof vector in RBDyn order (floating-base entries used as
   * given, usually zero). Cleared by targetWrench(const sva::ForceVecd &) and reset(). */
  void targetTorque(const Eigen::VectorXd & tau);

  /** True if the objective is a joint torque (see targetTorque) */
  bool hasTorqueTarget() const noexcept { return hasTorqueTarget_; }

  /** Joint torque objective, meaningful only if hasTorqueTarget() */
  const Eigen::VectorXd & targetTorque() const noexcept { return torque_; }

  /** Get the frame */
  const mc_rbdyn::RobotFrame & frame() const noexcept { return *frame_; }

  /** Get the current Transpose Dynamic Jacobian */
  const Eigen::MatrixXd & dynamicJacobianTranspose() const { return dynamicJacMatTranspose_; }

  const Eigen::Matrix6d & cartesianInertia() const { return cartesianInertiaMat_; }

  /** Damping lambda added as lambda^2 I to Lambda^{-1} before the inversion (0: exact Lambda) */
  double damping() const noexcept { return damping_; }
  void damping(double lambda) noexcept { damping_ = lambda; }

protected:
  void updateb();
  void updateJacobian();
  void computeDynamicJacobian();

  mc_rbdyn::ConstRobotFramePtr frame_;
  mc_tvm::RobotFrame & tvm_frame_;
  const mc_rbdyn::Robot & robot_;
  const mc_tvm::Robot & tvm_robot_;

  /** Computation intermediate */
  rbd::Jacobian frameJac_;
  Eigen::MatrixXd shortJacMat_;
  Eigen::MatrixXd jacMat_;
  Eigen::MatrixXd dynamicJacMatTranspose_; // (J^#)^T = Λ J M^{-1}
  Eigen::Matrix6d cartesianInertiaMat_; // Λ = (J M^{-1} J^T)^{-1}

  /** Inversion options */
  double damping_ = 0.0;

  /** Target */
  sva::ForceVecd wrench_;

  /** True if the objective is the joint torque torque_ */
  bool hasTorqueTarget_ = false;
  Eigen::VectorXd torque_;
};

} // namespace bmc_tvm
