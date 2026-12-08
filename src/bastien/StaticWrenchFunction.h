// Ported from bastien-muraccioli/mc_rtc master (c319c1faf, 2026-12-04) for the WrenchTask vs StaticWrenchTask
// comparison (2026-12-07). Renamed namespaces (bmc_tvm, bmc_tasks) so it links next to the installed mc_rtc, whose
// own mc_tasks::WrenchTask / mc_tvm::WrenchFunction differ. MetaTaskLoader registrations removed.
/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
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

/** Static wrench function: the wrench F at a frame produced by the actuated joint torques through the static
 * (kinematic) relation tau = J^T F (Siciliano & Khatib, Handbook of Robotics, Sec. 1.10 and Eq. 26.2).
 *
 * The function is
 *
 *   f(tau) = (J_a J_a^T + lambda^2 I)^{-1} J_a tau_a - F_target
 *
 * where J_a holds the actuated columns of the frame Jacobian (world orientation, origin at the frame) and lambda is
 * a damping factor (damped least squares). Every tau = J_a^T F + (I - J_a^T J_a^{+T}) tau_0 zeroes the function, so
 * the remaining torque space is left to the other tasks. With lambda = 0 and rank(J_a) = 6, J_a^{+T} J_a^T = I.
 *
 * Differences with WrenchFunction (dynamically consistent, Lambda J M^{-1}):
 * - no mass matrix: the null-space torques are the minimum-norm ones, not the kinetic-energy-minimizing ones;
 * - floating-base columns are excluded: on a floating-base robot, tau_a = J_a^T F is the torque that produces F when
 *   the base is held, and the base part of J^T F must come from the contact forces (handled by the dynamics
 *   constraint of the QP).
 *
 * F is the wrench exerted by the robot at the frame, expressed in the world orientation at the frame origin.
 */
class StaticWrenchFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(StaticWrenchFunction, B, Jacobian)

  /** Constructor, set the objective to the current static wrench at the frame
   *
   * \param frame Controlled frame
   *
   * \param damping Damping factor lambda of the damped pseudo-inverse
   */
  StaticWrenchFunction(const mc_rbdyn::RobotFrame & frame, double damping = 1e-2);

  /** Set the target wrench to the current static wrench */
  void reset();

  /** Static wrench produced by the current joint torques: J_a^{+T} tau_a */
  sva::ForceVecd currentWrench();

  /** Get the current objective */
  const sva::ForceVecd & targetWrench() const noexcept { return wrench_; }

  /** Set the objective (world orientation, origin at the frame) */
  void targetWrench(const sva::ForceVecd & wrench) noexcept
  {
    wrench_ = wrench;
    hasTorqueTarget_ = false;
  }

  /** Set the objective as a joint torque: the target wrench is \f$J^{+T} \tau\f$, computed at every update with the
   * same Jacobian as the function (no delay). \p tau is a full dof vector in RBDyn order (floating-base entries
   * ignored). Cleared by targetWrench(const sva::ForceVecd &) and reset(). */
  void targetTorque(const Eigen::VectorXd & tau);

  /** True if the objective is a joint torque (see targetTorque) */
  bool hasTorqueTarget() const noexcept { return hasTorqueTarget_; }

  /** Joint torque objective, meaningful only if hasTorqueTarget() */
  const Eigen::VectorXd & targetTorque() const noexcept { return torque_; }

  /** Damping factor of the pseudo-inverse */
  double damping() const noexcept { return damping_; }
  void damping(double damping) noexcept { damping_ = damping; }

  /** Get the frame */
  const mc_rbdyn::RobotFrame & frame() const noexcept { return *frame_; }

  /** Static Jacobian transpose pseudo-inverse J^{+T} (6 x nrDof, zero on the floating-base columns) */
  const Eigen::MatrixXd & staticJacobianTranspose() const noexcept { return staticJacMatTranspose_; }

protected:
  void updateb();
  void updateJacobian();
  void computeStaticJacobian();

  mc_rbdyn::ConstRobotFramePtr frame_;
  const mc_rbdyn::Robot & robot_;
  const mc_tvm::Robot & tvm_robot_;

  /** Number of floating-base dofs (6 or 0) */
  Eigen::DenseIndex nFb_;
  /** Damping factor lambda */
  double damping_;

  /** Body Jacobian helper and intermediates */
  rbd::Jacobian frameJac_;
  Eigen::MatrixXd shortJacMat_;
  Eigen::MatrixXd jacMat_;

  /** J^{+T} over the full torque vector */
  Eigen::MatrixXd staticJacMatTranspose_;

  /** Target */
  sva::ForceVecd wrench_;

  /** True if the objective is the joint torque torque_ */
  bool hasTorqueTarget_ = false;
  Eigen::VectorXd torque_;
};

} // namespace bmc_tvm
