// Ported from bastien-muraccioli/mc_rtc master (c319c1faf, 2026-12-04) for the WrenchTask vs StaticWrenchTask
// comparison (2026-12-07). Renamed namespaces (bmc_tvm, bmc_tasks) so it links next to the installed mc_rtc, whose
// own mc_tasks::WrenchTask / mc_tvm::WrenchFunction differ. MetaTaskLoader registrations removed.
/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tasks/TrajectoryTaskGeneric.h>

namespace bmc_tasks
{
using namespace ::mc_tasks;

/*! \brief Control the static wrench exerted at a frame (torque control, TVM backend only).
 *
 * The task enforces, in the least-squares sense,
 *
 *   \f[ J_a^{+T} \tau_a = F_{target}, \qquad J_a^{+T} = (J_a J_a^T + \lambda^2 I)^{-1} J_a \f]
 *
 * with \f$J_a\f$ the actuated columns of the frame Jacobian. Its solutions are
 * \f$\tau_a = J_a^T F + (I - J_a^T J_a^{+T})\tau_0\f$: the static wrench transmission \f$\tau = J^T F\f$ plus a
 * free null-space torque left to lower-weight tasks.
 *
 * Compared with WrenchTask (dynamically consistent inverse \f$\bar{J}^T = \Lambda J M^{-1}\f$), this task does not
 * use the mass matrix: it does not decouple the task dynamics, and its null-space torques are minimum norm instead
 * of kinetic-energy minimizing. On a floating-base robot, \f$\tau_a = J_a^T F\f$ is the torque that produces F when
 * the base is held; the base part of \f$J^T F\f$ must come from the contact forces of the dynamics constraint.
 *
 * The wrench is the one exerted by the robot at the frame, in world orientation at the frame origin.
 */
struct StaticWrenchTask : public TrajectoryTaskGeneric
{
public:
  /*! \brief Constructor
   *
   * \param frame Frame controlled by this task
   *
   * \param weight Task weight
   *
   * \param pinvDamping Damping factor lambda of the Jacobian pseudo-inverse
   */
  StaticWrenchTask(const mc_rbdyn::RobotFrame & frame, double weight = 500.0, double pinvDamping = 1e-2);

  /*! \brief Reset the target to the static wrench produced by the current torques */
  void reset() override;

  void load(mc_solver::QPSolver & solver, const mc_rtc::Configuration & config) override;

  /*! \brief Get the task's target */
  sva::ForceVecd targetWrench() const;

  /*! \brief Set the task's target (world orientation, origin at the frame) */
  void targetWrench(const sva::ForceVecd & worldWrench);

  /*! \brief Set the task's target as a joint torque
   *
   * The target wrench is \f$J^{+T} \tau\f$, recomputed at every solver update with the Jacobian used by the task (no
   * one-step delay as when computing it from staticJacobianTranspose() before the solve). Setting a wrench target or
   * resetting the task goes back to a wrench target.
   *
   * \param tau Full dof vector in RBDyn order (floating-base entries ignored)
   */
  void targetTorque(const Eigen::VectorXd & tau);

  /*! \brief Static wrench produced by the current joint torques */
  sva::ForceVecd currentWrench();

  /*! \brief Damping factor lambda of the Jacobian pseudo-inverse (not the task-dynamics damping) */
  double pinvDamping() const;
  void pinvDamping(double lambda);

  /*! \brief J^{+T} (6 x nrDof, zero on the floating-base columns) */
  Eigen::MatrixXd staticJacobianTranspose() const;

  /*! \brief Controlled frame */
  const mc_rbdyn::RobotFrame & frame() const noexcept { return *frame_; }

protected:
  mc_rbdyn::ConstRobotFramePtr frame_;
  void addToGUI(mc_rtc::gui::StateBuilder & gui) override;
  void addToLogger(mc_rtc::Logger & logger) override;
};

using StaticWrenchTaskPtr = std::shared_ptr<StaticWrenchTask>;

} // namespace bmc_tasks
