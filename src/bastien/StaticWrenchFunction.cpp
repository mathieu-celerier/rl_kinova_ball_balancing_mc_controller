// Ported from bastien-muraccioli/mc_rtc master (c319c1faf, 2026-12-04) for the WrenchTask vs StaticWrenchTask
// comparison (2026-12-07). Renamed namespaces (bmc_tvm, bmc_tasks) so it links next to the installed mc_rtc, whose
// own mc_tasks::WrenchTask / mc_tvm::WrenchFunction differ. MetaTaskLoader registrations removed.
/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include "bastien/StaticWrenchFunction.h"

#include <mc_tvm/Robot.h>

#include <mc_rbdyn/Robot.h>
#include <mc_rbdyn/RobotFrame.h>
#include <mc_rbdyn/hat.h>
#include <mc_rtc/logging.h>

#include <RBDyn/MultiBodyConfig.h>

#include <Eigen/Cholesky>

namespace bmc_tvm
{
using namespace ::mc_tvm;

StaticWrenchFunction::StaticWrenchFunction(const mc_rbdyn::RobotFrame & frame, double damping)
: tvm::function::abstract::LinearFunction(6), frame_(frame), robot_(frame.robot()), tvm_robot_(robot_.tvmRobot()),
  nFb_(tvm_robot_.qFloatingBase()->space().tSize()), damping_(damping), frameJac_(robot_.mb(), frame.body()),
  shortJacMat_(6, frameJac_.dof()), jacMat_(6, robot_.mb().nrDof()),
  staticJacMatTranspose_(Eigen::MatrixXd::Zero(6, robot_.mb().nrDof())), wrench_(sva::ForceVecd::Zero())
{
  registerUpdates(Update::B, &StaticWrenchFunction::updateb);
  registerUpdates(Update::Jacobian, &StaticWrenchFunction::updateJacobian);
  addOutputDependency<StaticWrenchFunction>(Output::B, Update::B);
  addOutputDependency<StaticWrenchFunction>(Output::Jacobian, Update::Jacobian);
  auto & tvm_robot = frame_->robot().tvmRobot();
  addInputDependency<StaticWrenchFunction>(Update::Jacobian, tvm_robot, Robot::Output::FV);
  // B uses the Jacobian of the same update when the objective is a joint torque
  addInternalDependency<StaticWrenchFunction>(Update::B, Update::Jacobian);

  // Only tau is a variable: the jacobian of every declared variable is then defined
  addVariable(tvm_robot_.tau(), true);
  reset();
}

void StaticWrenchFunction::computeStaticJacobian()
{
  // World-oriented Jacobian at the frame origin, over the full dof vector (floating base first).
  // Same construction as mc_tvm::RobotFrame::updateJacobian: body-origin Jacobian in world orientation, then the
  // linear rows are shifted to the frame origin (v_f = v_b + omega x r_bf).
  const auto & bodyPos = robot_.mbc().bodyPosW[frame_->bodyMbcIndex()];
  const Eigen::Matrix3d h = -mc_rbdyn::hat(bodyPos.rotation().transpose() * frame_->X_b_f().translation());
  shortJacMat_ = frameJac_.jacobian(robot_.mb(), robot_.mbc());
  shortJacMat_.bottomRows<3>() += h * shortJacMat_.topRows<3>();
  frameJac_.fullJacobian(robot_.mb(), shortJacMat_, jacMat_);

  const Eigen::DenseIndex nA = jacMat_.cols() - nFb_;
  const auto Ja = jacMat_.rightCols(nA);

  // J_a^{+T} = (J_a J_a^T + lambda^2 I)^{-1} J_a
  Eigen::Matrix6d JJt = Ja * Ja.transpose();
  JJt.diagonal().array() += damping_ * damping_;
  staticJacMatTranspose_.leftCols(nFb_).setZero();
  staticJacMatTranspose_.rightCols(nA) = JJt.ldlt().solve(Ja);
}

void StaticWrenchFunction::updateJacobian()
{
  computeStaticJacobian();
  splitJacobian(staticJacMatTranspose_, tvm_robot_.tau());
}

void StaticWrenchFunction::updateb() // A tau + b = 0
{
  if(hasTorqueTarget_) { wrench_ = sva::ForceVecd(Eigen::Vector6d(staticJacMatTranspose_ * torque_)); }
  b_ = -wrench_.vector();
}

void StaticWrenchFunction::targetTorque(const Eigen::VectorXd & tau)
{
  if(tau.size() != robot_.mb().nrDof())
  {
    mc_rtc::log::error_and_throw("[StaticWrenchFunction] Torque target has size {} but {} (nrDof) is expected",
                                 tau.size(), robot_.mb().nrDof());
  }
  torque_ = tau;
  hasTorqueTarget_ = true;
}

sva::ForceVecd StaticWrenchFunction::currentWrench()
{
  computeStaticJacobian();
  Eigen::VectorXd tau = rbd::dofToVector(robot_.mb(), robot_.mbc().jointTorque);
  return sva::ForceVecd(Eigen::Vector6d(staticJacMatTranspose_ * tau));
}

void StaticWrenchFunction::reset()
{
  hasTorqueTarget_ = false;
  wrench_ = currentWrench();
}

} // namespace bmc_tvm
