// Ported from bastien-muraccioli/mc_rtc master (c319c1faf, 2026-12-04) for the WrenchTask vs StaticWrenchTask
// comparison (2026-12-07). Renamed namespaces (bmc_tvm, bmc_tasks) so it links next to the installed mc_rtc, whose
// own mc_tasks::WrenchTask / mc_tvm::WrenchFunction differ. MetaTaskLoader registrations removed.
/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tvm/DynamicFunction.h>
#include "bastien/WrenchFunction.h"

#include <mc_tvm/Robot.h>
#include <mc_tvm/RobotFrame.h>

#include <mc_rbdyn/Robot.h>
#include <mc_rbdyn/RobotFrame.h>
#include <mc_rbdyn/hat.h>
#include <mc_rtc/logging.h>
#include <SpaceVecAlg/EigenTypedef.h>

#include <Eigen/Cholesky>
#include <Eigen/src/Core/Matrix.h>

namespace bmc_tvm
{
using namespace ::mc_tvm;

WrenchFunction::WrenchFunction(const mc_rbdyn::RobotFrame & frame)
: tvm::function::abstract::LinearFunction(6), frame_(frame), tvm_frame_(frame.tvm_frame()), robot_(frame.robot()),
  tvm_robot_(robot_.tvmRobot()), frameJac_(tvm_frame_.rbdJacobian()), shortJacMat_(6, frameJac_.dof()),
  jacMat_(6, robot_.mb().nrDof()), dynamicJacMatTranspose_(6, robot_.mb().nrDof()),
  cartesianInertiaMat_(Eigen::Matrix6d::Zero()), wrench_(sva::ForceVecd::Zero())
{
  registerUpdates(Update::B, &WrenchFunction::updateb);
  registerUpdates(Update::Jacobian, &WrenchFunction::updateJacobian);
  addOutputDependency<WrenchFunction>(Output::B, Update::B);
  addOutputDependency<WrenchFunction>(Output::Jacobian, Update::Jacobian);

  auto & robot = frame_->robot();
  auto & tvm_robot = robot.tvmRobot();

  addInputDependency<WrenchFunction>(Update::Jacobian, tvm_robot, Robot::Output::H);
  // B uses the Jacobian of the same update when the objective is a joint torque
  addInternalDependency<WrenchFunction>(Update::B, Update::Jacobian);
  addInputDependency<WrenchFunction>(Update::Jacobian, tvm_frame_, mc_tvm::RobotFrame::Output::Jacobian);
  addInputDependency<WrenchFunction>(Update::B, tvm_frame_, mc_tvm::RobotFrame::Output::NormalAcceleration);
  addInputDependency<WrenchFunction>(Update::B, tvm_robot, Robot::Output::C);
  addInputDependency<WrenchFunction>(Update::B, tvm_robot, Robot::Output::tau);
  addVariable(tvm::dot(tvm_robot.q(), 2), true);
  addVariable(tvm_robot.tau(), true);
  // The function does not depend on qddot: its jacobian block is allocated uninitialized by TVM, set it to zero
  jacobian_[tvm::dot(tvm_robot.q(), 2).get()].setZero();
  jacobian_[tvm::dot(tvm_robot.q(), 2).get()].properties(tvm::internal::MatrixProperties::ZERO);
  jacobian_[tvm_robot.tau().get()] = Eigen::MatrixXd::Identity(robot.mb().nrDof(), robot.mb().nrDof());
  jacobian_[tvm_robot.tau().get()].properties(tvm::internal::MatrixProperties::IDENTITY);
  velocity_.setZero();
  reset();
}

void WrenchFunction::reset()
{
  wrench_ = currentWrench();
  hasTorqueTarget_ = false;
}

void WrenchFunction::targetTorque(const Eigen::VectorXd & tau)
{
  if(tau.size() != robot_.mb().nrDof())
  {
    mc_rtc::log::error_and_throw("[WrenchFunction] Torque target has size {} but {} (nrDof) is expected", tau.size(),
                                 robot_.mb().nrDof());
  }
  torque_ = tau;
  hasTorqueTarget_ = true;
}

sva::ForceVecd WrenchFunction::currentWrench()
{
  computeDynamicJacobian();
  auto tau = robot_.mbc().jointTorque;
  Eigen::VectorXd tau_vec = rbd::sDofToVector(robot_.mb(), tau);
  Eigen::VectorXd wrenchVec_ = dynamicJacobianTranspose() * tau_vec;
  return sva::ForceVecd(wrenchVec_.head<3>(), wrenchVec_.tail<3>());
}

void WrenchFunction::computeDynamicJacobian()
{
  // World-oriented Jacobian at the frame origin (same construction as mc_tvm::RobotFrame::updateJacobian), so that
  // Lambda, Jbar^T and the target wrench share the world orientation used by the tasks
  const auto & bodyPos = robot_.mbc().bodyPosW[frame_->bodyMbcIndex()];
  const Eigen::Matrix3d h = -mc_rbdyn::hat(bodyPos.rotation().transpose() * frame_->X_b_f().translation());
  shortJacMat_ = frameJac_.jacobian(robot_.mb(), robot_.mbc());
  shortJacMat_.bottomRows<3>() += h * shortJacMat_.topRows<3>();
  frameJac_.fullJacobian(robot_.mb(), shortJacMat_, jacMat_);

  rbd::ForwardDynamics fd(robot_.mb());
  fd.computeH(robot_.mb(), robot_.mbc());

  const Eigen::MatrixXd & H = fd.H();

  // 1. Factorize H (SPD)
  Eigen::LDLT<Eigen::MatrixXd> H_ldlt(H);

  // 2. Compute M^{-1} J^T
  Eigen::MatrixXd MinvJt = H_ldlt.solve(jacMat_.transpose());

  // 3. Inverse Cartesian inertia Λ^{-1} = J M^{-1} J^T (+ λ² I)
  Eigen::Matrix6d JMinvJT = jacMat_ * MinvJt;
  JMinvJT.diagonal().array() += damping_ * damping_;

  // Λ = (J M^{-1} J^T + λ² I)^{-1} using LDLT
  cartesianInertiaMat_ = JMinvJT.ldlt().solve(Eigen::Matrix6d::Identity());

  // 4. Compute (J^#)^T = Λ J M^{-1}
  Eigen::MatrixXd JMInv = MinvJt.transpose(); // = J M^{-1}
  dynamicJacMatTranspose_ = cartesianInertiaMat_ * JMInv;
}

void WrenchFunction::updateJacobian()
{
  computeDynamicJacobian();
  splitJacobian(dynamicJacobianTranspose(), tvm_robot_.tau());
}

void WrenchFunction::updateb() // Ax + b = 0
{
  if(hasTorqueTarget_) { wrench_ = sva::ForceVecd(Eigen::Vector6d(dynamicJacMatTranspose_ * torque_)); }
  b_ = -wrench_.vector();
}

} // namespace bmc_tvm
