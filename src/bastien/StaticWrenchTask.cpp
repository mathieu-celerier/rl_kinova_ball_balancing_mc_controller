// Ported from bastien-muraccioli/mc_rtc master (c319c1faf, 2026-12-04) for the WrenchTask vs StaticWrenchTask
// comparison (2026-12-07). Renamed namespaces (bmc_tvm, bmc_tasks) so it links next to the installed mc_rtc, whose
// own mc_tasks::WrenchTask / mc_tvm::WrenchFunction differ. MetaTaskLoader registrations removed.
/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include "bastien/StaticWrenchTask.h"

#include <mc_tasks/MetaTaskLoader.h>

#include "bastien/StaticWrenchFunction.h"

#include <mc_rtc/gui/Force.h>
#include <mc_rtc/gui/NumberInput.h>

namespace bmc_tasks
{
using namespace ::mc_tasks;

static inline mc_rtc::void_ptr_caster<bmc_tvm::StaticWrenchFunction> tvm_error{};

StaticWrenchTask::StaticWrenchTask(const mc_rbdyn::RobotFrame & frame, double weight, double pinvDamping)
: TrajectoryTaskGeneric(frame.robot().robots(), frame.robot().robotIndex(), 0, weight), frame_(frame)
{
  if(backend_ != Backend::TVM)
  {
    mc_rtc::log::error_and_throw("[StaticWrenchTask] Only implemented for the TVM backend, got {}", backend_);
  }
  finalize<Backend::TVM, bmc_tvm::StaticWrenchFunction>(frame, pinvDamping);
  type_ = "static_wrench";
  name_ = "static_wrench_" + frame.robot().name() + "_" + frame.name();
  isNoneTaskDynamics_ = true;
}

void StaticWrenchTask::reset()
{
  TrajectoryTaskGeneric::reset();
  tvm_error(errorT)->reset();
}

void StaticWrenchTask::load(mc_solver::QPSolver & solver, const mc_rtc::Configuration & config)
{
  TrajectoryTaskGeneric::load(solver, config);
  if(config.has("pinvDamping")) { pinvDamping(config("pinvDamping")); }
  if(config.has("target")) { targetWrench(config("target")); }
}

void StaticWrenchTask::targetTorque(const Eigen::VectorXd & tau)
{ tvm_error(errorT)->targetTorque(tau); }

sva::ForceVecd StaticWrenchTask::targetWrench() const
{ return tvm_error(errorT)->targetWrench(); }

void StaticWrenchTask::targetWrench(const sva::ForceVecd & worldWrench)
{ tvm_error(errorT)->targetWrench(worldWrench); }

sva::ForceVecd StaticWrenchTask::currentWrench()
{ return tvm_error(errorT)->currentWrench(); }

double StaticWrenchTask::pinvDamping() const
{ return tvm_error(errorT)->damping(); }

void StaticWrenchTask::pinvDamping(double lambda)
{ tvm_error(errorT)->damping(lambda); }

Eigen::MatrixXd StaticWrenchTask::staticJacobianTranspose() const
{ return tvm_error(errorT)->staticJacobianTranspose(); }

void StaticWrenchTask::addToLogger(mc_rtc::Logger & logger)
{
  logger.addLogEntry(name_ + "_wrench_current", this, [this]() { return currentWrench(); });
  logger.addLogEntry(name_ + "_wrench_target", this, [this]() { return targetWrench(); });
  logger.addLogEntry(name_ + "_eval", this, [this]() { return eval(); });
  logger.addLogEntry(name_ + "_weight", this, [this]() { return weight(); });
  logger.addLogEntry(name_ + "_dimWeight", this, [this]() { return dimWeight(); });
}

void StaticWrenchTask::addToGUI(mc_rtc::gui::StateBuilder & gui)
{
  MetaTask::addToGUI(gui);
  auto fConf_target = mc_rtc::gui::ForceConfig();
  fConf_target.color = mc_rtc::gui::Color::Blue;
  fConf_target.force_scale = 0.01;
  auto fConf_current = mc_rtc::gui::ForceConfig();
  fConf_current.color = mc_rtc::gui::Color::Yellow;
  fConf_current.force_scale = 0.01;
  gui.addElement({"Tasks", name_, "Wrench"},
                 mc_rtc::gui::Force(
                     "wrench_target", fConf_target, [this]() { return this->targetWrench(); },
                     [this]() { return this->frame_->position(); }),
                 mc_rtc::gui::Force(
                     "wrench", fConf_current, [this]() { return this->currentWrench(); },
                     [this]() { return this->frame_->position(); }));
  gui.addElement(
      {"Tasks", name_, "Gains"},
      mc_rtc::gui::NumberInput(
          "weight", [this]() { return this->weight(); }, [this](const double & w) { this->weight(w); }),
      mc_rtc::gui::NumberInput(
          "pinvDamping", [this]() { return this->pinvDamping(); }, [this](const double & d) { this->pinvDamping(d); }));
}

} // namespace bmc_tasks

