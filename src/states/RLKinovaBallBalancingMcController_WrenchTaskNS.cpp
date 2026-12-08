#include "RLKinovaBallBalancingMcController_WrenchTaskNS.h"

#include "../RLKinovaBallBalancingMcController.h"

void RLKinovaBallBalancingMcController_WrenchTaskNS::configure(const mc_rtc::Configuration & config) {}

void RLKinovaBallBalancingMcController_WrenchTaskNS::start(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<RLKinovaBallBalancingMcController &>(ctl_);
  ctl.utilsClass.start_rl_state(ctl, "RL_State");
  // Hold the posture the arm has on entry (the policy's settled pose when coming from RL), not the
  // Initial pose: the null-space pull then does not fight the policy at rest
  ctl.compliantPostureTask->reset();
  // setGains, not damping() then stiffness(): stiffness(s) resets the damping to 2 sqrt(s), which with
  // stiffness 0 left the null space with no damping at all
  ctl.compliantPostureTask->setGains(ctl.wrenchNsPostureStiffness, ctl.wrenchNsPostureDamping);
  ctl.solver().addTask(ctl.compliantPostureTask);
  ctl.solver().addTask(ctl.activeWrenchTask());
}

bool RLKinovaBallBalancingMcController_WrenchTaskNS::run(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<RLKinovaBallBalancingMcController &>(ctl_);
  ctl.utilsClass.run_rl_state(ctl);
  ctl.wrenchTaskUpdate();
  if(ctl.wrenchNsPostureStiffness > 0.0)
  {
    // Pull the null space towards the policy's own joint target: the wrench carries the task-space
    // part of the policy, the posture task its null-space part, so the posture no longer drifts
    std::map<std::string, std::vector<double>> target;
    for(size_t i = 0; i < ctl.wrenchPostureJointNames().size(); ++i)
    {
      target[ctl.wrenchPostureJointNames()[i]] = {ctl.q_rl(static_cast<Eigen::Index>(i))};
    }
    ctl.compliantPostureTask->target(target);
  }
  ctl.applyWrenchTarget();
  return false;
}

void RLKinovaBallBalancingMcController_WrenchTaskNS::teardown(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<RLKinovaBallBalancingMcController &>(ctl_);
  ctl.utilsClass.teardown_rl_state(ctl);
  ctl.solver().removeTask(ctl.compliantPostureTask);
  ctl.solver().removeTask(ctl.activeWrenchTask());
}

EXPORT_SINGLE_STATE("RLKinovaBallBalancingMcController_WrenchTaskNS", RLKinovaBallBalancingMcController_WrenchTaskNS)
