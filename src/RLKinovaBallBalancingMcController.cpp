#include "RLKinovaBallBalancingMcController.h"

#include <RBDyn/FD.h>
#include <RBDyn/FK.h>
#include <RBDyn/Jacobian.h>
#include <RBDyn/MultiBodyConfig.h>
#include <Eigen/Cholesky>
#include <fstream>
#include <Eigen/src/Core/Matrix.h>

#include <mc_rtc/gui/Transform.h>
#include <mc_tvm/Robot.h>
#include <mc_tvm/TorqueFunction.h>
#include <mc_tvm/WrenchFunction.h>

#include <algorithm>

namespace
{

// mc_tvm::TorqueFunction has the same defect as WrenchFunction below: it adds the joint acceleration
// as a variable and never writes that Jacobian block. Found 2026-12-07: in mc_mujoco the block held an
// identity with a zero first entry, so the QP solved tau + qdd = tau_d and sent tau_d - qdd on joints
// 2-7 (exact, logged eval ~0). An acceleration feedback the policy never saw, which made the arm sway
// at ~1 Hz on the QP but not in bypass. The task object is reached through TorqueTask's private pt_
// (a details::TVMTorqueTask, single inheritance from TrajectoryTaskGeneric) and its protected errorT.
template<typename Tag, typename Tag::type M>
struct PrivateMember
{
  friend typename Tag::type get(Tag) { return M; }
};
struct TorqueTaskImpl
{
  using type = mc_rtc::void_ptr mc_tasks::TorqueTask::*;
  friend type get(TorqueTaskImpl);
};
template struct PrivateMember<TorqueTaskImpl, &mc_tasks::TorqueTask::pt_>;

struct TrajectoryTaskErrorAccess : public mc_tasks::TrajectoryTaskGeneric
{
  static mc_rtc::void_ptr & error(mc_tasks::TrajectoryTaskGeneric & t)
  {
    return t.*(&TrajectoryTaskErrorAccess::errorT);
  }
};

// The block itself, with its TVM matrix properties (TVM picks specialised paths from them, so zeroing the
// values alone leaves a block still flagged as whatever it was): Bastien Muraccioli's mc_rtc fix sets both.
struct TorqueFunctionJacobianAccess : public mc_tvm::TorqueFunction
{
  static tvm::internal::MatrixWithProperties & ddqBlock(mc_tvm::TorqueFunction & f, const tvm::VariablePtr & ddq)
  {
    auto & map = f.*(&TorqueFunctionJacobianAccess::jacobian_);
    return map[ddq.get()];
  }
};

// Returns the largest magnitude found in the block (NaN if any), for the log
double zeroTorqueTaskAccelerationJacobian(mc_tasks::TorqueTask & task, mc_rbdyn::Robot & robot)
{
  auto & impl = task.*get(TorqueTaskImpl{});
  auto & generic = *static_cast<mc_tasks::TrajectoryTaskGeneric *>(impl.get());
  auto & f = *static_cast<mc_tvm::TorqueFunction *>(TrajectoryTaskErrorAccess::error(generic).get());
  const auto ddq = tvm::dot(robot.tvmRobot().q(), 2);
  auto & J = TorqueFunctionJacobianAccess::ddqBlock(f, ddq);
  const double found = J.hasNaN() ? std::numeric_limits<double>::quiet_NaN() : J.cwiseAbs().maxCoeff();
  J.setZero();
  J.properties(tvm::internal::MatrixProperties::ZERO);
  return found;
}

// mc_tvm::WrenchFunction declares the joint acceleration as a variable but never writes its Jacobian
// block, and TVM only resizes it on addVariable: the QP multiplies the acceleration by uninitialised
// memory. Whatever the heap left there decides whether the wrench task's first solve succeeds (QLD
// fail code 1 at entry of a wrench state, seemingly at random, more often with more allocations
// around). The function does not depend on the acceleration, so that block must be zero.
struct WrenchFunctionJacobianAccess : public mc_tvm::WrenchFunction
{
  static tvm::internal::MatrixWithProperties & ddqBlock(mc_tvm::WrenchFunction & f, const tvm::VariablePtr & ddq)
  {
    auto & map = f.*(&WrenchFunctionJacobianAccess::jacobian_);
    return map[ddq.get()];
  }
};

struct ZeroedAccelerationWrenchTask : public mc_tasks::WrenchTask
{
  using mc_tasks::WrenchTask::WrenchTask;

  // Returns the largest magnitude found there (NaN if any), for the log
  double zeroAccelerationJacobian(mc_rbdyn::Robot & robot)
  {
    auto & f = *static_cast<mc_tvm::WrenchFunction *>(errorT.get());
    const auto ddq = tvm::dot(robot.tvmRobot().q(), 2);
    // Values and TVM properties both (see TorqueFunctionJacobianAccess): values alone still failed at entry
    auto & J = WrenchFunctionJacobianAccess::ddqBlock(f, ddq);
    const double found = J.hasNaN() ? std::numeric_limits<double>::quiet_NaN() : J.cwiseAbs().maxCoeff();
    J.setZero();
    J.properties(tvm::internal::MatrixProperties::ZERO);
    return found;
  }
};

} // namespace

RLKinovaBallBalancingMcController::RLKinovaBallBalancingMcController(mc_rbdyn::RobotModulePtr rm,
                                                                     double dt,
                                                                     const mc_rtc::Configuration & config)
: mc_control::fsm::Controller(rm, dt, config, Backend::TVM)
{
  config_ = config;
  currentPolicyIndex = size_t(config_("default_policy_index", 0));
  // In-place overload: leaves the member at its default when the key is absent.
  config_("control_frame", controlFrameName);
  // Initialize Constraints
  selfCollisionConstraint->setCollisionsDampers(solver(), {1.2, 70.0});
  solver().removeConstraintSet(dynamicsConstraint);
  dynamicsConstraint = mc_rtc::unique_ptr<mc_solver::DynamicsConstraint>(
      new mc_solver::DynamicsConstraint(robots(), 0, {diPercent_, dsPercent_, 0.0, 1.2, 100.0}, velPercent_, true));
  solver().addConstraintSet(dynamicsConstraint);
  // Remove the default posture task created by the FSM
  solver().removeTask(getPostureTask(robot().name()));

  initializeRobot();
  initializeRLPolicy();
  configureBallSpawn();
  if(config_.has("sim_ft_sensor"))
  {
    auto c = config_("sim_ft_sensor");
    c("enabled", simFtCompensationEnabled_);
    c("force_gain", simFtForceGain_);
    c("remove_calibration_offset", simFtRemoveCalibOffset_);
  }
  if(config_.has("sim_realism"))
  {
    auto c = config_("sim_realism");
    if(c.has("ft_noise"))
    {
      auto n = c("ft_noise");
      n("force_floor", simFtNoise_[0]);
      n("force_slope", simFtNoise_[1]);
      n("couple_floor", simFtNoise_[2]);
      n("couple_slope", simFtNoise_[3]);
    }
    c("ft_delay_steps", simFtDelaySteps_);
    if(c.has("ft_vibration_file"))
    {
      const std::string path = c("ft_vibration_file");
      c("ft_vibration_gain", simFtVibrationGain_);
      std::ifstream f(path);
      Eigen::Vector6d v;
      while(f >> v[0] >> v[1] >> v[2] >> v[3] >> v[4] >> v[5]) { simFtVibration_.push_back(v); }
      if(simFtVibration_.empty()) { mc_rtc::log::error("sim_realism: no samples read from {}", path); }
      else
      {
        mc_rtc::log::info("sim_realism: F/T vibration {} samples ({} s) from {}, gain {}", simFtVibration_.size(),
                          simFtVibration_.size() / 1000.0, path, simFtVibrationGain_);
      }
    }
    if(c.has("friction_compensation"))
    {
      auto f = c("friction_compensation");
      simFricCoulomb_ = f("coulomb");
      simFricViscous_ = f("viscous");
      f("velocity_threshold", simFricVelThreshold_);
      f("smooth_velocity", simFricSmoothVel_);
      f("acceleration_threshold", simFricAccelThreshold_);
      f("apply_on_qp", simFricOnQP_);
    }
  }
  resetFtInertiaFilter();
  if(config_.has("ft_inertia_compensation"))
  {
    auto c = config_("ft_inertia_compensation");
    c("enabled", ftInertiaCompensation);
    c("cutoff_hz", ftInertiaCutoffHz);
  }

  addGui();
  addLog();

  // Kinova Dependant -----
  // mc_kortex reads the datastore's TorqueMode on every tick and it overrides torque_control.mode
  // from etc/mc_kortex.yaml. This used to be hard-coded to "Custom", so the 2026-12-07 15:31 run
  // with mode: feedforward actually ran the custom law (friction compensation added). Set it only
  // when the config asks (kortex_torque_mode: Default | Feedforward | Custom); otherwise the yaml rules.
  if(config_.has("kortex_torque_mode"))
  {
    const std::string mode = config_("kortex_torque_mode");
    datastore().make<std::string>("TorqueMode", mode);
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] Forcing mc_kortex TorqueMode {}", mode);
  }
  else
  {
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] mc_kortex torque mode left to its torque_control.mode");
  }
  datastore().make_call("getPostureTask", [this]() -> mc_tasks::PostureTaskPtr { return postureTask; });
  mc_rtc::log::success("RLKinovaBallBalancingMcController init done");
}

bool RLKinovaBallBalancingMcController::run()
{
  updateFtInertia();
  bool run = manageModeSwitching();
  applySimFrictionOnQP();
  applyTestPush();
  runBallPushSchedule();
  if(byPassQPControl()) // Run RL without taking the QP into account
  {
    return true;
  }
  return run; // Return false if QP fails
}

double RLKinovaBallBalancingMcController::simFrictionCompensation(int i, double q_dot, double qdd_r)
{
  // Stands in for mc_kortex's threshold friction compensation, which the real arm adds to whatever
  // torque the controller sends, but only in simulation (the a400f model has the friction).
  if(simFricCoulomb_.size() != static_cast<Eigen::Index>(jointNames_.size()) || !simulationFtCompensationActive())
  {
    return 0.0;
  }
  if(simFricSmoothVel_ > 0)
  {
    return simFricCoulomb_(i) * std::tanh(q_dot / simFricSmoothVel_) + simFricViscous_(i) * q_dot;
  }
  if(std::abs(q_dot) > simFricVelThreshold_)
  {
    return std::copysign(simFricCoulomb_(i), q_dot) + simFricViscous_(i) * q_dot;
  }
  // mc_kortex's stiction branch (torqueFrictionComputation): below the velocity threshold it pushes
  // the full Coulomb term along the commanded acceleration. alphaD is zero in bypass, so this only
  // ever fires on the QP path.
  if(qdd_r > simFricAccelThreshold_) return simFricCoulomb_(i);
  if(qdd_r < -simFricAccelThreshold_) return -simFricCoulomb_(i);
  return 0.0;
}

void RLKinovaBallBalancingMcController::applySimFrictionOnQP()
{
  // On the real arm mc_kortex adds its friction compensation to whatever torque it receives, QP or
  // bypass. In simulation byPassQPControl adds it itself; this does the same after the QP, so the
  // a400f (frictionloss) model can be used to judge the QP path. Opt-in: sim_realism
  // friction_compensation apply_on_qp: true. The real arm is unaffected (simFrictionCompensation
  // returns 0 outside simulation).
  simFricQP_.setZero(static_cast<Eigen::Index>(jointNames_.size()));
  if(!simFricOnQP_ || !useQP || !isTorqueControl_) return;
  auto & real_robot = realRobot(robots()[0].name());
  int i = 0;
  for(const auto & joint_name : jointNames_)
  {
    const auto jIdx = robot().jointIndexByName(joint_name);
    double q_dot = real_robot.mbc().alpha[jIdx][0];
    double qdd_r = robot().mbc().alphaD[jIdx][0];
    simFricQP_(i) = simFrictionCompensation(i, q_dot, qdd_r);
    robot().mbc().jointTorque[jIdx][0] += simFricQP_(i);
    i++;
  }
}

void RLKinovaBallBalancingMcController::reset(const mc_control::ControllerResetData & reset_data)
{
  mc_control::fsm::Controller::reset(reset_data);

  // By now the interface has registered its datastore calls, so a still-negative answer is the real
  // one and worth stating: the compensation silently not firing is indistinguishable from it not
  // being needed, and on hardware it must not fire.
  if(!simFtCompensationLogged_)
  {
    simFtCompensationLogged_ = true;
    if(simFtCompensationEnabled_ && !simulationFtCompensationActive())
    {
      mc_rtc::log::info("[RLKinovaBallBalancingMcController] Real F/T sensor: using its reading as measured");
    }
  }
}

void RLKinovaBallBalancingMcController::initializeRobot()
{
  useQP = policyConfig()("use_QP", true);
  isTorqueControl_ = policyConfig()("is_torque_control", false);
  if(isTorqueControl_)
  {
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] Using Torque Control mode");
    datastore().make<std::string>("ControlMode", "Torque");
  }
  else
  {
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] Using Position Control mode");
    datastore().make<std::string>("ControlMode", "Position");
  }

  // get the joints order (urdf) depending on the robot used
  robotName_ = robot().name();
  // Remove the floating base joints if they exist
  dofNumber = robot().mb().nrDof();

  q_rl = Eigen::VectorXd::Zero(dofNumber);
  q_zero = Eigen::VectorXd::Zero(dofNumber);
  kp_ = Eigen::VectorXd::Zero(dofNumber);
  kd_ = Eigen::VectorXd::Zero(dofNumber);
  kpBase_ = Eigen::VectorXd::Zero(dofNumber);
  kdBase_ = Eigen::VectorXd::Zero(dofNumber);

  tau_rl_ = Eigen::VectorXd::Zero(dofNumber);

  actionScale = Eigen::VectorXd::Zero(dofNumber);
  currentActionScaled = Eigen::VectorXd::Zero(dofNumber);

  jointNames_ = robot().refJointOrder();

  // Get the gains from the configuration or set default values
  pdGainsRatio_ = policyConfig()("pd_gains_ratio", 1.0);
  std::map<std::string, double> actionScale_map = policyConfig()("action_scale");
  std::map<std::string, double> kp_map = policyConfig()("kp");
  std::map<std::string, double> kd_map = policyConfig()("kd");
  std::map<std::string, double> q0_map = policyConfig()("q0");

  // Get the default posture target from the robot's posture task
  std::shared_ptr<mc_tasks::PostureTask> FSMPostureTask = getPostureTask(robot().name());
  auto posture = FSMPostureTask->posture();
  int i = 0;
  for(const auto & joint_name : jointNames_)
  {
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] Found joint: {}", joint_name);
    if(const auto & t = posture[robot().jointIndexByName(joint_name)]; !t.empty())
    {
      kpBase_[i] = kp_map.at(joint_name);
      kdBase_[i] = kd_map.at(joint_name);
      q_zero[i] = q0_map.at(joint_name);
      q_rl[i] = t[0];
      actionScale[i] = actionScale_map.at(joint_name);
      i++;
    }
  }

  kp_ = pdGainsRatio_ * kpBase_;
  kd_ = sqrt(pdGainsRatio_) * kdBase_;
  // Initialize Task
  torqueJointTask = std::make_shared<mc_tasks::TorqueJointTask>(solver(), robot().robotIndex(), 100.0, 1);
  torqueJointTask->setStiffness(kp_);
  torqueJointTask->setDamping(kd_);
  if(config_("zero_torque_task_ddq_jacobian", true)) // false only to reproduce pre-2026-12-07 behaviour
  {
    const double garbage = zeroTorqueTaskAccelerationJacobian(*torqueJointTask, robot());
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] Zeroed the torque task's acceleration Jacobian (held max "
                      "|value| {})",
                      garbage);
  }

  auto zeroedWrenchTask =
      std::make_shared<ZeroedAccelerationWrenchTask>(controlFrameName, robots(), robot().robotIndex(), 500.0);
  const double garbage = zeroedWrenchTask->zeroAccelerationJacobian(robot());
  if(garbage != 0.0)
  {
    mc_rtc::log::warning("[RLKinovaBallBalancingMcController] Zeroed the wrench task's acceleration Jacobian, which "
                         "held uninitialised memory (max |value| {})",
                         garbage);
  }
  wrenchTask = zeroedWrenchTask;
  wrenchTask_target = sva::ForceVecd::Zero();
  config_("wrench_task_impl", wrenchTaskImpl);
  {
    const auto & frame = robot().frame(controlFrameName);
    // Built only when selected: constructing a TVM function registers it on the robot's update graph
    if(wrenchTaskImpl == "dynamic")
    {
      bWrenchTask = std::make_shared<bmc_tasks::WrenchTask>(frame, 500.0);
      bWrenchTask->name("bastien_wrench");
    }
    if(wrenchTaskImpl == "static")
    {
      bStaticWrenchTask = std::make_shared<bmc_tasks::StaticWrenchTask>(frame, 500.0);
      bStaticWrenchTask->name("bastien_static_wrench");
    }
  }
  if(wrenchTaskImpl != "legacy" && wrenchTaskImpl != "dynamic" && wrenchTaskImpl != "static")
  {
    mc_rtc::log::error_and_throw("[RLKinovaBallBalancingMcController] wrench_task_impl must be legacy, dynamic or static, "
                                 "got {}",
                                 wrenchTaskImpl);
  }
  mc_rtc::log::info("[RLKinovaBallBalancingMcController] Wrench states use the {} wrench task", wrenchTaskImpl);
  wrenchTauD_ = Eigen::VectorXd::Zero(robot().mb().nrDof());

  compliantPostureTask = std::make_shared<mc_tasks::CompliantPostureTask>(solver(), robot().robotIndex(), 1, 1);
  config_("wrench_ns_posture_stiffness", wrenchNsPostureStiffness);
  config_("wrench_ns_posture_damping", wrenchNsPostureDamping);
  config_("wrench_lambda_damping", wrenchLambdaDamping);
}

void RLKinovaBallBalancingMcController::initializeRLPolicy()
{
  // load policy specific configuration
  policyPaths_ = config_("policy_path", std::vector<std::string>{"walking_better_h1.onnx"});
  if(currentPolicyIndex >= policyPaths_.size())
  {
    mc_rtc::log::error_and_throw("default_policy_index {} is out of range: policy_path has {} entries",
                                 currentPolicyIndex, policyPaths_.size());
  }
  // Every policy is loaded here, once. Building an ONNX session takes far longer than a 1 ms tick,
  // so loading on a GUI switch would stall the real-time loop with the arm under its last command.
  loadedPolicies_.resize(policyPaths_.size());
  for(size_t i = 0; i < policyPaths_.size(); ++i)
  {
    loadedPolicies_[i] = loadPolicyFile(i, policyPaths_[i]);
  }
  if(config_("policies").size() < policyPaths_.size())
  {
    mc_rtc::log::info("{} policies share the last of the {} \"policies\" entries", policyPaths_.size(),
                      config_("policies").size());
  }
  configRL();
  currentObservation = Eigen::VectorXd::Zero(rlPolicy->getObservationSize());
  currentAction = Eigen::VectorXd::Zero(rlPolicy->getActionSize());

  resetRLEpisode();
}

void RLKinovaBallBalancingMcController::resetRLEpisode()
{
  // What a training episode starts from: no previous action and every history slot holding the
  // current state. q_rl is left alone: an RL state's first tick recomputes it from this action.
  //
  // Carrying the last action over instead is what made Initial -> RL diverge under the QP:
  // Initial ran the policy without applying it, so its action fed back through the observation
  // alone and wound up to ~300 (balancing needs ~1), and entering RL applied that at once.
  currentAction.setZero();
  currentActionScaled.setZero();

  initializeRLObservation();

  for(int i = 0; i < HISTORY_SIZE; ++i)
  {
    jointPos[i] = jointPos[0];
    jointVel[i] = jointVel[0];
    jointAction[i] = jointAction[0];
    eePos[i] = eePos[0];
    eeQuat[i] = eeQuat[0];
    eeLinVel[i] = eeLinVel[0];
    eeAngVel[i] = eeAngVel[0];
    eeWrench[i] = eeWrench[0];
  }
}

void RLKinovaBallBalancingMcController::initializeRLObservation()
{
  auto & real_robot = realRobot(robots()[0].name());
  Eigen::VectorXd q = Eigen::VectorXd::Zero(dofNumber);
  Eigen::VectorXd q_dot = Eigen::VectorXd::Zero(dofNumber);
  const auto & q_mbc = real_robot.mbc().q;
  const auto & q_dot_mbc = real_robot.mbc().alpha;
  size_t i = 0;
  for(const auto & joint_name : jointNames_)
  {
    size_t mbcIndex = real_robot.mb().jointIndexByName(joint_name);
    if(mbcIndex >= q_mbc.size() || mbcIndex >= q_dot_mbc.size())
    {
      mc_rtc::log::error("Joint '{}' not found in the robot's MBC. Skipping.", joint_name);
      continue;
    }
    if(q_mbc[mbcIndex].empty())
    {
      continue;
    }

    q[i] = q_mbc[mbcIndex][0];
    q_dot[i] = q_dot_mbc[mbcIndex][0];
    i++;
  }

  sva::PTransformd eePosW = real_robot.bodyPosW(controlFrameName);
  Eigen::Vector3d eeCurrentPosition = eePosW.translation();

  Eigen::Vector3d eeCurrentLinearVel = real_robot.bodyVelW(controlFrameName).linear();
  Eigen::Vector3d eeCurrentAngularVel = real_robot.bodyVelW(controlFrameName).angular();

  Eigen::Vector4d eeCurrentOrientation = Eigen::Vector4d::Zero();
  // Eigen::Quaterniond quat = Eigen::Quaterniond(eePosW.rotation()).normalized();
  Eigen::Quaterniond quat = Eigen::Quaterniond(eePosW.rotation().transpose()).normalized();
  eeCurrentOrientation << quat.w(), quat.x(), quat.y(), quat.z();

  // Gravity-compensated, in the sensor frame, force first: exactly what the policy's ee_ft_wrench
  // term reproduces in simulation (mode "mc_rtc_calibrated" -- see ball_balancing_mdp.py's
  // ee_ft_mc_rtc_calibrated_wrench, whose docstring names this call). It returns that quantity
  // un-negated, so nothing is flipped here; the negation this used to carry belonged to the raw
  // wrench() reading it was written against.
  const auto & eeForceSensor = real_robot.forceSensor("EEForceSensor");
  sva::ForceVecd wrench = eeForceSensor.wrenchWithoutGravity(real_robot);
  if(ftInertiaCompensation) { wrench = wrench - ftInertiaWrench_; }
  wrench = applySimulationFtResponse(eeForceSensor, wrench);

  // Negated, because mc_rtc and the training pipeline use opposite sign conventions for this
  // sensor. Measured at a static pose with an empty plate (2026-08-18 log): MuJoCo's own force
  // sensor -- the quantity ball_balancing_mdp.py's ee_ft_wrench term consumes -- reads
  // [ 0.1212  2.9803 -0.4245] N there, while mc_rtc reports [-0.1054 -2.9816  0.4170] N. Same
  // magnitudes, every component flipped.
  //
  // The racquet's own weight cancels under either convention, since the calibration was measured
  // in the same one as the sensor it came from, so an empty plate reads ~0 both ways and no static
  // check catches this. What does not cancel is the external load: writing R for MuJoCo's reading
  // and G for the gravity term, training's observation is gain*R - G ~ +R_ball while mc_rtc's
  // wrenchWithoutGravity is -R + G ~ -R_ball. The ball pushes the observation the wrong way.
  //
  // The simulation response above must stay on the mc_rtc-convention quantity -- it reconstructs
  // the raw reading via wrench() and the calibration offset, both of which are in that convention
  // -- so the flip belongs here, after it, and applies on hardware too: the convention being
  // matched is the policy's, not the robot's.
  wrench = -wrench;
  wrench = applySimulationRealism(wrench, q_dot);

  Eigen::Vector6d eeCurrentWrench = Eigen::Vector6d::Zero();
  eeCurrentWrench.head<3>() = wrench.force();
  eeCurrentWrench.tail<3>() = wrench.couple();

  if(ftTareStepsLeft_ > 0)
  {
    ftTareSum_ += eeCurrentWrench;
    if(--ftTareStepsLeft_ == 0)
    {
      ftObsBias = ftTareSum_ / FT_TARE_STEPS;
      mc_rtc::log::success("F/T observation tared, bias {}", ftObsBias.transpose());
    }
  }
  eeCurrentWrench -= ftObsBias;

  jointPos[0] = q - q_zero;
  jointVel[0] = q_dot;
  jointAction[0] = currentAction;
  eePos[0] = eeCurrentPosition;
  eeQuat[0] = eeCurrentOrientation;
  eeLinVel[0] = eeCurrentLinearVel;
  eeAngVel[0] = eeCurrentAngularVel;
  eeWrench[0] = eeCurrentWrench;

  mc_rtc::log::info("jointPos[0]: {}", jointPos[0].transpose());
  mc_rtc::log::info("jointVel[0]: {}", jointVel[0].transpose());
  mc_rtc::log::info("jointAction[0]: {}", jointAction[0].transpose());
  mc_rtc::log::info("eePos[0]: {}", eePos[0].transpose());
  mc_rtc::log::info("eeQuat[0]: {}", eeQuat[0].transpose());
  mc_rtc::log::info("eeLinVel[0]: {}", eeLinVel[0].transpose());
  mc_rtc::log::info("eeAngVel[0]: {}", eeAngVel[0].transpose());
  mc_rtc::log::info("eeWrench[0]: {}", eeWrench[0].transpose());
}

namespace
{
// ForceSensorCalibData::wfToSensor without the offset. Reimplemented because libmc_rbdyn does not
// export it; updateFtInertia checks it once against wrench() - wrenchWithoutGravity().
sva::ForceVecd payloadWrenchInSensor(const mc_rbdyn::detail::ForceSensorCalibData & calib,
                                     const sva::PTransformd & X_0_p,
                                     const sva::PTransformd & X_p_f,
                                     const Eigen::Vector3d & worldForce)
{
  const sva::PTransformd X_0_ds = calib.X_f_ds * X_p_f * X_0_p;
  sva::PTransformd X_0_vb = calib.X_p_vb * X_0_p;
  X_0_vb.rotation().setIdentity();
  const sva::PTransformd X_vb_ds = X_0_ds * X_0_vb.inv();
  return X_vb_ds.dualMul(sva::ForceVecd(Eigen::Vector3d::Zero(), worldForce));
}
} // namespace

void RLKinovaBallBalancingMcController::resetFtInertiaFilter()
{
  ftInertiaFilterPrimed_ = false;
  ftAccIn_.fill(Eigen::Vector3d::Zero());
  ftAccOut_.fill(Eigen::Vector3d::Zero());
  ftInertiaWrench_ = sva::ForceVecd::Zero();
}

void RLKinovaBallBalancingMcController::updateFtInertia()
{
  auto & real_robot = realRobot(robots()[0].name());
  const auto & fs = real_robot.forceSensor("EEForceSensor");
  const auto & calib = fs.calib();
  if(calib.mass <= 0) { return; }

  // Calibrated payload CoM, and its velocity from the parent body's (bodyVelW is taken at the body
  // origin, in world axes)
  const sva::PTransformd X_0_p = real_robot.bodyPosW(fs.parentBody());
  if(!ftInertiaTransformChecked_)
  {
    ftInertiaTransformChecked_ = true;
    const sva::ForceVecd mine =
        payloadWrenchInSensor(calib, X_0_p, fs.X_p_f(), calib.worldForce.force()) + calib.offset;
    const sva::ForceVecd ref = fs.wrench() - fs.wrenchWithoutGravity(real_robot);
    const double err = (mine - ref).vector().norm();
    if(err > 1e-6)
    {
      mc_rtc::log::error("F/T inertia: payload transform differs from mc_rtc's by {}, compensation disabled", err);
      ftInertiaCompensation = false;
      ftInertiaBroken_ = true;
    }
    else { mc_rtc::log::info("F/T inertia: payload transform matches mc_rtc's gravity compensation"); }
  }
  if(ftInertiaBroken_) { ftInertiaCompensation = false; return; }
  const Eigen::Vector3d p_c = (calib.X_p_vb * X_0_p).translation();
  const sva::MotionVecd v_p = real_robot.bodyVelW(fs.parentBody());
  const Eigen::Vector3d v_c = v_p.linear() + v_p.angular().cross(p_c - X_0_p.translation());
  if(!ftInertiaFilterPrimed_)
  {
    ftComVelPrev_ = v_c;
    ftInertiaFilterPrimed_ = true;
    return;
  }
  const Eigen::Vector3d acc = (v_c - ftComVelPrev_) / timeStep;
  ftComVelPrev_ = v_c;

  const double K = std::tan(M_PI * ftInertiaCutoffHz * timeStep);
  const double norm = 1.0 / (1.0 + std::sqrt(2.0) * K + K * K);
  const double b0 = K * K * norm, b1 = 2 * b0, b2 = b0;
  const double a1 = 2 * (K * K - 1) * norm, a2 = (1 - std::sqrt(2.0) * K + K * K) * norm;
  const Eigen::Vector3d accF = b0 * acc + b1 * ftAccIn_[0] + b2 * ftAccIn_[1] - a1 * ftAccOut_[0] - a2 * ftAccOut_[1];
  ftAccIn_[1] = ftAccIn_[0];
  ftAccIn_[0] = acc;
  ftAccOut_[1] = ftAccOut_[0];
  ftAccOut_[0] = accF;

  // Accelerating by a reads like gravity g - a, so the extra term is the calibration's gravity
  // wrench with the world force replaced by -m a. Its sign follows worldForce's own convention.
  const Eigen::Vector3d gConv = calib.worldForce.force() / calib.mass;
  const double sign = gConv.z() < 0 ? 1.0 : -1.0;
  ftInertiaWrench_ = payloadWrenchInSensor(calib, X_0_p, fs.X_p_f(), -sign * calib.mass * accF);
}

void RLKinovaBallBalancingMcController::requestFtTare()
{
  // The observation is only refreshed at policy steps, so the average is taken over those
  if(!rlStateActive)
  {
    mc_rtc::log::warning("F/T tare not started: the observation only updates in an RL state");
    return;
  }
  ftTareSum_.setZero();
  ftTareStepsLeft_ = FT_TARE_STEPS;
  mc_rtc::log::info("F/T tare: averaging the next {} observation steps, keep the plate empty", FT_TARE_STEPS);
}

size_t RLKinovaBallBalancingMcController::policyConfigIndex() const
{
  return std::min(currentPolicyIndex, config_("policies").size() - 1);
}

void RLKinovaBallBalancingMcController::switchPolicy(int policyIndex, bool reloadFromDisk)
{
  if(policyIndex < 0 || policyIndex >= static_cast<int>(policyPaths_.size()))
  {
    mc_rtc::log::error("Invalid policy index: {}", policyIndex);
    return;
  }
  if(rlStateActive)
  {
    mc_rtc::log::error("Policy not switched: leave the RL state first (Initial holds the arm), then switch");
    return;
  }

  mc_rtc::log::info("Switching from policy [{}] to policy [{}]", currentPolicyIndex, policyIndex);
  if(reloadFromDisk)
  {
    // Outside the RL states only (checked above): this blocks the loop for the whole load.
    try
    {
      loadedPolicies_[size_t(policyIndex)] = loadPolicyFile(size_t(policyIndex), policyPaths_[size_t(policyIndex)]);
    }
    catch(const std::exception &)
    {
      mc_rtc::log::error("Reload failed, keeping the previously loaded copy");
    }
  }
  currentPolicyIndex = size_t(policyIndex);

  // Update policy-specific boolean flags
  useQP = policyConfig()("use_QP", true);
  isTorqueControl_ = policyConfig()("is_torque_control", false);
  if(isTorqueControl_)
    datastore().get<std::string>("ControlMode") = "Torque";
  else
    datastore().get<std::string>("ControlMode") = "Position";

  configRL();

  // Update PD gains
  pdGainsRatio_ = policyConfig()("pd_gains_ratio", 1.0);
  std::map<std::string, double> kp_map = policyConfig()("kp");
  std::map<std::string, double> kd_map = policyConfig()("kd");
  std::map<std::string, double> q0_map = policyConfig()("q0");
  std::map<std::string, double> actionScale_map = policyConfig()("action_scale");

  for(int i = 0; i < dofNumber; ++i)
  {
    // Same order initializeRobot() filled these vectors in. Not mb().joint(i + 1): kinova_bota_plate
    // has a fixed joint between Root and joint_1, so that shifted every value one joint down - q0,
    // gains and action scale alike - and the arm swung to a nonsense posture on every switch.
    const auto & jName = jointNames_[size_t(i)];
    if(kp_map.count(jName))
    {
      kpBase_(i) = kp_map[jName];
    }
    if(kd_map.count(jName))
    {
      kdBase_(i) = kd_map[jName];
    }
    if(q0_map.count(jName))
    {
      q_zero[i] = q0_map[jName];
    }
    if(actionScale_map.count(jName))
    {
      actionScale[i] = actionScale_map[jName];
    }
  }
  // Update PD gains
  kp_ = pdGainsRatio_ * kpBase_;
  kd_ = sqrt(pdGainsRatio_) * kdBase_;
  torqueJointTask->setStiffness(kp_);
  torqueJointTask->setDamping(kd_);
}

bool RLKinovaBallBalancingMcController::byPassQPControl()
{
  if(useQP) return false; // QP is not bypassed, do nothing
  if(!isTorqueControl_)
  {
    mc_rtc::log::warning("[RLKinovaBallBalancingMcController] QP can't be bypassed in position control mode.");
    mc_rtc::log::warning("[RLKinovaBallBalancingMcController] QP is enforced.");
    return false;
  }

  robot().forwardKinematics();
  robot().forwardVelocity();
  robot().forwardAcceleration();

  auto & real_robot = realRobot(robots()[0].name());

  int i = 0;
  for(const auto & joint_name : jointNames_)
  {
    double q = real_robot.mbc().q[robot().jointIndexByName(joint_name)][0];
    double q_dot = real_robot.mbc().alpha[robot().jointIndexByName(joint_name)][0];
    tau_rl_(i) = kp_(i) * (q_rl(i) - q) - kd_(i) * q_dot;
    tau_rl_(i) += simFrictionCompensation(i, q_dot);
    // The QP bounds the torque by the robot module's limits (95 / 45 N.m); bypassing it must not
    // drop them. Without this, nullspace_free 7000's first action from Initial asked for 174 N.m on
    // joint 3 and threw the arm (2026-10-28 17:22); mc_mujoco hid it by clipping at the motors.
    const auto jIdx = robot().jointIndexByName(joint_name);
    tau_rl_(i) = std::clamp(tau_rl_(i), robot().tl()[jIdx][0], robot().tu()[jIdx][0]);
    robot().mbc().jointTorque[jIdx][0] = tau_rl_(i);
    i++;
  }
  return true;
}

void RLKinovaBallBalancingMcController::toggleQPControl()
{
  // Which path the policy takes is a property of the state, not a flag that can be flipped under
  // it: the policy only reaches the QP through torqueJointTask, and only the RL state adds that
  // task and feeds it q_rl. Flipping useQP inside RLWithoutQP therefore handed the arm to a QP
  // with nothing tracking the policy -- the actions kept being computed and went nowhere, and the
  // arm drifted away for as long as it was left alone (the racquet passed the vertical, pointing
  // at the ground, ~30 s after the toggle). So switch states instead; the two RL states differ in
  // exactly this, and each sets useQP itself on entry.
  //
  // Entering an RL state respawns the ball unless that is unchecked in the GUI, so a switch
  // restarts the balancing attempt rather than continuing the current one.
  const std::string & current = executor_.state();
  if(current == "RLKinovaBallBalancingMcController_RLWithoutQP")
  {
    resume("RLKinovaBallBalancingMcController_RL");
    return;
  }
  if(current == "RLKinovaBallBalancingMcController_RL")
  {
    resume("RLKinovaBallBalancingMcController_RLWithoutQP");
    return;
  }
  // Everywhere else the flag is still meaningful: Initial and the WrenchTask states drive the QP
  // through tasks of their own, so they keep working whichever way it is set.
  useQP = !useQP;
}

void RLKinovaBallBalancingMcController::addLog()
{
  // Robot State variables
  logger().addLogEntry("RLKinovaBallBalancingMcController_ftInertiaWrench", [this]() -> const sva::ForceVecd & { return ftInertiaWrench_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_ballPush",
                       [this]() { return Eigen::Vector3d(ballPushLogTime_, ballPushLogSpeed_, ballPushLogAngle_); });
  logger().addLogEntry("RLKinovaBallBalancingMcController_ftInertiaCompensation", [this]() { return ftInertiaCompensation; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_ftObsBias", [this]() -> const Eigen::Vector6d & { return ftObsBias; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_kp_base", [this]() { return kpBase_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_kd_base", [this]() { return kdBase_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_kp_current", [this]() { return kp_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_kd_current", [this]() { return kd_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_pd_gains_ratio", [this]() { return pdGainsRatio_; });

  // RL variables
  logger().addLogEntry("RLKinovaBallBalancingMcController_RL_q", [this]() { return q_rl; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_RL_qZero", [this]() { return q_zero; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_RL_currentObservation",
                       [this]() { return currentObservation; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_RL_currentAction", [this]() { return currentAction; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_RL_tau", [this]() { return tau_rl_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_simFrictionQP", [this]() { return simFricQP_; });

  // Controller state variables
  logger().addLogEntry("RLKinovaBallBalancingMcController_useQP", [this]() { return useQP; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_wrenchTaskSpaceErrorOnly",
                       [this]() { return wrenchTaskSpaceErrorOnly; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_wrenchTaskNullspaceError",
                       [this]() -> const Eigen::VectorXd & { return wrenchTaskNullspaceError_; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_testPushActive", [this]() { return testPushRemaining_ > 0.0; });
  logger().addLogEntry("RLKinovaBallBalancingMcController_testPushForce", [this]() { return testPushForce_; });
  // Simulated ball pose (mc_mujoco's <ball>::GetPosW; identity when not simulated), for replay videos
  logger().addLogEntry("RLKinovaBallBalancingMcController_simBallPose",
                       [this]()
                       {
                         const auto call = ballObjectName_ + "::GetPosW";
                         if(!datastore().has(call)) { return sva::PTransformd::Identity(); }
                         return datastore().call<sva::PTransformd>(call);
                       });
  logger().addLogEntry("RLKinovaBallBalancingMcController_isTorqueControl", [this]() { return isTorqueControl_; });

  // Raw sensor reading alongside the compensated one in eeWrench_0: without it there is no way to
  // tell from a log whether the simulation compensation fired, or what it did.
  logger().addLogEntry("RLKinovaBallBalancingMcController_eeWrench_raw",
                       [this]() -> Eigen::Vector6d
                       {
                         const auto & fs = realRobot(robots()[0].name()).forceSensor("EEForceSensor");
                         Eigen::Vector6d w = Eigen::Vector6d::Zero();
                         w.head<3>() = fs.wrench().force();
                         w.tail<3>() = fs.wrench().couple();
                         return w;
                       });
  logger().addLogEntry("RLKinovaBallBalancingMcController_simFtCompensation",
                       [this]() { return simDetected_ == 1; });

  // Log observation
  for(int i = 0; i < HISTORY_SIZE; ++i)
  {
    logger().addLogEntry("RLKinovaBallBalancingMcController_eePos_" + std::to_string(i),
                         [this, i]() { return eePos[i]; });
    logger().addLogEntry("RLKinovaBallBalancingMcController_eeLinVel_" + std::to_string(i),
                         [this, i]() { return eeLinVel[i]; });
    logger().addLogEntry("RLKinovaBallBalancingMcController_eeAngVel_" + std::to_string(i),
                         [this, i]() { return eeAngVel[i]; });
    logger().addLogEntry("RLKinovaBallBalancingMcController_eeQuat_" + std::to_string(i),
                         [this, i]() { return eeQuat[i]; });
    logger().addLogEntry("RLKinovaBallBalancingMcController_eeWrench_" + std::to_string(i),
                         [this, i]() { return eeWrench[i]; });
  }
}

void RLKinovaBallBalancingMcController::addGui()
{
  gui()->addElement(
      {"RLKinovaBallBalancingMcController", "Policy"},
      mc_rtc::gui::Label("Current policy",
                         [this]() -> const std::string & { return policyPaths_[currentPolicyIndex]; }),
      mc_rtc::gui::ComboInput(
          "Select policy", policyPaths_, [this]() -> const std::string & { return policyPaths_[currentPolicyIndex]; },
          [this](const std::string & selected) { // Capture config by VALUE (makes a safe copy)
            // Find the index of the selected policy
            auto it = std::find(policyPaths_.begin(), policyPaths_.end(), selected);
            if(it != policyPaths_.end())
            {
              int newIndex = static_cast<int>(std::distance(policyPaths_.begin(), it));
              mc_rtc::log::info("User requested policy switch to [{}]: {}", newIndex, selected);
              // Switch to new policy without reinitializing robot
              switchPolicy(newIndex);
            }
          }),
      mc_rtc::gui::Button("Reload current policy",
                          [this]()
                          {
                            mc_rtc::log::info("User requested to reload current policy [{}]", currentPolicyIndex);
                            switchPolicy(int(currentPolicyIndex), true);
                          }));

  // Add PD gains ratio slider
  gui()->addElement({"RLKinovaBallBalancingMcController", "PD Gains"},
                    mc_rtc::gui::NumberSlider(
                        "PD Gains Ratio", [this]() { return pdGainsRatio_; },
                        [this](double v)
                        {
                          pdGainsRatio_ = v;
                          kp_ = pdGainsRatio_ * kpBase_;
                          kd_ = sqrt(pdGainsRatio_) * kdBase_;
                          torqueJointTask->setStiffness(kp_);
                          torqueJointTask->setDamping(kd_);
                        },
                        0.0, 2.0),
                    mc_rtc::gui::Label("Current kp", kp_), mc_rtc::gui::Label("Current kd", kd_));

  gui()->addElement({"RLKinovaBallBalancingMcController", "F/T tare"},
                    mc_rtc::gui::Button("Tare F/T observation (empty plate, in RL)", [this]() { requestFtTare(); }),
                    mc_rtc::gui::Button("Clear F/T tare",
                                        [this]()
                                        {
                                          ftTareStepsLeft_ = 0;
                                          ftObsBias.setZero();
                                          mc_rtc::log::info("F/T observation tare cleared");
                                        }),
                    mc_rtc::gui::ArrayLabel("Bias", {"Fx", "Fy", "Fz", "Tx", "Ty", "Tz"},
                                            [this]() -> const Eigen::Vector6d & { return ftObsBias; }));

  gui()->addElement({"RLKinovaBallBalancingMcController", "F/T inertia"},
                    mc_rtc::gui::Checkbox(
                        "Remove payload inertia (not in training)", [this]() { return ftInertiaCompensation; },
                        [this]()
                        {
                          ftInertiaCompensation = !ftInertiaCompensation;
                          mc_rtc::log::info("F/T inertia compensation {}", ftInertiaCompensation ? "on" : "off");
                        }),
                    mc_rtc::gui::NumberInput(
                        "Cutoff (Hz)", [this]() { return ftInertiaCutoffHz; },
                        [this](double v)
                        {
                          ftInertiaCutoffHz = std::clamp(v, 1.0, 100.0);
                          resetFtInertiaFilter();
                        }),
                    mc_rtc::gui::ArrayLabel("Inertial force (sensor frame)", {"Fx", "Fy", "Fz"},
                                            [this]() -> Eigen::Vector3d { return ftInertiaWrench_.force(); }));

  gui()->addElement({"RLKinovaBallBalancingMcController", "Ball"},
                    mc_rtc::gui::Button("Respawn ball on plate", [this]() { spawnBall(); }),
                    mc_rtc::gui::NumberInput(
                        "Push speed (m/s)", [this]() { return ballPushGuiSpeed_; },
                        [this](double v) { ballPushGuiSpeed_ = v; }),
                    mc_rtc::gui::NumberInput(
                        "Push angle in control frame (deg)", [this]() { return ballPushGuiAngle_; },
                        [this](double v) { ballPushGuiAngle_ = v; }),
                    mc_rtc::gui::Button("Push ball (sim)", [this]() { pushBall(ballPushGuiSpeed_, ballPushGuiAngle_); }),
                    mc_rtc::gui::Checkbox(
                        "Respawn on RL state entry", [this]() { return spawnBallOnRLState; },
                        [this]() { spawnBallOnRLState = !spawnBallOnRLState; }));

  gui()->addElement({"RLKinovaBallBalancingMcController", "Wrench task"},
                    mc_rtc::gui::Checkbox(
                        "Task-space part of the policy error only", [this]() { return wrenchTaskSpaceErrorOnly; },
                        [this]()
                        {
                          wrenchTaskSpaceErrorOnly = !wrenchTaskSpaceErrorOnly;
                          mc_rtc::log::info("Wrench task: {}", wrenchTaskSpaceErrorOnly
                                                                   ? "task-space part of the policy error only"
                                                                   : "full joint error (null-space part leaks)");
                        }),
                    mc_rtc::gui::NumberInput(
                        "Null-space posture stiffness (WrenchTaskNS)", [this]() { return wrenchNsPostureStiffness; },
                        [this](double k)
                        {
                          wrenchNsPostureStiffness = std::max(0.0, k);
                          compliantPostureTask->setGains(wrenchNsPostureStiffness, wrenchNsPostureDamping);
                        }),
                    mc_rtc::gui::NumberInput(
                        "Null-space posture damping (WrenchTaskNS)", [this]() { return wrenchNsPostureDamping; },
                        [this](double d)
                        {
                          wrenchNsPostureDamping = std::max(0.0, d);
                          compliantPostureTask->setGains(wrenchNsPostureStiffness, wrenchNsPostureDamping);
                        }),
                    mc_rtc::gui::NumberInput(
                        "Lambda inverse damping", [this]() { return wrenchLambdaDamping; },
                        [this](double d) { wrenchLambdaDamping = std::max(0.0, d); }));
  gui()->addElement({"RLKinovaBallBalancingMcController", "Test push (simulation only)"},
                    mc_rtc::gui::ArrayInput(
                        "Force on forearm_link, world [N]", {"fx", "fy", "fz"},
                        [this]() -> const Eigen::Vector3d & { return testPushForce_; },
                        [this](const Eigen::Vector3d & f) { testPushForce_ = f; }),
                    mc_rtc::gui::NumberInput(
                        "Duration [s]", [this]() { return testPushDuration_; },
                        [this](double d) { testPushDuration_ = std::max(d, 0.0); }),
                    mc_rtc::gui::Button("Push",
                                        [this]()
                                        {
                                          if(!datastore().has(ballObjectName_ + "::SetPosW"))
                                          {
                                            mc_rtc::log::error("Test push refused: not running in mc_mujoco");
                                            return;
                                          }
                                          testPushRemaining_ = testPushDuration_;
                                        }));

  gui()->addElement({"ControlMode"},
                    mc_rtc::gui::Button("Switch Control Mode",
                                        [this]()
                                        {
                                          controlModeChanged_ = true;
                                          isTorqueControl_ = !isTorqueControl_;
                                        }),
                    mc_rtc::gui::Label("Current Control Mode",
                                       [this]() { return isTorqueControl_ ? "Torque Control" : "Position Control"; }),
                    mc_rtc::gui::Button("Toggle QP Control", [this]() { toggleQPControl(); }),
                    mc_rtc::gui::Label("QP Control", [this]() { return useQP ? "Enforced" : "Bypassed"; }));
}

std::unique_ptr<RLPolicyInterface> RLKinovaBallBalancingMcController::loadPolicyFile(size_t index,
                                                                                    const std::string & path)
{
  mc_rtc::log::info("Loading RL policy [{}]: {}", index, path);
  std::unique_ptr<RLPolicyInterface> policy;
  try
  {
    policy = std::make_unique<RLPolicyInterface>(path);
  }
  catch(const std::exception & e)
  {
    mc_rtc::log::error_and_throw("Failed to load RL policy: {}", e.what());
  }
  mc_rtc::log::success("RL policy [{}] loaded successfully", index);
  return policy;
}

void RLKinovaBallBalancingMcController::configRL()
{
  rlPolicy = loadedPolicies_[currentPolicyIndex].get();
  mc_rtc::log::info("Using RL policy [{}]: {}", currentPolicyIndex, policyPaths_[currentPolicyIndex]);
  // Initialize observation vector with the correct size from the loaded policy
  currentObservation = Eigen::VectorXd::Zero(rlPolicy->getObservationSize());
  mc_rtc::log::info("Initialized observation vector with size: {}", rlPolicy->getObservationSize());
  currentAction = Eigen::VectorXd::Zero(rlPolicy->getActionSize());
  mc_rtc::log::info("Initialized action vector with size: {}", rlPolicy->getActionSize());
  policyStepSize = policyConfig()("policy_step_size", 0.01);

  int physicsStepSize = policyConfig()("physics_step_size", 0.001);
  if(physicsStepSize - timeStep > 1e-6)
  {
    mc_rtc::log::warning("Physics step size ({:.3f} s) is larger than controller time step ({:.3f} s). This may cause "
                         "issues with the policy. Consider fixing the controller time step.",
                         physicsStepSize, timeStep);
  }
}

bool RLKinovaBallBalancingMcController::manageModeSwitching()
{
  if(controlModeChanged_)
  {
    if(isTorqueControl_)
    {
      mc_rtc::log::info("Switching to Torque Control");
      datastore().assign<std::string>("ControlMode", "Torque");
    }
    else
    {
      mc_rtc::log::info("Switching to Position Control");
      datastore().assign<std::string>("ControlMode", "Position");
    }
    controlModeChanged_ = false;
  }

  if(isTorqueControl_)
  {
    return mc_control::fsm::Controller::run(mc_solver::FeedbackType::ClosedLoopIntegrateReal);
  }
  else
  {
    return mc_control::fsm::Controller::run();
  }
}

void RLKinovaBallBalancingMcController::configureBallSpawn()
{
  if(!config_.has("ball_spawn"))
  {
    return;
  }
  auto c = config_("ball_spawn");
  // In-place overloads: every key is optional and leaves the member at its default when absent.
  c("enabled", spawnBallOnRLState);
  c("object", ballObjectName_);
  c("ball_radius", ballRadius_);
  c("clearance", ballSpawnClearance_);
  c("head_centre", ballHeadCentre_);
  c("head_semi_axes", ballHeadSemiAxes_);
  if(config_.has("ball_push"))
  {
    auto p = config_("ball_push");
    p("schedule", ballPushSchedule_);
    p("force_schedule", ballForceSchedule_);
    p("start", ballPushStart_);
    p("period", ballPushPeriod_);
    p("settle", ballPushSettle_);
    mc_rtc::log::info("ball_push: {} velocity + {} force pushes, start {} s, period {} s, settle {} s", ballPushSchedule_.size(), ballForceSchedule_.size(),
                      ballPushStart_, ballPushPeriod_, ballPushSettle_);
  }
}

bool RLKinovaBallBalancingMcController::simulationFtCompensationActive()
{
  if(!simFtCompensationEnabled_) { return false; }

  // mc_mujoco registers <robot>::SetPosW and <robot>::SetPDGains for every simulated robot in
  // MjSimImpl::makeDatastoreCalls, unconditionally. Neither exists on the real robot, and unlike
  // the <object>::SetPosW call spawnBall() keys off, these do not depend on anything being declared
  // in mc_mujoco.yaml - so this asks about the interface, not about the scene.
  //
  // A negative answer is deliberately never cached. This is first reached from the constructor, via
  // initializeRLPolicy(), and mc_mujoco only calls makeDatastoreCalls() *after* MCGlobalController
  // is built (mj_sim.cpp: 767 constructs, 771 registers, 791 init()). Latching "not simulation"
  // there would silently disable the compensation for the entire run - which is precisely the
  // failure this whole block exists to fix, so it must not be reintroduced by the detection itself.
  if(simDetected_ != 1 && datastore().has(robot().name() + "::SetPDGains"))
  {
    simDetected_ = 1;
    mc_rtc::log::info("[RLKinovaBallBalancingMcController] Simulated F/T sensor: applying the trained sensor "
                      "response (force gain {}{})",
                      simFtForceGain_, simFtRemoveCalibOffset_ ? ", calibration offset removed" : "");
  }
  return simDetected_ == 1;
}

sva::ForceVecd RLKinovaBallBalancingMcController::applySimulationFtResponse(const mc_rbdyn::ForceSensor & fs,
                                                                           const sva::ForceVecd & calibrated)
{
  if(!simulationFtCompensationActive()) { return calibrated; }

  // The policy reads what a *Bota* would report, because that is what it was trained on:
  // ball_balancing_mdp.py's ee_ft_wrench term runs MuJoCo's exact wrench through
  // apply_ft_sensor_response before compensating gravity. MuJoCo's own sensor is ideal, so in
  // simulation that model has to be added back here or the observation is not the one the policy
  // learned. On hardware it must NOT be: the sensor already behaves this way physically, and
  // applying it twice would be the same error with the opposite sign.
  //
  // Two corrections, and both have to happen on the raw reading, before gravity compensation -
  // that is where they happen on hardware, and the compensation is a subtraction, so correcting
  // the wrong side of it does not commute. Working backwards from what mc_rtc hands us:
  //
  //   calibrated = raw - wfToSensor            (ForceSensor::wrenchWithoutGravity)
  //   wfToSensor = offset + gravity            (ForceSensorCalibData::wfToSensor)
  //   wanted     = gain * raw - gravity
  //              = calibrated + offset - (1 - gain) * raw
  //
  // 1. The offset. It is a *measured* sensor bias, and MuJoCo's sensor has none for it to cancel,
  //    so subtracting it injects a constant error instead of removing one - here it is nearly 3 N,
  //    against a 0.64 N ball. The training term omits it for exactly this reason. Adding it back
  //    leaves gravity as the only thing compensated, which is what the policy saw.
  // 2. The force gain. The real sensor reads ~3.7 % low, and the calibration file was measured on
  //    hardware, so it holds 0.9633 * true_mass. Subtracting that measured gravity from an
  //    unscaled MuJoCo force over-subtracts by 3.7 % of the payload - about 0.11 N standing, plus
  //    3.7 % of the ball's own weight. The couple channel keeps unit gain: the residuals against
  //    the rigid model show no measurable error there, and the training model scales force only.
  // 3. The sensor frame. MuJoCo reports at the *model* sensor site, while mc_rtc's calibration
  //    resolves gravity in the *actual* sensor frame -- the two differ by the misalignment the
  //    calibration carries as X_f_ds (about 1 deg here). On hardware there is no such split: the
  //    Bota reports in its own physical frame, which is the actual one. The training term rotates
  //    MuJoCo's reading by the same X_f_ds for this reason, so the raw contribution below is
  //    rotated to match; left unrotated it leaves ~0.06 N on a 3 N reading, ~9 % of the ball.
  //
  // Writing R for MuJoCo's reading, A for that rotation, K for `calibrated` and W = fs.wrench():
  //
  //   wanted = gain * (A R) - gravity  =  K + offset - W + gain * (A W)
  //
  // which is what this returns (unit gain on the couple). With A = I it collapses to
  // K + offset - (1 - gain) * W, the form this had before the rotation was accounted for.
  sva::ForceVecd wrench = calibrated;
  if(simFtRemoveCalibOffset_) { wrench = wrench + fs.offset(); }
  const sva::ForceVecd & raw = fs.wrench();
  const Eigen::Matrix3d & R_f_ds = fs.calib().X_f_ds.rotation();
  return sva::ForceVecd(wrench.couple() - raw.couple() + R_f_ds * raw.couple(),
                        wrench.force() - raw.force() + simFtForceGain_ * (R_f_ds * raw.force()));
}

sva::ForceVecd RLKinovaBallBalancingMcController::applySimulationRealism(const sva::ForceVecd & wrench,
                                                                        const Eigen::VectorXd & q_dot)
{
  if(!simulationFtCompensationActive()) { return wrench; }
  sva::ForceVecd out = wrench;
  if(simFtNoise_.any())
  {
    const double speed = q_dot.norm();
    std::normal_distribution<double> n(0.0, 1.0);
    const double sf = simFtNoise_[0] + simFtNoise_[1] * speed;
    const double sc = simFtNoise_[2] + simFtNoise_[3] * speed;
    out = out + sva::ForceVecd(Eigen::Vector3d(n(simRng_), n(simRng_), n(simRng_)) * sc,
                               Eigen::Vector3d(n(simRng_), n(simRng_), n(simRng_)) * sf);
  }
  if(!simFtVibration_.empty())
  {
    const size_t i = static_cast<size_t>(simFtVibrationTime_ * 1000.0) % simFtVibration_.size();
    const Eigen::Vector6d & v = simFtVibration_[i];
    out = out + sva::ForceVecd(v.tail<3>(), v.head<3>()) * simFtVibrationGain_;
    simFtVibrationTime_ += policyStepSize;
  }
  if(simFtDelaySteps_ > 0)
  {
    simFtDelayBuffer_.push_back(out);
    while(static_cast<int>(simFtDelayBuffer_.size()) > simFtDelaySteps_ + 1) { simFtDelayBuffer_.pop_front(); }
    out = simFtDelayBuffer_.front();
  }
  return out;
}

void RLKinovaBallBalancingMcController::spawnBall()
{
  // mc_mujoco registers <object>::SetPosW for every entry of the `objects` map in
  // ~/.config/mc_rtc/mc_mujoco/mc_mujoco.yaml (mj_sim.cpp: makeDatastoreCalls). The call is absent
  // on the real robot, and in simulation when the ball is simply not declared - neither is an
  // error here, so warn once and carry on rather than throwing from an FSM state entry.
  const auto setPosW = ballObjectName_ + "::SetPosW";
  if(!datastore().has(setPosW))
  {
    if(!ballSpawnUnavailableWarned_)
    {
      mc_rtc::log::warning("[RLKinovaBallBalancingMcController] No {} datastore call: not respawning the ball. Declare "
                           "the object in ~/.config/mc_rtc/mc_mujoco/mc_mujoco.yaml to enable it.",
                           setPosW);
      ballSpawnUnavailableWarned_ = true;
    }
    return;
  }

  // Where the ball goes: the highest point of the plate head, plus one ball radius and a small gap.
  //
  // The head is modelled as the ellipsoid {c + S u, ||u|| = 1} with c = ballHeadCentre_ and
  // S = diag(ballHeadSemiAxes_) in the control frame. The point of that ellipsoid furthest along a
  // direction d is c + S (S d)/||S d||. Computing it from the plate's current orientation, instead
  // of applying a fixed offset, keeps the drop point on top of the head whatever the tilt is - the
  // policy is free to be off the nominal posture when the state is entered.
  //
  // Poses come from the real robot: that is what MuJoCo actually simulates, and the ball is being
  // placed in MuJoCo's world.
  const auto & real_robot = realRobot(robots()[0].name());
  const sva::PTransformd & X_0_p = real_robot.bodyPosW(controlFrameName);
  // sva stores rotations as world -> body, hence E_0_p for world quantities and its transpose to
  // bring body quantities back to the world.
  const Eigen::Matrix3d & E_0_p = X_0_p.rotation();
  const Eigen::Vector3d up_p = E_0_p * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d top_p =
      ballHeadCentre_ + ballHeadSemiAxes_.cwiseProduct(ballHeadSemiAxes_.cwiseProduct(up_p).normalized());

  Eigen::Vector3d ballPos = X_0_p.translation() + E_0_p.transpose() * top_p;
  ballPos.z() += ballRadius_ + ballSpawnClearance_;

  // Identity rotation: the ball is a sphere, and SetPosW zeroes its linear and angular velocities,
  // so this is a clean respawn rather than a teleport of a moving body.
  const sva::PTransformd X_0_ball(ballPos);
  datastore().call<void, const sva::PTransformd &>(setPosW, X_0_ball);
  mc_rtc::log::info("[RLKinovaBallBalancingMcController] Respawned '{}' at [{:.3f}, {:.3f}, {:.3f}]", ballObjectName_,
                    ballPos.x(), ballPos.y(), ballPos.z());
}

void RLKinovaBallBalancingMcController::pushBall(double speed, double angleDeg)
{
  const auto setVelW = ballObjectName_ + "::SetVelW";
  const auto getPosW = ballObjectName_ + "::GetPosW";
  if(!datastore().has(setVelW) || !datastore().has(getPosW))
  {
    mc_rtc::log::error("[RLKinovaBallBalancingMcController] No {}: ball push needs the patched mc_mujoco", setVelW);
    return;
  }
  const auto & real_robot = realRobot(robots()[0].name());
  const sva::PTransformd & X_0_p = real_robot.bodyPosW(controlFrameName);
  const Eigen::Matrix3d E_p_0 = X_0_p.rotation().transpose(); // body -> world
  const double a = angleDeg * M_PI / 180.0;
  const Eigen::Vector3d d = E_p_0 * Eigen::Vector3d(std::cos(a), std::sin(a), 0.0);
  const Eigen::Vector3d n = E_p_0 * Eigen::Vector3d::UnitZ();
  const sva::PTransformd X_0_b = datastore().call<sva::PTransformd>(getPosW);
  // Plate velocity at the ball's position, so the push is relative to the (possibly moving) plate
  const sva::MotionVecd v_p = real_robot.bodyVelW(controlFrameName);
  const Eigen::Vector3d v_plate = v_p.linear() + v_p.angular().cross(X_0_b.translation() - X_0_p.translation());
  const Eigen::Vector3d v_rel = speed * d;
  const Eigen::Vector3d w_world = n.cross(v_rel) / ballRadius_ + v_p.angular(); // rolling on the plate
  // MuJoCo free joint: linear in world axes, angular in the body frame; sva rotation is world -> body
  const sva::MotionVecd v_ball(X_0_b.rotation() * w_world, v_plate + v_rel);
  datastore().call<void, const sva::MotionVecd &>(setVelW, v_ball);
  ballPushLogSpeed_ = speed;
  ballPushLogAngle_ = angleDeg;
  ballPushLogTime_ = ballPushClock_;
  mc_rtc::log::info("[RLKinovaBallBalancingMcController] Pushed '{}' at {:.2f} m/s, {:.0f} deg", ballObjectName_, speed,
                    angleDeg);
}

void RLKinovaBallBalancingMcController::forcePushBall(double force, double duration, double angleDeg)
{
  const auto setForceW = ballObjectName_ + "::SetForceW";
  if(!datastore().has(setForceW))
  {
    mc_rtc::log::error("[RLKinovaBallBalancingMcController] No {}: force push needs the patched mc_mujoco", setForceW);
    return;
  }
  const auto & real_robot = realRobot(robots()[0].name());
  const Eigen::Matrix3d E_p_0 = real_robot.bodyPosW(controlFrameName).rotation().transpose();
  const double a = angleDeg * M_PI / 180.0;
  ballForceW_ = force * (E_p_0 * Eigen::Vector3d(std::cos(a), std::sin(a), 0.0));
  ballForceRemaining_ = duration;
  updateBallForcePush();
  ballPushLogSpeed_ = -force; // negative = force push (N), positive = velocity push (m/s)
  ballPushLogAngle_ = angleDeg;
  ballPushLogTime_ = ballPushClock_;
  mc_rtc::log::info("[RLKinovaBallBalancingMcController] Force push on '{}': {:.2f} N for {:.3f} s, {:.0f} deg",
                    ballObjectName_, force, duration, angleDeg);
}

void RLKinovaBallBalancingMcController::updateBallForcePush()
{
  // mc_mujoco applies a queued force for one controller step only, so it is re-sent every step
  if(ballForceW_.isZero()) { return; }
  if(ballForceRemaining_ <= 0.0)
  {
    ballForceW_.setZero();
    return;
  }
  ballForceRemaining_ -= timeStep;
  const auto setForceW = ballObjectName_ + "::SetForceW";
  if(datastore().has(setForceW)) { datastore().call<void, const Eigen::Vector3d &>(setForceW, ballForceW_); }
}

void RLKinovaBallBalancingMcController::runBallPushSchedule()
{
  if(!rlStateActive)
  {
    ballPushClock_ = 0.0;
    ballPushNext_ = 0;
    if(ballForceRemaining_ > 0.0)
    {
      ballForceRemaining_ = 0.0;
      updateBallForcePush();
    }
    return;
  }
  ballPushClock_ += timeStep;
  updateBallForcePush();
  const size_t nv = ballPushSchedule_.size(), nTotal = nv + ballForceSchedule_.size();
  if(ballPushNext_ >= 2 * nTotal) { return; }
  const size_t k = ballPushNext_ / 2;
  const double cycle = ballPushStart_ + k * ballPushPeriod_;
  if(ballPushNext_ % 2 == 0 && ballPushClock_ >= cycle)
  {
    spawnBall();
    ++ballPushNext_;
  }
  else if(ballPushNext_ % 2 == 1 && ballPushClock_ >= cycle + ballPushSettle_)
  {
    if(k < nv) { pushBall(ballPushSchedule_[k].x(), ballPushSchedule_[k].y()); }
    else
    {
      const Eigen::Vector3d & f = ballForceSchedule_[k - nv];
      forcePushBall(f.x(), f.y(), f.z());
    }
    ++ballPushNext_;
  }
}

void RLKinovaBallBalancingMcController::applyTestPush()
{
  if(testPushRemaining_ <= 0.0) { return; }
  testPushRemaining_ -= timeStep;
  rbd::Jacobian jac(robot().mb(), "forearm_link");
  Eigen::MatrixXd J(6, robot().mb().nrDof());
  jac.fullJacobian(robot().mb(), jac.jacobian(robot().mb(), robot().mbc()), J);
  // World-frame Jacobian at the body origin, angular rows first
  const Eigen::VectorXd tau_push = J.bottomRows<3>().transpose() * testPushForce_;
  int i = 0;
  for(const auto & joint_name : jointNames_)
  {
    robot().mbc().jointTorque[robot().jointIndexByName(joint_name)][0] += tau_push(i++);
  }
}

void RLKinovaBallBalancingMcController::wrenchTaskUpdate()
{
  auto & real_robot = realRobot(robots()[0].name());
  Eigen::VectorXd q_err = Eigen::VectorXd::Zero(dofNumber);
  Eigen::VectorXd q_dot = Eigen::VectorXd::Zero(dofNumber);
  int i = 0;
  for(const auto & joint_name : jointNames_)
  {
    q_err(i) = q_rl(i) - real_robot.mbc().q[robot().jointIndexByName(joint_name)][0];
    q_dot(i) = real_robot.mbc().alpha[robot().jointIndexByName(joint_name)][0];
    i++;
  }
  if(wrenchTaskSpaceErrorOnly)
  {
    // P = M^-1 J^T Lambda J keeps the part of a joint motion that moves the frame and drops its
    // dynamically consistent null-space part (P is invariant to where and in which axes J is taken)
    const auto & frame = robot().frame(controlFrameName);
    rbd::Jacobian jac(robot().mb(), frame.body(), frame.X_b_f().translation());
    Eigen::MatrixXd J(6, robot().mb().nrDof());
    jac.fullJacobian(robot().mb(), jac.jacobian(robot().mb(), robot().mbc()), J);
    rbd::ForwardDynamics fd(robot().mb());
    fd.computeH(robot().mb(), robot().mbc());
    Eigen::LDLT<Eigen::MatrixXd> H_ldlt(fd.H());
    const Eigen::MatrixXd MinvJt = H_ldlt.solve(J.transpose());
    const Eigen::Matrix6d lambda = (J * MinvJt).ldlt().solve(Eigen::Matrix6d::Identity());
    const Eigen::MatrixXd P = MinvJt * lambda * J;
    // Task error from forward kinematics, not J (q_rl - q): the posture is free to drift far (rad)
    // from the policy's, where the linearisation commands the wrong racquet motion. Mapped back to an
    // equivalent joint error with the dynamically consistent inverse M^-1 J^T Lambda.
    auto poseAt = [&](const Eigen::VectorXd & qa)
    {
      rbd::MultiBodyConfig mbc = robot().mbc();
      for(size_t j = 0; j < jointNames_.size(); ++j)
      {
        mbc.q[robot().jointIndexByName(jointNames_[j])][0] = qa(static_cast<Eigen::Index>(j));
      }
      rbd::forwardKinematics(robot().mb(), mbc);
      return frame.X_b_f() * mbc.bodyPosW[robot().bodyIndexByName(frame.body())];
    };
    Eigen::VectorXd q_now(dofNumber);
    for(size_t j = 0; j < jointNames_.size(); ++j)
    {
      q_now(static_cast<Eigen::Index>(j)) = real_robot.mbc().q[robot().jointIndexByName(jointNames_[j])][0];
    }
    const sva::PTransformd X_now = poseAt(q_now);
    const sva::PTransformd X_rl = poseAt(q_now + q_err);
    // Jacobian rows: angular then linear, world axes, at the frame origin. sva rotations are transposed.
    const Eigen::Matrix3d R_err = X_rl.rotation().transpose() * X_now.rotation();
    const Eigen::AngleAxisd aa(R_err);
    Eigen::Vector6d dx;
    dx << aa.angle() * aa.axis(), X_rl.translation() - X_now.translation();
    const Eigen::VectorXd q_err_task = MinvJt * lambda * dx;
    wrenchTaskNullspaceError_ = q_err - q_err_task;
    q_err = q_err_task;
    q_dot = P * q_dot;
  }
  else { wrenchTaskNullspaceError_.setZero(dofNumber); }
  const Eigen::VectorXd tau_d = kp_.cwiseProduct(q_err) - kd_.cwiseProduct(q_dot);
  wrenchTauD_ = tau_d;
  Eigen::VectorXd wrenchVec;
  if(wrenchLambdaDamping > 0.0)
  {
    // Same dynamic Jacobian transpose as mc_tvm::WrenchFunction (frame Jacobian at the frame), with
    // (J M^-1 J^T + d^2 I)^-1 in place of the undamped inverse
    const auto & frame = robot().frame(controlFrameName);
    rbd::Jacobian jac(robot().mb(), frame.body(), frame.X_b_f().translation());
    Eigen::MatrixXd J(6, robot().mb().nrDof());
    jac.fullJacobian(robot().mb(), jac.jacobian(robot().mb(), robot().mbc(), frame.position()), J);
    rbd::ForwardDynamics fd(robot().mb());
    fd.computeH(robot().mb(), robot().mbc());
    const Eigen::MatrixXd MinvJt = Eigen::LDLT<Eigen::MatrixXd>(fd.H()).solve(J.transpose());
    const Eigen::Matrix6d A =
        J * MinvJt + wrenchLambdaDamping * wrenchLambdaDamping * Eigen::Matrix6d::Identity();
    wrenchVec = A.ldlt().solve(MinvJt.transpose() * tau_d);
  }
  else { wrenchVec = wrenchTask->dynamicJacobianTranspose() * tau_d; }
  wrenchTask_target = sva::ForceVecd(wrenchVec.head<3>(), wrenchVec.tail<3>());
}
