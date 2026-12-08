#pragma once

#include <mc_control/fsm/Controller.h>
#include <mc_rbdyn/ForceSensor.h>
#include <mc_tasks/TorqueJointTask.h>

#include <mc_tasks/CompliantPostureTask.h>
#include <mc_tasks/WrenchTask.h>
#include <mc_tasks/StaticWrenchTask.h>

#include "api.h"

#include "RLPolicyInterface.h"
#include "utils.h"
#include <deque>
#include <random>
#include <string>
#include <vector>

struct RLKinovaBallBalancingMcController_DLLAPI RLKinovaBallBalancingMcController : public mc_control::fsm::Controller
{
  RLKinovaBallBalancingMcController(mc_rbdyn::RobotModulePtr rm, double dt, const mc_rtc::Configuration & config);

  bool run() override;
  void reset(const mc_control::ControllerResetData & reset_data) override;
  void initializeRLObservation();
  // Start of a balancing attempt: zero last action, observation history refilled.
  void resetRLEpisode();
  void wrenchTaskUpdate();

  // Drop the simulated ball back onto the plate. Called on entry of every RL state (utils.cpp) and
  // from the GUI. Silently does nothing outside mc_mujoco - see the definition.
  void spawnBall();
  // Simulation only: give the ball a plate-relative velocity of `speed` m/s along `angleDeg` in the
  // control frame's x-y plane, rolling. Needs mc_mujoco's <object>::SetVelW (patched mc_mujoco).
  void pushBall(double speed, double angleDeg);
  void runBallPushSchedule();
  // Simulation only: apply `force` N at the ball's centre along `angleDeg` (control-frame x-y plane) for
  // `duration` s. Needs mc_mujoco's <object>::SetForceW.
  void forcePushBall(double force, double duration, double angleDeg);
  void updateBallForcePush();
  // What the GUI's "Toggle QP Control" button does: switch between the two RL states rather than
  // flip useQP under the running state. See the definition for why.
  void toggleQPControl();
  // Whether entering an RL state respawns the ball. Toggled from the GUI.
  bool spawnBallOnRLState = true;

  // Empty-plate tare of the observed wrench, set from the GUI. On the real arm the gravity-compensated
  // reading is not zero with nothing on the plate (2026-10-26: about 0.3 N normal and 0.3 N lateral in
  // the balancing pose, against ~0 in simulation), and the policy reads a lateral force as an
  // off-centre ball. Subtracted from the observation after the sign flip.
  void requestFtTare();
  Eigen::Vector6d ftObsBias = Eigen::Vector6d::Zero();

  // Removes the payload's inertial wrench from the observed F/T, estimated from the encoders: the
  // calibrated payload CoM's velocity is differentiated and low-passed, then mapped into the sensor
  // frame the way the calibration maps gravity. Off by default: training's ee_ft_mc_rtc_calibrated_wrench
  // keeps this inertia (MuJoCo's raw sensor minus static gravity only), so turning it on feeds the
  // policy a signal it was not trained on. Offline on the 2026-10-26 18:56 log, the 10 Hz causal
  // estimate removed 55-75 % of the sub-8 Hz force variation; a higher cutoff mostly adds noise.
  bool ftInertiaCompensation = false;
  double ftInertiaCutoffHz = 10.0;

  // Task
  std::shared_ptr<mc_tasks::TorqueJointTask> torqueJointTask;
  std::shared_ptr<mc_tasks::CompliantPostureTask> compliantPostureTask;
  const std::map<std::string, std::vector<double>> posture_init_default = {
      {"joint_1", {0}}, {"joint_2", {0.262}}, {"joint_3", {3.14}}, {"joint_4", {-2.269}},
      {"joint_5", {0}}, {"joint_6", {0.96}},  {"joint_7", {1.57}}};
  std::shared_ptr<mc_tasks::WrenchTask> wrenchTask;
  sva::ForceVecd wrenchTask_target;
  // Which task carries the policy's wrench in the wrench states (config wrench_task_impl, 2026-12-07):
  // All three use mc_rtc's own tasks (bastien-muraccioli/mc_rtc master):
  //   legacy  - mc_tasks::WrenchTask fed wrenchTask_target, a wrench computed from the policy torque before
  //             the solve (dynamicJacobianTranspose, or the damped form with wrench_lambda_damping)
  //   dynamic - mc_tasks::WrenchTask fed the policy torque through targetTorque (wrench = Jbar^T tau at
  //             every QP update, no one-step delay)
  //   static  - mc_tasks::StaticWrenchTask (classic Jacobian, wrench = J^{+T} tau), fed the same torque
  std::string wrenchTaskImpl = "legacy";
  std::shared_ptr<mc_tasks::WrenchTask> bWrenchTask;
  std::shared_ptr<mc_tasks::StaticWrenchTask> bStaticWrenchTask;
  Eigen::VectorXd wrenchTauD_; // policy torque the wrench is built from (set by wrenchTaskUpdate)
  mc_tasks::MetaTaskPtr activeWrenchTask() const
  {
    if(wrenchTaskImpl == "dynamic") return bWrenchTask;
    if(wrenchTaskImpl == "static") return bStaticWrenchTask;
    return wrenchTask;
  }
  void applyWrenchTarget()
  {
    if(wrenchTaskImpl == "dynamic") bWrenchTask->targetTorque(wrenchTauD_);
    else if(wrenchTaskImpl == "static") bStaticWrenchTask->targetTorque(wrenchTauD_);
    else wrenchTask->targetWrench(wrenchTask_target);
  }
  // Build the wrench from the task-space part of the policy's joint error only. The full error also
  // carries the null-space displacement (posture moved by WrenchTaskNS or a push), and the dynamic
  // Jacobian transpose does not cancel K_p times that, so it leaks into the racquet wrench.
  bool wrenchTaskSpaceErrorOnly = true;
  Eigen::VectorXd wrenchTaskNullspaceError_; // Null-space part of q_rl - q that was removed (logged)
  // WrenchTaskNS posture task: stiffness 0 leaves the null space free (it drifts with every push);
  // > 0 pulls it back to the posture held when the state was entered (the policy's own settled pose)
  double wrenchNsPostureStiffness = 0.0;
  double wrenchNsPostureDamping = 5.0;
  // Damping added to J M^-1 J^T before inverting it for the wrench target (0 = mc_tvm's undamped inverse)
  double wrenchLambdaDamping = 0.0;
  const std::vector<std::string> & wrenchPostureJointNames() const { return jointNames_; }
  // Simulation-only elbow push for testing the wrench states headless: J^T F of a world-frame force at
  // the forearm_link origin, added to the commanded torque after the QP (so the controller sees it as
  // an external force). Refused unless the ball's mc_mujoco datastore call exists.
  Eigen::Vector3d testPushForce_ = Eigen::Vector3d(0.0, 30.0, 0.0);
  double testPushDuration_ = 2.0;
  double testPushRemaining_ = 0.0;
  void applyTestPush();

  int dofNumber = 0;

  // Public RL related variables
  Eigen::VectorXd q_rl;
  Eigen::VectorXd q_zero; // Reference joint positions

  Eigen::VectorXd currentObservation;
  Eigen::VectorXd currentAction; // Raw output from the policy
  Eigen::VectorXd
      currentActionScaled; // Scaled action after applying actionScale, share the same size as q_rl, for the joints that
                           // are not controlled by the policy the value is 0 in currentActionScaled.

  Eigen::VectorXd actionScale;
  double policyStepSize; // Time interval between policy updates in seconds

  size_t currentPolicyIndex = 0;
  // Entry of the "policies" block configuring the current policy: its own entry when the block has
  // one, else the last, so policies trained with the same task configuration share one block.
  size_t policyConfigIndex() const;
  RLPolicyInterface * rlPolicy = nullptr; // Points into loadedPolicies_
  // Set by utils while an RL state runs. Switching policy is refused then: the new policy would take
  // over mid-balance from an action history it did not produce.
  bool rlStateActive = false;
  utils utilsClass; // Utility functions for RL controller

  // Body/frame the WrenchTask and the end-effector observations are expressed in. Must match the
  // frame the policy was trained in, so it is read from the controller configuration
  // ("control_frame") rather than hardcoded -- policies trained against a different end-effector
  // may well name a different link.
  std::string controlFrameName = "racquet_frame";

  bool useQP = true;

  // observation
  static constexpr int HISTORY_SIZE = 5; // Number of past time steps to include in the observation
  std::array<Eigen::VectorXd, HISTORY_SIZE> jointPos, jointVel, jointAction;
  std::array<Eigen::Vector3d, HISTORY_SIZE> eePos, eeLinVel, eeAngVel;
  std::array<Eigen::Vector4d, HISTORY_SIZE> eeQuat;
  std::array<Eigen::Vector6d, HISTORY_SIZE> eeWrench;

private:
  mc_rtc::Configuration config_;
  void addLog();
  void addGui();

  void initializeRobot();
  void configRL(); // Select loadedPolicies_[currentPolicyIndex] and size the observation/action
  std::unique_ptr<RLPolicyInterface> loadPolicyFile(size_t index, const std::string & path);
  void initializeRLPolicy();
  void switchPolicy(int policyIndex, bool reloadFromDisk = false); // Switch to a different policy at runtime
  mc_rtc::Configuration policyConfig() const { return config_("policies")[policyConfigIndex()]; }

  bool manageModeSwitching(); // Handle switching between Torque and Position control modes
  bool byPassQPControl(); // Directly use RL output without QP modifications
  double simFrictionCompensation(int i, double q_dot, double qdd_r = 0.0); // mc_kortex's compensation, in simulation only
  void applySimFrictionOnQP(); // the same compensation added after the QP, sim only, opt-in (apply_on_qp)

  void configureBallSpawn(); // Read the "ball_spawn" configuration block

  // Simulation-only F/T sensor compensation, all read from the "sim_ft_sensor" configuration
  // block. MuJoCo's force sensor is ideal; the real Bota is not, and the policy was trained on a
  // model of the real one. Two corrections, both no-ops on hardware - see the definitions.
  bool simulationFtCompensationActive();
  sva::ForceVecd applySimulationFtResponse(const mc_rbdyn::ForceSensor & fs, const sva::ForceVecd & calibrated);
  bool simFtCompensationEnabled_ = true;
  double simFtForceGain_ = 0.9633;
  bool simFtRemoveCalibOffset_ = true;
  // -1 = not yet determined. Resolved on first use rather than at construction: the simulation
  // registers the datastore calls this keys off after the controller is built.
  int simDetected_ = -1;
  bool simFtCompensationLogged_ = false;

  // Simulation-only imperfections of the real arm, read from the "sim_realism" block, all off by
  // default. They exist to test, in mc_mujoco, which hardware effect makes the policy agitated:
  // - ft_noise: training's F/T noise model (ball_balancing_mdp.py _ft_sensor_noise), sd = floor +
  //   slope * ||q_dot||, force and couple separately, drawn at every observation
  // - ft_delay_steps: the observed wrench is that many policy steps old
  // - friction_compensation: the term mc_kortex's custom torque mode adds on hardware, Coulomb plus
  //   viscous above a velocity threshold, added to the bypass torque. Pair it with a model whose
  //   joints have frictionloss, or it pushes a frictionless arm
  sva::ForceVecd applySimulationRealism(const sva::ForceVecd & wrench, const Eigen::VectorXd & q_dot);
  Eigen::Vector4d simFtNoise_ = Eigen::Vector4d::Zero(); // force floor, force slope, couple floor, couple slope
  int simFtDelaySteps_ = 0;
  std::deque<sva::ForceVecd> simFtDelayBuffer_;
  // Recorded real-arm F/T vibration (1 kHz, 6 columns: force then couple, policy convention), looped and
  // added to the observation's wrench at each policy step. sim_realism: ft_vibration_file / ft_vibration_gain
  std::vector<Eigen::Vector6d> simFtVibration_;
  double simFtVibrationGain_ = 1.0;
  double simFtVibrationTime_ = 0.0;
  Eigen::VectorXd simFricCoulomb_;
  Eigen::VectorXd simFricViscous_;
  double simFricVelThreshold_ = 0.05;
  // > 0 replaces the threshold by coulomb * tanh(q_dot / smooth_velocity), the candidate fix
  double simFricSmoothVel_ = 0.0;
  // mc_kortex acceleration_threshold (rad/s^2): its stiction branch, see simFrictionCompensation
  double simFricAccelThreshold_ = 5.0;
  bool simFricOnQP_ = false; // apply_on_qp: also add the compensation after the QP
  Eigen::VectorXd simFricQP_ = Eigen::VectorXd::Zero(7);
  std::mt19937 simRng_{42};

  // Ball respawn, all read from the "ball_spawn" configuration block. The head of the plate is
  // modelled as an ellipsoid in the control frame: defaults measured off mc_kinova's plate.STL,
  // whose ovoid spans [-0.2284, -0.0233] along the mesh y axis with a maximum radius of 0.0615 m,
  // mapped into the link frame by the visual origin rpy="-pi/2 0 pi/4" (mesh -y becomes link +z).
  std::string ballObjectName_ = "ball";
  // ball_push: each entry [speed m/s, angle deg]; one entry per cycle of `period` s, starting `start`
  // s after RL entry: respawn the ball at the cycle start, push it `settle` s later.
  std::vector<Eigen::Vector2d> ballPushSchedule_;
  std::vector<Eigen::Vector3d> ballForceSchedule_; // ball_push: force_schedule, entries [force N, duration s, angle deg]
  double ballForceRemaining_ = 0.0;
  Eigen::Vector3d ballForceW_ = Eigen::Vector3d::Zero();
  double ballPushStart_ = 5.0, ballPushPeriod_ = 8.0, ballPushSettle_ = 3.0;
  double ballPushClock_ = 0.0;
  size_t ballPushNext_ = 0; // index into the schedule, x2 (+1 once the respawn of that cycle is done)
  double ballPushGuiSpeed_ = 0.2, ballPushGuiAngle_ = 0.0;
  double ballPushLogSpeed_ = 0.0, ballPushLogAngle_ = 0.0, ballPushLogTime_ = -1.0;
  double ballRadius_ = 0.0335; // kinova_ball.xml sphere size
  double ballSpawnClearance_ = 0.01; // Gap left between plate and ball, so it settles by falling
  Eigen::Vector3d ballHeadCentre_ = {0.0, 0.0, 0.1257};
  Eigen::Vector3d ballHeadSemiAxes_ = {0.0615, 0.0615, 0.1025};
  bool ballSpawnUnavailableWarned_ = false;

  // Run every tick, before the FSM: the filter must see every sample, not just policy steps
  void updateFtInertia();
  void resetFtInertiaFilter();
  sva::ForceVecd ftInertiaWrench_ = sva::ForceVecd::Zero(); // Sensor frame, mc_rtc convention
  Eigen::Vector3d ftComVelPrev_ = Eigen::Vector3d::Zero();
  bool ftInertiaFilterPrimed_ = false;
  bool ftInertiaTransformChecked_ = false;
  bool ftInertiaBroken_ = false; // The startup check failed: never compensate
  // 2nd-order Butterworth on the CoM acceleration, direct form I
  std::array<Eigen::Vector3d, 2> ftAccIn_, ftAccOut_;

  // F/T tare in progress: observation steps still to average, and their running sum. 2 s: while the
  // policy balances, a 0.25 s average scattered by 0.3 N, a 2 s one by 0.04 N (2026-10-28 logs).
  static constexpr int FT_TARE_STEPS = 200;
  int ftTareStepsLeft_ = 0;
  Eigen::Vector6d ftTareSum_ = Eigen::Vector6d::Zero();

  std::string robotName_;
  std::vector<std::string> jointNames_;

  // Mode switching
  bool isTorqueControl_ = false;
  bool controlModeChanged_ = false;

  // Constraint configuration
  double velPercent_ = 0.95;
  double dsPercent_ = 0.01;
  double diPercent_ = 0.1;

  // Gains
  double pdGainsRatio_ = 1.0;
  Eigen::VectorXd kp_; // Gains set to the robot/simulator = pd_gains_ratio * kp_base
  Eigen::VectorXd kd_; // Gains set to the robot/simulator = pd_gains_ratio * kd_base
  Eigen::VectorXd kpBase_; // Base RL PD gains from config
  Eigen::VectorXd kdBase_; // Base RL PD gains from config

  Eigen::VectorXd tau_rl_; // Torque output from the RL policy

  // RL
  std::vector<std::string> policyPaths_;
  std::vector<std::unique_ptr<RLPolicyInterface>> loadedPolicies_; // One per policyPaths_ entry
};
