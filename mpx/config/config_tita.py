import jax.numpy as jnp
import jax
import os
import sys

# float64 before any array of this module: weights, references and model data exactly as written.
jax.config.update("jax_enable_x64", True)

dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.abspath(os.path.join(dir_path, '..')) + '/data/tita/tita.xml'

joints_name = [
    'joint_left_leg_1', 'joint_left_leg_2', 'joint_left_leg_3', 'joint_left_leg_4',
    'joint_right_leg_1', 'joint_right_leg_2', 'joint_right_leg_3', 'joint_right_leg_4',
]

contact_frame = ['left_leg_4_collision', 'right_leg_4_collision']
body_name = ['left_leg_4', 'right_leg_4']

simulation_frequency = 500
whole_body_frequency = 100
mpc_frequency = 50
dt_mpc = 0.025
N = 12
mpc_horizon_s = N * dt_mpc
mpc_iterations = 1
# MPC terminal balance term (weight W_mpc w_stab): "com" = CoM over the wheel-contact midpoint
# (original), "dcm" = capture point relative to the moving contacts (objectives._terminal_stability).
# See D-13 (dcm_tail) in docs/DECISIONS.md (thesis repo).
terminal_stability = "com"
wbc_lookahead_dt = 0.0
# Baseline redesign (branch `baseline`). Defaults reproduce the original controller. See D-10, D-11.
# mpc_solver: "fddp" = constraints as penalties (w_eq) + one FDDP step (original);
#             "ip"   = constrained OCP (objectives.wheeled_dfcip_*_constrained) solved with the
#                      primal-dual interior-point SQP of jax_ocp_solvers (ip_mpc).
mpc_solver = "fddp"
mu_mpc = 0.9                       # friction coefficient of the MPC cone ("ip" only)
fz_min_mpc = 5.0                   # N, minimum normal force per wheel in the MPC ("ip" only)
fz_max_mpc = 27.68978 * 9.81      # N, maximum normal force per wheel (= m g: CoM vertical acceleration <= g)
ip_barrier0 = 1e-2                 # initial complementarity of a cold start
ip_regularization0 = 1e-6          # initial Riccati regularisation
ip_multiplier_regularization = 1e-8
# Step acceptance of the IP solver (mpx/utils/ip_solver.py): "rti" = full fraction-to-boundary
# step (real-time iteration); "merit" = exact l1 merit function of the barrier problem;
# "original" = jax_ocp_solvers.ip_mpc (primal OR complementarity decrease). See D-12.
ip_line_search = "rti"
# Terminal stability as a hard constraint ("ip" only): |h_stab(x_N)|_inf <= eps (m), with h_stab
# selected by terminal_stability. None = terminal cost only (weight w_stab).
terminal_constraint_eps = None
# wbc_reference: "measured" = WBC task position/velocity references equal the measurement, only
#                the MPC feedforward acts (original); "plan" = the MPC plan at the time elapsed
#                since its solve, so the WBC PD terms act on the deviation from the plan. See D-14.
wbc_reference = "measured"
# height_reference: CoM height reference of the MPC. "measured" = restarts from the measured height
# and vertical velocity at every solve (original; the reference sinks with the CoM); "command" =
# contact height + commanded height, zero vertical velocity (mpc_utils.reference_generator_dfcip_online).
# See D-16.
height_reference = "measured"
# speed_reference: forward-speed and yaw-rate references of the MPC. "measured" = start from the
# measured v / omega at every solve (original; the reference follows a runaway); "command" = the
# command profile only (second order, tau_v / tau_omega), continued between solves. Rejected: see D-18.
# "yaw_command" = yaw rate from the command profile, forward speed from the measurement (rejected in D-112: falls after
# pushes with motor delay; the governor slope alpha_default was raised instead).
speed_reference = "measured"

# Named controller variants for the --set option of the eval scripts and the viewer:
# "--set preset=baseline" expands to the overrides below (later --set items still apply on top).
# See D-10 ... D-16 (baseline); "original" and "tuned" are comparison points.
PRESETS = {
    "original": [],
    "tuned":    ["terminal_stability=dcm", "W_mpc.w_stab=1e6", "dt_mpc=0.05"],
    "baseline": ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm_tail",
                 "terminal_constraint_eps=0.005", "height_reference=command"],
    # baseline + stiffer yaw-rate and height tracking (w_a unchanged: lowering it costs robustness).
    # v2 172/190 vs 174 (1 fixed / 3 broken, p = 0.63); held-out yaw error vs profile 0.058 -> 0.041
    # rad/s, height RMSE 2.0 -> 1.0 mm. See D-28, D-30 in docs/DECISIONS.md.
    "baseline_tracking": ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm_tail",
                          "terminal_constraint_eps=0.005", "height_reference=command",
                          "W_mpc.w_omega=500", "W_mpc.w_pcomz=2e5"],
}

# ---------------------------------------------------------------------------------------------
# MPC prediction model. "dfcip" = reduced model (point-mass CoM + unicycle contacts) with the WBC
# (mpc_wrapper_dfcip, the baseline); "wb" = whole-body MPC (full multibody dynamics with rolling
# wheel contacts, mpx/utils/tita_wb.py, mpc_wrapper_tita_wb) that outputs the joint torques itself.
# See D-31 ... D-34 in docs/DECISIONS.md (thesis repo).
mpc_model = "dfcip"
# Whole-body MPC ("wb" only). Cost weights (tita_wb.WB_WEIGHT_KEYS); D-33, D-36, tuned in D-37.
W_wb = dict(
    w_h=2e4, w_vz=1e1, w_vxy=1e2, w_omega=5e1, w_theta=0e0,   # w_vxy 3e2 -> 1e2 while driving: speed limit cycle, D-117
    w_rp=1e3, w_omega_rp=1e1,
    w_hiproll=1e2, w_posture=1e0, w_sym=1e2, w_dq=1e0,    # w_dq 0.1 -> 1: wheel rocking, D-36
    w_tau=1e-4, w_f=1e-6, w_fint=1e-2,
    w_stab=1e4,
    # Stepping (D-40): zero effect while rolling (gated by the contact schedule). Provisional.
    w_comxy=1e4, w_swing=1e5, w_hold=1e4,
)
# Speed weight during the maneuvers (any teleop mode other than "walk": jumps, climb, curb jump, stand-up). None = the
# value of W_wb. D-117: while driving 100 removes a 3.6 Hz speed limit cycle, but the climb needs the stiffer 300, the
# value every maneuver was tuned with. See D-117 in docs/DECISIONS.md.
wb_w_vxy_maneuver = 3e2
wb_contact_T = 0.1          # s, time constant of the contact-height correction in the rolling equality
wb_joint_margin = 0.02      # rad, joint position limits of the MPC = model range shrunk by this
wb_tau_max = [100.0] * 8    # N m, |tau| bound (tita.xml actuator ctrlrange / forcerange)
wb_kp = [40.0, 40.0, 40.0, 0.0, 40.0, 40.0, 40.0, 0.0]   # N m/rad, joint PD to the plan (D-34)
wb_kd = [2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 1.0]          # N m s/rad
wb_solver = "fast"          # "fast" = ip_solver_wb.py, real time; "generic" = ip_solver.py, same step (D-56)
wb_cold_iterations = 30     # SQP iterations of the first solve after a reset
# Offset-free MPC (D-35): disturbance moment about the base yaw axis (wheel scrub), estimated from
# the yaw-rate prediction error. Provisional values; gain lowered in D-110.
wb_dist_gain = 0.05         # observer gain L (fraction of the error corrected per solve); 0.2 wound up with motor
                            # delay and turned the robot (D-110 in docs/DECISIONS.md)
wb_dist_inertia = 0.9       # kg m^2, yaw inertia of the robot (config.inertia zz 0.70 + legs/wheels, rounded)
wb_dist_max = 10.0          # N m, |d| bound

wb_step_freeze_dist = True  # hold the yaw-disturbance estimate during a step (D-42)
# Terminal capture point: "reference" = omega0 = sqrt(g / h) with h the reference CoM height above the
# support point of each stage (D-69); "fixed" = the former constant sqrt(g / 0.4), for comparisons.
wb_omega0 = "reference"
# Capture-point stability constraint of the whole-body MPC (D-78): |DCM - a_tail/omega0^2|_inf <= eps on the
# last stage's state while rolling (Scianca et al.; the reduced MPC's D-13). None = terminal cost only.
# On by default since D-78 (benchmark v2: not worse in survival, comparable tracking).
wb_terminal_constraint_eps = 0.005
# Sideways the capture point may lie anywhere within this fraction of the half distance between the wheels (0.5 =
# +-0.14 m); along the travel |.| <= eps as before. None = both directions |.| <= eps (D-78), which kept the robot
# from turning while driving. See D-109 in docs/DECISIONS.md.
wb_terminal_lateral = 0.5
# When a maneuver schedule switches the rows of that constraint off, restart their slack and multiplier from the
# values of an inactive row (D-93; default since D-95). False = the base frozen in D-92 (tag base-frozen-d92), in
# which the values left from rolling destabilise the solver at the start of a jump.
wb_term_gate_reset = True
# Safety stop (D-94): go to idle (joint damping only) when the base tilt exceeds safety_tilt_deg, or a leg joint is
# faster than safety_dq_leg for safety_dq_steps consecutive physics steps. On by default since D-96; None = off (the
# bases of D-92 and D-95). It acts in TitaSim (viewer, maneuver probes); the driving benchmarks (baseline_eval.py) only
# record when it would have acted.
safety_tilt_deg = 45.0      # deg
safety_dq_leg = 20.0        # rad/s; 30 in D-96, when climbs reached 28. With the limit below, healthy motion stays
                            # under 18 for this long (D-98)
safety_dq_steps = 5

# Leg joints limited to the 15 rad/s of DDT's URDF (D-98). The simulated motors give no driving torque beyond it
# (experiments/speed_envelope.py). The controller stays below with an MPC penalty on leg speeds above the first value
# (rad/s, weight), zero below it and while both wheels are on the ground (D-99), and a braking torque above the guard speed (rad/s, N m s/rad). None = off (bases up
# to D-97).
wb_dq_soft = (9.0, 100.0)
leg_speed_guard = (12.0, 5.0)
# Wheels in the air (limit 50 rad/s): driving torque fades out between the first two speeds, braking above (D-100).
air_wheel_speed = (25.0, 40.0, 1.0)
# One wheel in the air, the other on the ground (stepping, climbing), D-102. Jumps keep the values above.
air_wheel_speed_step = (20.0, 35.0, 1.5)
wb_air_wheel_tau = (3.0, 0.03)     # MPC weight on the torque of the lifted (left, right) wheel: the limits above cut that
                                   # torque, so the plan must not count on it. In the climb the left wheel is lifted in
                                   # step 1, the right one in the step on the ground and in step 2. None = off
wb_stagger = 3e3                  # MPC weight on the fore-aft offset between the wheels after a climb; None = off (D-102)
step_touchdown_gate = True         # no touchdown accepted from a wheel on its way up (D-102)
# Terminal cost of the whole-body MPC (D-79): "heuristic" = stage state terms + capture point (D-33);
# "lqr" = quasi-infinite-horizon cost 1/2 e' P e while rolling, P of the DARE of the model linearised at the steady
# state of height wb_terminal_lqr_h, with the stage cost's own weights, times wb_terminal_lqr_scale (tita_wb_lqr).
wb_terminal_cost = "heuristic"
wb_terminal_lqr_h = 0.40
wb_terminal_lqr_speed = 1.0   # m/s; standing (0) has no isolated steady state, the DARE does not converge (D-79)
wb_terminal_lqr_scale = 1.0

# Sensing of the simulated controller (mpx/utils/tita_sim.py, mpx/utils/tita_estimator.py). D-70 ... D-75.
#   "estimated": only the real robot's sensors (8 joints q/dq/effort; IMU orientation/gyro/accelerometer),
#                with noise, bias and delay, through the state estimator; MPC solve and actuation delays
#   "true":      the simulator's exact state (privileged), as in D-01 ... D-69, for comparisons
sensing = "estimated"
sensor_params = {}          # overrides of tita_estimator.SensorParams (noise, bias, delay), e.g. {"acc_bias": 0.2}
estimator_params = {}       # overrides of tita_estimator.EstimatorParams (filter noise, contact thresholds)
# Where the curb maneuvers (jump F10, climb F8/F9) get the curb from, with sensing = "estimated":
#   "tof": only the two simulated ToF sensors and the curb estimator (mpx/utils/tita_tof.py, D-97, D-105): nothing the
#          real robot does not have. Curbs only: bars and blocks to jump over (D-68) still need the map
#   "map": exact terrain around the robot (privileged stand-in, D-75); map_err = (m along the heading, m height)
#          shifts the edge away from the robot and raises the curb, to measure what error the maneuvers tolerate
terrain_source = "tof"
map_err = (0.0, 0.0)
tof_params = {}             # overrides of tita_tof.ToFParams
curb_est_params = {}        # overrides of tita_tof.CurbEstParams
mpc_delay_ms = (4.0, 8.0)   # time from the measurement to the new plan taking effect: uniform per solve (D-74)
# Extra physics steps (2 ms each) from a torque command to the motors, on top of the 2 ms sensor delay of
# SensorParams.delay_steps and the zero-order hold of the 500 Hz loop (D-74). 0: one read-compute-write cycle
# of ros2_control. 1 (4 ms in total) destabilises the DDT stand-up PD (hip roll Kp 600) when it runs in the
# ROS loop (pvt_ctrl false), not the MPC: measure the latency on the robot (D-76).
act_delay_steps = 0
# Latency handling of the torque layer (D-87). Both off = the behaviour of D-77.
#   drive_pd:            the joint PD runs in the motor drivers (MIT mode of the DDT SDK, set_target_joint_mit with
#                        pvt_ctrl true): the controller sends (feed-forward torque, q_des, dq_des) and the gains; the
#                        drivers apply the PD on their own encoders at every physics step, so the actuation latency
#                        delays the setpoints but not the joint feedback.
#   torque_lookahead_ms: the torque layer reads the plan this much ahead (the known actuation latency), so the
#                        command describes the time at which it acts. Negative: that fraction of the simulated
#                        actuation latency (-1 = all of it), i.e. a latency measured on the robot.
# Both on since D-114 (docs/DECISIONS.md): drive PD with half the latency of look-ahead. On the robot: pvt_ctrl true and
# torque_lookahead_ms = half of the measured actuation latency.
drive_pd = True             # D-114
torque_lookahead_ms = -0.5  # D-114: half the simulated actuation latency
drive_pd_delay_steps = 0     # diagnostic only (D-89): physics steps of delay of the joint state the drivers' PD sees

PRESETS["wb"] = ["mpc_model=wb", "mpc_solver=ip", "height_reference=command",
                 # torque layer (planned torque + joint PD to the plan) at every physics step, 500 Hz (D-77)
                 "whole_body_frequency=500", "dt_wbc=0.002", "wbc_period_steps=1"]
# wb + the tuned weights of the grid (D-38): best tracking (held-out J_track 0.68 vs 0.93 for wb), but
# v2 177/190 vs 182 for wb (2 fixed / 7 broken, p = 0.18), so wb stays the default. See D-39.
# The last two entries are the faster yaw-rate shaping S2: held-out J2_cmd 0.391 -> 0.234. See D-45, D-49, D-50.
PRESETS["wb_tracking"] = PRESETS["wb"] + ["W_wb.w_h=6e5", "wb_dist_gain=0.6", "W_wb.w_dq=1",
                                          "tau_omega=0.15", "alpha_default=3.0"]

# wb for high speed: smooth speed profile, URDF torque limits, command cap. See D-54, D-55.
#   wb_fast      4.15 m/s cap: the DDT URDF wheel limit (50 rad/s = 4.6 m/s) minus balance headroom
#   wb_unlocked  5.15 m/s cap: ASSUMES wheels up to ~65 rad/s ("API unlocked" TITA, unverified)
_WB_SPEED = ["a_prof_max=2.0", "j_prof_max=6.0", "wb_tau_max=[80, 80, 80, 20, 80, 80, 80, 20]",
             "mu_mpc=0.5"]      # 0.9 planned forces a slippery floor cannot give (D-59)
PRESETS["wb_fast"] = PRESETS["wb"] + _WB_SPEED + ["v_wheel_cmd_max=4.15"]
PRESETS["wb_unlocked"] = PRESETS["wb"] + _WB_SPEED + ["v_wheel_cmd_max=5.15"]

dt_sim = 1.0 / simulation_frequency
dt_wbc = 1.0 / whole_body_frequency
mpc_period_steps = simulation_frequency / mpc_frequency
wbc_period_steps = round(simulation_frequency / whole_body_frequency)
mpc_shift_nodes = round(1.0 / (mpc_frequency * dt_mpc))

T_TRAJECTORY = 60
grav = 9.81

robot_height = 0.44  # Robot base height in meters
h_min = 0.28
h_max = 0.4

a_default = 4.0       # m/s^2
a_prof_max = None     # m/s^2, acceleration bound of the speed profile ("wb" only); None = off (original)
j_prof_max = None     # m/s^3, jerk bound of the same profile; None = off (original)
v_wheel_cmd_max = None  # m/s, cap on the commanded rim speed of the faster wheel ("wb" only); None = off
tau_v = 0.25          # s; a 1 m/s step peaks at 1/(e*tau) = 1.47 m/s^2
alpha_default = 3.0   # rad/s^2: yaw-rate reference governor slope (1 until D-112: too little yaw feedback, the yaw
                      # rate wandered with the estimation noise; see D-112 in docs/DECISIONS.md)
tau_omega = 0.5       # s
az_default = 1.0      # m/s^2, ramp of the vertical velocity reference
com_z_to_track = 0.4
clearence_speed = 0.4

mu = 0.9
use_terrain_estimator = False

p0 = jnp.array([0, 0, robot_height])
p0_c = jnp.array([0, 0, 0])
quat0 = jnp.array([1, 0, 0, 0])

q0 = jnp.array([0.0, 0.5, -1.0, 0.0, 0.0, 0.5, -1.0, 0.0])

n_joints = len(joints_name)
n_contact = len(contact_frame)
nx = 13
nu = 9
mass = 27.68978  # Sum of inertial masses in the canonical tita_running.urdf
d = 0.557  # wheel track (m), fixed: transform_up stand_jpos (hip roll 0.05). MPC lever arm of the
           # contact moments, WBC wheel acceleration references and track width task reference
# Centroidal inertia at q0 from the aligned model, expressed in the base frame.
inertia = jnp.array([
    [1.090008860808705, -2.6318929583168255e-05, -0.029887671948266012],
    [-2.6318929583168255e-05, 0.4984221717169791, -2.0791225890770537e-05],
    [-0.029887671948266012, -2.0791225890770537e-05, 0.7010938745906233],
])

grf_ref = jnp.array(n_contact*[0.0, 0.0, (grav*mass)/2.0])
u_ref = jnp.concatenate([jnp.array([0.0, 0.0, 0.0]), jnp.array(grf_ref)])

Kp = jnp.diag(jnp.tile(jnp.array([500,500,500]),n_contact))
Kd = jnp.diag(jnp.tile(jnp.array([20,20,20]),n_contact))

# Whole-body controller
base_body_name = 'base_link'
wheel_radius = 0.0925

weight_phases = ("W", "W_standup")
posture_joint_ids = (0, 4)
wbc_force_reg_mpc = True  # regularize the WBC forces towards the MPC plan (False: towards zero)

_W_wbc = dict(
    Kp_motion=5e1, Kd_motion=3e1,   # COM and base orientation tasks
    Kp_wheel=5e1, Kd_wheel=3e1,     # wheel tasks
    Kp_reg=1e2, Kd_reg=2e1,         # posture regularization
    w_posture=0.1,
    w_qddot=1e-12,
    w_force=1e-4,                   # force regularization; stabilizes convergence while braking
    w_com=1e0, w_lwheel=1e0, w_rwheel=1e0, w_base=1e0,
    Ki_com=[0.0, 0.0, 0e2],         # 1/s^3, integral of the COM error
    Ki_base=0e2,                    # 1/s^3, integral of the base roll/pitch error, 0 = off
    Ki_wheel=10.0,                   # 1/s, integral of the wheel acceleration not made (friction), 0 = off
    # Track width task: internal lateral contact force F_in = Kp_track * (d - track), positive =
    # the legs push the wheels outwards (mpc_utils, section 5). The
    # rolling constraint cannot hold the track; in Gazebo the contacts creep inwards when driving
    # (0.542 -> 0.499 m in the D1 drive, camber -2 -> -5.7 deg). Reference: the MPC track d.
    w_track=1e-2,                   # 1/N^2, 0 = off (1e-2 holds the track in Gazebo)
    Kp_track=1e3,                   # N/m
)
_wbc_params = dict(
    # Integral of the COM task (Ki_com): a_com += Ki_com * integral(COM error). z only: removes the
    # steady-state sag when the actuators are weaker than the model (real robot legs ~1.3x).
    # Integrates only while Ki_com z > 0. No band; |integral| <= max.
    com_integral_max=0.05,          # m*s
    # Integral of the base orientation task (Ki_base, roll/pitch only), as Ki_com:
    # a_base += Ki_base * integral(base levelling error). No band; |integral| <= max.
    base_integral_max=0.3,          # rad*s
    # Integral of the wheel tasks (Ki_wheel): a_wheel += Ki_wheel * deficit, deficit = integral of
    # (wheel acceleration the MPC asked - the one the wheel made), per wheel, along the heading
    # (mpx_cpp_solver.wbc). No band; |deficit| <= max.
    wheel_integral_max=1.0,         # m/s
)
def replace(base, **changes):
    """Copy of the dict base with the given keys replaced (key order kept); unknown keys raise."""
    unknown = set(changes) - set(base)
    if unknown:
        raise KeyError(f"replace: unknown keys {sorted(unknown)}")
    return {**base, **changes}


W_wbc = {
    "W": dict(
        weights=replace(_W_wbc, Kd_motion=3e1, Ki_com=[0.0, 0.0, 1e2]),
        **_wbc_params
        ),
    "W_standup": dict(
        weights=replace(_W_wbc, Kd_motion=3e1, Ki_com=[0.0, 0.0, 0.0]),
        **_wbc_params
        ),
}

# MPC cost weights and input bounds (base values of every phase; W_mpc overrides them by name).
# The wrapper builds the diagonal weight matrix in this key order, which is the index order the
# cost and the Hessian read it by (objectives.wheeled_dfcip_*): do not reorder or add keys here
# without changing them (mpc_wrapper_dfcip.weight_matrix).
_W_mpc = dict(
    w_pcomxy=0e0,   # CoM position in the xy plane
    w_pcomz=2e4,    # CoM height
    w_vcomxy=3e2,   # CoM velocity in the xy plane
    w_vcomz=1e1,    # CoM vertical velocity
    w_c=0e0,        # Ground-projected CoM position
    w_vcz=0e0,      # Ground-projected CoM vertical velocity
    w_theta=0e0,    # Heading
    w_v=1e1,        # Ground-projected CoM forward velocity
    # NOTE: was 5. With w_vcomxy=300 on WORLD-frame CoM velocity and a reference asking
    # for 5 m/s^2 braking (the pendulum delivers ~1.5), weight 5 made yawing the cheapest
    # way to cut CoM-velocity error: alpha opposed omega_ref. Since omega_ref ramps from
    # MEASURED omega, the excursion fed itself (vx 2->0, wz 0->0.6 measured 3.3 rad/s).
    # 50 removes it on the flat test set; braking also needs the WBC joint-limit relaxation
    # in mpc_utils.py or the knee-limit QP becomes infeasible.
    w_omega=5e1,    # Angular velocity

    # Control weights for the wheel-related inputs
    w_a=1e-1,       # Linear acceleration
    w_ac_z=1e-1,    # Vertical acceleration
    w_alpha=1e-3,   # Angular acceleration

    # Control weights for the ground reaction forces
    w_fcxy=1e-7,    # Horizontal forces
    w_fcz=1e-4,     # Vertical force
    w_eq=1e6,       # Equality-constraint penalty
    w_stab=1e6,     # Terminal constraint: CoM over the wheel-contact midpoint (= w_eq)

    # Bounds on the wheel-related MPC inputs, |u| <= bound: an inequality constraint in the
    # MPC, penalised with w_eq like the other constraints. 100 = inactive; the W_mpc phases
    # set their own. "W": 2 with the reference ramps at 0.5 (mpc_utils a_default...):
    # smooth starts and stops; 1 falls braking from -0.6 m/s (Gazebo 2026-10-21).
    a_max=100.0,      # m/s^2, linear acceleration
    ac_z_max=100.0,   # m/s^2, vertical acceleration
    alpha_max=100.0,  # rad/s^2, angular acceleration
)


# MPC, one entry per phase: "weights" = cost weights and input bounds.
# "W_standup": while standing up from transform_up (C++ node: from the takeover until the
# COM holds at h_mpc), then "W". At the end of transform_up the shins rest on the ground and
# the CoM is ~2.7 cm behind the wheels: with "W" the MPC sees a falling pendulum and jerks
# the wheels (a up to 12 m/s^2, hips swinging at 7 rad/s). A soft terminal stability and
# weighted wheel accelerations move the wheels under the CoM while it rises
# (Gazebo 2026-10-21: w_a 5 falls, 2-3 stands; bounds remove the ac_z chatter).
# a_max = 3 m/s^2 is kept as a hard bound in the constrained MPC: see D-15 in docs/DECISIONS.md.
W_mpc = {
    "W": dict(
        weights=replace(_W_mpc, w_stab=1e4, w_a=2e0, w_ac_z=1e0, w_alpha=1e-1,
                        a_max=3.0, ac_z_max=1.0, alpha_max=1.0),
        ),
    "W_standup": dict(
        weights=replace(_W_mpc, w_stab=1e4, w_a=2e0, w_ac_z=1e0, w_alpha=1e-1,
                        a_max=3.0, ac_z_max=1.0, alpha_max=1.0),
        ),
}
