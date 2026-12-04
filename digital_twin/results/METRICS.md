# Results metrics (digital twin)

Every key of `results/metrics.json`, with its value from the last run, unit and meaning.

> All values come from the **MuJoCo digital twin** (simulation), not from the hardware. The robot model uses the real geometry, mass and MG995 data, and the controller is a port of the real firmware loop. Imperfection parameters (servo offsets, left/right gain mismatch) are modelling assumptions chosen to give realistic drift, not measurements.

Regenerate with `digital_twin\.venv\Scripts\python.exe digital_twin\scripts\generate_results.py` (full run took 75 s on this PC).

## Run information

| key | value | unit | meaning |
|---|---|---|---|
| `realtime_factor` | 31.95 | x | headless simulation speed: simulated seconds per wall-clock second (PID-ON walk) |
| `realtime_factor_arena` | 25.04 | x | headless simulation speed during the arena run (includes per-tick state recording for the video) |
| `generated_at` | 2026-11-28T18:26:26 | ISO time | when this file was generated |
| `quick_mode` | False | bool | true if generated with --quick (shortened runs; not for final results) |
| `total_runtime_s` | 75.07 | s | wall-clock time of the whole generate_results.py run |
| `mujoco_version` | 4.0.1 | - | MuJoCo version used |
| `robot_config` | Hexapod H1 (as built) | - | robot configuration name (configs/hexapod_default.json = the real robot) |
| `section_errors` | 0 | count | number of result sections that failed (0 = everything generated) |

## 1. Heading PID ON vs OFF (straight walk with imperfections)

| key | value | unit | meaning |
|---|---|---|---|
| `pid_on_final_yaw_err_deg` | -0.07466 | deg | PID ON: true heading change at the end of the walk (ground truth from physics; target 0) |
| `pid_on_final_yaw_est_deg` | -0.2827 | deg | PID ON: IMU (complementary filter) heading estimate at the end, relative to the start |
| `pid_on_max_abs_yaw_err_deg` | 1.064 | deg | PID ON: largest |true heading change| during the walk |
| `pid_on_rms_yaw_err_deg` | 0.4132 | deg | PID ON: RMS of the true heading change over the walk |
| `pid_on_lateral_drift_mm` | 40.2 | mm | PID ON: sideways offset of the body centre at the end, in the start frame (+ = left) |
| `pid_on_forward_m` | 1.428 | m | PID ON: forward distance walked, in the start frame |
| `pid_off_final_yaw_err_deg` | -18.91 | deg | PID OFF: true heading change at the end of the walk |
| `pid_off_final_yaw_est_deg` | -18.8 | deg | PID OFF: IMU heading estimate at the end, relative to the start |
| `pid_off_max_abs_yaw_err_deg` | 18.98 | deg | PID OFF: largest |true heading change| during the walk |
| `pid_off_rms_yaw_err_deg` | 10.77 | deg | PID OFF: RMS of the true heading change over the walk |
| `pid_off_lateral_drift_mm` | -198.1 | mm | PID OFF: sideways offset of the body centre at the end, in the start frame (+ = left) |
| `pid_off_forward_m` | 1.483 | m | PID OFF: forward distance walked, in the start frame |
| `pid_walk_duration_s` | 20 | s | duration of the straight walk used for the PID ON/OFF comparison |
| `pid_yaw_err_reduction_pct` | 99.61 | % | 1 - |final heading error ON| / |final heading error OFF| |
| `pid_lateral_drift_reduction_pct` | 79.7 | % | 1 - |lateral drift ON| / |lateral drift OFF| |
| `walk_speed_mm_s` | 71.42 | mm/s | average forward speed over the PID-ON walk (includes the start-up acceleration) |
| `walk_speed_cmd_mm_s` | 83.33 | mm/s | commanded speed at full stick and pot1 = 255 (firmware VMAX = 2 x 50 mm / 1.2 s) |
| `walk_speed_steady_mm_s` | 72.75 | mm/s | forward speed of the PID-ON walk after the first 3 s |

## 2. 60° turn step response

| key | value | unit | meaning |
|---|---|---|---|
| `turn_rise_time_s` | 2.66 | s | +60 deg step: time for the IMU heading to go from 10 % to 90 % of the step |
| `turn_overshoot_pct` | 3.206 | % | +60 deg step: peak overshoot beyond the target, in % of the step |
| `turn_overshoot_deg` | 1.924 | deg | +60 deg step: peak overshoot beyond the target |
| `turn_settling_time_s` | 3.6 | s | +60 deg step: time after which the heading stays within +-5 % (+-3 deg) of the target |
| `turn_steady_state_err_deg` | 0.8096 | deg | +60 deg step: mean (target - IMU heading) over the last 1 s of the 8 s window |
| `turn_done_time_s` | 3.76 | s | +60 deg step: time of the firmware 'turn done' event (|e| < 5 deg held for 0.3 s) |
| `turn_true_yaw_change_deg` | 59.08 | deg | +60 deg step: true body rotation from physics at the end of the window |
| `turn_peak_rate_cmd_dps` | 20 | deg/s | +60 deg step: largest turn-rate command from the PID (saturates at 20 deg/s) |
| `turn_neg_rise_time_s` | 2.64 | s | -60 deg step: 10-90 % rise time |
| `turn_neg_overshoot_pct` | 4.72 | % | -60 deg step: overshoot in % of the step |
| `turn_neg_overshoot_deg` | 2.832 | deg | -60 deg step: overshoot |
| `turn_neg_settling_time_s` | 3.58 | s | -60 deg step: settling time into the +-5 % band |
| `turn_neg_steady_state_err_deg` | 0.1283 | deg | -60 deg step: mean (target - IMU heading) over the last 1 s |
| `turn_neg_done_time_s` | 3.76 | s | -60 deg step: time of the firmware 'turn done' event |
| `turn_neg_true_yaw_change_deg` | -60.18 | deg | -60 deg step: true body rotation from physics |
| `turn_neg_peak_rate_cmd_dps` | 20 | deg/s | -60 deg step: largest |turn-rate command| |
| `turn_step_deg` | 60 | deg | size of the heading step (what one IR trigger commands) |

## 3. Autonomous arena run

| key | value | unit | meaning |
|---|---|---|---|
| `auto_duration_s` | 120 | s | length of the autonomous-mode part of the arena run |
| `auto_path_length_m` | 5.245 | m | distance travelled by the body centre in AUTO mode |
| `auto_avoidance_count` | 7 | count | IR-triggered avoidance manoeuvres (single-IR turns + double-IR back-ups) |
| `auto_turn_count` | 5 | count | single-IR triggers (60 deg turns) |
| `auto_backup_count` | 2 | count | double-IR triggers (1.5 s back-up, then 90 deg right turn) |
| `auto_ir_left_triggers` | 1 | count | left-IR triggers (turn right) |
| `auto_ir_right_triggers` | 4 | count | right-IR triggers (turn left) |
| `auto_body_contacts` | 0 | count | contact episodes between the torso shell and any obstacle or wall |
| `auto_robot_contact_episodes` | 0 | count | contact episodes between ANY robot part (incl. legs) and obstacles/walls |
| `auto_turn_timeouts` | 0 | count | turns aborted by the 8 s firmware timeout |
| `auto_max_tilt_deg` | 0.6358 | deg | largest |roll| or |pitch| of the body in AUTO mode (truth) |
| `auto_mean_speed_mm_s` | 43.71 | mm/s | path length / AUTO duration (includes turning in place and back-ups) |
| `auto_soc_start_pct` | 94.87 | % | battery state of charge at AUTO start (config initial SOC 95 %) |
| `auto_soc_end_pct` | 85.93 | % | battery state of charge at the end of the arena run |
| `auto_servo_current_mean_a` | 10.38 | A | mean servo-rail current in AUTO mode |
| `auto_flipped` | False | bool | true if the body tilted more than 45 deg |
| `arena_seed` | 0 | - | arena layout seed (0 = canonical layout) |

## 4. Power, torque and runtime

| key | value | unit | meaning |
|---|---|---|---|
| `stand_current_a` | 5.389 | A | servo-rail current while standing, mean over a window >= 3 s after the stand-up |
| `stand_battery_current_a` | 3.087 | A | battery current while standing (same window) |
| `walk_current_mean_a` | 10.6 | A | servo-rail current while walking at full speed (mean, first 1 s excluded) |
| `walk_current_peak_a` | 13.85 | A | largest 20 ms-average servo-rail current while walking |
| `walk_current_p95_a` | 13.38 | A | 95th percentile of the 20 ms-average servo-rail current while walking |
| `walk_battery_current_a` | 5.969 | A | battery current while walking (mean) |
| `walk_buck_limited_pct` | 0 | % | share of walking time where the rail current exceeded the 15 A buck limit (flag only) |
| `turn_current_mean_a` | 10.64 | A | servo-rail current while turning in place at 20 deg/s |
| `standup_current_peak_a` | 32.42 | A | largest 20 ms-average servo-rail current during power-up and stand-up from lying (above the 15 A buck limit: the model flags it but does not limit it) |
| `buck_limit_a` | 15 | A | SZBK buck converter constant-current limit used by the model |
| `walk_peak_util_substep_pct` | 88.62 | % stall | largest single-servo torque within any 2 ms physics step while walking |
| `standup_current_peak_no_quirk_a` | 24.08 | A | same stand-up peak with safety.replicate_powerup_dt = false, i.e. without the firmware's 1.1 s loop-dt jump after the blocking powerUpServos() |
| `standup_current_mean_3s_a` | 14.38 | A | mean servo-rail current over the first 3 s after ARM (power-up + stand-up) |
| `walk_util_coxa_peak_pct` | 34.01 | % stall | walking (PID ON, 6 V): peak 20 ms-average coxa torque over all legs |
| `walk_util_coxa_p95_pct` | 29.81 | % stall | walking: highest per-servo 95th-percentile coxa torque |
| `static_util_coxa_pct` | 0 | % stall | static analysis: worst coxa torque over the tripod support sets (vertical loads) |
| `walk_util_femur_peak_pct` | 70.89 | % stall | walking: peak 20 ms-average femur torque over all legs |
| `walk_util_femur_p95_pct` | 58.31 | % stall | walking: highest per-servo 95th-percentile femur torque |
| `static_util_femur_pct` | 57.9 | % stall | static analysis: worst femur torque over the tripod support sets |
| `walk_util_tibia_peak_pct` | 51.18 | % stall | walking: peak 20 ms-average tibia torque over all legs |
| `walk_util_tibia_p95_pct` | 48 | % stall | walking: highest per-servo 95th-percentile tibia torque |
| `static_util_tibia_pct` | 9.1 | % stall | static analysis: worst tibia torque over the tripod support sets |
| `femur_util_6v_pct` | 57.85 | % stall | static worst-case femur torque in tripod support, 6.0 V supply, reach 60 mm (firmware design) |
| `femur_util_walk_p95_6v_pct` | 47.52 | % stall | physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos, 20 ms averages), 6.0 V, reach 60 |
| `body_sag_6v_mm` | 1.524 | mm | physics: commanded minus measured body height while standing, 6.0 V, reach 60 |
| `stand_current_6v_a` | 5.385 | A | study: standing servo-rail current, 6.0 V, reach 60 |
| `walk_current_6v_a` | 10.61 | A | study: mean walking servo-rail current, 6.0 V, reach 60 |
| `walk_speed_6v_mm_s` | 69.27 | mm/s | study: average walking speed, 6.0 V, reach 60 |
| `femur_util_5v_pct` | 65.83 | % stall | static worst-case femur torque, 5.0 V supply (stall torque interpolated to 9.67 kg.cm), reach 60 mm |
| `femur_util_walk_p95_5v_pct` | 59.05 | % stall | physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos), 5.0 V, reach 60 |
| `body_sag_5v_mm` | 1.843 | mm | physics: body sag while standing, 5.0 V, reach 60 |
| `stand_current_5v_a` | 5.996 | A | study: standing servo-rail current, 5.0 V, reach 60 |
| `walk_current_5v_a` | 12.09 | A | study: mean walking servo-rail current, 5.0 V, reach 60 |
| `walk_speed_5v_mm_s` | 68.57 | mm/s | study: average walking speed, 5.0 V, reach 60 |
| `femur_util_6v_reach100_pct` | 97.55 | % stall | static worst-case femur torque, 6.0 V, wide 100 mm reach |
| `femur_util_walk_p95_6v_reach100_pct` | 63.3 | % stall | physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos), 6.0 V, reach 100 |
| `body_sag_6v_reach100_mm` | 4.796 | mm | physics: body sag while standing, 6.0 V, reach 100 |
| `stand_current_6v_reach100_a` | 9.608 | A | study: standing servo-rail current, 6.0 V, reach 100 |
| `walk_current_6v_reach100_a` | 10.75 | A | study: mean walking servo-rail current, 6.0 V, reach 100 |
| `walk_speed_6v_reach100_mm_s` | 62 | mm/s | study: average walking speed, 6.0 V, reach 100 |
| `femur_util_5v_reach100_pct` | 111 | % stall | static worst-case femur torque, 5.0 V, wide 100 mm reach (>100 % = would stall) |
| `femur_util_walk_p95_5v_reach100_pct` | 70.33 | % stall | physics: 95th percentile of femur torque while walking (pooled over the 6 femur servos), 5.0 V, reach 100 |
| `body_sag_5v_reach100_mm` | 5.779 | mm | physics: body sag while standing, 5.0 V, reach 100 |
| `stand_current_5v_reach100_a` | 11.04 | A | study: standing servo-rail current, 5.0 V, reach 100 |
| `walk_current_5v_reach100_a` | 12.15 | A | study: mean walking servo-rail current, 5.0 V, reach 100 |
| `walk_speed_5v_reach100_mm_s` | 59.75 | mm/s | study: average walking speed, 5.0 V, reach 100 |
| `runtime_stand_min` | 37.58 | min | predicted runtime from full charge to the 10.5 V cutoff at the standing current |
| `runtime_auto_min` | 19.58 | min | predicted runtime from full charge to the 10.5 V cutoff at the mean autonomous-mode current |
| `runtime_walk_min` | 19.17 | min | predicted runtime from full charge to the 10.5 V cutoff at the full-speed walking current |

## 5. Static analysis

| key | value | unit | meaning |
|---|---|---|---|
| `static_stand_margin_mm` | 183.5 | mm | static stability margin with all six feet down (COM to support-polygon edge) |
| `static_walk_min_margin_mm` | 79.74 | mm | smallest static stability margin while walking (tripod support) |
| `static_max_stride_mm` | 179.6 | mm | largest forward stride reachable within the joint limits |
| `static_stand_current_a` | 6.293 | A | static (analytic) standing-current estimate |
| `static_walk_current_a` | 8.496 | A | static walking-current estimate (x1.35 dynamic factor) |
| `static_runtime_walk_min` | 24.96 | min | static runtime estimate while walking (from SOC 95 %) |
| `static_femur_util_pct` | 57.85 | % stall | static worst-case femur torque in tripod support at 6 V (same as femur_util_6v_pct) |
| `stand_femur_deg` | 37.56 | deg | femur angle of the stand pose (firmware convention, + = up) |
| `stand_tibia_deg` | -40.87 | deg | tibia angle of the stand pose (firmware convention, + = foot outward) |

## 6. Gait

| key | value | unit | meaning |
|---|---|---|---|
| `gait_period_s` | 1.2 | s | gait cycle period |
| `gait_duty_factor_cmd` | 0.5 | - | commanded duty factor (fraction of the cycle a foot is on the ground) |
| `gait_duty_factor_measured_mean` | 0.5302 | - | measured duty factor from the foot touch sensors, mean of the 6 legs |
| `gait_duty_factor_measured_min` | 0.4888 | - | measured duty factor, smallest leg |
| `gait_duty_factor_measured_max` | 0.5548 | - | measured duty factor, largest leg |

## 7. Auto-tuning

| key | value | unit | meaning |
|---|---|---|---|
| `tuned_kp` | 2.304 | - | auto-tuned heading PID Kp |
| `tuned_ki` | 0 | 1/s | auto-tuned heading PID Ki |
| `tuned_kd` | 0.082 | s | auto-tuned heading PID Kd |
| `firmware_kp` | 1.2 | - | heading PID Kp in the firmware (Config.h) |
| `firmware_ki` | 0.15 | 1/s | heading PID Ki in the firmware |
| `firmware_kd` | 0.05 | s | heading PID Kd in the firmware |
| `autotune_cost_firmware` | 42.17 | - | auto-tune cost of the firmware gains (lower is better) |
| `autotune_cost_tuned` | 37.71 | - | auto-tune cost of the best gains found |
| `autotune_improvement_pct` | 10.57 | % | cost reduction of the tuned gains vs the firmware gains |
| `autotune_evals` | 60 | count | number of simulations evaluated by the auto-tuner |
| `autotune_elapsed_s` | 17.29 | s | wall-clock time of the auto-tuning |
| `autotune_workers` | 12 | count | parallel worker processes used by the auto-tuner |
| `tuned_turn_overshoot_pct` | 1.436 | % | +60 deg step overshoot with the auto-tuned gains |
| `tuned_turn_settling_time_s` | 3.68 | s | +60 deg step settling time (+-5 %) with the auto-tuned gains |
| `tuned_turn_rise_time_s` | 2.64 | s | +60 deg step 10-90 % rise time with the auto-tuned gains |

## 8. Morphology gallery

| key | value | unit | meaning |
|---|---|---|---|
| `morph_quadruped_walk_15s_m` | 0.3807 | m | quadruped example: forward distance in a 15 s full-speed walk |
| `morph_quadruped_servos` | 12 | count | servo count of the quadruped example |
| `morph_quadruped_static_max_util_pct` | 62.05 | % stall | quadruped: static worst-case joint torque while walking |
| `morph_quadruped_walk_current_a` | 6.463 | A | quadruped: mean servo-rail current while walking |
| `morph_hexapod_walk_15s_m` | 1.067 | m | hexapod (real robot): forward distance in a 15 s full-speed walk |
| `morph_hexapod_servos` | 18 | count | servo count of the hexapod |
| `morph_hexapod_static_max_util_pct` | 57.85 | % stall | hexapod: static worst-case joint torque while walking |
| `morph_hexapod_walk_current_a` | 10.61 | A | hexapod: mean servo-rail current while walking |
| `morph_octopod_walk_15s_m` | 1.07 | m | octopod example: forward distance in a 15 s full-speed walk |
| `morph_octopod_servos` | 24 | count | servo count of the octopod example |
| `morph_octopod_static_max_util_pct` | 47.05 | % stall | octopod: static worst-case joint torque while walking |
| `morph_octopod_walk_current_a` | 13.78 | A | octopod: mean servo-rail current while walking |

## 9. Renders and videos

| key | value | unit | meaning |
|---|---|---|---|
| `hero_render_count` | 4 | count | number of 1920x1080 hero renders written |
| `video_auto_frames` | 850 | frames | frames in twin_autonomous.mp4 (counted by re-opening the file) |
| `video_auto_duration_s` | 28.33 | s | duration of twin_autonomous.mp4 |
| `video_auto_fps` | 30 | 1/s | frame rate of twin_autonomous.mp4 |
| `video_auto_segments` | 2 | count | continuous segments in twin_autonomous.mp4 (cuts are labelled in the video) |
| `video_pid_frames` | 480 | frames | frames in twin_pid_on_off.mp4 (counted by re-opening the file) |
| `video_pid_duration_s` | 16 | s | duration of twin_pid_on_off.mp4 (15 s walk + 1 s hold) |
| `video_pid_fps` | 30 | 1/s | frame rate of twin_pid_on_off.mp4 |

## Script timing

| key | value | unit | meaning |
|---|---|---|---|
| `runtime_section_pid_s` | 2.027 | s | wall-clock time of the 'pid' section of this script |
| `runtime_section_turn_s` | 1.28 | s | wall-clock time of the 'turn' section of this script |
| `runtime_section_arena_s` | 6.067 | s | wall-clock time of the 'arena' section of this script |
| `runtime_section_power_s` | 5.749 | s | wall-clock time of the 'power' section of this script |
| `runtime_section_static_s` | 1.249 | s | wall-clock time of the 'static' section of this script |
| `runtime_section_gait_s` | 0.3988 | s | wall-clock time of the 'gait' section of this script |
| `runtime_section_autotune_s` | 18.84 | s | wall-clock time of the 'autotune' section of this script |
| `runtime_section_morph_s` | 4.093 | s | wall-clock time of the 'morph' section of this script |
| `runtime_section_hero_s` | 0.555 | s | wall-clock time of the 'hero' section of this script |
| `runtime_section_video_auto_s` | 21.55 | s | wall-clock time of the 'video_auto' section of this script |
| `runtime_section_video_pid_s` | 13.26 | s | wall-clock time of the 'video_pid' section of this script |

<!-- thermal:begin (generated by scripts/generate_results.py, section 'thermal'; edits are overwritten) -->
## 10. Buck converter overheating: thermal model (MODEL ESTIMATE)

> **Model estimate, not a measurement.** `metrics.json["thermal"]` comes from `hexapod_twin/thermal.py`, a lumped 2-node RC model of the SZBK 20 A buck converter, using typical published values for this class of module and hand estimates from the robot's geometry. The servo-rail load is the twin's simulated current. Treat the absolute temperatures as ±15-20 °C. The *comparison* between the enclosures is the robust result. Generated 2026-11-28T19:31:20; figures `fig_buck_thermal.png` and `fig_buck_losses.png`.

Session profile: stand-up spike (mean 14.4 A over 3 s), stand until 1 min (5.4 A), then continuous walking (10.6 A avg, 13.9 A peak). Load source: 20 ms servo-rail trace of the twin's power run (results/data/power_sequence.csv).

### Key numbers

| key | value | unit | meaning |
|---|---|---|---|
| `thermal.ambient_c` | 30 | °C | room temperature (lab in Bengaluru); 25-35 °C sensitivity below |
| `thermal.v_in_v / v_out_v` | 11.1 / 6.0 | V | battery side (3S nominal) / servo-rail set-point |
| `thermal.cc_limit_a` | 15 | A | buck constant-current limit (as in config.power.buck_limit_a) |
| `thermal.load_stand_a` | 5.389 | A | servo-rail current while standing (twin) |
| `thermal.load_walk_mean_a` | 10.61 | A | mean servo-rail current while walking (6 whole gait cycles of the twin's trace) |
| `thermal.load_walk_peak_a` | 13.85 | A | peak 20 ms servo-rail current while walking |
| `thermal.load_walk_rms_a` | 10.75 | A | RMS walking current (the I² losses follow this, not the mean) |
| `thermal.p_loss_10a_w` | 5.328 | W | buck loss at 10 A, 11.1 V → 6.0 V (sanity check: several W, not tens) |
| `thermal.p_loss_stand_w` | 2.539 | W | buck loss while standing |
| `thermal.p_loss_walk_w` | 5.847 | W | buck loss averaged over the walking ripple |
| `thermal.p_loss_walk_peak_w` | 8.439 | W | buck loss at the walking peak current |
| `thermal.p_loss_cc_limit_w` | 9.504 | W | buck loss at the 15 A CC limit |
| `thermal.eff_stand_pct / eff_walk_pct / eff_cc_limit_pct` | 92.7 / 91.6 / 90.5 | % | efficiency η |
| `thermal.p_other_walk_w` | 8.046 | W | other heat inside the shell while walking (logic + share of coxa-servo heat) |
| `thermal.t_fail_c` | 120 | °C | failure threshold (band 110-130 °C), see basis below |
| `thermal.standup_spike_delta_c` | 0.2433 | K | extra hot-spot heating from one stand-up spike vs standing (too short to matter) |
| `thermal.battery_pack_walk_min` | 19.17 | min | one 2200 mAh pack lasts this long when walking (twin): longer runs need pack swaps or a bench supply |

### Per enclosure (`thermal.enclosures.<enclosure>.<key>`)

| key | closed shell (as built) | vents, buck at a vent | 30 mm fan + vents | unit | meaning |
|---|---|---|---|---|---|
| `r_th_k_per_w` | 9.0 | 7.5 | 2.5 | K/W | hot-spot → its local air (R1) |
| `f_room` | 0.00 | 0.70 | 0.80 | - | share of the heatsink's air that is room air (0 = only shell air) |
| `r_shell_k_per_w` | 2.90 | 1.90 | 0.60 | K/W | shell air → room (R2: walls, vents, fan) |
| `c_th_j_per_k` | 60 | 60 | 60 | J/K | hot-spot heat capacity (C1) |
| `c_shell_j_per_k` | 250 | 250 | 250 | J/K | shell-interior heat capacity (C2) |
| `r_eff_k_per_w` | 11.90 | 7.66 | 2.52 | K/W | effective hot-spot rise per W of buck loss alone, at steady state |
| `tau_fast_min` | 6.1 | 6.5 | 2.2 | min | fast time constant (heatsink) |
| `tau_slow_min` | 17.9 | 8.7 | 2.7 | min | slow time constant (shell soak) |
| `temp_5min_c` | 52 | 50 | 43 | °C | hot-spot temperature 5 min into the session |
| `temp_10min_c` | 71 | 63 | 45 | °C | … after 10 min |
| `temp_20min_c` | 93 | 74 | 46 | °C | … after 20 min (end of the session) |
| `temp_20min_band_c` | 82–101 | 63–83 | 41–50 | °C | after 20 min with all thermal resistances ×0.7 – ×1.3 |
| `status_20min` | HOT | WARM | OK | - | OK / WARM >70 / HOT >90 / CRITICAL >110 / FAILED ≥120 °C |
| `rise_rate_end_c_per_min` | 1.72 | 0.61 | 0.01 | °C/min | still rising at the end of the session by |
| `shell_20min_c` | 56 | 46 | 35 | °C | shell-air temperature after 20 min (PLA softens from ~55-60 °C) |
| `steady_walk_c` | 123 | 79 | 46 | °C | equilibrium with continuous walking |
| `steady_walk_band_c` | 95–151 | 64–94 | 41–50 | °C | equilibrium with continuous walking, R ×0.7 – ×1.3 |
| `steady_shell_walk_c` | 70 | 48 | 35 | °C | shell-air equilibrium with continuous walking |
| `steady_stand_c` | 75 | 52 | 37 | °C | equilibrium while standing still |
| `steady_cc_limit_c` | 174 | 108 | 55 | °C | equilibrium at the 15 A CC limit |
| `time_to_fail_walk_min` | 61 | never | never | min | continuous walking from cold until 120 °C (never = stays below) |
| `time_to_fail_walk_band_min` | never–30 | never–never | never–never | min | same with R ×0.7 – ×1.3 |
| `time_to_fail_cc_limit_min` | 16 | never | never | min | continuous 15 A (pushing / legs fighting) from cold until 120 °C |

### Ambient sensitivity (closed shell, same session)

| ambient | after 20 min | status | equilibrium walking | time to 120 °C walking |
|---|---|---|---|---|
| 25 °C | 88 °C | WARM | 118 °C | never |
| 30 °C | 93 °C | HOT | 123 °C | 61 min |
| 35 °C | 98 °C | HOT | 128 °C | 43 min |

### What tips it over (`thermal.scenarios`, continuous load from a cold start)

| scenario | enclosure | rail current | time to 120 °C | equilibrium |
|---|---|---|---|---|
| Walking (10.6 A avg), 30 °C | Closed shell (as built) | 10.6 A | 61 min | 123 °C |
| Walking, hot day 35 °C | Closed shell (as built) | 10.6 A | 43 min | 128 °C |
| Walking, R_th +30 % | Closed shell (as built) | 10.6 A | 30 min | 151 °C |
| Walking + 1 stalled servo (+2.4 A) | Closed shell (as built) | 13.0 A | 24 min | 148 °C |
| Pushing / legs fighting at the 15 A CC limit | Closed shell (as built) | 15.0 A | 16 min | 174 °C |
| Jam at 20 A with the CC knob at max | Closed shell (as built) | 20.0 A | 8 min | 246 °C |
| Standing still (5.4 A) | Closed shell (as built) | 5.4 A | never | 75 °C |
| Vents: pushing at 15 A | Vents, buck at a vent | 15.0 A | never | 108 °C |
| Fan: pushing at 15 A | 30 mm fan + vents | 15.0 A | never | 55 °C |

### Model estimate - assumptions

| parameter | value used | plausible range / basis |
|---|---|---|
| Topology | non-synchronous buck: TL494-class PWM, high-side N-MOSFET, dual Schottky freewheel diode, powder-core toroid, CC sense shunt; no thermal shutdown | typical construction of 300 W / 20 A CC/CV modules |
| Input / output | 11.1 V (3S nominal) -> 6.0 V servo rail; CC limit 15 A | 12.6 V full pack gives ~6 % more loss |
| Switching frequency | 100 kHz | 65-150 kHz |
| MOSFET R_ds(on), hot | 10 mΩ | 8-15 mΩ |
| Switching time t_r + t_f | 120 ns | 60-200 ns |
| Schottky V_f = V_f0 + r_d·I (hot) | 0.38 V + 12 mΩ·I (0.51 V at 10.6 A) | 0.45-0.60 V at 10 A |
| Inductor DCR | 6 mΩ | 4-10 mΩ |
| Shunt + PCB + terminals | 8 mΩ | 5-15 mΩ |
| Core + quiescent | 0.2 W + 0.3 W | 0.25-0.9 W |
| Temperature dependence of R_ds(on), V_f, leakage | not modelled (hot values used; R_ds rises and V_f falls with temperature, so they partly cancel) | - |
| Logic electronics heat inside the shell | 2.0 W | 1.5-3.0 W (LM2596 + Arduino Mega + NRF24 PA/LNA + IMU + IR) |
| Coxa-servo heat into the shell | 9.5 % of servo-rail power (6.0 W at 10.6 A) | 5-13 %: coxa servos draw 19 % of the rail current when walking (twin); 30-70 % of their heat stays inside |
| Shell | closed hexagonal PLA shell, 240 x 220 x 46 mm, ~0.11 m² outer surface | from the twin geometry |
| Ambient | 30 °C (lab in Bengaluru) | 25-35 °C (shifts every temperature 1:1) |
| Enclosure: Closed shell (as built) | R1 9.0 K/W, C1 60 J/K, f_room 0.0, R2 2.9 K/W, C2 250 J/K | R1 7.0-12.0, R2 2.0-4.3 K/W, C2 150-450 J/K. Buck inside the closed 3D-printed shell, with no openings. In open air the module's hot-spot resistance is ~7 K/W: two small extruded heatsinks, plus the toroid and the PCB. That fits the usual seller advice to add cooling above ~15 A. The 46 mm body leaves only ~10-15 mm above the fins, so the plume is choked: +30 % -> 9 K/W. Shell air to room: 2.9 K/W. That is ~0.11 m² with an inside film of ~5 W/m²K (convection + radiation), a 2.5 mm PLA wall (0.17 K/W), and an outside film of ~10 W/m²K (convection ~4 + radiation ~6). |
| Enclosure: Vents, buck at a vent | R1 7.5 K/W, C1 60 J/K, f_room 0.7, R2 1.9 K/W, C2 250 J/K | R1 6.0-9.5, R2 1.4-2.5 K/W, C2 150-450 J/K. The buck is mounted under a cut-out in the top plate, with its heatsink fins in the opening, plus side inlet slots. The fins see ~70 % room air, with almost open-air natural convection (7.5 K/W). The shell is only 46 mm tall, so the chimney flow is weak: ~0.15 L/s through ~2 x 15 cm² of vents, which gives 1/(rho·c_p·Q) ~5.7 K/W, in parallel with the walls -> 1.9 K/W. |
| Enclosure: 30 mm fan + vents | R1 2.5 K/W, C1 60 J/K, f_room 0.8, R2 0.6 K/W, C2 250 J/K | R1 1.8-3.5, R2 0.45-0.9 K/W, C2 150-450 J/K. A 30 mm 5 V fan (~4 CFM free air, ~0.4 W) in the shell wall blows room air across the buck heatsinks and out through the vents. Forced convection at ~2 m/s raises the fins' heat-transfer coefficient ~3-4x (7 -> 2.5 K/W). The fan also replaces the shell air: ~1.2 L/s against the vent restriction is 0.69 K/W, in parallel with the walls -> 0.6 K/W. |
| Failure threshold | 120 °C hot-spot (band 110-130 °C) | Failure is taken at a hot-spot (heatsink / diode-MOSFET tab) temperature of 120 °C, with a band of 110-130 °C. There, the 105 °C-rated electrolytic capacitors next to the heatsinks are beyond their rating. The Schottky junction runs ~5-10 K hotter still, and its reverse leakage rises exponentially (thermal runaway). The MOSFET and the commercial-grade PWM controller are far outside their comfortable range, and the solder joints of the tabs degrade. The module has no over-temperature shutdown, so nothing stops it. |
| Not modelled | temperature-dependent R_ds(on)/V_f, battery sag, sunlight, the airflow from walking (~0.07 m/s), heat-soak between sessions | each shifts the result by a few °C |

Thermal network: hot-spot (C1) → local air through R1. A share `f_room` of that air is room air, the rest is shell air. Shell air (C2) → room through R2. The losses are η(I, V_in, V_out) of a non-synchronous buck: diode V_f·I·(1−D) + MOSFET I²R_ds·D + switching ½·V_in·I·t_sw·f_sw + gate drive + I²(DCR + shunt) + core + quiescent. The network is integrated exactly (matrix exponential).

<!-- thermal:end -->

<!-- systems:begin (generated by scripts/generate_results.py, section 'systems'; edits are overwritten) -->
## 11. Engineering physics: actuators, power tree, whole-robot heating (MODEL ESTIMATE)

> **Model estimate, not a measurement.** `metrics.json["systems"]` comes from `hexapod_twin/systems/` (actuator datasheet profiles, battery + regulators + rails, and a lumped thermal network of 44 nodes). Heat inputs are the twin's own actuator and power-system outputs while walking (configs/hexapod_full_systems.json). Typical / estimated parameters, each with a source in `hexapod_twin/systems/thermal_db.py`. Treat absolute temperatures as ±15-20 °C; the comparisons are the robust result. Generated 2026-11-28T22:24:19; figures `fig_component_thermal.png`, `fig_power_tree.png`, `fig_actuator_comparison.png`.

Session: stand-up, stand until 1 min, then continuous walking (the recorded 60 s walking profile repeats); scenario `flat`, room 30 °C. Walking: 10.60 A servo rail, 6.00 A battery. Cost of the whole systems layer: 0.175 ms per control tick (headless 23x real time).

### Component temperatures after 20 min (`systems.enclosures.<enclosure>.components.<key>`)

| component | limit | closed shell (as built) | vents, buck at a vent | 30 mm fan + vents |
|---|---|---|---|---|
| Servo winding (hottest) (`wind`) | 120 °C | 102 °C HOT | 102 °C HOT | 102 °C HOT |
| Servo case (hottest) (`case`) | 85 °C | 82 °C HOT | 82 °C HOT | 82 °C HOT |
| SZBK buck hot-spot (`reg`) | 120 °C | 95 °C HOT | 76 °C WARM | 46 °C OK |
| MCU board (`mcu`) | 105 °C | 70 °C WARM | 63 °C WARM | 54 °C OK |
| Wiring / XT60 (`wire`) | 100 °C | 65 °C WARM | 57 °C OK | 49 °C OK |
| Logic regulator (`lreg`) | 150 °C | 60 °C OK | 52 °C OK | 43 °C OK |
| Shell air (`shell`) | 60 °C | 55 °C WARM | 45 °C WARM | 36 °C OK |
| Battery (`batt`) | 80 °C | 42 °C OK | 39 °C OK | 36 °C OK |
| Radio (`radio`) | 85 °C | 66 °C WARM | 58 °C OK | 49 °C OK |

| key | closed shell | vents | fan + vents | meaning |
|---|---|---|---|---|
| `buck_20min_c` | 95.0 | 76.1 | 46.4 | buck hot-spot after 20 min (this network) |
| `buckthermal_20min_c` | 93.5 | 74.2 | 45.7 | the same from BuckThermal (`metrics.json["thermal"]`) |
| `buck_delta_vs_buckthermal_c` | 1.6 | 1.9 | 0.8 | difference (the network adds wiring heat and resolves the logic boards; agreement check) |
| `n_hot_nodes` | 10 | 9 | 9 | nodes at HOT or worse after 20 min |
| `n_failed_nodes` | 0 | 0 | 0 | nodes FAILED during the session |

Accelerated-time check: the live twin with `time_scale_thermal` = 20 walked 60 s (21 thermal minutes, from a cold start without the standing minute): buck 97.3 °C, hottest winding 100.1 °C, shell air 55.6 °C.

### Power tree while walking (`systems.power_tree`, W)

| key | value | meaning |
|---|---|---|
| `chemical_w` | 72.82 | battery chemical power (OCV × I) |
| `pack_heat_w` | 0.68 | pack internal resistance I²R |
| `wiring_w` | 0.29 | main leads, XT60, switch, fuse |
| `regulator_loss_w` | 6.12 | servo buck loss |
| `distribution_w` | 1.15 | servo-rail distribution (bus, terminals, leg cables) |
| `servo_delivered_w` | 62.47 | electrical power reaching the servos |
| `servo_copper_w` | 11.93 | winding copper loss |
| `servo_case_w` | 46.69 | motor iron/brushes, gears, driver (case heat) |
| `servo_mech_out_w` | 3.84 | positive mechanical work into the legs |
| `servo_absorbed_w` | 0.09 | work absorbed by back-driven servos (back to heat) |
| `logic_reg_loss_w` | 0.25 | LM2596 loss |
| `logic_delivered_w` | 1.88 | MCU, radio, IMU, IR |
| `efficiency_to_servos_pct` | 85.78 | % of the battery power that reaches the servos |
| `balance_error_pct` | 0.00 | energy-ledger closing error (%) |

### Actuator comparison on this robot (`systems.actuators.<id>`)

| actuator | supply | stall torque | stance margin | walk current | servo power | hottest winding @15 min | first trip | latency | mass |
|---|---|---|---|---|---|---|---|---|---|
| MG995 (as built) | 6.0 V | 1.08 N·m | 54 % | 10.6 A | 62 W | 99 °C HOT (RM-femur) | none in 15 min | 13.0 ms | 55 g |
| MG996R | 6.0 V | 1.08 N·m | 54 % | 10.6 A | 62 W | 100 °C HOT (RM-femur) | none in 15 min | 12.0 ms | 55 g |
| DS3218 (20 kg) | 6.0 V | 2.00 N·m | 79 % | 7.6 A | 45 W | 66 °C OK (RM-femur) | none in 15 min | 11.5 ms | 60 g |
| XL430-W250 (smart) | 11.1 V | 1.40 N·m | 69 % | 5.5 A | 67 W | 97 °C HOT (RM-femur) | overheat shutdown after 11 min (RM-femur case) | 1.3 ms | 57 g |

Stance margin = 1 − (largest mean joint torque while standing) / stall torque at the supply. Latency = mean command latency (half the PWM / bus frame + electronics). Winding temperature: the same 15-min session (1 min stand, then walking) through the thermal network, closed shell, as if it kept running; 'first trip' is when a winding would burn out or a smart servo's overheat shutdown (internal sensor, case node) would cut its torque.

### Thermal network - assumptions

| parameter | value used | source / range |
|---|---|---|
| Servo winding -> case / case -> air | 10.0 / 28.0 K/W convection + radiation (eps 0.9) + brackets | No thermal datasheet exists for hobby servos. The profile values (actuator_db: R_winding-case, R_case-amb still-air CONVECTION, C_winding, C_case, t_max) are used as given. The network adds the two paths the profile leaves out: RADIATION from the case, h_rad = 4·eps·sigma·T_m³ = 6.9 W/m²K at eps 0.9 and T_m 50 °C over the case area from dims_mm (MG995: 0.0068 m² -> 0.047 W/K), and CONDUCTION into the aluminium brackets (~0.01 W/K, estimate). MG995 total: 1/28 + 0.047 + 0.010 = 0.093 W/K -> 10.7 K/W case -> room (plausible range 8-16 K/W). |
| Servo heat capacities | winding 5.0 J/K, case 35.0 J/K | masses x specific heats |
| Servo losses | I²·R_w (R_w = V/I_stall) + gear loss (eta 0.65) + 75 % of output work returned | Electrical input per servo P = V_rail·I. Winding (copper) loss I_m²·R_w with I_m = I - I_idle and R_w = V_rated / I_stall (the stall current is set by the winding + driver resistance). The idle current V·I_idle is the servo PCB (case node). The rest is shaft power: the gear loss (1 - eta_gear) heats the case; of the eta_gear·P_shaft delivered to the leg, walking returns most as negative work that back-drives the servos again (heat in the servos). Only work_export_frac = 25 % (10-40 %, assumption) leaves the servo as foot slip, impacts and structure damping. |
| Coxa servos | 50 % of their heat goes into the shell air | Coxa servos are mounted in the body plate with ~half of the servo inside the shell: 50 % of their heat is released into the shell air (the same 50 % as BuckThermal SHELL_SOURCES), the outer half sheds the rest through half the case area. The reverse flow from hot shell air into the coxa servos is not resolved (it would cool the shell by a few K). Femur and tibia servos are on the legs, in free air. |
| Battery | R_amb 8.0 K/W, C from mass | Battery strapped under the body plate, outside the shell (assumption; the BuckThermal shell heat does not include the battery either). Heat = I_batt²·R_pack (pack + leads resistance from the power system). Mass from capacity: 3S 2200 mAh ~180 g; C = m·1.0 J/gK. R_amb 8 K/W (6-11). |
| Logic heat | MCU 1.4 W, radio 0.3 W, LM2596 eta 0.85 | Logic load 7.5 V x 0.25 A = 1.9 W (config.power: logic_v x logic_current_a): Mega board ~1.4 W (incl. its 5 V linear regulator), radio ~0.3 W, IMU ~0.02 W, IR modules (outside, ~0.15 W, not modelled). LM2596 loss at 85 % efficiency ~0.33 W. Total inside the shell ~2.0 W, matching BuckThermal's p_logic_w = 2.0 W. |
| Wiring / XT60 | 4 mΩ main + 4 mΩ rail | I²R in the main battery leads + XT60 + switch (~4 mΩ, 2-8) at the battery current, and in the servo-rail bus (~4 mΩ, 2-10) at the rail current. The buck's own terminals/PCB are already in BuckThermal's 8 mΩ shunt+PCB term, so they are not counted twice. With the power system's distribution loss (bus + terminals + leg cables), 50 % (30-70) is taken as inside the shell; the leg cables shed the rest to the room. |
| Ambient | per world | Ambient by world: default 30 °C (lab in Bengaluru, as BuckThermal), indoor lab 26 °C, forest 24 °C, alpine 9 °C, beach 32 °C, desert 41 °C (hot afternoon). Mars: -40 °C (a mild equatorial afternoon is -20..+20 °C, nights -80 °C); at ~0.6 kPa convection is ~10x weaker, so every conductance to the outside is scaled by 0.5 (radiation, ~half of h on Earth, remains). Simple factor, documented as such. |
| Node mcu | C 15.0 J/K, R 12.0 K/W | Mega PCB 101x53 mm FR4 + parts ~35 g -> 15 J/K; two faces 0.0107 m² at ~5 W/m²K in confined air plus conduction to standoffs -> 12 K/W (8-20) board-average to shell air. |
| Node logic_regulator | C 5.0 J/K, R 30.0 K/W | LM2596 module: TO-263 on a 43x21 mm PCB, junction-to-air ~30 K/W (TI app note for ~1 in² copper; 25-40). |
| Node radio | C 3.0 J/K, R 40.0 K/W | NRF24 PA/LNA module + adapter ~6 g; 40 K/W (30-60) to shell air. |
| Node imu | C 1.0 J/K, R 80.0 K/W | GY-521 board ~2 g; 80 K/W. Self-heating is negligible; it follows the shell air. |
| Node wiring | C 12.0 J/K, R 15.0 K/W | 14 AWG main leads (~0.3 m), XT60, power switch, rail bus to the two PCA9685 boards: ~40 g copper + insulation -> 12 J/K; 15 K/W to shell air. |
| Status limits: servo_winding | WARM >70, HOT >100, CRITICAL >115, FAILED ≥130 °C | Enamelled copper of small DC motors is class B/F (130/155 °C) but the brush gear, plastic end-bell and ferrite magnets of hobby-servo motors limit it to ~110-130 °C. FAILED = t_max_winding_c of the actuator profile (130 °C default): burnt winding or melted brush holder, the servo stops (joint limp). |
| Status limits: servo_case | WARM >55, HOT >70, CRITICAL >85, FAILED never (status only) °C | Servo cases are nylon/ABS; they soften from ~85-95 °C and the potentiometer drifts above ~70 °C. Status only, no failure latch. |
| Status limits: regulator | WARM >70, HOT >90, CRITICAL >110, FAILED ≥120 °C | Same levels and failure threshold as BuckThermal (hexapod_twin/thermal.py, STATUS_LEVELS / T_FAIL_C): 105 °C capacitors next to the heatsinks; no thermal shutdown. |
| Status limits: battery | WARM >45, HOT >60, CRITICAL >70, FAILED ≥80 °C | LiPo: discharge rated up to 60 °C (typical datasheets), warn at 60 °C, critical at 70 °C (accelerated ageing, swelling); 80 °C = cell damage, stop using the pack. |
| Status limits: mcu | WARM >60, HOT >75, CRITICAL >85, FAILED ≥105 °C | ATmega2560 and most MCUs: industrial range -40..85 °C. Above ~105 °C brown-outs, flash/EEPROM errors and resets are expected (assumption). |
| Status limits: logic_regulator | WARM >85, HOT >105, CRITICAL >125, FAILED ≥150 °C | LM2596: junction rated 125 °C, thermal shutdown ~150 °C (TI datasheet). |
| Status limits: electronics | WARM >60, HOT >75, CRITICAL >85, FAILED never (status only) °C | nRF24L01+ / MPU-6050: rated -40..85 °C (datasheets). Status only. |
| Status limits: wiring | WARM >60, HOT >80, CRITICAL >100, FAILED never (status only) °C | PVC hook-up wire 80-105 °C, silicone wire 200 °C, XT60 housing (PA) ~120 °C. Status only. |
| Status limits: shell_air | WARM >45, HOT >55, CRITICAL >60, FAILED never (status only) °C | PLA glass transition ~55-60 °C: above it the printed shell creeps and the mounts sag. Status only. |

Network: servo winding → case → room (convection + radiation + brackets); the coxa servos release half of their heat into the shell air; the buck hot-spot and the shell air use BuckThermal's R/C per enclosure; MCU, LM2596, radio, IMU and wiring sit in the shell air; the battery is strapped under the body. Linear, integrated exactly (matrix exponential) for any step; statuses OK / WARM / HOT / CRITICAL / FAILED (latched).

<!-- systems:end -->

## Notes on interpretation

* **Heading error** uses the physics ground truth (`yaw_true`), relative to the heading at the start of the walk. The PID itself only sees the IMU estimate (`*_yaw_est_*`).
* **Turn metrics** use the IMU heading estimate, i.e. the signal the firmware PID controls. Rise time is 10→90 % of the 60° step, overshoot is relative to the step size, settling uses a ±5 % (±3°) band, and `turn_done_time_s` is the firmware's own completion criterion (|e| < 5° held for 0.3 s).
* **Contacts**: `auto_body_contacts` counts torso-shell contact episodes (SPEC: body↔obstacle); `auto_robot_contact_episodes` also counts legs brushing walls or obstacles.
* **Static vs physics torque**: the static numbers put the whole weight on one tripod with the centre of mass in the middle and no dynamics (the same method as the design document). The physics numbers are measured in MuJoCo while walking (20 ms averages). The physics peaks come out below the static worst case at the wide 100 mm reach, so the static number is the conservative design bound. Both say the same thing: 6 V and a 60 mm reach leave margin, and 5 V with a 100 mm reach does not.
* **5 V** means the MG995 stall torque linearly interpolated between the 4.8 V (9.4 kg·cm) and 6 V (11 kg·cm) datasheet values, i.e. 9.67 kg·cm. The design document's hand calculation used 9.4 kg·cm for its '5 V' column.
* **Runtime** is predicted by discharging the battery model (3S LiPo OCV curve, 35 mΩ, 90 % buck efficiency) from full charge at a constant average load until the terminal voltage reaches the firmware's 10.5 V cutoff.
* **Current peaks** above 15 A are only flagged by the power model (`walk_buck_limited_pct`); the model does not reduce servo torque when the buck converter current-limits.
