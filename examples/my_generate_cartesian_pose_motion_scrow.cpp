// Copyright (c) 2023 Franka Robotics GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <cmath>
#include <iostream>

#include <franka/exception.h>
#include <franka/robot.h>

#include "examples_common.h"
#include <Eigen/Dense>

#include <atomic>
#include <fstream>
#include <iomanip>

#include <thread>
#include <chrono>

#include <sstream>
#include <string>
#include <array>

Eigen::Matrix4d arrayToEigen(const std::array<double, 16>& T) {
  Eigen::Matrix4d M;
  for (int col = 0; col < 4; col++) {
    for (int row = 0; row < 4; row++) {
      M(row, col) = T[col * 4 + row];  // 列主序
    }
  }
  return M;
}
std::array<double, 16> eigenToArray(const Eigen::Matrix4d& M) {
  std::array<double, 16> T;
  for (int col = 0; col < 4; col++) {
    for (int row = 0; row < 4; row++) {
      T[col * 4 + row] = M(row, col);
    }
  }
  return T;
}

/**
 * @example generate_cartesian_pose_motion.cpp
 * An example showing how to generate a Cartesian motion.
 *
 * @warning Before executing this example, make sure there is enough space in front of the robot.
 */

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <robot-hostname>" << std::endl;
    return -1;
  }
  try {
    franka::Robot robot(argv[1]);
    setDefaultBehavior(robot);

    // First move the robot to a suitable joint configuration
    std::array<double, 7> q_goal = {{
      57.4 * M_PI / 180.0,
      44.1 * M_PI / 180.0,
      -56.3 * M_PI / 180.0,
      -127.4 * M_PI / 180.0,
      60.8 * M_PI / 180.0,
      123.0 * M_PI / 180.0,
      92.7 * M_PI / 180.0
    }};
    
    MotionGenerator motion_generator(0.5, q_goal);
    std::cout << "WARNING: This example will move the robot! "
              << "Please make sure to have the user stop button at hand!" << std::endl
              << "Press Enter to continue..." << std::endl;
    std::cin.ignore();
    robot.control(motion_generator);
    std::cout << "Finished moving to initial joint configuration." << std::endl;

    // Set additional parameters always before the control loop, NEVER in the control loop!
    // Set collision behavior.
    robot.setCollisionBehavior(
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}});

    std::this_thread::sleep_for(std::chrono::seconds(3));
    std::array<double, 16> initial_pose;
    double time = 0.0;

     // ---------- 实时安全日志缓冲区与 wrapper ----------
    const double expected_period_s = 0.001; // 估计控制周期（根据你的系统调整）
    size_t capacity = static_cast<size_t>(std::ceil(10 / expected_period_s)) + 1000;
    std::vector<std::array<double, 8>> log_buffer(capacity); // 每行：{time, j0..j6}
    std::atomic<size_t> log_index{0};


    robot.control([&time, &initial_pose, &log_buffer, &log_index,&capacity](const franka::RobotState& robot_state,
                                         franka::Duration period) -> franka::CartesianPose {
      time += period.toSec();

      if (time == 0.0) {
        initial_pose = robot_state.O_T_EE;
      }

      // 读取 traj 内部时间（在同一线程内安全）
      double t = time;
      // 记录 robot_state.q（或记录 out.q 如需记录命令）
      size_t idx = log_index.fetch_add(1, std::memory_order_relaxed);
      if (idx < capacity) {
        log_buffer[idx][0] = t;
        for (int k = 0; k < 7; ++k) log_buffer[idx][k + 1] = robot_state.q[k];
      }

      Eigen::Matrix4d T0 = arrayToEigen(initial_pose);
      Eigen::Matrix4d T = T0;

      // ===== 平移（你原来的）=====
      constexpr double kRadius = 0.08;
      double angle = 2*M_PI  * (1 - std::cos(M_PI / 10.0 * time));
      T(0, 3) += kRadius * std::sin(angle);
      T(1, 3) += kRadius * (std::cos(angle) - 1);
      T(2, 3) += 0.04 * (angle / (4*M_PI));  
      // ===== 姿态：RPY =====
      Eigen::Matrix3d R0 = T0.block<3,3>(0,0);
      Eigen::Vector3d rpy = R0.eulerAngles(2, 1, 0);

      // 只改 yaw（最安全)
      rpy[1] +=  1.0/6.0*M_PI * (1 - std::cos(M_PI / 2.5 * time))/2.0;  
      Eigen::Matrix3d R = (
          Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitX())
      ).toRotationMatrix();

      T.block<3,3>(0,0) = R;

      if (time >= 10.0) {
        std::cout << std::endl << "Finished motion, shutting down example" << std::endl;
        return franka::MotionFinished(eigenToArray(T));
      }
      return eigenToArray(T);
    });

    // control 返回后把缓冲区写成 CSV
    size_t recorded = std::min(log_index.load(std::memory_order_relaxed), capacity);
    const std::string out_path = "/home/ubuntu/libfranka/examples/trajectory_log.csv";
    std::ofstream ofs(out_path);
    if (ofs) {
      ofs << "time";
      for (int i = 0; i < 7; ++i) ofs << ",j" << i;
      ofs << "\n";
      ofs << std::fixed << std::setprecision(6);
      for (size_t i = 0; i < recorded; ++i) {
        ofs << log_buffer[i][0];
        for (int k = 1; k < 8; ++k) ofs << "," << log_buffer[i][k];
        ofs << "\n";
      }
      ofs.close();
      std::cout << "Wrote " << recorded << " samples to " << out_path << std::endl;
    } else {
      std::cerr << "Failed to open " << out_path << " for writing\n";
    }
    // ---------- 日志结束 ----------

  } catch (const franka::Exception& e) {
    std::cout << e.what() << std::endl;
    return -1;
  }

  return 0;
}
