// ...existing code...
// Copyright (c) 2023 Franka Robotics GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <cmath>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <array>

#include <franka/exception.h>
#include <franka/robot.h>

#include "examples_common.h"

#include <Eigen/Dense>


// === 多段五次样条轨迹生成器（每段五次多项式，C2 连续，端点速度加速度为 0） ===
class QuinticMultiSegment {
 public:
  QuinticMultiSegment(const std::vector<std::array<double, 7>>& points,
                      const std::vector<double>& times)
      : points_(points), times_(times), t_(0.0), started_(false) {
    const size_t N = points_.size();
    if (N < 2 || times_.size() != N) {
      throw std::runtime_error("Waypoints / times size mismatch or too few points");
    }
    const size_t M = N - 1;  // 段数
    // 节点速度/加速度初始化（端点为零）
    v_.assign(N, std::array<double, 7>{});
    a_.assign(N, std::array<double, 7>{});
    for (size_t i = 0; i < N; ++i) {
      for (int j = 0; j < 7; ++j) {
        v_[i][j] = 0.0;
        a_[i][j] = 0.0;
      }
    }
    // 内部节点速度使用中心差分近似
    for (size_t i = 1; i + 1 < N; ++i) {
      double dt = times_[i + 1] - times_[i - 1];
      if (dt == 0.0) continue;
      for (int j = 0; j < 7; ++j) {
        v_[i][j] = (points_[i + 1][j] - points_[i - 1][j]) / dt;
      }
    }
    // 内部节点加速度近似（中心二阶差分）
    for (size_t i = 1; i + 1 < N; ++i) {
      double dt1 = times_[i] - times_[i - 1];
      double dt2 = times_[i + 1] - times_[i];
      double dt = times_[i + 1] - times_[i - 1];
      if (dt == 0.0) continue;
      for (int j = 0; j < 7; ++j) {
        double v_prev = (points_[i][j] - points_[i - 1][j]) / (dt1 == 0.0 ? 1.0 : dt1);
        double v_next = (points_[i + 1][j] - points_[i][j]) / (dt2 == 0.0 ? 1.0 : dt2);
        a_[i][j] = 2.0 * (v_next - v_prev) / dt;
      }
    }
    // 预计算每段每关节的五次多项式系数（局部时间 tau in [0, T]）
    coefs_.resize(M);
    for (size_t seg = 0; seg < M; ++seg) {
      double t0 = times_[seg];
      double t1 = times_[seg + 1];
      double T = t1 - t0;
      if (T <= 0.0) throw std::runtime_error("Non-positive segment duration");
      coefs_[seg].resize(7);
      for (int j = 0; j < 7; ++j) {
        Eigen::Matrix<double, 6, 6> A;
        Eigen::Matrix<double, 6, 1> b;
        A.setZero();
        // 条件： p(0)=p0, p'(0)=v0, p''(0)=a0, p(T)=p1, p'(T)=v1, p''(T)=a1
        A(0, 0) = 1;
        A(1, 1) = 1;
        A(2, 2) = 2;
        double T1 = T;
        double T2 = T * T;
        double T3 = T2 * T;
        double T4 = T3 * T;
        double T5 = T4 * T;
        A(3, 0) = 1; A(3, 1) = T1; A(3, 2) = T2; A(3, 3) = T3; A(3, 4) = T4; A(3, 5) = T5;
        A(4, 1) = 1; A(4, 2) = 2 * T1; A(4, 3) = 3 * T2; A(4, 4) = 4 * T3; A(4, 5) = 5 * T4;
        A(5, 2) = 2; A(5, 3) = 6 * T1; A(5, 4) = 12 * T2; A(5, 5) = 20 * T3;

        b << points_[seg][j], v_[seg][j], a_[seg][j], points_[seg + 1][j], v_[seg + 1][j], a_[seg + 1][j];
        Eigen::Matrix<double, 6, 1> c = A.fullPivLu().solve(b);
        std::array<double, 6> coef;
        for (int k = 0; k < 6; ++k) coef[k] = c(k);
        coefs_[seg][j] = coef;
      }
    }
  }

  franka::JointPositions operator()(const franka::RobotState& robot_state,
                                   franka::Duration period) {
    t_ += period.toSec();
    if (!started_) {
      started_ = true;
      // 使用机器人当前位姿作为第一个路点以避免跳跃
      for (int j = 0; j < 7; ++j) points_[0][j] = robot_state.q[j];
    }
    // 到达结束
    if (t_ >= times_.back()) {
      std::array<double, 7> last = points_.back();
      franka::JointPositions out = last;
      return franka::MotionFinished(out);
    }
    // 寻找当前段
    size_t seg = 0;
    while (seg + 1 < times_.size() && t_ > times_[seg + 1]) ++seg;
    double t0 = times_[seg];
    double tau = t_ - t0;  // 局部时间
    std::array<double, 7> pos{};
    for (int j = 0; j < 7; ++j) {
      const auto& c = coefs_[seg][j];
      double t2 = tau * tau;
      double t3 = t2 * tau;
      double t4 = t3 * tau;
      double t5 = t4 * tau;
      pos[j] = c[0] + c[1] * tau + c[2] * t2 + c[3] * t3 + c[4] * t4 + c[5] * t5;
    }
    franka::JointPositions out = pos;
    return out;
  }

 private:
  std::vector<std::array<double, 7>> points_;
  std::vector<double> times_;
  std::vector<std::array<double, 7>> v_;
  std::vector<std::array<double, 7>> a_;
  std::vector<std::vector<std::array<double, 6>>> coefs_;
  double t_;
  bool started_;
};

// 解析 CSV 格式：每行 time, j0..j6
static bool parseWaypointsFile(const std::string& path,
                               std::vector<std::array<double, 7>>& points,
                               std::vector<double>& times,
                               std::string& err) {
  std::ifstream ifs(path);
  if (!ifs) {
    err = "Cannot open file: " + path;
    return false;
  }
  std::string line;
  size_t lineno = 0;
  while (std::getline(ifs, line)) {
    ++lineno;
    // trim
    std::string s = line;
    // skip comments / empty
    bool all_space = true;
    for (char c : s) if (!isspace((unsigned char)c)) { all_space = false; break; }
    if (all_space) continue;
    if (!s.empty() && s[0] == '#') continue;
    // replace commas with spaces
    for (char &c : s) if (c == ',') c = ' ';
    std::istringstream iss(s);
    std::vector<double> vals;
    double v;
    while (iss >> v) vals.push_back(v);
    if (vals.empty()) continue;
    if (vals.size() != 8) {
      err = "Line " + std::to_string(lineno) + " must contain 8 numbers (time + 7 joints)";
      return false;
    }
    double t = vals[0];
    std::array<double, 7> q;
    for (int i = 0; i < 7; ++i) q[i] = vals[1 + i];
    times.push_back(t);
    points.push_back(q);
  }
  if (points.size() < 2) {
    err = "Need at least two waypoints";
    return false;
  }
  // validate times strictly increasing and start at 0.0
  for (size_t i = 1; i < times.size(); ++i) {
    if (!(times[i] > times[i - 1])) {
      err = "Times must be strictly increasing (line " + std::to_string(i + 1) + ")";
      return false;
    }
  }
  if (std::abs(times.front() - 0.0) > 1e-9) {
    err = "First time must be 0.0";
    return false;
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <robot-hostname> [waypoints.csv]" << std::endl;
    return -1;
  }
  try {
    franka::Robot robot(argv[1]);
    setDefaultBehavior(robot);

    // First move the robot to a suitable joint configuration
    std::array<double, 7> q_goal = {{0, -M_PI_4, 0, -3 * M_PI_4, 0, M_PI_2, M_PI_4}};
    MotionGenerator motion_generator(0.5, q_goal);
    std::cout << "WARNING: This example will move the robot! "
              << "Please make sure to have the user stop button at hand!" << std::endl
              << "Press Enter to continue..." << std::endl;
    std::cin.ignore();
    robot.control(motion_generator);
    std::cout << "Finished moving to initial joint configuration." << std::endl;

    // Set additional parameters always before the control loop, NEVER in the control loop!
    robot.setCollisionBehavior(
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}});

    std::vector<std::array<double, 7>> waypoints;
    std::vector<double> times;

    if (argc == 3) {
      std::string err;
      if (!parseWaypointsFile(argv[2], waypoints, times, err)) {
        std::cerr << "Failed to parse waypoints file: " << err << std::endl;
        return -1;
      }
      std::cout << "Loaded " << waypoints.size() << " waypoints, total time " << times.back() << " s\n";
    } else {
      // 内置示例路点与时间
      double last_time = 10.0;
      waypoints = {
          q_goal,
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 16.0, 0 + M_PI / 16.0, M_PI_2, M_PI_4 + M_PI / 16.0}},
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 8.0, 0 + M_PI / 8.0, M_PI_2, M_PI_4 + M_PI / 8.0}},
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 8.0 + M_PI / 16.0, 0 + M_PI / 8.0 + M_PI / 16.0, M_PI_2,
            M_PI_4 + M_PI / 8.0 + M_PI / 16.0}},
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 4.0, 0 + M_PI / 4.0, M_PI_2, M_PI_4 + M_PI / 4.0}},
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 8.0 + M_PI / 16.0, 0 + M_PI / 8.0 + M_PI / 16.0, M_PI_2,
            M_PI_4 + M_PI / 8.0 + M_PI / 16.0}},
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 8.0, 0 + M_PI / 8.0, M_PI_2, M_PI_4 + M_PI / 8.0}},
          {{0, -M_PI_4, 0, -3 * M_PI_4 + M_PI / 16.0, 0 + M_PI / 16.0, M_PI_2, M_PI_4 + M_PI / 16.0}},
          q_goal};
      times = {0.0, last_time * 1.0 / 8.0, last_time * 2.0 / 8.0, last_time * 3.0 / 8.0, last_time * 4.0 / 8.0,
               last_time * 5.0 / 8.0, last_time * 6.0 / 8.0, last_time * 7.0 / 8.0, last_time};
    }

    // 构造轨迹并运行
    QuinticMultiSegment traj(waypoints, times);
    robot.control(traj);

  } catch (const franka::Exception& e) {
    std::cout << e.what() << std::endl;
    return -1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}
// ...existing code...