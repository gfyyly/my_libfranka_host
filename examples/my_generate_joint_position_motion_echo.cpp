// Copyright (c) 2023 Franka Robotics GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <cmath>
#include <iostream>

#include <franka/exception.h>
#include <franka/robot.h>

#include "examples_common.h"

#include <vector>
#include <Eigen/Dense>

#include <atomic>
#include <fstream>
#include <iomanip>

#include <thread>
#include <chrono>

#include <sstream>
#include <string>
#include <array>

/**
 * @example generate_joint_position_motion.cpp
 * An example showing how to generate a joint position motion.
 *
 * @warning Before executing this example, make sure there is enough space in front of the robot.
 */

    // std::array<double, 7> initial_position;
    // double time = 0.0;注意，目前需要手动确保当前位置与起始点相同

    // === 多段五次样条轨迹生成器（每段五次多项式，C2 连续，端点速度加速度为 0） ===
class QuinticMultiSegment {
 public:
  QuinticMultiSegment(const std::vector<std::array<double, 7>>& points,
                      const std::vector<double>& times)
      : points_(points), times_(times), t_(0.0), started_(false) {
    const size_t N = points_.size();
    if (times_.size() != N) {
      throw std::runtime_error("QuinticMultiSegment: points.size() != times.size()");
    }
    if (N < 2) {
      throw std::runtime_error("QuinticMultiSegment: need at least two points");
    }
    // 校验 times 严格递增并且段长度 > 0
    for (size_t i = 1; i < times_.size(); ++i) {
      if (!(times_[i] > times_[i - 1])) {
        throw std::runtime_error("QuinticMultiSegment: times must be strictly increasing");
      }
    }
    const size_t M = N - 1;  // 段数

    // 初始化速度/加速度（端点为 0）
    v_.assign(N, std::array<double, 7>{});
    a_.assign(N, std::array<double, 7>{});
    for (size_t i = 0; i < N; ++i) {
      for (int j = 0; j < 7; ++j) {
        v_[i][j] = 0.0;
        a_[i][j] = 0.0;
      }
    }
    // 内部节点速度中心差分（避免除 0）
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
      for (int j = 0; j < 7; ++j) {
        double v_prev = (dt1 == 0.0) ? 0.0 : (points_[i][j] - points_[i - 1][j]) / dt1;
        double v_next = (dt2 == 0.0) ? 0.0 : (points_[i + 1][j] - points_[i][j]) / dt2;
        if (dt != 0.0) {
          a_[i][j] = 2.0 * (v_next - v_prev) / dt;
        } else {
          a_[i][j] = 0.0;
        }
      }
    }

    // 预计算每段每关节的五次多项式系数（局部时间 tau in [0,T]）
    coefs_.resize(M);
    for (size_t seg = 0; seg < M; ++seg) {
      double t0 = times_[seg];
      double t1 = times_[seg + 1];
      double T = t1 - t0;
      if (T <= 0.0) {
        throw std::runtime_error("QuinticMultiSegment: non-positive segment duration");
      }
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
      for (int j = 0; j < 7; ++j) points_[0][j] = robot_state.q[j];
    }
    if (t_ >= times_.back()) {
      std::array<double, 7> last = points_.back();
      franka::JointPositions out = last;
      return franka::MotionFinished(out);
    }
    // 找到当前段
    size_t seg = 0;
    while (seg + 1 < times_.size() && t_ > times_[seg + 1]) ++seg;
    double t0 = times_[seg];
    double tau = t_ - t0; // 局部时间
    std::array<double, 7> pos{};
    for (int j = 0; j < 7; ++j) {
      const auto& c = coefs_[seg][j];
      // Horner 展开计算 p(tau)（数值稳定）
      double res = c[5];
      res = res * tau + c[4];
      res = res * tau + c[3];
      res = res * tau + c[2];
      res = res * tau + c[1];
      res = res * tau + c[0];
      pos[j] = res;
    }
    franka::JointPositions out = pos;
    return out;
  }

  // 让外部读取轨迹内部时间（在同一线程内读取 operator() 更新后的 t_ 是安全的）
  double currentTime() const { return t_; }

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
    std::this_thread::sleep_for(std::chrono::seconds(1));
    // Set additional parameters always before the control loop, NEVER in the control loop!
    // Set collision behavior.
    robot.setCollisionBehavior(
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}},
        {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}});

    // std::array<double, 7> initial_position;
    // double time = 0.0;
    // robot.control([&initial_position, &time](const franka::RobotState& robot_state,
    //                                          franka::Duration period) -> franka::JointPositions {
    //   time += period.toSec();

    //   if (time == 0.0) {
    //     initial_position = robot_state.q;
    //   }

    //   double delta_angle = M_PI / 8.0 * (1 - std::cos(M_PI / 2.5 * time));

    //   franka::JointPositions output = {{initial_position[0], initial_position[1],
    //                                     initial_position[2], initial_position[3] + delta_angle,
    //                                     initial_position[4] + delta_angle, initial_position[5],
    //                                     initial_position[6] + delta_angle}};

    //   if (time >= 5.0) {
    //     std::cout << std::endl << "Finished motion, shutting down example" << std::endl;
    //     return franka::MotionFinished(output);
    //   }
    //   return output;
    // });

  // 示例：构造多路点（替换为你的几十个点与相应时间）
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


    // std::vector<std::array<double,7>> waypoints = {
    //   q_goal,
    //   // {{96.2/180*M_PI, 87.6/180*M_PI, -88.5/180*M_PI, -137.1*M_PI/180, 163.1/180*M_PI, 140.6/180*M_PI, -28.5/180*M_PI}},
    //   {{78.8/180.0*M_PI, 87.5/180.0*M_PI, -87.8/180.0*M_PI, -122.5*M_PI/180.0, 163.1/180.0*M_PI, 140.5/180.0*M_PI, -28.5/180.0*M_PI}},
    //   {{76.1/180.0*M_PI, 87.6/180.0*M_PI, -87.6/180.0*M_PI, -113.7*M_PI/180.0, 163.1/180.0*M_PI, 137.6/180.0*M_PI, -28.5/180.0*M_PI}},
    //   {{90.8/180.0*M_PI, 87.4/180.0*M_PI, -87.1/180.0*M_PI, -123.7*M_PI/180.0, 163.1/180.0*M_PI, 137.5/180.0*M_PI, -28.5/180.0*M_PI}}
      
    // };
    // double last_time = 10.0; // 总时长 10 秒
    // std::vector<double> times = {0.0, last_time*1.0/3.0, last_time*2.0/3.0, last_time}; // 累积时间点，最后值为总时长

    QuinticMultiSegment traj(waypoints, times);
    // robot.control(traj);

    // ---------- 实时安全日志缓冲区与 wrapper ----------
    const double expected_period_s = 0.001; // 估计控制周期（根据你的系统调整）
    size_t capacity = static_cast<size_t>(std::ceil(times.back() / expected_period_s)) + 1000;
    std::vector<std::array<double, 8>> log_buffer(capacity); // 每行：{time, j0..j6}
    std::atomic<size_t> log_index{0};

    auto logging_wrapper = [&](const franka::RobotState& robot_state,
                               franka::Duration period) -> franka::JointPositions {
      // 先调用 traj 生成输出（traj 会更新其内部时间 t_）
      franka::JointPositions out = traj(robot_state, period);
      // 读取 traj 内部时间（在同一线程内安全）
      double t = traj.currentTime();
      // 记录 robot_state.q（或记录 out.q 如需记录命令）
      size_t idx = log_index.fetch_add(1, std::memory_order_relaxed);
      if (idx < capacity) {
        log_buffer[idx][0] = t;
        for (int k = 0; k < 7; ++k) log_buffer[idx][k + 1] = robot_state.q[k];
      }
      return out;
    };

      // 运行 control（回调在实时线程内执行，不会分配内存）
      // 运行 control：计时开始
    auto t_start = std::chrono::steady_clock::now();

    robot.control(logging_wrapper);
    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();
    std::cout << "Control loop runtime: " << elapsed_s << " s" << std::endl;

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

    // === 结束替换 ===

  } catch (const franka::Exception& e) {
    std::cout << e.what() << std::endl;
    return -1;
  }

  return 0;
}
