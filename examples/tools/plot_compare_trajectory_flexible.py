#!/usr/bin/env python3
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import List, Tuple

def load_waypoints(path: str) -> Tuple[np.ndarray, np.ndarray]:
    times = []
    pts = []
    with open(path, 'r') as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            s = s.replace(',', ' ')
            vals = s.split()
            try:
                nums = [float(v) for v in vals]
            except:
                raise RuntimeError(f"Parse error line {lineno}: '{line.strip()}'")
            if len(nums) != 8:
                raise RuntimeError(f"Line {lineno} must have 8 numbers (time + 7 joints)")
            times.append(nums[0])
            pts.append(nums[1:])
    if len(times) < 2:
        raise RuntimeError("Need at least two waypoints")
    times = np.array(times, dtype=float)
    pts = np.array(pts, dtype=float)  # shape (N,7)
    # validate strictly increasing
    if not np.all(np.diff(times) > 0):
        raise RuntimeError("Times must be strictly increasing")
    return times, pts

def load_recorded(path: str) -> Tuple[np.ndarray, np.ndarray]:
    times = []
    pts = []
    with open(path, 'r') as f:
        rdr = csv.reader(f)
        header = next(rdr)
        # allow header contains 'time' as first col
        for row in rdr:
            if not row:
                continue
            # skip comments
            if row[0].startswith('#'):
                continue
            vals = [float(x) for x in row]
            if len(vals) < 8:
                continue
            times.append(vals[0])
            pts.append(vals[1:8])
    if len(times) == 0:
        raise RuntimeError("No recorded samples found in " + path)
    return np.array(times, dtype=float), np.array(pts, dtype=float)

def compute_node_v_a(times: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N = len(times)
    v = np.zeros_like(pts)
    a = np.zeros_like(pts)
    # interior v central diff
    for i in range(1, N-1):
        dt = times[i+1] - times[i-1]
        if dt != 0:
            v[i, :] = (pts[i+1,:] - pts[i-1,:]) / dt
    # endpoints v remain 0
    # a via central second difference
    for i in range(1, N-1):
        dt1 = times[i] - times[i-1]
        dt2 = times[i+1] - times[i]
        dt = times[i+1] - times[i-1]
        v_prev = (pts[i,:] - pts[i-1,:]) / (dt1 if dt1 != 0 else 1.0)
        v_next = (pts[i+1,:] - pts[i,:]) / (dt2 if dt2 != 0 else 1.0)
        if dt != 0:
            a[i,:] = 2.0 * (v_next - v_prev) / dt
    return v, a

def compute_quintic_coefs(times: np.ndarray, pts: np.ndarray, v: np.ndarray, a: np.ndarray):
    # returns coefs with shape (M_segments, 7, 6) coeffs c0..c5
    N = len(times)
    M = N - 1
    coefs = np.zeros((M, 7, 6), dtype=float)
    for seg in range(M):
        t0 = times[seg]
        t1 = times[seg+1]
        T = t1 - t0
        if T <= 0:
            raise RuntimeError("Non-positive segment duration")
        T1 = T
        T2 = T*T
        T3 = T2*T
        T4 = T3*T
        T5 = T4*T
        A = np.zeros((6,6))
        A[0,0] = 1
        A[1,1] = 1
        A[2,2] = 2
        A[3,:] = np.array([1, T1, T2, T3, T4, T5])
        A[4,:] = np.array([0, 1, 2*T1, 3*T2, 4*T3, 5*T4])
        A[5,:] = np.array([0, 0, 2, 6*T1, 12*T2, 20*T3])
        for j in range(7):
            b = np.array([pts[seg,j], v[seg,j], a[seg,j], pts[seg+1,j], v[seg+1,j], a[seg+1,j]])
            c = np.linalg.solve(A, b)
            coefs[seg,j,:] = c  # c0..c5
    return coefs

def eval_quintic_at(coefs_seg: np.ndarray, tau: float) -> np.ndarray:
    # coefs_seg shape (7,6)
    t = tau
    t2 = t*t
    t3 = t2*t
    t4 = t3*t
    t5 = t4*t
    vals = coefs_seg[:,0] + coefs_seg[:,1]*t + coefs_seg[:,2]*t2 + coefs_seg[:,3]*t3 + coefs_seg[:,4]*t4 + coefs_seg[:,5]*t5
    return vals

def sample_theoretical(times: np.ndarray, pts: np.ndarray, coefs: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    M = len(times)-1
    out = np.zeros((len(sample_times), 7))
    seg_idx = 0
    for i, t in enumerate(sample_times):
        # clamp to range
        if t <= times[0]:
            out[i,:] = pts[0,:]
            continue
        if t >= times[-1]:
            out[i,:] = pts[-1,:]
            continue
        # advance seg_idx
        while seg_idx+1 < len(times)-1 and t > times[seg_idx+1]:
            seg_idx += 1
        t0 = times[seg_idx]
        tau = t - t0
        out[i,:] = eval_quintic_at(coefs[seg_idx], tau)
    return out

def compute_metrics(theo: np.ndarray, rec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # per joint errors
    err = rec - theo
    mse = np.mean(err**2, axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(err), axis=0)
    maxe = np.max(np.abs(err), axis=0)
    final_err = np.abs(rec[-1,:] - theo[-1,:])
    return rmse, mae, maxe, final_err

def main():
    ap = argparse.ArgumentParser(description="Plot and compare theoretical quintic trajectory and recorded trajectory")
    ap.add_argument("waypoints", help="waypoints CSV (time, j0..j6)")
    ap.add_argument("recorded", help="recorded CSV (time, j0..j6) produced by robot run")
    ap.add_argument("--out", help="output plot file (png). if omitted show on screen", default=None)
    ap.add_argument("--start", type=float, help="plot start time (s)", default=None)
    ap.add_argument("--end", type=float, help="plot end time (s)", default=None)
    args = ap.parse_args()

    times, pts = load_waypoints(args.waypoints)
    rec_t, rec_pts = load_recorded(args.recorded)

    v, a = compute_node_v_a(times, pts)
    coefs = compute_quintic_coefs(times, pts, v, a)

    # sample theoretical trajectory at recorded timestamps for direct comparison
    sample_t = rec_t
    theo_pts = sample_theoretical(times, pts, coefs, sample_t)

    rmse, mae, maxe, final_err = compute_metrics(theo_pts, rec_pts)

    # 打印指标
    print("Per-joint metrics (joint 0..6):")
    for j in range(7):
        print(f"j{j}: RMSE={rmse[j]:.6f} rad, MAE={mae[j]:.6f}, MAX={maxe[j]:.6f}, FINAL_ERR={final_err[j]:.6f}")

    # 绘图
# 关闭原来的子图方式，改成每个关节单独一个窗口
    start = args.start if args.start is not None else sample_t[0]
    end   = args.end   if args.end   is not None else sample_t[-1]

    # 1. 每个关节一个独立窗口（7个位置图 + 1个误差图）
    for j in range(7):
        plt.figure(figsize=(12, 6))                    # 每个窗口默认大小，可随意拖拽放大
        plt.plot(sample_t, theo_pts[:,j], '-', linewidth=2, label=f'theoretical j{j}')
        plt.plot(sample_t, rec_pts[:,j], '--', linewidth=2, label=f'recorded j{j}')
        plt.title(f'Joint {j} Trajectory Comparison', fontsize=16)
        plt.xlabel('Time [s]')
        plt.ylabel(f'j{j} [rad]')
        plt.legend()
        plt.grid(True, alpha=0.5)
        plt.xlim(start, end)
        
        # 让窗口支持交互（缩放、平移、保存等工具栏全都有）
        plt.get_current_fig_manager().window.is_maximized()  # 可选：启动时最大化
        # 如果你用的是 PyQt5/Qt5Agg 后端，下面的写法更稳：
        # plt.get_current_fig_manager().window.setWindowTitle(f"Joint {j}")
    
    # 2. 单独一个误差总览窗口
    plt.figure(figsize=(12, 6))
    err = rec_pts - theo_pts
    for j in range(7):
        plt.plot(sample_t, err[:,j], label=f'err j{j}')
    plt.title('Tracking Error (recorded - theoretical)', fontsize=16)
    plt.xlabel('Time [s]')
    plt.ylabel('Error [rad]')
    plt.legend(ncol=2)
    plt.grid(True, alpha=0.5)
    plt.xlim(start, end)
    plt.axhline(0, color='k', linewidth=0.8)

    # ====================== 关键：如果不是保存图片，就弹出所有窗口 ======================
    if args.out:
        # 如果指定了 --out，就把所有图保存下来（8张独立png）
        for j in range(7):
            plt.figure(j+1)  # Matplotlib 的 figure 编号从1开始
            plt.savefig(f"{os.path.splitext(args.out)[0]}_joint{j}.png", dpi=300, bbox_inches='tight')
            print(f"Saved joint {j} to {os.path.splitext(args.out)[0]}_joint{j}.png")
        plt.figure(8)
        plt.savefig(args.out, dpi=300, bbox_inches='tight')
        print("Saved error plot to", args.out)
        plt.close('all')
    else:
        print("\n弹出 8 个独立窗口（7个关节轨迹 + 1个误差图），可以随意拖动、缩放、保存...")
        plt.show()        # 这行会阻塞，直到你把所有窗口关掉

    # 另存性能指标到 csv
    metrics_out = os.path.splitext(args.recorded)[0] + "_metrics.csv"
    with open(metrics_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["joint","rmse","mae","max_abs","final_err"])
        for j in range(7):
            w.writerow([j, f"{rmse[j]:.6f}", f"{mae[j]:.6f}", f"{maxe[j]:.6f}", f"{final_err[j]:.6f}"])
    print("Wrote metrics to", metrics_out)

if __name__ == "__main__":
    main()