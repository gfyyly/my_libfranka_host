#!/usr/bin/env python3
# 将稀疏 waypoints CSV 插值到固定时间步长（默认 0.1s）
import sys
import math
import os

def load_waypoints(path):
    times = []
    points = []
    with open(path, 'r') as f:
        for lineno, line in enumerate(f,1):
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
            points.append(nums[1:])
    if len(times) < 2:
        raise RuntimeError("Need at least two waypoints")
    for i in range(1, len(times)):
        if not (times[i] > times[i-1]):
            raise RuntimeError("Times must be strictly increasing")
    return times, points

def interp_linear(times, points, t):
    # find segment
    if t <= times[0]:
        return points[0]
    if t >= times[-1]:
        return points[-1]
    # binary search
    lo = 0
    hi = len(times)-1
    while hi - lo > 1:
        mid = (lo + hi)//2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    t0 = times[lo]; t1 = times[hi]
    dt = t1 - t0
    if dt == 0.0:
        alpha = 0.0
    else:
        alpha = (t - t0) / dt
    p0 = points[lo]; p1 = points[hi]
    return [(1.0-alpha)*p0[i] + alpha*p1[i] for i in range(7)]

def densify(in_path, out_path, step=0.1):
    times, points = load_waypoints(in_path)
    t_start = times[0]
    t_end = times[-1]
    # generate times at given step, include last exactly
    n = int(math.ceil((t_end - t_start) / step))
    new_times = [round(t_start + i*step, 10) for i in range(n+1)]
    if new_times[-1] < t_end:
        new_times.append(t_end)
    with open(out_path, 'w') as f:
        f.write("# densified waypoints (time, j0..j6) generated from {}\n".format(os.path.basename(in_path)))
        for t in new_times:
            q = interp_linear(times, points, t)
            f.write("{:.6f}, ".format(t) + ", ".join("{:.6f}".format(x) for x in q) + "\n")
    print("Wrote {} points to {}".format(len(new_times), out_path))

def main():
    if len(sys.argv) < 3:
        print("Usage: densify_waypoints.py <input.csv> <output.csv> [step_s]")
        sys.exit(1)
    inp = sys.argv[1]; out = sys.argv[2]
    step = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    densify(inp, out, step)

if __name__ == "__main__":
    main()