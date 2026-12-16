"""發射路徑檢查：從錄影逐格追蹤射手，列出每一發實際撞到哪些隊友。

用法：python check_path.py 影片.mp4 [開始秒數 結束秒數 格子1-4]...
"""
import sys

import cv2
import numpy as np

import bot


def track(path, t0, t1):
    """回傳 [(秒, {編號: (x, y)})]，座標是 900x1600。"""
    v = cv2.VideoCapture(path)
    out = []
    while True:
        t = v.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, im = v.read()
        if not ok or t > t1:
            return out
        if t < t0:                       # 錄影的每格間隔不固定，直接跳秒數會跳過頭，所以從頭讀
            continue
        big = cv2.resize(im, (900, 1600))
        out.append((t, {k: p[:2] for k, p in bot.locate_by_order(big, 0.6).items()}))


def analyse(path, t0, t1, slot):
    rows = track(path, t0, t1)
    me = [(t, o[slot]) for t, o in rows if slot in o]
    mates, dist, when = {}, {}, {}
    prev = None
    for t, o in rows:
        mates.update({k: p for k, p in o.items() if k != slot})
        if slot not in o:
            continue
        p = np.array(o[slot], float)
        a = prev[1] if prev and t - prev[0] < 0.12 else p      # 兩格之間走過的線段也算
        for k, m in mates.items():
            m = np.array(m, float); d = p - a
            u = np.clip(np.dot(m - a, d) / (d @ d), 0, 1) if d @ d else 0
            q = float(np.linalg.norm(a + u * d - m))
            if q < dist.get(k, 1e9):
                dist[k], when[k] = q, t
        prev = (t, p)
    return rows, me, dist, when


if __name__ == "__main__":
    a = sys.argv[2:]
    for i in range(0, len(a), 3):
        t0, t1, s = float(a[i]), float(a[i + 1]), int(a[i + 2])
        rows, me, dist, when = analyse(sys.argv[1], t0, t1, s)
        xs = [p[0] for _, p in me]; ys = [p[1] for _, p in me]
        L = sum(np.hypot(b[0] - c[0], b[1] - c[1]) for (_, c), (_, b) in zip(me, me[1:]))
        print(f"第 {s} 格 {t0}-{t1}s：看到射手 {len(me)}/{len(rows)} 格，路徑約 {L:.0f}px，"
              f"範圍 x {min(xs)}-{max(xs)} y {min(ys)}-{max(ys)}")
        for k in sorted(dist):
            print(f"   {k}: 最近 {dist[k]:.0f}px（{when[k]:.2f}s）{'撞到' if dist[k] < 125 else '沒撞到'}")
