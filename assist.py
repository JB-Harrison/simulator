"""人機協作精準瞄準輔助：
- 滑鼠移到哪，自動搜尋 720 個方向（0.5° 間隔）找出能繞過阻礙到達目標點的最佳反彈路徑
- 使用 stages/ruins.py 實測校正的牆壁邊界 (bot.BOUNDS) 與敵人碰撞框 (contact / first_box / boss_boxes)
- 自動標出成對敵人與貼牆的卡點縫隙（洋紅色十字），左鍵自動吸附

用法：
  python assist.py               # 通用模式
  python assist.py 大和武 1       # 載入歷戰遺址關卡參數

操作：
  滑鼠移動     尋路模式：自動找能到達滑鼠位置的最少反彈路徑
  左鍵         鎖定目前路徑（靠近洋紅色十字 35px 內會自動吸附縫隙中心）
  右鍵 / Space 精準發射（含自動集氣）
  M            切換「尋路模式 (SEEK)」/「直線模式 (DIRECT)」
  [ / ]        微調鎖定角度 -0.5° / +0.5°
  , / .        微調鎖定角度 -0.1° / +0.1°
  S            開啟當前角色的 SS
  R            重新截圖
  Q / Esc      離開
"""
import math
import sys
import time

import cv2
import numpy as np

import adbctl
import bot

SCALE = 0.56                      # 視窗顯示縮放（900x1600 -> 504x896）
WIN = "MS Aim Assist"
DIRS_720 = np.array([(math.cos(math.radians(d * 0.5)), math.sin(math.radians(d * 0.5))) for d in range(720)], float)


def load_stage(name, lv):
    if not name:
        return None
    from stages import ruins
    ruins.load(name, lv)
    return ruins


def simulate_720(me, enemies, main, rev, ruins_mod, battle_no, steps=110):
    """用 stages/ruins.py 的實測邊界與碰撞框，一次向量化模擬 720 個方向。"""
    x0, y0, x1, y1 = bot.BOUNDS
    lo, hi = np.array([x0, y0], float), np.array([x1, y1], float)
    n_dirs = len(DIRS_720)
    pos = np.tile(np.clip(np.array(me[:2], float), lo, hi), (n_dirs, 1))
    d = DIRS_720.copy()

    n = len(enemies)
    c = np.array([e[:2] for e in enemies], float).reshape(-1, 2)
    big = np.array([e in main for e in enemies], bool)
    isrev = np.array([e in rev for e in enemies], bool)

    use_ruins_box = ruins_mod is not None and n > 0
    if use_ruins_box:
        boxes = np.array([ruins_mod.PLAY.first_box if r and ruins_mod.PLAY.first_box else ruins_mod.BOX for r in isrev], float).reshape(-1, 5)
        made = ruins_mod.PLAY.boss_boxes(battle_no) if big.any() else ()
        for q, e in enumerate(main):
            at = enemies.index(e)
            box = made[q - len(main)] if len(made) >= len(main) - q else None
            boxes[at] = box if box else np.nan
        edge = np.minimum(0.0, ruins_mod.contact(pos[0] - c, big, isrev, boxes)[0] - 4.0)
        step_len = ruins_mod.STEP
    else:
        step_len = 12.0

    trajs = np.zeros((n_dirs, steps + 1, 2), float)
    bounces_at = np.zeros((n_dirs, steps + 1), int)
    hits_at = np.zeros((n_dirs, steps + 1), int)
    trajs[:, 0] = pos

    was = np.zeros((n_dirs, n), bool)
    bounces = np.zeros(n_dirs, int)
    hits = np.zeros(n_dirs, int)
    enemy_hit_steps = [[] for _ in range(n_dirs)]

    for s in range(1, steps + 1):
        pos = pos + d * step_len
        over = (pos < lo) | (pos > hi)
        wall_hit = over.any(axis=1)
        bounces += wall_hit.astype(int)
        d[over] *= -1.0
        np.clip(pos, lo, hi, out=pos)

        if n > 0:
            if use_ruins_box:
                gapv, norm = ruins_mod.contact(pos[:, None] - c[None], big, isrev, boxes)
                inside = gapv < edge
            else:
                rel = pos[:, None] - c[None]
                dist = np.linalg.norm(rel, axis=-1)
                rad = np.array([min(bot.BALL_R + (e[2] if len(e) > 2 else 55.0),
                                    max(1.0, math.hypot(e[0] - trajs[0, 0, 0], e[1] - trajs[0, 0, 1]) - 2.0))
                                for e in enemies])
                inside = dist < rad[None]
                norm = rel / np.maximum(dist, 1e-6)[..., None]

            new_hit = inside & ~was
            if new_hit.any():
                hit_idx = new_hit.argmax(axis=1)
                has_new = new_hit.any(axis=1)
                rows = np.where(has_new)[0]
                nrm = norm[rows, hit_idx[rows]]
                dot = (d[rows] * nrm).sum(axis=1, keepdims=True)
                # 只在球往敵人裡面衝時反彈
                into = dot[:, 0] < 0
                r_in = rows[into]
                if len(r_in):
                    n_in = nrm[into]
                    d_in = dot[into]
                    d[r_in] -= 2.0 * d_in * n_in
                    dn = np.linalg.norm(d[r_in], axis=1, keepdims=True)
                    d[r_in] /= np.maximum(dn, 1e-6)
                    bounces[r_in] += 1
                hits += has_new.astype(int)
                for r_i in rows:
                    enemy_hit_steps[r_i].append((int(round(pos[r_i, 0])), int(round(pos[r_i, 1]))))
            was = inside

        trajs[:, s] = pos
        bounces_at[:, s] = bounces
        hits_at[:, s] = hits

    return {
        "trajs": trajs,
        "bounces_at": bounces_at,
        "hits_at": hits_at,
        "enemy_hit_steps": enemy_hit_steps,
    }


def trace_single(me, direction, enemies, main, rev, ruins_mod, battle_no, steps=110):
    """微調單一角度時，用相同物理規則追蹤該條路徑。"""
    x0, y0, x1, y1 = bot.BOUNDS
    lo, hi = np.array([x0, y0], float), np.array([x1, y1], float)
    pos = np.clip(np.array(me[:2], float), lo, hi)
    d = np.array(direction, float)
    n = len(enemies)
    c = np.array([e[:2] for e in enemies], float).reshape(-1, 2)
    big = np.array([e in main for e in enemies], bool)
    isrev = np.array([e in rev for e in enemies], bool)
    use_ruins_box = ruins_mod is not None and n > 0
    if use_ruins_box:
        boxes = np.array([ruins_mod.PLAY.first_box if r and ruins_mod.PLAY.first_box else ruins_mod.BOX for r in isrev], float).reshape(-1, 5)
        made = ruins_mod.PLAY.boss_boxes(battle_no) if big.any() else ()
        for q, e in enumerate(main):
            at = enemies.index(e)
            box = made[q - len(main)] if len(made) >= len(main) - q else None
            boxes[at] = box if box else np.nan
        edge = np.minimum(0.0, ruins_mod.contact(pos - c, big, isrev, boxes)[0] - 4.0)
        step_len = ruins_mod.STEP
    else:
        step_len = 12.0

    pts = [(int(round(pos[0])), int(round(pos[1])))]
    hit_pts = []
    was = np.zeros(n, bool)
    bounces = 0
    for _ in range(steps):
        pos = pos + d * step_len
        over = (pos < lo) | (pos > hi)
        if over.any():
            d[over] *= -1.0
            np.clip(pos, lo, hi, out=pos)
            bounces += 1
        if n > 0:
            if use_ruins_box:
                gapv, nrm_all = ruins_mod.contact(pos - c, big, isrev, boxes)
                inside = gapv < edge
            else:
                rel = pos - c
                dist = np.linalg.norm(rel, axis=-1)
                rad = np.array([min(bot.BALL_R + (e[2] if len(e) > 2 else 55.0),
                                    max(1.0, math.hypot(e[0] - pts[0][0], e[1] - pts[0][1]) - 2.0))
                                for e in enemies])
                inside = dist < rad
                nrm_all = rel / np.maximum(dist, 1e-6)[:, None]
            new_hit = inside & ~was
            if new_hit.any():
                idx = int(new_hit.argmax())
                nrm = nrm_all[idx]
                dot = float(np.dot(d, nrm))
                if dot < 0:
                    d = d - 2.0 * dot * nrm
                    d /= max(float(np.linalg.norm(d)), 1e-6)
                    bounces += 1
                hit_pts.append((int(round(pos[0])), int(round(pos[1]))))
            was = inside
        pts.append((int(round(pos[0])), int(round(pos[1]))))
        if bounces > 5:
            break
    return pts, hit_pts


def seek_best_dir(tx, ty, sim):
    """在 720 條模擬路線中，找出能到達 (tx, ty) 且反彈次數最少、最接近目標的方向。"""
    trajs = sim["trajs"]
    dists = np.hypot(trajs[:, :, 0] - tx, trajs[:, :, 1] - ty)
    best_step = dists.argmin(axis=1)
    min_dist = dists[np.arange(len(trajs)), best_step]
    b_at = sim["bounces_at"][np.arange(len(trajs)), best_step]
    h_at = sim["hits_at"][np.arange(len(trajs)), best_step]

    reach = min_dist <= 45.0
    if reach.any():
        # 優先：反彈次數最少（0次直射 > 1次反彈 > 2次反彈），同次數時選最貼近目標
        score = b_at * 100.0 + min_dist - h_at * 2.0
        score[~reach] = 1e9
        best_i = int(score.argmin())
    else:
        best_i = int(min_dist.argmin())

    end_s = int(best_step[best_i])
    pts = [(int(round(p[0])), int(round(p[1]))) for p in trajs[best_i, :max(end_s + 15, 2)]]
    return tuple(DIRS_720[best_i]), pts, sim["enemy_hit_steps"][best_i], int(b_at[best_i]), float(min_dist[best_i])


def find_gaps(enemies):
    """找出敵人之間的卡點縫隙（距離 120~310 px 的成對敵人中點），以及貼牆敵人與牆的縫隙。"""
    gaps = []
    for i in range(len(enemies)):
        x1, y1 = float(enemies[i][0]), float(enemies[i][1])
        for j in range(i + 1, len(enemies)):
            x2, y2 = float(enemies[j][0]), float(enemies[j][1])
            d = math.hypot(x2 - x1, y2 - y1)
            if 120 <= d <= 310:
                gaps.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0, "pair"))
    l, t, r, b = bot.BOUNDS
    for e in enemies:
        ex, ey = float(e[0]), float(e[1])
        if ex - l < 130:
            gaps.append(((ex + l) / 2.0, ey, "wall"))
        if r - ex < 130:
            gaps.append(((ex + r) / 2.0, ey, "wall"))
        if ey - t < 130:
            gaps.append((ex, (ey + t) / 2.0, "wall"))
        if b - ey < 130:
            gaps.append((ex, (ey + b) / 2.0, "wall"))
    return gaps


def detect_state(img, ruins_mod):
    """辨識目前行動格、射手座標、敵人/弱點/縫隙與 720 方向模擬快取。"""
    slot = bot.active_slot(img)
    me = bot.shooter_pos(img, slot) if slot is not None else None
    balls = bot.locate_balls(img)
    enemies, main, rev, weaks, battle_no = [], [], [], [], 1
    if ruins_mod is not None and slot is not None:
        try:
            battle_no = ruins_mod.now(img)[0]
            enemies, main, rev = ruins_mod.find_enemies(img, balls)
            weaks = [w for w in ruins_mod.weak_points(img, main) if w]
        except Exception:
            pass
    gaps = find_gaps(enemies)
    sim = simulate_720(me, enemies, main, rev, ruins_mod, battle_no) if me is not None else None
    return slot, me, balls, enemies, main, rev, weaks, gaps, battle_no, sim


def draw_overlay(base, slot, me, balls, enemies, weaks, gaps, target_xy, path_info, locked, seek_mode, status):
    vis = base.copy()
    l, t, r, b = bot.BOUNDS
    cv2.rectangle(vis, (l, t), (r, b), (90, 90, 90), 1)
    for ball in balls:
        cv2.circle(vis, (int(ball[0]), int(ball[1])), 38, (255, 200, 0), 2)
    for e in enemies:
        cv2.circle(vis, (int(e[0]), int(e[1])), 44, (0, 80, 255), 2)
    for w in weaks:
        cv2.circle(vis, (int(w[0]), int(w[1])), 14, (0, 255, 255), 3)
    for gx, gy, kind in gaps:
        px, py = int(round(gx)), int(round(gy))
        col = (255, 0, 255) if kind == "pair" else (255, 140, 255)
        cv2.drawMarker(vis, (px, py), col, cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 16, col, 2)

    if target_xy is not None:
        cv2.circle(vis, (int(target_xy[0]), int(target_xy[1])), 12, (255, 255, 255), 2)

    if me is not None:
        mx, my = int(me[0]), int(me[1])
        cv2.circle(vis, (mx, my), 42, (0, 255, 0), 3)
        if path_info is not None:
            aim_dir, pts, hit_pts, bounces, dist_err = path_info
            color = (0, 255, 0) if locked else (0, 220, 255)
            for i in range(len(pts) - 1):
                cv2.line(vis, pts[i], pts[i + 1], color, 3 if i < 15 else 2, cv2.LINE_AA)
            for hx, hy in hit_pts:
                cv2.circle(vis, (hx, hy), 9, (0, 0, 255), -1)
            deg = math.degrees(math.atan2(aim_dir[1], aim_dir[0]))
            tag = f"{'LOCK ' if locked else ''}{deg:.1f} deg | b={bounces} hits={len(hit_pts)}"
            cv2.putText(vis, tag, (24, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv2.LINE_AA)

    mode_str = "SEEK" if seek_mode else "DIRECT"
    info = f"slot={slot + 1 if slot is not None else '-'} [{mode_str}] | {status}"
    cv2.rectangle(vis, (0, 0), (900, 62), (20, 20, 20), -1)
    cv2.putText(vis, info, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(vis, "L-Click:Lock  R-Click/Space:Shoot  M:Seek/Direct  [,./]:Fine  S:SS  R:Refresh  Q:Quit",
                (12, 1575), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (220, 220, 220), 2, cv2.LINE_AA)
    return cv2.resize(vis, (int(900 * SCALE), int(1600 * SCALE)))


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    lv = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    ruins_mod = load_stage(name, lv)
    adbctl.warm_touch()

    state = {
        "img": adbctl.screenshot(),
        "hover_xy": None,
        "locked_dir": None,
        "locked_xy": None,
        "seek_mode": True,
        "fire": False,
        "status": "Ready (hover target)",
        "dirty": True,
        "scene": None,
    }

    def refresh(msg="Refreshed"):
        state["img"] = adbctl.screenshot()
        state["locked_dir"] = None
        state["locked_xy"] = None
        state["dirty"] = True
        state["status"] = msg

    def get_scene():
        if state["dirty"] or state["scene"] is None:
            state["scene"] = detect_state(state["img"], ruins_mod)
            state["dirty"] = False
        return state["scene"]

    def compute_path(target_xy, locked_dir, scene):
        slot, me, balls, enemies, main, rev, weaks, gaps, battle_no, sim = scene
        if me is None:
            return None
        if locked_dir is not None:
            pts, hit_pts = trace_single(me, locked_dir, enemies, main, rev, ruins_mod, battle_no)
            return locked_dir, pts, hit_pts, 0, 0.0
        if target_xy is None:
            return None
        if state["seek_mode"] and sim is not None:
            return seek_best_dir(target_xy[0], target_xy[1], sim)
        vx, vy = target_xy[0] - me[0], target_xy[1] - me[1]
        norm = math.hypot(vx, vy)
        if norm < 5:
            return None
        d = (vx / norm, vy / norm)
        pts, hit_pts = trace_single(me, d, enemies, main, rev, ruins_mod, battle_no)
        return d, pts, hit_pts, 0, 0.0

    def rotate_locked(delta_deg):
        scene = get_scene()
        p = compute_path(state["hover_xy"], state["locked_dir"], scene)
        if p is None:
            return
        d = p[0]
        rad = math.radians(delta_deg)
        c, s = math.cos(rad), math.sin(rad)
        state["locked_dir"] = (d[0] * c - d[1] * s, d[0] * s + d[1] * c)
        state["status"] = f"Adjusted {delta_deg:+.1f} deg"

    def on_mouse(event, x, y, flags, param):
        rx, ry = x / SCALE, y / SCALE
        scene = get_scene()
        me, gaps = scene[1], scene[7]
        if me is None:
            return
        snap = False
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and gaps:
            best = min(gaps, key=lambda g: math.hypot(g[0] - rx, g[1] - ry))
            if math.hypot(best[0] - rx, best[1] - ry) <= 35:
                rx, ry = best[0], best[1]
                snap = True
        if event == cv2.EVENT_MOUSEMOVE:
            state["hover_xy"] = (rx, ry)
        elif event == cv2.EVENT_LBUTTONDOWN:
            p = compute_path((rx, ry), None, scene)
            if p is not None:
                state["locked_dir"] = p[0]
                state["locked_xy"] = (rx, ry)
                state["status"] = "Snapped to gap!" if snap else f"Locked (bounces={p[3]})"
        elif event == cv2.EVENT_RBUTTONDOWN:
            if state["locked_dir"] is None:
                p = compute_path((rx, ry), None, scene)
                if p is not None:
                    state["locked_dir"] = p[0]
                    state["locked_xy"] = (rx, ry)
            state["fire"] = True

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        scene = get_scene()
        slot, me, balls, enemies, main, rev, weaks, gaps, battle_no, sim = scene
        target_xy = state["locked_xy"] or state["hover_xy"]
        path_info = compute_path(target_xy, state["locked_dir"], scene)

        if state["fire"]:
            state["fire"] = False
            if slot is not None and me is not None and path_info is not None:
                aim_dir = path_info[0]
                bot.update_party(state["img"], slot)
                state["status"] = "Shooting..."
                cv2.imshow(WIN, draw_overlay(state["img"], slot, me, balls, enemies, weaks, gaps,
                                             target_xy, path_info, True, state["seek_mode"], state["status"]))
                cv2.waitKey(1)
                bot.shoot(aim_dir, tag="assist", slot=slot, before=state["img"], pos=me)
                state["locked_dir"] = None
                state["locked_xy"] = None
                state["status"] = "Waiting next turn..."
                cv2.imshow(WIN, draw_overlay(state["img"], slot, me, balls, enemies, weaks, gaps,
                                             None, None, False, state["seek_mode"], state["status"]))
                cv2.waitKey(1)
                t0 = time.time()
                while time.time() - t0 < 25:
                    time.sleep(0.6)
                    nxt = adbctl.screenshot()
                    if bot.active_slot(nxt) is not None and time.time() - t0 > 2.5:
                        state["img"] = nxt
                        state["dirty"] = True
                        state["status"] = "Next turn ready"
                        break
                else:
                    refresh("Timeout - press R to refresh")
                continue

        cv2.imshow(WIN, draw_overlay(state["img"], slot, me, balls, enemies, weaks, gaps,
                                     target_xy, path_info, state["locked_dir"] is not None,
                                     state["seek_mode"], state["status"]))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            refresh()
        elif key == ord("m"):
            state["seek_mode"] = not state["seek_mode"]
            state["locked_dir"] = None
            state["locked_xy"] = None
            state["status"] = f"Mode: {'SEEK' if state['seek_mode'] else 'DIRECT'}"
        elif key in (32, 13):
            if path_info is not None:
                state["fire"] = True
        elif key == ord("["):
            rotate_locked(-0.5)
        elif key == ord("]"):
            rotate_locked(0.5)
        elif key == ord(","):
            rotate_locked(-0.1)
        elif key == ord("."):
            rotate_locked(0.1)
        elif key == ord("s") and ruins_mod is not None and slot is not None:
            ok = ruins_mod.open_ss(slot)
            refresh("SS ON" if ok else "SS failed")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
