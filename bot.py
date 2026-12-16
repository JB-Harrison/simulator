"""怪物彈珠：自動彈向隊友。

用法：停在關卡畫面後執行 `python bot.py`，打完這一關（看不到隊伍欄）就會停止。
隊伍設定在 PARTY：每一格對應 tpl/ 裡的彈珠模板名稱。
"""
import math
import os
import sys
import time

import cv2
import numpy as np

import adbctl

HERE = os.path.dirname(os.path.abspath(__file__))
import json

# 角色庫：chars/characters.json，每個角色一張頭像（隊伍欄）+ 一張彈珠（盤面）
CHARS = json.load(open(os.path.join(HERE, "chars", "characters.json"), encoding="utf-8"))
PORTRAIT = {k: cv2.imread(os.path.join(HERE, v["portrait"])) for k, v in CHARS.items()}
BALL = {k: cv2.imread(os.path.join(HERE, v["ball"])) for k, v in CHARS.items() if v.get("ball")}


def char_type(name):
    """角色類型：「貫通」會穿過敵人，「反射」撞到敵人會彈開；不知道的當作反射（比較保守）。"""
    return CHARS.get(name, {}).get("type", "?") if name else "?"
SLOT_X0 = (20, 190, 358, 530)                  # 每格頭像的左邊界
PARTY = ["c1", "c1", "c2", "c3"]               # 會被 detect_party 每回合更新
SLOT_X = (100, 270, 440, 610)                  # 每格頭像的中心 x
RAISED_Y = 1242                                # 輪到的頭像會凸出到這一列
BOARD = (60, 1175)                             # 盤面 y 範圍
MATCH_TH = 0.6
DRAG = 170                                     # 拖曳距離（像素）

TPL = BALL
LOG = os.path.join(HERE, "log")
os.makedirs(LOG, exist_ok=True)


def is_panel(bgr):
    b, g, r = bgr
    return b < 40 and 160 < g < 220 and r > 235


HUD_TPL = cv2.imread(os.path.join(HERE, "tpl", "hud_menu.png"))


def in_battle_screen(img):
    """右下角藍色選單按鈕在不在（HP 列會因中毒等特效變色，不能用底色判斷）。"""
    roi = img[1415:1520, 795:900]
    return cv2.matchTemplate(roi, HUD_TPL, cv2.TM_CCOEFF_NORMED).max() > 0.8


def active_slot(img):
    """回傳輪到的格子（0-3）；不在戰鬥中或判斷不出來回傳 None。"""
    if not in_battle_screen(img):
        return None
    raised = [i for i, x in enumerate(SLOT_X)
              if not is_panel(img[RAISED_Y, x - 30:x + 30].mean(axis=0))]
    return raised[0] if len(raised) == 1 else None


# 「顯示回合順序」開啟時，彈珠上方有紅字 1st/2nd/3rd/4th
ORDER_DY = 45   # 標記中心到彈珠中心的垂直距離


def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 150, 110), (8, 255, 255)) | cv2.inRange(hsv, (172, 150, 110), (180, 255, 255))


ORDER_TPL = {i: red_mask(cv2.imread(os.path.join(HERE, "tpl", f"ord{i}.png"))) for i in (1, 2, 3, 4)}


ORDER_TPL_HALF = {i: cv2.resize(t, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for i, t in ORDER_TPL.items()}


def locate_by_order(img, th=0.55):
    """回傳 {出手順序: (x, y)}，用紅字順序標記找彈珠位置。1 就是這回合的射手。"""
    y0, y1 = BOARD
    m = cv2.resize(red_mask(img[y0:y1]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # 縮小一半比對，快 4 倍
    out = {}
    for i, t in ORDER_TPL_HALF.items():
        res = cv2.matchTemplate(m, t, cv2.TM_CCOEFF_NORMED)
        _, sc, _, loc = cv2.minMaxLoc(res)
        if sc >= th:
            h, w = t.shape[:2]
            out[i] = (2 * loc[0] + w, 2 * loc[1] + h + y0 + ORDER_DY, round(float(sc), 2))
    return out


def detect_party(img):
    """比對隊伍欄四格頭像，回傳角色代號列表；認不出的存到 log/unknown_slotN.png。"""
    party = []
    for i, x0 in enumerate(SLOT_X0):
        roi = img[1270:1425, x0 + 15:x0 + 180]      # 留空間給「輪到時往上凸」的位移
        best, score = None, 0.0
        for k, tpl in PORTRAIT.items():
            sc = float(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED).max())
            if sc > score:
                best, score = k, sc
        if score < 0.6:
            cv2.imwrite(os.path.join(LOG, f"unknown_slot{i + 1}.png"), img[1250:1430, x0:x0 + 170])
            best = None
        party.append(best)
    return party


def peaks(res, k, min_dist=70):
    res = res.copy()
    out = []
    for _ in range(k):
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < MATCH_TH:
            break
        out.append((loc, score))
        x, y = loc
        res[max(0, y - min_dist):y + min_dist, max(0, x - min_dist):x + min_dist] = -1
    return out


def locate_balls(img):
    """回傳 {角色名: [(x, y, score), ...]}"""
    y0, y1 = BOARD
    board = img[y0:y1]
    found = {}
    for name in set(n for n in PARTY if n and n in TPL):
        tpl = TPL[name]
        h, w = tpl.shape[:2]
        res = cv2.matchTemplate(board, tpl, cv2.TM_CCOEFF_NORMED)
        found[name] = [(x + w // 2, y + h // 2 + y0, s)
                       for (x, y), s in peaks(res, PARTY.count(name))]
    return found


def gold_ring(img, x, y):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (18, 120, 200), (35, 255, 255))
    mask = np.zeros(gold.shape, np.uint8)
    cv2.circle(mask, (x, y), 92, 255, -1)
    cv2.circle(mask, (x, y), 62, 0, -1)
    return cv2.countNonZero(gold & mask)


def unit(dx, dy):
    d = (dx * dx + dy * dy) ** 0.5 or 1
    return dx / d, dy / d


SHOOTER_TYPE = "?"
SLOT_TYPES = ["?", "?", "?", "?"]   # 一次編組畫面讀到的每一格類型（優先於角色庫）
_TYPES_FILE = os.path.join(LOG, "team_types.json")
if os.path.exists(_TYPES_FILE):
    SLOT_TYPES[:] = json.load(open(_TYPES_FILE, encoding="utf-8"))


def set_slot_types(types):
    SLOT_TYPES[:] = types
    json.dump(types, open(_TYPES_FILE, "w", encoding="utf-8"), ensure_ascii=False)


def plan(img, slot):
    """貫通型會直接穿過敵人，所以敵人擋不住它：不考慮敵人，直接朝隊友打。"""
    global ENEMIES, SHOOTER_TYPE
    party = detect_party(img)
    if all(party):
        PARTY[:] = party
    SHOOTER_TYPE = SLOT_TYPES[slot] if SLOT_TYPES[slot] != "?" else \
        char_type(party[slot] if party[slot] else PARTY[slot])
    ENEMIES = [] if SHOOTER_TYPE == "貫通" else detect_enemies(img)
    return _plan(img, slot)


def _plan(img, slot):
    """決定射擊方向，回傳 (shooter, target, (ux, uy))。"""
    party = detect_party(img)
    if all(party):
        PARTY[:] = party
    order = locate_by_order(img)
    # 四個回合標記都找到了，就不用再跑比較慢的彈珠模板
    balls = {} if len(order) >= 4 else locate_balls(img)

    # 優先用回合順序標記：1st 是射手，其餘是隊友；再補上模板找到、但不在標記附近的彈珠
    if 1 in order:
        shooters = [order[1]]
        targets = [v for k, v in order.items() if k != 1]
        for bs in balls.values():
            for b in bs:
                near = [p for p in order.values() if (p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2 < 70 ** 2]
                if not near:
                    targets.append(b)
        balls = {**balls, "order": list(order.values())}
        return aim(shooters, targets, balls)

    me = PARTY[slot]
    mine = balls.get(me, [])
    if not mine:
        return None, None, None, balls

    if len(mine) == 1:
        shooters = [mine[0]]
    else:
        # 同角色有兩顆：用金色光圈判斷，差距不明顯就兩個都列入考慮
        rings = sorted(((gold_ring(img, x, y), (x, y, s)) for x, y, s in mine), reverse=True)
        if rings[0][0] > 1.6 * max(rings[1][0], 1):
            shooters = [rings[0][1]]
        else:
            shooters = [b for _, b in rings]

    targets = [b for n, bs in balls.items() for b in bs if b not in shooters]
    return aim(shooters, targets, balls)


ENEMIES = []           # 這一回合偵測到的敵人 (x, y, r)，由 plan() 更新
ENEMY_R = 55
LAST_AIM = ""


def detect_enemies(img):
    """用敵人腳下的血條（黃色或紅色的扁長條）找敵人；敵人中心約在血條上方 65 像素。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yel = (h >= 18) & (h <= 35) & (s_ > 140) & (v > 170)
    red = ((h <= 8) | (h >= 172)) & (s_ > 150) & (v > 150)
    m = np.zeros(img.shape[:2], np.uint8)
    m[180:1150, 40:860] = ((yel | red)[180:1150, 40:860]).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if 30 <= w <= 110 and 3 <= hh <= 16 and w / hh >= 3.5 and a >= 0.6 * w * hh:
            out.append((x + w / 2, y + hh / 2 - 65, ENEMY_R))
    return out


def simulate_all(start, dirs, others, enemies=()):
    """一次模擬所有方向（numpy）。回傳每個方向的 (撞到幾顆, 第一次撞到的距離, 第一顆的索引, 是否直接撞到)。"""
    n = len(dirs)
    x0, y0, x1, y1 = BOUNDS[0] + BALL_R, BOUNDS[1] + BALL_R, BOUNDS[2] - BALL_R, BOUNDS[3] - BALL_R
    x = np.full(n, min(max(start[0], x0), x1), float)
    y = np.full(n, min(max(start[1], y0), y1), float)
    dx, dy = dirs[:, 0].copy(), dirs[:, 1].copy()
    m = len(others)
    ox = np.array([o[0] for o in others], float).reshape(1, -1) if m else np.zeros((1, 0))
    oy = np.array([o[1] for o in others], float).reshape(1, -1) if m else np.zeros((1, 0))
    hit_at = np.full((n, m), np.inf)
    first_bounce = np.full(n, np.inf)
    first_enemy = np.full(n, np.inf)
    ex = np.array([e[0] for e in enemies], float).reshape(1, -1)
    ey = np.array([e[1] for e in enemies], float).reshape(1, -1)
    er = np.array([BALL_R + e[2] for e in enemies], float).reshape(1, -1)
    step, travelled = 12, 0
    while travelled < PATH_LEN:
        x += dx * step
        y += dy * step
        travelled += step
        bx = (x < x0) | (x > x1)
        by = (y < y0) | (y > y1)
        dx[bx] = -dx[bx]
        dy[by] = -dy[by]
        np.clip(x, x0, x1, out=x)
        np.clip(y, y0, y1, out=y)
        first_bounce[(bx | by) & np.isinf(first_bounce)] = travelled
        if len(enemies):
            inside = (((ex - x[:, None]) ** 2 + (ey - y[:, None]) ** 2) < er ** 2).any(axis=1)
            first_enemy[inside & np.isinf(first_enemy)] = travelled
        if m:
            near = ((ox - x[:, None]) ** 2 + (oy - y[:, None]) ** 2) < HIT_DIST ** 2
            hit_at[near & np.isinf(hit_at)] = travelled
    hits = np.isfinite(hit_at).sum(axis=1) if m else np.zeros(n, int)
    first = hit_at.min(axis=1) if m else np.full(n, np.inf)
    first_i = hit_at.argmin(axis=1) if m else np.zeros(n, int)
    direct = (hits > 0) & (first < first_bounce) & (first < first_enemy)
    first = np.where(np.isfinite(first), first, PATH_LEN)
    return hits, first, first_i, direct


DIRS = np.array([(math.cos(math.radians(d)), math.sin(math.radians(d))) for d in range(0, 360, 2)])


def aim(shooters, targets, balls):
    """規則：
    1. 有「直接撞得到隊友、中間沒有敵人擋住」的方向 → 只從這些方向挑（不靠牆壁反彈）。
    2. 都被敵人擋住 → 才用牆壁反彈，挑整條路線撞到最多隊友的方向。
    射手不確定（兩顆同角色）時，取各候選射手的最差情況。"""
    global LAST_AIM
    if not targets:
        return shooters[0], None, None, balls
    hits = first = None
    direct = np.ones(len(DIRS), bool)
    first_target = None
    for k, sh in enumerate(shooters):
        others = [t for t in targets if t is not sh] + [o for o in shooters if o is not sh]
        h, f, fi, d = simulate_all(sh, DIRS, others, ENEMIES)
        if k == 0:
            hits, first, fidx, oth0 = h, f, fi, others
        else:
            hits, first = np.minimum(hits, h), np.maximum(first, f)
        direct &= d
    key = hits * 10000 - first                 # 撞越多越好，同樣多就越早撞到越好
    if direct.any():
        i = int(np.argmax(np.where(direct, key, -np.inf)))
        LAST_AIM = f"直接撞（撞 {hits[i]} 顆）"
    else:
        i = int(np.argmax(key))
        LAST_AIM = f"被敵人擋住，用反彈（撞 {hits[i]} 顆）"
    first_target = oth0[int(fidx[i])] if hits[i] else None
    return shooters[0], first_target, tuple(DIRS[i]), balls


BOUNDS = (65, 180, 835, 1145)   # 盤面內牆：左、上、右、下
BALL_R = 48                     # 彈珠半徑
HIT_DIST = 2 * BALL_R           # 中心距離小於這個就算撞到
PATH_LEN = 2600                 # 模擬的移動距離（大約一發會走的長度）


def simulate(start, d, others, enemies=()):
    """從 start 往 d 方向走，牆壁反彈。
    回傳 (撞到幾顆, 第一次撞到的距離, 第一顆, 是否「直接撞到」)。
    直接撞到 = 第一顆隊友是在第一次碰牆之前、也在碰到任何敵人之前撞到的。"""
    x, y = start[0], start[1]
    dx, dy = d
    x0, y0, x1, y1 = BOUNDS[0] + BALL_R, BOUNDS[1] + BALL_R, BOUNDS[2] - BALL_R, BOUNDS[3] - BALL_R
    x, y = min(max(x, x0), x1), min(max(y, y0), y1)   # 彈珠貼著牆時，起點先收進盤面內
    hit = {}
    step = 12
    travelled = 0
    first_bounce = None
    first_enemy = None
    while travelled < PATH_LEN:
        x += dx * step
        y += dy * step
        travelled += step
        if x < x0 or x > x1:
            dx = -dx
            x = min(max(x, x0), x1)
            first_bounce = first_bounce or travelled
        if y < y0 or y > y1:
            dy = -dy
            y = min(max(y, y0), y1)
            first_bounce = first_bounce or travelled
        if first_enemy is None:
            for e in enemies:
                if (e[0] - x) ** 2 + (e[1] - y) ** 2 < (BALL_R + e[2]) ** 2:
                    first_enemy = travelled
                    break
        for i, o in enumerate(others):
            if i not in hit and (o[0] - x) ** 2 + (o[1] - y) ** 2 < HIT_DIST ** 2:
                hit[i] = travelled
    if not hit:
        return 0, PATH_LEN, None, False
    first_i = min(hit, key=hit.get)
    t = hit[first_i]
    direct = (first_bounce is None or t < first_bounce) and (first_enemy is None or t < first_enemy)
    return len(hit), t, others[first_i], direct


# 集氣條（實測）：橘色外框 y≈106..146，裡面黑色槽 x≈45..770，集氣時由左往右填藍綠色
GAUGE_FRAME_Y = 142
GAUGE_FILL_Y = 128
GAUGE_X0, GAUGE_X1 = 48, 768
GAUGE_FULL = 0.97          # 填到 97% 以上視為滿
HOLD_MAX = 10.0


def gauge_present(img):
    row = img[GAUGE_FRAME_Y, 100:700].astype(int)
    orange = (row[:, 0] < 40) & (row[:, 1] > 70) & (row[:, 1] < 150) & (row[:, 2] > 220)
    return orange.mean() > 0.8


def gauge_fill(img):
    """回傳 0..1 的集氣比例：最右邊亮起的位置（條子分段，中間有黑色間隔，所以不能只看連續段）。"""
    row = img[GAUGE_FILL_Y - 3:GAUGE_FILL_Y + 4, GAUGE_X0:GAUGE_X1].astype(int).mean(axis=0)
    lit = (row.sum(axis=1) > 90).astype(np.uint8)
    # 去掉觸控十字線之類 1~3 像素寬的細線：只保留連續 ≥ 8 像素的亮段
    idx, runs, start = [], 0, None
    for i, v in enumerate(np.append(lit, 0)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 8:
                idx.append(i)
            start = None
    if not idx:
        return 0.0
    return idx[-1] / len(lit)


RELEASE_LEAD = 0.15        # 預測滿格前提早多少秒放開（太晚就調大，太早就調小）
CHARGE_MODEL = {}          # 每一格記住的集氣週期 (T, c, p)
NOT_CHARGE = {}            # 確認過不是集氣型的格子（每換一次隊伍要清掉）
CHARGE_SAMPLES = {}        # 每一格累積的 (τ, 比例) 樣本，越打越準


def fit_charge(samples):
    """samples: [(τ, f)]，τ 是按下後的秒數。
    模型：f = (((τ - c) mod T) / T) ** p，每 T 秒滿一次。回傳 (T, c, p, 誤差)。"""
    best = None
    for p in (1.0, 1.5, 2.0, 2.5):
        for c10 in range(-20, 9):
            c = c10 * 0.08
            for T100 in range(80, 400, 2):
                T = T100 / 100
                err = 0.0
                for tau, f in samples:
                    x = tau - c
                    err += (((x % T) / T) ** p - f) ** 2
                if best is None or err < best[3]:
                    best = (T, c, p, err)
    return best


STRIP_Y0, STRIP_ROWS = 100, 60          # 集氣時只串流畫面最上方這一條（約 0.12 秒一張）
FRAME_AGE = 0.08                        # 收到時這張畫面大約已經是 0.08 秒前的
TOUCH_LAT = 0.04                        # 送出放開指令到遊戲收到的延遲


class GaugeStream:
    """在模擬器裡連續截圖，只把集氣條那一條傳回來。"""
    def __init__(self):
        import subprocess
        w = 900
        self.n = STRIP_ROWS * w * 4
        off = 16 + STRIP_Y0 * w * 4 + 1
        # 傳不出去（電腦這邊關掉了）head 就會失敗，迴圈跟著結束，不會殘留在模擬器裡
        cmd = f"while screencap | tail -c +{off} | head -c {self.n}; do :; done"
        self.p = subprocess.Popen([adbctl.ADB, "-s", adbctl.SERIAL, "exec-out", cmd],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self):
        buf = self.p.stdout.read(self.n)
        t = time.time() - FRAME_AGE
        if len(buf) != self.n:
            return t, None
        strip = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(STRIP_ROWS, 900, 4), cv2.COLOR_RGBA2BGR)
        img = np.zeros((STRIP_Y0 + STRIP_ROWS, 900, 3), np.uint8)   # 補成原本的座標，沿用 gauge_present/gauge_fill
        img[STRIP_Y0:] = strip
        return t, img

    def close(self):
        self.p.kill()


def shoot(direction, tag="shot", slot=None):
    """按下 → 拖到瞄準位置 → 上方出現集氣條就一直看著它，算出「下一刻會到 100%」就放開；
    沒有集氣條就直接放開。"""
    ux, uy = direction
    cx, cy = 450, 620   # 從畫面中間拖，往反方向拉
    adbctl.touch_down(cx, cy)
    for k in (0.35, 0.7, 1.0):
        adbctl.touch_move(cx - ux * DRAG * k, cy - uy * DRAG * k)
    t0 = time.time()
    if NOT_CHARGE.get(slot):
        time.sleep(0.05)                             # 這一格已經確認不是集氣型：拖完直接放開
        adbctl.touch_up()
        return False
    adbctl.pause_stream()                       # 集氣時先停掉背景全畫面截圖，集氣條讀得更快
    stream = GaugeStream()
    charging, samples, run, reason, missing = False, [], [], "超時", 0
    try:
        while time.time() - t0 < HOLD_MAX:
            t, img = stream.read()
            if img is None:
                reason = "串流中斷"
                break
            if not gauge_present(img):
                if charging:
                    missing += 1                     # 偶爾有一張讀壞，連續 3 張都沒有才算真的消失
                    if missing >= 3:
                        reason = "集氣條消失"
                        break
                    continue
                if time.time() - t0 > 0.7:
                    reason = "不是集氣型"
                    break
                continue
            charging = True
            missing = 0
            f = gauge_fill(img)
            samples.append((round(t - t0, 2), round(f, 2)))
            cv2.imwrite(os.path.join(LOG, f"strip_{tag}_{len(samples):02d}_{int(f * 100)}.png"), img[STRIP_Y0:])
            if run and f < run[-1][1] - 0.15:
                run = []                             # 歸零重來，重新記這一輪
            run.append((t, f))
            if f >= GAUGE_FULL:
                reason = f"看到 {f:.2f}"
                break
            if len(run) >= 3 and f > 0.4:
                ts = np.array([p_[0] for p_ in run[-4:]]); fs = np.array([p_[1] for p_ in run[-4:]])
                c = np.polyfit(ts - ts[-1], fs, 2 if len(ts) >= 3 else 1)
                # 算出這一輪到 1.0 的時間
                roots = [r.real for r in np.roots(c - np.array([0] * (len(c) - 1) + [1.0]))
                         if abs(r.imag) < 1e-6 and r.real > -0.05]
                if roots:
                    t_full = ts[-1] + min(roots)
                    wait = t_full - time.time() - TOUCH_LAT
                    if wait < 0.13:                  # 下一張畫面來之前就會滿：算好時間放開
                        time.sleep(max(0.0, wait))
                        reason = f"預測滿格（最後看到 {f:.2f}）"
                        break
    finally:
        adbctl.touch_up()
        stream.close()
        adbctl.resume_stream()
    if slot is not None and not charging:
        NOT_CHARGE[slot] = True
    if charging:
        print(f"    集氣：{reason}，按了 {time.time() - t0:.2f} 秒，過程 {samples}", flush=True)
    return charging


def save_debug(img, n, slot, shooter, target, balls):
    dbg = img.copy()
    for name, bs in balls.items():
        for x, y, s in bs:
            cv2.circle(dbg, (x, y), 60, (0, 255, 0), 3)
            cv2.putText(dbg, f"{name} {s:.2f}", (x - 60, y - 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if shooter and target:
        cv2.arrowedLine(dbg, shooter[:2], target[:2], (0, 0, 255), 5)
    cv2.putText(dbg, f"turn {n} slot {slot + 1}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.imwrite(os.path.join(LOG, f"turn{n:03d}.png"), dbg)


def wait_turn(last_slot, timeout=60):
    """等到輪到新的格子（連續兩次讀到一樣的結果才算）。"""
    end = time.time() + timeout
    prev = None
    while time.time() < end:
        img = adbctl.screenshot()
        s = active_slot(img)
        if s is not None and s != last_slot and s == prev:
            time.sleep(0.6)
            return s, adbctl.screenshot()
        prev = s
        time.sleep(0.7)
    return None, None


def main(max_turns=200):
    adbctl.connect()
    last = None
    for n in range(1, max_turns + 1):
        slot, img = wait_turn(last, timeout=8 if n == 1 else 60)
        if slot is None and n == 1:
            img = adbctl.screenshot()
            slot = active_slot(img)
        if slot is None:
            print("看不到輪到誰（可能打完了或在過場），停止。")
            return
        shooter, target, direction, balls = plan(img, slot)
        save_debug(img, n, slot, shooter, target, balls)
        if direction is None:
            print(f"[{n}] 第 {slot + 1} 格：找不到彈珠，隨便往上射")
            direction = (0.3, -1)
        else:
            print(f"[{n}] 第 {slot + 1} 格 {PARTY[slot]} {shooter[:2]} -> {target[:2]}")
        shoot(direction)
        last = slot
        time.sleep(2)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
