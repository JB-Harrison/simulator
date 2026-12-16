"""未開之大地 據點 10 專屬瞄準（只有這一關用，共通打法不受影響）。依據見 docs/未開之大地_據點10.md。

- 尖刺每碰一格扣約 5,000 HP，但會加攻擊力 → 先碰 1～2 格再打敵人，依剩餘 HP 限制最多幾格。
- 反射制限小怪（ぷよリン）只有貫通打得動，打倒才有回血牆 → 最優先。反射型可先踩撃種變化面板變成貫通。
"""
import os
import cv2
import numpy as np
import bot

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_t = lambda n: cv2.imread(os.path.join(HERE, "tpl", n))
_g = lambda i: cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
SPIKE, WARP, PANEL, SKULL = _g(_t("m10_spike.png")), _t("m10_warp.png"), _g(_t("m10_panel.png")), _t("skull.png")
TITLE = _t("m10_title.png")

NAME = "據點 10（控制碰地刺的次數，優先用貫通打ぷよリン）"

SPIKE_HALF = (55, 56)      # 一格尖刺的半寬、半高
SPIKE_COST = 0.05          # 碰一格約扣總 HP 的 5%（5,000 / 約 10 萬）
HP_KEEP = 0.35             # 至少留這麼多 HP 給敵人的攻擊
SPIKE_MAX = 6              # HP 再多也不超過這個格數
RANGE = 9000               # 一發實際跑多遠（錄影實測 2,000～11,500 以上）；地刺來回撞會一直扣，要算完整段
STEP = 20
FADE = 3000                # 走越遠路線越不準：隊友、敵人的分數每 3,000 像素打 0.37 折
TOP, BOT = 180, 1150
INFO = {}                  # 最近一次辨識結果（畫圖、紀錄用）


def is_stage(img):
    """選擇隊伍、一次編組畫面的標題是不是「據點10」。"""
    return cv2.matchTemplate(img[330:720], TITLE, cv2.TM_CCOEFF_NORMED).max() > 0.95


def _find(img, tpl, th, dist):
    res = cv2.matchTemplate(img[TOP:BOT], tpl, cv2.TM_CCOEFF_NORMED)
    h, w = tpl.shape[:2]
    return [(x + w // 2, y + h // 2 + TOP) for (x, y), s in bot.peaks(res, 14, dist) if s > th]


def hp_left(img):
    """隊伍 HP 剩幾成（看血條長度；右半邊疊著數字，容許小缺口）。"""
    hsv = cv2.cvtColor(img[1203:1206, 130:690], cv2.COLOR_BGR2HSV)
    full = np.where(((hsv[..., 1] > 90) & (hsv[..., 2] > 150)).mean(0) > 0.5)[0]
    end = 0
    for x in full:
        if x - end > 40:
            break
        end = int(x)
    return end / 559


def heal_walls(img):
    """回血牆：左右牆邊連續 480 像素以上閃亮的黃白光點。回傳 [(邊, 起點, 終點)]。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    glow = (hsv[..., 2] > 235) & (hsv[..., 1] < 140)
    out = []
    for side, s in (("左", glow[TOP:BOT, 0:60]), ("右", glow[TOP:BOT, 840:900])):
        on, a = [s[k:k + 120].mean() > 0.12 for k in range(0, 960, 120)] + [False], None
        for k, v in enumerate(on):
            if v and a is None:
                a = k
            elif not v and a is not None:
                if k - a >= 4:
                    out.append((side, TOP + a * 120, TOP + k * 120))
                a = None
    return out


def find_panels(gray):
    """撃種變化面板；靠牆時只露出半塊，用半塊比對。"""
    out = _find(gray, PANEL, 0.8, 80)
    w = PANEL.shape[1] // 2
    for tpl, x0, dx in ((PANEL[:, w:], 0, -w // 2), (PANEL[:, :w], 780, w // 2)):
        for x, y in _find(gray[:, x0:x0 + 120], tpl, 0.8, 80):
            c = (x + x0 + dx, y)
            if not any(bot._near(c, q, 80) for q in out):
                out.append(c)
    return out


def find_boss(img, small, allies):
    """王的倒數數字散在身上（3 個以上、彼此 230 像素內），不靠近小怪和隊友。"""
    d = [c for c, _, _, color in bot.digit_parts(img)
         if color != "紅" and not any(bot._near(c, e, 90) for e in small) and not any(bot._near(c, p, 80) for p in allies)]
    best = max(([q for q in d if bot._near(q, c, 230)] for c in d), key=len, default=[])
    return tuple(float(v) for v in np.mean(best, axis=0)) + (110,) if len(best) >= 3 else None


def look(img):
    gray = _g(img)
    enemies = bot.detect_obstacles(img)
    allies = [q[:2] for q in bot.locate_by_order(img).values()]
    small = [e for e in enemies if e[2] < bot.BOSS_R]
    b = find_boss(img, small, allies)
    enemies = small + ([b] if b else [])
    slimes = []
    for mx, my in _find(img, SKULL, 0.65, 40):                 # 這關有骷髏標記的就是ぷよリン，本體在標記右下方
        cx, cy = mx + 43, my + 40
        e = next((e for e in enemies if e[2] < 100 and bot._near(e, (cx, cy), 60)), None)
        if e is None:
            e = (float(cx), float(cy), bot.ENEMY_R)
            enemies.append(e)
        slimes.append(e)
    INFO.update(enemies=enemies, slimes=slimes, spikes=_find(gray, SPIKE, 0.5, 60),
                warps=_find(img, WARP, 0.6, 60), panels=find_panels(gray), walls=heal_walls(img), hp=hp_left(img))
    return INFO


def spike_cap(hp):
    return int(min(SPIKE_MAX, max(0, (hp - HP_KEEP) / SPIKE_COST)))


def simulate(start, dirs, allies, f, pierce):
    """每個方向走一遍，回傳 (得分, 尖刺格數, 撞到幾顆隊友, 貫通打到幾隻ぷよリン, 回血牆次數)。"""
    n, (x0, y0, x1, y1) = len(dirs), bot.BOUNDS
    p = np.tile(np.clip(np.array(start[:2], float), (x0, y0), (x1, y1)), (n, 1))
    v = dirs.astype(float).copy()
    through, conf, score = np.full(n, pierce), np.ones(n), np.zeros(n)
    spikes, walls = np.zeros(n, int), np.zeros(n, int)
    E, A, S, W, P = f["enemies"], allies, f["spikes"], f["warps"], f["panels"]
    ally_hit, e_in, e_n = np.zeros((n, len(A)), bool), np.zeros((n, len(E)), bool), np.zeros((n, len(E)), int)
    s_in, w_hit, p_hit = np.zeros((n, len(S)), bool), np.zeros(n, bool), np.zeros((n, len(P)), bool)
    slime_hit = np.zeros((n, len(E)), bool)
    for j, s in enumerate(S):                                  # 射手本來就壓在尖刺上：離開再進來才算
        s_in[:, j] = (abs(p[:, 0] - s[0]) < SPIKE_HALF[0]) & (abs(p[:, 1] - s[1]) < SPIKE_HALF[1])
    for j, e in enumerate(E):
        e_in[:, j] = np.hypot(p[:, 0] - e[0], p[:, 1] - e[1]) < bot.BALL_R + e[2]
    for _ in range(RANGE // STEP):
        p += v * STEP
        conf *= np.exp(-STEP / FADE)
        bx, by = (p[:, 0] < x0) | (p[:, 0] > x1), (p[:, 1] < y0) | (p[:, 1] > y1)
        for side, a, b in f["walls"]:
            walls += bx & ((p[:, 0] < x0) if side == "左" else (p[:, 0] > x1)) & (p[:, 1] >= a) & (p[:, 1] < b)
        v[bx, 0] *= -1
        v[by, 1] *= -1
        np.clip(p, (x0, y0), (x1, y1), out=p)
        for j, s in enumerate(S):
            now = (abs(p[:, 0] - s[0]) < SPIKE_HALF[0]) & (abs(p[:, 1] - s[1]) < SPIKE_HALF[1])
            spikes += now & ~s_in[:, j]
            s_in[:, j] = now
        for j, q in enumerate(P):                              # 撃種變化面板：反射 <-> 貫通，一發算一次
            now = (np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) < 62) & ~p_hit[:, j]
            through ^= now
            p_hit[:, j] |= now
        for q in W:                                            # 進傳送洞之後的路線不可靠
            now = (np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) < 50) & ~w_hit
            conf[now] *= 0.4
            w_hit |= now
        for j, a in enumerate(A):
            now = (np.hypot(p[:, 0] - a[0], p[:, 1] - a[1]) < bot.HIT_DIST) & ~ally_hit[:, j]
            score += now * conf
            ally_hit[:, j] |= now
        for j, e in enumerate(E):
            d = p - np.array(e[:2])
            r = np.hypot(d[:, 0], d[:, 1])
            inside = r < bot.BALL_R + e[2]
            new = inside & ~e_in[:, j]
            e_in[:, j] = inside
            if not new.any():
                continue
            power = np.where(spikes > 0, 1.0, 0.5)             # 還沒自傷，攻擊力低
            if e in f["slimes"]:
                val = np.where(through, np.where(e_n[:, j] == 0, 5.0, 1.0), 0.0)      # 反射打不動
                slime_hit[:, j] |= new & through
            else:
                val = np.where(e_n[:, j] == 0, 2.0 if e[2] > 100 else 1.0, 0.5)
            score += new * (e_n[:, j] < 3) * val * power * conf
            e_n[:, j] += new
            k = np.where(new & ~through)[0]                    # 反射型撞到敵人會彈開
            if len(k):
                nrm = d[k] / np.maximum(r[k], 1)[:, None]
                dot = (v[k] * nrm).sum(1)
                v[k] -= 2 * np.minimum(dot, 0)[:, None] * nrm
                conf[k] *= 0.75
    return score, spikes, ally_hit.sum(1), slime_hit.sum(1), walls


def aim(img, me, targets, balls):
    """和 bot.aim 一樣回傳 (射手, 目標, 方向, balls)。"""
    f = look(img)
    cap, pierce = spike_cap(f["hp"]), bot.SHOOTER_TYPE == "貫通"
    score, spikes, hits, slimes, walls = simulate(me, bot.DIRS, targets, f, pierce)
    near = [np.roll(np.arange(len(score)), k) for k in range(-bot.SPREAD, bot.SPREAD + 1)]
    around = np.array([spikes[k] for k in near])
    expect = around.mean(0) + 0.5 * around.std(0)              # 預估會碰幾格（左右差 2 度一起看，稍微保守）
    deadly = max(0.0, (f["hp"] - 0.2) / SPIKE_COST)            # 再多就剩不到兩成血，撐不過敵人攻擊
    total = np.mean([score[k] for k in near], axis=0)
    total = total + 0.5 * np.minimum(expect, min(cap, 2)) - 1.2 * np.maximum(expect - cap, 0) - 4 * np.maximum(expect - deadly, 0)
    total += 1.5 * (1 - f["hp"]) * np.minimum(np.min([walls[k] for k in near], axis=0), 6)     # 血少就多碰回血牆
    i = int(np.argmax(total))
    INFO.update(dir=i, cap=cap, expect=expect)
    bot.LAST_AIM = (f"據點10：HP {f['hp']:.0%}，預估尖刺 {expect[i]:.0f} 格（上限 {cap}），"
                    f"撞隊友 {hits[i]} 顆，貫通打ぷよリン {slimes[i]}/{len(f['slimes'])} 隻，回血牆 {walls[i]} 次")
    ahead = lambda q: np.dot(bot.DIRS[i], np.array(q[:2]) - np.array(me[:2])) / max(1.0, np.hypot(q[0] - me[0], q[1] - me[1]))
    tgt = max(targets, key=ahead) if targets else None         # 只用來畫圖
    return me, tgt, tuple(bot.DIRS[i]), balls
