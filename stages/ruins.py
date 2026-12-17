"""歷戰遺址的共用工具：找敵人、找弱點、找愛心、模擬路線、開 SS。
各關的打法不寫在這裡，每關有自己的腳本（見 FILES），依據是 docs/歷戰遺址_*.md。
"""
import glob
import importlib
import os
import time
import cv2
import numpy as np
import adbctl
import bot
from stages import mikai_10

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = lambda n: cv2.imread(os.path.join(HERE, "tpl", n + ".png"))
OK = [cv2.resize(T("ss_ok"), None, fx=k, fy=k) for k in (0.85, 0.92, 1.0)]     # OK 會一直放大縮小
BAR = T("hpbar")              # 敵人血條的白色外框
BAR_MASK = np.ones(BAR.shape[:2], np.uint8)
BAR_MASK[6:15, 7:64] = 0       # 裡面的顏色會變，不比
GO = [cv2.resize(T("ss_go"), None, fx=k, fy=k) for k in (0.85, 0.92, 1.0, 1.1)]
HALF = lambda n, k=1.0: cv2.resize(T(n), None, fx=k / 2, fy=k / 2, interpolation=cv2.INTER_AREA)
HEART = [HALF(n, k) for n in ("heart_red", "heart_gold") for k in (0.8, 1.0)]
REVIVE = [HALF("rev_nekron_fire")] + [cv2.imread(f) for f in sorted(glob.glob(os.path.join(HERE, "tpl", "ruins", "p_*.png")))]
BOSS = {os.path.basename(f)[2:-4]: cv2.imread(f) for f in sorted(glob.glob(os.path.join(HERE, "tpl", "ruins", "b_*.png")))}    # 從攻略圖切出來的王，大小是畫面的一半
NUM = {n: T(f"bt{n}") for n in range(1, 9)}
LAST = 8                   # 這個系列的關卡都是 8 個小關，第 8 個是最終戰
# 小怪的碰撞範圍：切角的方形，不是圓形。（半寬, 半高, 切角距離, 中心往右, 中心往下），已含彈珠半徑。
# 2026-12-16 從兩段錄影量 95 個反彈點，再用 16 發實際路線驗證；紀錄在 docs/共通打法.md 第 10 節
BOX = (99, 100, 132, 8, -7)
FIRE_HP = 0.07                 # 碰一次傷害壁掉多少血
FIRE = 60                      # 球離牆多近就會被傷害壁燒到
BOSS_TOUCH = 130.0         # 沒量過的王先當圓形；量過的寫在各關的 boss_boxes
TOUCH = 105                # 畫圖工具用的大概大小


def contact(rel, big, first=None, boxes=None):
    """rel = 彈珠中心減敵人中心，形狀 (..., 敵人數, 2)。回傳 (離碰撞邊界多遠，負的是碰到；反彈方向)。"""
    box = np.array(BOX, float) if first is None or not PLAY.first_box else np.where(np.asarray(first)[:, None], PLAY.first_box, BOX).T
    round_ = np.asarray(big)
    if boxes is not None:                              # 每隻敵人各自的大小；王量過的是方形，沒量過（nan）才當圓形
        box = np.where(np.isnan(boxes), 100.0, boxes).T
        round_ = np.isnan(boxes[:, 0])
    w, h, c, ox, oy = box
    x, y = rel[..., 0] - ox, rel[..., 1] - oy
    sx, sy, z, q = np.where(x < 0, -1.0, 1.0), np.where(y < 0, -1.0, 1.0), np.zeros_like(x), 2 ** -0.5
    v = np.stack([abs(x) - w, abs(y) - h, (abs(x) + abs(y)) * q - c], -1)
    k = v.argmax(-1)[..., None]
    nrm = np.take_along_axis(np.stack([np.stack([sx, z], -1), np.stack([z, sy], -1), np.stack([sx * q, sy * q], -1)], -2),
                             k[..., None], -2)[..., 0, :]
    dist = np.linalg.norm(rel, axis=-1)
    v = np.where(round_, dist - BOSS_TOUCH, np.take_along_axis(v, k, -1)[..., 0])
    return v, np.where(round_[..., None], rel / np.maximum(dist, 1e-6)[..., None], nrm)

WEAK_TH = 0.55             # 弱點標記的相似度門檻（40 張實測，0.55 以上都正確）
WEAK = 1.5                 # 打中弱點多加的分數
STEP = 12
STATE = dict(battle=None, shots=0, used=0)


def reset():
    STATE.update(battle=None, shots=0, used=0)


def battle_no(img):
    """畫面左下「BATTLE n」的數字；看不清楚回傳 None。"""
    c = img[1460:1506, 28:80]
    s = {n: cv2.matchTemplate(c, t, cv2.TM_CCOEFF_NORMED).max() for n, t in NUM.items() if t is not None}
    n = max(s, key=s.get)
    return n if s[n] > 0.8 else None


def ss_ready(img, slot):
    """這一格的頭像左上角是不是顯示 OK。"""
    x = int(48 + 168.5 * slot)
    c = img[1235:1325, max(0, x - 50):x + 60]
    return max(cv2.matchTemplate(c, t, cv2.TM_CCOEFF_NORMED).max() for t in OK) > 0.8


def ss_on(img, slot):
    """SS 已經開了：這一格顯示 GO!"""
    x = int(48 + 168.5 * slot)
    c = img[1215:1335, max(0, x - 70):x + 110]
    return max(cv2.matchTemplate(c, t, cv2.TM_CCOEFF_NORMED).max() for t in GO) > 0.6


class Stage:
    """一關的打法。各關的腳本繼承它，只改和預設不同的地方。lv 是等級，n 是第幾小關，slot 是第幾格減 1。"""
    again = 0.15                   # 同一隻小怪每多打一下的分數
    ally = 1.0                     # 撞到一個隊友的分數
    wall_gap = True                # 只剩一隻敵人時，卡進牠和牆壁的縫隙連打
    wall_cost = (1, 1, 1, 1)       # 各格碰到傷害壁要扣的分數
    clear_bonus = 0.0              # 一發碰到全部小怪的加分
    first = []                     # 最優先要打倒的小怪樣板（tpl/ruins/ 的檔名）
    first_again = 0.4              # 最優先的小怪每多打一下的分數
    cross_w = 8.0                  # 停在王的雷射路徑上要扣的分數（血越少扣越多）
    stay_w = 3.0                   # 待在指定區的分數

    def __init__(self, lv):
        self.lv = lv

    speed_ally = None              # 撞到哪一格會加速（第幾格減 1）；沒撞到就只跑 reach，撞到跑 fast_reach
    fast_reach = 7000
    first_box = None               # 優先怪的碰撞大小和一般小怪不同時另外設，格式同 BOX
    spread = bot.SPREAD            # 左右各幾度一起平均：越大越挑「偏一點也有效」的路線
    keep_new = 1.0                 # 每碰到一隻新敵人，後面路線的可信度乘幾倍（卡在同一個縫隙裡不打折）
    jam = 0.0                      # 兩隻敵人的空隙（彈珠中心能動的寬度）小於這個像素：彈珠會卡在原地打到兩隻都倒
    jam_sure = (0.75, 0.35)        # 預測會卡住時的把握：（彈敵人不到 2 次就進縫, 彈更多次才進縫）。126 發實測
    jam_wall = ()                  # 這幾個小關，敵人和牆之間的縫也算（影片：第 4 小關把青鬼卡在牆邊）
    jam_spread = 2                 # 直接進縫距離短，只要左右這幾度內也進得去就算可靠
    finish = 0.0                   # 王這條血剩不到這個比例，就先把王收掉（過小關會補血）；0 = 不用
    boss_jam = 0.0                 # 王和牆（或小怪）的空隙小於這個像素就算可以卡王的縫；0 = 不用
    boss_jam_w = (5.0, 8.0)        # 卡王的縫加分：（一般, 同時打得到弱點再加）
    pinch_w = 1.0                  # 夾在王的縫裡，每打到王一下多加的分數
    weak_r = 85                    # 球心離弱點標記多近算打中弱點
    weak_w = 1.5                   # 打中弱點一次多加的分數
    jam_last = False               # 只剩一隻小怪、沒有第二隻可以夾時，卡牠和牆之間
    jam_bonus = 2.0                # 直接進縫的加分：影片每發都這樣打，而且停的位置可以預測
    wedge = 0.0                    # 卡在兩隻敵人之間：剛打完一隻、沒碰牆就打到另一隻，每次加幾分
    kill = 1.0                     # 打倒一隻小怪的加分（hit_dmg 有設才用）：少一隻，之後就少挨一次打
    hit_dmg = None                 # 打小怪一下約掉幾隻的血（實測）；有設就用「有效傷害」算分，不用下數
    ally_by = None                 # 撞到第 1～4 格各加幾分（友情技強弱差很多時用），沒設就都用 ally
    ally_bonus = 0.0               # 撞滿全部隊友的加分

    def rush(self, n, shot):
        """優先怪的傷害要乘幾倍（有全滅倒數的關卡，快到時要加重）。"""
        return 1.5

    def reach(self, slot):
        """這一格集滿氣大約能跑多遠（像素）。"""
        return 7000

    def wall(self, b, g, r):
        """傷害壁的顏色，沒有傷害壁就回傳 None。"""
        return None

    def cross(self, n, main):
        """王的十字雷射中心 (x, y, 直的半寬, 橫的半寬)；沒有就回傳 None。"""
        return None

    def boss_boxes(self, n):
        """這一小關每隻王的碰撞範圍（半寬、半高、削角、中心偏移 x、y），順序同 main；空的就當圓形。"""
        return ()

    def weak_slots(self, n):
        """這一小關的王，弱點標記會出現的位置（相對王的中心）。空的就整隻王找。"""
        return ()

    def stay(self, n, slot):
        """這一格要停在哪一區 (左, 上, 右, 下)，不指定就回傳 None。"""
        return None

    def fixed(self, n, shot, slot):
        """攻略指定的固定角度：回傳要瞄準的點，沒有就回傳 None。shot 是這個小關的第幾發。"""
        return None

    def ss(self, n, shot, hp, img, slot):
        """SS 好了，現在要不要放：回傳原因，不放就是空字串。"""
        if n == LAST:
            return "最終戰"
        # 血少不是放 SS 的理由（使用者 2026-12-16 指示）
        if shot > 8 and n < LAST - 2:
            return f"這個小關打了 {shot - 1} 發還沒過"
        return ""


FILES = {"伊邪那美": "izanami", "大和武": "yamato", "櫛田": "kushinada", "伊邪那岐": "izanagi", "月讀": "tsukuyomi"}
NAME, LV, PLAY = "", 0, Stage(0)           # 現在打的關卡，由 load() 設定


def load(name, lv):
    """換成這一關自己的腳本。沒有腳本的關卡不能打。"""
    global NAME, LV, PLAY
    NAME, LV, PLAY = name, lv, importlib.import_module("stages.ruins_" + FILES[name]).Play(lv)


def hp_left(img):
    """隊伍 HP 剩幾成。平常看綠色的長度；血條閃成灰、紫色時讀不到綠色，改量「和最左端同色」的長度。"""
    v = mikai_10.hp_left(img)
    if v > 0.03:
        return v
    bar = img[1203:1206, 130:690].astype(int)
    ref = np.median(bar[:, 2:12].reshape(-1, 3), 0)
    if ref.max() < 50 or (ref[2] > 2.5 * max(ref[0], ref[1]) and ref[2] < 170):      # 黑或暗紅是底色：幾乎沒血
        return 0.0
    full = np.where((np.abs(bar - ref).max(2) < 45).mean(0) > 0.5)[0]
    end = 0
    for x in full:
        if x - end > 40:                               # 右半邊疊著數字，容許小缺口
            break
        end = int(x)
    return end / 559


def now(img):
    """這一發是第幾小關的第幾發。瞄準比 want_ss 早執行，不能直接用 STATE。"""
    n = battle_no(img) or STATE["battle"] or 0
    return (n, STATE["shots"] + 1) if n == STATE["battle"] else (n, 1)


def want_ss(img, slot):
    """該不該放 SS，回傳原因（不放就是空字串）。每一發都要呼叫，才數得出這個小關打了幾發。"""
    n = battle_no(img) or STATE["battle"]
    if n != STATE["battle"]:
        STATE.update(battle=n, shots=0)
    if bot.LAST_AIM == "找不到射手":                 # 沒射出去，等一下會重看，不能算一發
        return ""
    STATE["shots"] += 1
    if not ss_ready(img, slot):
        return ""
    why = PLAY.ss(n or 0, STATE["shots"], hp_left(img), img, slot)
    if why and n != LAST:
        every, main, _ = find_enemies(img, [])
        if len(every) == 1 and not main:
            return ""                                  # 只剩一隻小怪，不浪費 SS
    return why


def _marks(img, tpls, th, gap):
    """縮小一半比對，比較快。回傳中心位置。"""
    g = cv2.resize(img[150:1180], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    out = []
    for t in tpls:
        h, w = t.shape[:2]
        res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        for (x, y), s in bot.peaks(res, 5, gap // 2):
            p = (2 * x + w, 2 * y + h + 150)
            if s > th and not any(bot._near(p, q, gap) for q in out):
                out.append(p)
    return out


def hearts(img):
    """場上的愛心（紅的、金的大愛心）。"""
    return _marks(img, HEART, 0.72, 50)


def small_enemies(img):
    """用血條的白色外框找小怪：不管剩多少血都找得到。身體中心約在血條上方 100 像素（錄影對照）。"""
    res = cv2.matchTemplate(img[190:1165], BAR, cv2.TM_CCORR_NORMED, mask=BAR_MASK)
    res[~np.isfinite(res)] = 0
    out = []
    for (x, y), v in bot.peaks(res, 24, 40):
        if v < 0.88:                                       # 真的血條都在 0.93 以上，其他都在 0.78 以下
            break
        out.append((x + BAR.shape[1] / 2, y + 190 + BAR.shape[0] / 2 - 100, bot.ENEMY_R))
    return out


def small_hp(img, e):
    """小怪血條剩下的比例。"""
    x, y = int(e[0]), int(e[1] + 100)
    v = img[max(0, y - 3):y + 3, max(0, x - 28):x + 30].astype(int)
    if not v.size:
        return 1.0
    b, g, r = v[..., 0], v[..., 1], v[..., 2]
    on = (((g > 110) & (r > 110) & (b < 120)) | ((r > 130) & (g < 90))).mean(0) > 0.5
    return float(np.clip(on.mean(), 0.05, 1))


def boss_hp(img):
    """王這條血還剩多少（上方血條，從左邊算同一個顏色到哪裡為止）。"""
    row = img[146:153, 96:732].astype(int).mean(0)
    same = np.abs(row - np.median(row[:12], 0)).max(1) < 70
    cut = np.where(np.convolve(~same, np.ones(8), "valid") >= 8)[0]
    return float(cut[0] / len(row)) if len(cut) else 1.0


def _star(deg):
    """弱點標記：黃、藍兩個空心三角形反方向轉，畫出某個角度的樣子（綠色頻道）。"""
    t = np.full((76, 76), 80, np.uint8)
    for a in (-90 + deg, 90 - deg):
        p = [(38 + 29 * np.cos(np.radians(a + k)), 38 + 29 * np.sin(np.radians(a + k))) for k in (0, 120, 240)]
        cv2.polylines(t, [np.array(p, np.int32)], True, 225, 8, cv2.LINE_AA)
    cv2.circle(t, (38, 38), 4, 225, -1)
    return t


STAR = [_star(d) for d in range(0, 120, 8)]


def weak_points(img, main):
    """每隻王的弱點標記位置，沒看到就是 None。"""
    out = []
    g = img[..., 1]
    slots = PLAY.weak_slots(now(img)[0])
    if slots and main:                                 # 弱點只會出現在固定幾個位置：只看那幾個位置，選最像的
        bx, by = main[-1][:2]
        best = []
        for sx, sy in slots:
            px, py = int(max(0, bx + sx - 56)), int(max(60, by + sy - 56))
            roi = g[py:int(by + sy + 56), px:int(bx + sx + 56)]
            if min(roi.shape) >= 76:
                best.append(max((v[1], px + v[3][0] + 38, py + v[3][1] + 38) for v in (cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)) for t in STAR)))
        v = max(best, default=(0, 0, 0))
        INFO["weak_v"] = v[0]
        return [None] * (len(main) - 1) + [v[1:] if v[0] > 0.4 else None]
    for m in main:
        x0, y0 = max(0, int(m[0]) - 270), max(60, int(m[1]) - 270)
        roi = g[y0:int(m[1]) + 270, x0:int(m[0]) + 270]
        best = max((cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)) for t in STAR), key=lambda v: v[1])
        out.append((x0 + best[3][0] + 38, y0 + best[3][1] + 38) if best[1] > WEAK_TH else None)
        INFO["weak_v"] = best[1]
    return out


def find_enemies(img, allies):
    """回傳 (所有敵人, 王, 最優先的小怪：會復活小怪的，加上這關指定的)。王（中王）用外觀認。"""
    small = small_enemies(img)
    rev = []
    for m in _marks(img, REVIVE + [cv2.imread(os.path.join(HERE, "tpl", "ruins", f + ".png")) for f in PLAY.first], 0.68, 60):
        e = next((e for e in small if bot._near(m, e, 80)), None)
        if e is None:                                  # 血條被擋住，用外觀補上
            e = (float(m[0]), float(m[1]), bot.ENEMY_R)
            small.append(e)
        rev.append(e)
    g = cv2.resize(img[60:1180], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    main = []
    for n, t in BOSS.items():
        _, v, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED))
        if v > 0.62:
            main.append((float(2 * x + t.shape[1]), float(2 * y + t.shape[0] + 60), float(bot.BOSS_R)))
    small = [e for e in small if not any(bot._near(e, m, 70) for m in main)]
    return small + main, main, [e for e in rev if e in small]


def route(img, me, targets, pierce, ss=False):
    """算每個方向整段路線的分數，回傳 (方向, 說明)。反射型把敵人當圓形一起模擬，每彈一次越不準。
    平常：隊友各 1 分，小怪第一次 0.5、之後每次 0.15，會復活小怪的再加 1 分，王每次 0.5 分；血少時愛心加分。
    SS：王每次 1 分、小怪每次 0.25 分、隊友各 0.4 分。"""
    allies = [p[:2] for p in bot.locate_by_order(img).values()]
    enemies, main, rev = find_enemies(img, allies)
    hp = hp_left(img)
    heart = hearts(img) if hp < 0.85 else []
    INFO.update(enemies=enemies, main=main, rev=rev, hearts=heart, hp=hp)
    if not enemies and not targets:
        return None, "沒看到敵人"
    x0, y0, x1, y1 = bot.BOUNDS
    lo, hi, dirs = np.array([x0, y0], float), np.array([x1, y1], float), bot.DIRS
    pos = np.tile(np.clip(np.array(me[:2], float), lo, hi), (len(dirs), 1))
    d = np.array(dirs, float)
    n = len(enemies)
    c = np.array([e[:2] for e in enemies], float).reshape(-1, 2)
    big = np.array([e in main for e in enemies], bool)
    isrev = np.array([e in rev for e in enemies], bool)
    again = np.where(big, 1.0 if ss or now(img)[0] == LAST else 0.5, np.where(isrev, PLAY.first_again, 0.25 if ss else PLAY.again))
    alone = n == 1 and not pierce and PLAY.wall_gap                      # 只剩一隻：卡進牠和牆壁的縫隙連打（貫通型不會彈，不適用）
    if alone:
        again = np.maximum(again, 1.0 if big[0] else 0.6)
    ally = 0.4 if ss else min(PLAY.ally, 0.5 if alone else 1.0)
    keep = 0.97 if PLAY.again > 0.2 or alone else 0.93    # 卡進縫隙後會一直彈，可信度不能太快打折
    once = np.where(big, 0.0, np.where(isrev, 1.0, 0.0) + (0.0 if ss else 0.35))
    boxes = np.array([PLAY.first_box if r and PLAY.first_box else BOX for r in isrev], float).reshape(-1, 5)
    made = PLAY.boss_boxes(now(img)[0]) if big.any() else ()
    for q, e in enumerate(main):                       # main 的順序：先大鬼、王在最後，由後往前對
        at = enemies.index(e)
        box = made[q - len(main)] if len(made) >= len(main) - q else None
        boxes[at] = box if box else np.nan
    weak = [w for w in weak_points(img, main) if w] if main else []
    INFO["weak"], whit, win = weak, np.zeros(len(dirs), int), np.zeros((len(dirs), len(weak)), bool)
    edge = np.minimum(0.0, contact(pos[0] - c, big, isrev, boxes)[0] - 4) if n else None      # 一開始就貼著的，要更靠近才算碰到
    a = np.array([t[:2] for t in targets], float).reshape(-1, 2)
    if PLAY.ally_by and not ss and len(a):             # 每個隊友是第幾格：看誰離標籤位置最近
        who = {k: np.array(p[:2], float) for k, p in bot.locate_by_order(img).items()}
        ally = np.array([PLAY.ally_by[min(who, key=lambda k: np.hypot(*(who[k] - q))) - 1] if who else ally for q in a])
    hs = np.array(heart, float).reshape(-1, 2)
    was = np.zeros((len(dirs), n), bool)
    seen, met, got = was.copy(), np.zeros((len(dirs), len(a)), bool), np.zeros((len(dirs), len(hs)), bool)
    eff, kills, score, conf, hits = np.zeros(len(dirs)), np.zeros(len(dirs)), np.zeros(len(dirs)), np.ones(len(dirs)), np.zeros(len(dirs))
    dw, slot = damage_walls(img), bot.active_slot(img) or 0
    cost = PLAY.wall_cost[slot]
    jams = np.zeros(len(dirs), int)
    was_jam, jam_at, bumps = jams.copy(), np.full(len(dirs), 99999), np.zeros(len(dirs), int)      # 卡住時已經走了多遠、之前彈過幾次敵人
    jam_bumps = np.full(len(dirs), 99)
    direct = np.zeros(len(dirs))                       # 分數裡來自「直接進縫」的部分
    bjam, bweak = np.zeros(len(dirs), bool), np.zeros(len(dirs), bool)      # 有沒有卡進王的縫、同時打得到弱點
    pinch = np.zeros(len(dirs), int)                   # 夾在王的縫裡打到王幾下
    reveff, wedge = np.zeros(len(dirs)), np.zeros(len(dirs), int)
    prev = np.full(len(dirs), -1)                      # 上一個碰到的敵人；碰到牆就清掉
    going, burnw = np.ones(len(dirs)), np.zeros(len(dirs))      # 還沒卡住、繼續跑的機率；用這個機率算的碰火次數
    burn, total = np.zeros(len(dirs), int), np.zeros(len(dirs), int)
    hot = np.zeros((4, len(dirs)), bool)               # 現在正在哪一面火牆的範圍裡
    zone = PLAY.stay(now(img)[0], slot)
    if dw and cost:
        cost *= min(3.0, max(0.6, 0.6 / max(hp, 0.05)))      # 血越少，碰傷害壁越危險；血多時寧可多打一點
    dmg = PLAY.hit_dmg and PLAY.hit_dmg * (1.5 if ss else 1.0)      # SS 打得比較痛，但也不要只盯著一隻打
    INFO["rev_hp"] = sum(small_hp(img, e) for e in rev) if dmg else 0.0      # 優先怪總共還剩幾隻份的血
    urgent = PLAY.rush(*now(img))
    if 3.5 <= urgent < 4 and rev:                      # 優先怪快來不及打完：冒一點險
        cost = cost * 0.5
    if urgent >= 4 and rev:                            # 這一發沒打倒優先怪就全滅：不用再怕傷害壁
        cost = cost * 0.1
    bossw = 1.0
    if PLAY.finish and main and now(img)[0] >= 4 and now(img)[1] > 1:      # 第一發時血條還在長，讀不準
        INFO["boss_hp"] = left_boss = boss_hp(img)
        if left_boss < PLAY.finish and not (rev and urgent >= 3.4):
            bossw = 3.0
            cost = cost * (0.3 if hp < 0.35 else 0.6)  # 血少時不收掉王，下一回合也會被打死
            again = np.where(big, again * bossw, again)
    mobw = 0.3 if ss and main and now(img)[0] == LAST else 1.0     # 最終戰的 SS 要打王
    left = np.tile([0.0 if b else small_hp(img, e) for e, b in zip(enemies, big)], (len(dirs), 1)) if dmg and n else None
    now_n, near_fire = now(img)[0], np.zeros((4, len(dirs)), bool)
    steps = slow = PLAY.reach(slot) // STEP
    quick = None
    where = bot.locate_by_order(img).get(PLAY.speed_ally + 1) if PLAY.speed_ally not in (None, slot) else None
    if where and len(a):
        quick, steps = int(np.hypot(*(a - np.array(where[:2])).T).argmin()), PLAY.fast_reach // STEP
    inzone, tail = np.zeros(len(dirs)), steps // 2
    laser = PLAY.cross(now(img)[0], main) if main else None
    inlaser, late = np.zeros(len(dirs)), steps * 2 // 3          # 停的位置算不準，用最後三分之一路程待在雷射範圍的比例代替
    done, sure = np.zeros(len(dirs), bool), np.ones(len(dirs))
    for step in range(steps):
        pos += d * STEP
        if quick is not None and step == slow:         # 沒加速的到這裡就停了
            conf = np.where(met[:, quick], conf, 0.0)
        if zone and step >= tail:                      # 停的位置算不準，用後半段待在那一區的時間比例代替
            inzone += (pos[:, 0] > zone[0]) & (pos[:, 1] > zone[1]) & (pos[:, 0] < zone[2]) & (pos[:, 1] < zone[3])
        if laser and step >= late:
            inlaser += (np.abs(pos[:, 0] - laser[0]) < laser[2]) | (np.abs(pos[:, 1] - laser[1]) < laser[3])
        over = (pos < lo) | (pos > hi)
        if dw and cost:
            kx = np.clip((pos[:, 0] / 900 * 14).astype(int), 0, 13)
            ky = np.clip(((pos[:, 1] - 180) / 970 * 14).astype(int), 0, 13)
            # 火有厚度：貼著牆平平滑過也會燒，每進去一次算一次（實測：影片 2057 最後一發）
            near = np.array([(pos[:, 1] < y0 + FIRE) & dw["上"][kx], (pos[:, 1] > y1 - FIRE) & dw["下"][kx],
                             (pos[:, 0] < x0 + FIRE) & dw["左"][ky], (pos[:, 0] > x1 - FIRE) & dw["右"][ky]])
            bad = (near & ~hot).sum(0)
            hot = near
            near_fire = near[[2, 3, 0, 1]]
            score -= cost * bad * np.maximum(conf, 0.7) * going     # 路線不準時反而可能多碰幾次，不能打折；卡住就停了，後面的火多半碰不到
            burn += bad
            burnw += bad * going
        d[over] *= -1
        prev[over.any(1)] = -1
        np.clip(pos, lo, hi, out=pos)
        if len(a):
            t = ((pos[:, None] - a[None]) ** 2).sum(2) < (2 * bot.BALL_R) ** 2
            score += ((t & ~met) * ally).sum(1) * conf
            if PLAY.ally_bonus and not ss:
                full = (met | t).all(1) & ~met.all(1)
                score += PLAY.ally_bonus * full * conf
            met |= t
        if len(hs):
            t = ((pos[:, None] - hs[None]) ** 2).sum(2) < (bot.BALL_R + 25) ** 2
            # 快死時愛心最重要，而且越早碰到越可靠
            worth = (0.3 if urgent >= 4 and rev and hp > 0.2 else 1.0) * 15 * max(0.1, 1 - step * STEP / 2500) if hp < 0.35 else (0.3 if urgent >= 4 and rev else 1.0) * 15 * (1 - hp) ** 1.5      # 倒數快歸零時先打優先怪，不要去撿愛心
            score += worth / bossw * (t & ~got).sum(1) * np.minimum(conf, sure)
            got |= t
        if n:
            rel = pos[:, None] - c[None]
            gapv, norm = contact(rel, big, isrev, boxes)
            inside = gapv < edge
            new = inside & ~was
            if left is None:
                score += ((new * again).sum(1) + ((new & ~seen) * once).sum(1)) * conf
            else:                                      # 有效傷害：不超過牠剩的血，打倒再加分
                cutv = np.minimum(new * dmg, left) * ~big
                anyrev, jamrev = ((left > 1e-6) & isrev).any(1), np.zeros(len(dirs), bool)      # 這次卡的有沒有優先怪
                if PLAY.jam:
                    trust = np.where(bumps < 2, PLAY.jam_sure[0], PLAY.jam_sure[1])
                    near = (gapv < PLAY.jam) & (left > 1e-6) & ~big
                    for k in np.where(near.sum(1) >= 2)[0]:
                        j = np.where(near[k])[0]
                        for q in range(len(j) - 1):
                            for r in j[q + 1:]:
                                if gapv[k, j[q]] + gapv[k, r] < PLAY.jam and norm[k, j[q]] @ norm[k, r] < -0.7:
                                    cutv[k, [j[q], r]] = np.maximum(cutv[k, [j[q], r]], trust[k] * left[k, [j[q], r]])
                                    jams[k] += 1
                                    jamrev[k] |= isrev[j[q]] | isrev[r]
                    lone = ((left > 1e-6) & ~big).sum(1) == 1 if PLAY.jam_last else np.zeros(len(dirs), bool)
                    if now_n in PLAY.jam_wall or lone.any():
                        gaps = np.stack([pos[:, 0] - x0, x1 - pos[:, 0], pos[:, 1] - y0, y1 - pos[:, 1]], 1)      # 到左、右、上、下牆還有多遠
                        for m, (ax, sg) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1))):
                            hit = near & (gapv + gaps[:, m, None] < PLAY.jam) & (norm[:, :, ax] * sg < -0.7)
                            if now_n not in PLAY.jam_wall:
                                hit &= lone[:, None]
                            if cost:                   # 那面牆有火就不要卡
                                hit &= ~near_fire[m][:, None]
                            for k, q in zip(*np.where(hit)):
                                cutv[k, q] = max(cutv[k, q], trust[k] * left[k, q])
                                jams[k] += 1
                                jamrev[k] |= isrev[q]
                dead = (left > 1e-6) & (left - cutv <= 1e-6)
                left = left - cutv
                eff += cutv.sum(1) * conf
                reveff += (cutv * isrev).sum(1) * conf
                kills += dead.sum(1)
                direct += ((cutv * 5 + dead * PLAY.kill) * np.where(isrev, urgent, 1.0)).sum(1) * conf * mobw * ((jams > was_jam) & (bumps < 2))
                score += ((new & big) * again).sum(1) * conf
                score += ((cutv * 5 + dead * PLAY.kill) * np.where(isrev, urgent, 1.0)).sum(1) * conf * mobw
            hits += (new & big).sum(1)
            if left is not None and PLAY.jam:
                stuck = jams > was_jam
                first = stuck & (jam_at > 90000)
                jam_at[first] = step * STEP
                jam_bumps[first] = bumps[first]
                kills += 2 * trust * stuck * conf
                more = (2 * PLAY.kill * trust + PLAY.jam_bonus * max(0.3, 1.5 - step * STEP / 1000) * (bumps < 2)) * stuck * conf * mobw * np.where(jamrev, max(1.0, urgent / 1.5), np.where(anyrev, 0.3, 1.0))
                score += more
                direct += more * (bumps < 2)
                going[stuck & (bumps < 2)] *= 0.5               # 實戰：卡得不牢會再滑出去（00:56 那場一發碰火掉 56%）
                conf[stuck] *= 1 - trust[stuck]       # 卡完就停在那裡，後面的路多半走不到
                was_jam = jams.copy()
            if PLAY.wedge:
                k = np.where(new.any(1))[0]
                j = new[k].argmax(1)
                w = (prev[k] >= 0) & (prev[k] != j)
                if left is not None:                   # 兩隻都還活著才有縫可以卡
                    w &= ((left[k, j] > 1e-6) | big[j]) & ((left[k, prev[k]] > 1e-6) | big[prev[k]])
                wedge[k] += w
                score[k] += PLAY.wedge * w * conf[k]
                prev[k] = j
            if PLAY.boss_jam and big.any() and not pierce:     # 卡王的縫：夾在王和牆、或王和小怪之間連打
                gaps = np.stack([pos[:, 0] - x0, x1 - pos[:, 0], pos[:, 1] - y0, y1 - pos[:, 1]], 1)
                tight = np.zeros(len(dirs), bool)
                for b in np.where(big)[0]:
                    for m, (ax, sg) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1))):
                        hit = (gapv[:, b] + gaps[:, m] < PLAY.boss_jam) & (norm[:, b, ax] * sg < -0.6)
                        tight |= hit & ~near_fire[m] if cost else hit
                    for q in np.where(~big)[0]:
                        alive = left[:, q] > 1e-6 if left is not None else True
                        tight |= alive & (gapv[:, b] + gapv[:, q] < PLAY.boss_jam) & ((norm[:, b] * norm[:, q]).sum(1) < -0.6)
                hitw = np.zeros(len(dirs), bool)
                for w in weak:
                    hitw |= tight & (((pos - np.array(w)) ** 2).sum(1) < 110 ** 2)
                g1, g2 = tight & ~bjam, hitw & ~bweak
                more = (PLAY.boss_jam_w[0] * g1 + PLAY.boss_jam_w[1] * g2) * conf * max(0.3, 1.2 - step * STEP / 2500)
                score += more
                bjam |= tight
                t = tight & (new & big).any(1)         # 在縫裡來回彈才真的扣很多血，只是路過不算
                pinch += t
                score += PLAY.pinch_w * t * conf
                bweak |= hitw
            for q, w in enumerate(weak):
                at = ((pos - np.array(w)) ** 2).sum(1) < (60 if pierce else PLAY.weak_r) ** 2
                t = at & ~win[:, q] if pierce else at & (new & big).any(1)
                win[:, q] = at
                score += PLAY.weak_w * bossw * t * conf
                whit += t
            total += (new & ~big).sum(1)
            first_hit = (new & ~seen).sum(1) if PLAY.keep_new < 1 and not pierce else None
            was = inside
            seen |= inside
            if PLAY.clear_bonus and (~big).sum() > 1:
                al = seen[:, ~big].all(1) & ~done
                score += PLAY.clear_bonus * al * conf
                done |= al
            if not pierce:
                for j in np.where(inside.any(0))[0]:
                    k = np.where(inside[:, j])[0]
                    nrm = norm[k, j]
                    dot = (d[k] * nrm).sum(1)
                    h = dot < 0
                    d[k[h]] -= 2 * dot[h][:, None] * nrm[h]
                    conf[k[h]] *= keep
                    bumps[k[h]] += 1
                    sure[k[h]] *= 0.6                  # 撞過敵人之後路線誤差變大，愛心常常吃不到（實戰連續兩次）
            if first_hit is not None:
                conf *= PLAY.keep_new ** first_hit
    if laser:
        inlaser /= steps - late
        score -= PLAY.cross_w * min(3.0, max(0.6, 0.6 / max(hp, 0.05))) * inlaser
    if zone and not ss:
        inzone /= tail
        score += PLAY.stay_w * inzone
    if dw and cost:                                   # 光是火牆就會燒死的方向不要選（碰一次約 7%）
        score -= 25 / bossw * np.clip((burnw * FIRE_HP - hp + 0.14) / 0.14, 0, 1)
    INFO.update(pinch=pinch, bjam=bjam, bweak=bweak, bhits=hits, whit=whit, jam_at=jam_at, jam_bumps=jam_bumps, jams=jams, inlaser=inlaser, wedge=wedge, reveff=reveff, kills=kills, eff=eff, burn=burn, score=score, met=met)
    s = np.mean([np.roll(score - direct, k) for k in range(-PLAY.spread, PLAY.spread + 1)], axis=0)
    s += np.mean([np.roll(direct, k) for k in range(-PLAY.jam_spread, PLAY.jam_spread + 1)], axis=0)
    i = int(np.argmax(s))
    how = f"撞隊友 {int(met[i].sum())} 顆、小怪 {int((seen[i] & ~big).sum())}/{int((~big).sum())} 隻" if n else f"撞隊友 {int(met[i].sum())} 顆"
    how += f"、優先怪 {int((seen[i] & isrev).sum())}/{len(rev)}" if rev else ""
    how += f"、王 {int(hits[i])} 次" if big.any() else ""
    how += f"、弱點 {int(whit[i])} 次" if weak else ""
    how += f"、王剩 {INFO['boss_hp']:.0%} 先收掉" if bossw > 1 else ""
    how += f"、待在指定區 {inzone[i]:.0%}" if zone and not ss else ""
    how += f"、停在雷射上 {inlaser[i]:.0%}" if laser else ""
    how += f"、共打小怪 {int(total[i])} 下" if total[i] else ""
    how += f"、卡縫 {int(jams[i])} 組" if PLAY.jam else ""
    how += ("、卡王的縫打弱點" if bweak[i] else "、卡王的縫") + f"（夾著打 {int(pinch[i])} 下）" if bjam[i] else ""
    how += "、剩一隻優先連打" if alone else ""
    how += f"、傷害壁 {int(burn[i])} 次" if dw and any(v.any() for v in dw.values()) else ""
    how += f"、愛心 {int(got[i].sum())}/{len(heart)}" if heart else ""
    return tuple(dirs[i]), f"{how}（{s[i]:.1f} 分，HP {hp:.0%}）"


INFO = {}


def damage_walls(img):
    """四面牆各分 14 段，發亮的段就是傷害壁。回傳 {邊: 14 個 True/False}。"""
    f = img.astype(int)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    m = PLAY.wall(b, g, r)
    if m is None:
        return {}

    balls = [p[:2] for p in bot.locate_by_order(img).values()]

    def cut(a, ax, at, start, size):
        """at = 牆的座標；start、size = 這面牆的起點和長度。隊友貼著牆會擋住火，那幾段不能當成沒有火。"""
        v = np.array([x.mean() > 0.6 for x in np.array_split(a.mean(ax), 14)])
        mid = start + (np.arange(14) + 0.5) * size / 14
        hid = np.zeros(14, bool)
        for p in balls:
            if abs(p[1 - ax] - at) < 110:
                hid |= abs(mid - p[ax]) < 85
        see = ~hid
        if v.sum() >= 8 or (see.sum() >= 3 and v[see].mean() >= 0.75):
            return np.ones(14, bool)                   # 看得到的幾乎都著火：整面都是
        for i in np.where(hid & ~v)[0]:                # 只有一段著火：被擋住的照最近一段看得到的算
            if see.any():
                k = np.where(see)[0]
                v[i] = v[k[np.abs(k - i).argmin()]]
        return v

    return {"上": cut(m[165:205], 0, 185, 0, 900), "下": cut(m[1125:1160], 0, 1142, 0, 900),
            "左": cut(m[180:1150, 5:35], 1, 20, 180, 970), "右": cut(m[180:1150, 865:895], 1, 880, 180, 970)}


def ss_aim(img, me, targets, pierce):
    return route(img, me, targets, pierce, ss=True)


def aim(img, me, targets, balls):
    """和 bot.aim 一樣回傳 (射手, 目標, 方向, balls)。"""
    p = PLAY.fixed(*now(img), bot.active_slot(img) or 0)
    if p:
        v = np.array(p, float) - np.array(me[:2], float)
        d, how = tuple(v / np.linalg.norm(v)), f"攻略固定角度，瞄準 {p}"
    else:
        d, how = route(img, me, targets, bot.SHOOTER_TYPE == "貫通")
    bot.LAST_AIM = f"歷戰：{how}"
    try:                                               # 每發的方向，事後對照錄影用
        with open(os.path.join(HERE, "log", "shots.csv"), "a", encoding="utf-8") as o:
            o.write(f"{time.time():.2f},{now(img)[0]},{now(img)[1]},{bot.active_slot(img)},{me[0]:.0f},{me[1]:.0f},{d[0]:.4f},{d[1]:.4f}\n")
    except (OSError, TypeError):
        pass
    return me, (targets[0] if targets and d else None), d, balls


def open_ss(slot):
    """點頭像開 SS，看到 GO! 才算成功。只點一下：再點一次會變成取消。"""
    adbctl.tap(int(82 + 169 * slot), 1350)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        time.sleep(0.15)
        img = adbctl.screenshot()
        if ss_on(img, slot):
            STATE["used"] += 1
            return True
    cv2.imwrite(os.path.join(HERE, "log", f"stop_{time.strftime('%H%M%S')}_ss{slot + 1}.png"), img)
    return not ss_ready(img, slot)                     # OK 不見了也算開了
