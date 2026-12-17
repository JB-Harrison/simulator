"""怪物彈珠：自動彈向隊友。

用法：停在關卡畫面後執行 `python bot.py`，打完這一關（看不到隊伍欄）就會停止。
隊伍設定在 PARTY：每一格對應 tpl/ 裡的彈珠模板名稱。
"""
import math
import os
import sys
import threading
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
PARTY = [None] * 4                             # 這場每一格的角色代號；認不出來就是 None，絕不沿用別隊的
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
    """回傳 {格子編號 1~4: (x, y, 分數)}。標記固定跟著角色：隊伍欄第 k 格永遠是「k」，
    不會隨回合改變，所以這回合的射手是 order[slot + 1]，不是 order[1]。"""
    y0, y1 = BOARD
    m = cv2.resize(red_mask(img[y0:y1]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # 縮小一半比對，快 4 倍
    out = {}
    for i, t in ORDER_TPL_HALF.items():
        res = cv2.matchTemplate(m, t, cv2.TM_CCOEFF_NORMED)
        _, sc, _, loc = cv2.minMaxLoc(res)
        if sc >= th:
            h, w = t.shape[:2]
            out[i] = (2 * loc[0] + w, 2 * loc[1] + h + y0 + ORDER_DY, round(float(sc), 2))
    # 字形很像（2nd／3rd）：某顆被擋住時，它的模板會誤認到別顆的標記上。同一個位置只留分數高的
    for i in sorted(out, key=lambda k: out[k][2]):
        if any(j != i and _near(out[i], out[j], 30) for j in out):
            del out[i]
    _by_look(img, out)
    return out


LOOK = {}                # 每一格彈珠的樣子（標記看得清楚時存下來）


def _by_look(img, out):
    """貼著上面的彈珠，標記會被王的血條整個蓋住：用之前存的樣子在最上面那一條找，找到就補進 out。"""
    for k, (x, y, s) in out.items():
        if s > 0.8 and 42 <= x < 858 and 260 < y < 1130:
            LOOK[k] = cv2.resize(img[y - 30:y + 42, x - 42:x + 42], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    miss = [k for k in (1, 2, 3, 4) if k not in out]
    if not miss:
        return
    board = cv2.resize(img[160:1190], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for k in miss:
        # 自己沒存過樣子（剛開場就被小怪血條蓋住標記），借同一隻角色另一顆的
        t = LOOK[k] if k in LOOK else next((LOOK[j] for j in LOOK if PARTY[j - 1] and PARTY[j - 1] == PARTY[k - 1]), None)
        if t is None:
            continue
        r = cv2.matchTemplate(board, t, cv2.TM_CCOEFF_NORMED)
        for q in out.values():                         # 已經找到的那幾顆不算
            cx, cy = int((q[0] - 42) / 2), int((q[1] - 30 - 160) / 2)
            r[max(0, cy - 35):max(0, cy + 35), max(0, cx - 35):max(0, cx + 35)] = -1
        _, v, _, (x, y) = cv2.minMaxLoc(r)
        if v > (LOOK_TH if y < 40 else LOOK_TH_MID):
            out[k] = (2 * x + 42, 2 * y + 190, round(float(v), 2))


LOOK_TH = 0.55           # 實測：認對 0.82 以上、認錯 0.45
LOOK_TH_MID = 0.75       # 場地中間：278 次認對 5% 分位 0.86，塗掉那顆時最高只有 0.66


def _recall(mask, k, pos, r=12):
    """標記 k 的紅字有多少比例出現在 pos 這顆彈珠的標記位置上（0~1）。"""
    t = (ORDER_TPL_HALF[k] > 100).astype(np.float32)
    h, w = t.shape
    x, y = int((pos[0] - w) / 2), int((pos[1] - BOARD[0] - ORDER_DY - h) / 2)
    roi = mask[max(0, y - r):y + h + r, max(0, x - r):x + w + r]
    if roi.shape[0] < h or roi.shape[1] < w:
        return 0.0
    return float(cv2.matchTemplate((roi > 100).astype(np.float32), t, cv2.TM_CCORR).max() / t.sum())


def _recall_base():
    """兩個標記「沒有」重疊時，k 也會湊巧蓋到 j 多少（當基準）。"""
    base = {}
    for j, t in ORDER_TPL_HALF.items():
        pad = cv2.copyMakeBorder(t, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)
        h, w = t.shape
        pos = (2 * 40 + w, 2 * 40 + h + BOARD[0] + ORDER_DY)
        for k in ORDER_TPL_HALF:
            if k != j:
                base[k, j] = _recall(pad, k, pos)
    return base


RECALL_BASE = _recall_base()


def stacked_on(img, k, order):
    """標記 k 不見了：是不是整顆疊在另一顆彈珠後面（兩個標記的字疊在一起）。是的話回傳那個位置。"""
    y0, y1 = BOARD
    m = cv2.resize(red_mask(img[y0:y1]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    best = max(((_recall(m, k, p) - RECALL_BASE[k, j], p[:2]) for j, p in order.items() if j != k), default=(0, None))
    return best[1] if best[0] > STACK_MARGIN else None


STACK_MARGIN = 0.05


class Tracker:
    """記住每顆彈珠停下來的位置。彈珠停著不會自己動（錄影實測差 0 像素），
    所以標記被敵人蓋住時，就用最後一次看到它停著的位置。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.seen, self.rest = {}, {}

    def observe(self, order, now=None):
        now = now or time.time()
        for k, p in order.items():
            if p[2] < 0.6:
                continue
            q = self.seen.get(k)
            if q and _near(q[1], p, 8) and now - q[0] < 3:
                self.rest[k] = (now, p[:2])          # 連續兩次在同一個地方＝停著
            elif k in self.rest and not _near(self.rest[k][1], p, 25):
                del self.rest[k]                     # 看到它動了，舊位置作廢
            self.seen[k] = (now, p)

    def get(self, k, since=0):
        """since 之後還看到它停著的位置；沒有就回傳 None。"""
        r = self.rest.get(k)
        return r[1] if r and r[0] >= since else None


TRACK = Tracker()
SHOT_AT = 0.0            # 上一發放開的時間：這之後才看到的位置最可靠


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
        dy = CHARS[name].get("ball_dy", 0)
        found[name] = [(x + w // 2, y + h // 2 + y0 + dy, s)
                       for (x, y), s in peaks(res, PARTY.count(name))]
    return found


def locate_half(img, name, others):
    """標記被蓋住時（例如停在最上面、被王的血條擋住）：只用彈珠的下半張圖找，避開已經認出來的彈珠。"""
    tpl = TPL.get(name)
    if tpl is None:
        return None
    h, w = tpl.shape[:2]
    top = h * 45 // 100
    res = cv2.matchTemplate(img[BOARD[0]:BOARD[1]], tpl[top:], cv2.TM_CCOEFF_NORMED)
    for _ in range(6):
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < 0.5:
            return None
        p = (x + w // 2, y + BOARD[0] - top + h // 2 + CHARS[name].get("ball_dy", 0))
        if not any(_near(p, o, 70) for o in others):
            return p
        res[max(0, y - 50):y + 50, max(0, x - 50):x + 50] = -1
    return None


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


SLOT_DATA = [{}, {}, {}, {}]   # 還沒登記的角色，這一場先把學到的（要不要集氣、滿格時間）記在格子上
PENDING = {}                   # 認不出來的頭像，連續兩回合都一樣才登記


def new_battle():
    """換一場：隊伍重新認，上一隊的資料不能帶過來。"""
    PARTY[:] = [None] * 4
    for d in SLOT_DATA:
        d.clear()
    PENDING.clear()


def who(slot):
    """這一格角色的資料：登記過就是角色庫那一筆，還沒登記就用這一場的暫存。"""
    return CHARS.get(PARTY[slot]) or SLOT_DATA[slot]


def update_party(img, slot):
    """更新每一格是誰。認不出來的頭像連續兩回合都一樣，就自動登記成新角色（名字之後再補）。"""
    party = detect_party(img)
    for i, name in enumerate(party):
        if name:
            PARTY[i] = name
            PENDING.pop(i, None)
            continue
        if PARTY[i] or i == slot:              # 這場認出來過（只是被特效蓋住），或正凸起來：不登記
            continue
        x0 = SLOT_X0[i]
        roi = img[1270:1425, x0 + 15:x0 + 180]
        old = PENDING.get(i)
        if old is None or cv2.matchTemplate(roi, old, cv2.TM_CCOEFF_NORMED).max() < 0.8:
            PENDING[i] = img[1300:1400, x0 + 60:x0 + 160].copy()
            continue
        new = next((k for k, t in PORTRAIT.items()
                    if cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED).max() >= 0.6), None)   # 同隊有兩隻一樣的
        if new is None:
            new = f"c{max(int(k[1:]) for k in CHARS) + 1}"
            path = f"chars/{new}_portrait.png"
            cv2.imwrite(os.path.join(HERE, path), old)
            CHARS[new] = {"name": f"未命名{new[1:]}", "portrait": path, "type": SLOT_TYPES[i], **SLOT_DATA[i]}
            PORTRAIT[new] = old
            save_chars()
            print(f"    登記新角色 {new}（第 {i + 1} 格）", flush=True)
        PARTY[i] = new
        PENDING.pop(i, None)
    return party


def plan(img, slot):
    """貫通型會直接穿過敵人，所以敵人擋不住它：不考慮敵人，直接朝隊友打。"""
    global ENEMIES, SHOOTER_TYPE
    party = update_party(img, slot)
    SHOOTER_TYPE = SLOT_TYPES[slot] if SLOT_TYPES[slot] != "?" else \
        char_type(PARTY[slot])
    ENEMIES = [] if SHOOTER_TYPE == "貫通" else detect_obstacles(img)
    return _plan(img, slot)


def _near(a, b, r):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 < r * r


def shooter_pos(img, slot):
    """這一格彈珠上的標記位置；被擋住看不到時回傳 None。"""
    p = locate_by_order(img).get(slot + 1)
    return p[:2] if p else None


def _plan(img, slot):
    """決定射擊方向，回傳 (shooter, target, (ux, uy), balls)。PARTY 由 plan() 先更新好。"""
    global LAST_AIM
    LAST_AIM = "找不到射手"
    order = locate_by_order(img)
    # 四個標記都找到了，就不用再跑比較慢的彈珠模板
    balls = {} if len(order) >= 4 else locate_balls(img)
    # 模板找到、但附近沒有標記的彈珠（標記被王或特效擋住的那幾顆）
    extra = [(n, b) for n, bs in balls.items() for b in bs
             if not any(_near(p, b, 70) for p in order.values())]
    balls = {**balls, "order": list(order.values())}

    HIDDEN.clear()
    TRACK.observe(order)
    free = [(n, b) for n, b in extra]
    for k in [slot + 1] + [k for k in (1, 2, 3, 4) if k != slot + 1]:
        if k in order:
            continue
        name = PARTY[k - 1]
        taken = list(order.values()) + [v[0] for v in HIDDEN.values()]
        mem = TRACK.get(k, SHOT_AT)
        mine = [b for n, b in free if n == name and not any(_near(b, o, 70) for o in taken)]
        if mem:
            pos, how = mem, "記憶"
        elif mine:
            # 同角色有兩顆都沒標記：射手用金色光圈判斷
            pos = max(mine, key=lambda b: gold_ring(img, b[0], b[1])) if k == slot + 1 else mine[0]
            how = "外觀"
        else:
            pos, how = stacked_on(img, k, order), "疊在別顆後面"
            if pos is None:
                pos, how = locate_half(img, name, taken), "半張外觀"
            if pos is None and k == slot + 1:
                pos, how = TRACK.get(k), "舊記憶"     # 只有射手才用：總比亂射好
        if pos is not None:
            HIDDEN[k] = (pos[:2], how)
    balls["hidden"] = [(*p, 0) for p, _ in HIDDEN.values()]

    me = order.get(slot + 1) or (HIDDEN.get(slot + 1) or (None,))[0]
    if me is None:
        return None, None, None, balls
    targets = [v for k, v in order.items() if k != slot + 1]
    targets += [v[0] for k, v in HIDDEN.items() if k != slot + 1]
    if STAGE_AIM:                                  # 有特殊機制的關卡用自己的瞄準（stages/），沒有就用共通打法
        return STAGE_AIM(img, me, targets, balls)
    return aim([me], targets, balls)


STAGE_AIM = None       # 特殊關卡的瞄準函式，由 auto.py 依關卡設定；None＝共通打法
ENEMIES = []           # 這一回合偵測到的敵人 (x, y, r)，由 plan() 更新
ENEMY_R = 55
LAST_AIM = ""
HIDDEN = {}            # 這一回合標記被擋住、改用其他方法找到的彈珠 {編號: (位置, 方法)}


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


_digit_cache = [None, []]


def digit_parts(img):
    """盤面上所有像倒數數字的色塊：[(中心, 高, 黑邊比例, 顏色)]。同一張畫面只算一次。"""
    if _digit_cache[0] is img:
        return _digit_cache[1]
    top = 180
    hsv = cv2.cvtColor(img[top:1130], cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < 70).astype(np.uint8)
    kernel, out = np.ones((7, 7), np.uint8), []
    masks = (("青", cv2.inRange(hsv, (86, 171, 171), (98, 255, 255))),
             ("紅", cv2.inRange(hsv, (0, 171, 100), (4, 255, 255)) | cv2.inRange(hsv, (174, 171, 100), (180, 255, 255))),
             ("黃", cv2.inRange(hsv, (24, 151, 191), (32, 255, 255))))
    for color, m in masks:
        _, lab, st, _ = cv2.connectedComponentsWithStats(m)
        x, y, w, h, a = st.T
        ok = (h >= 14) & (h <= 62) & (w >= 8) & (w <= 40) & (y + top > 190) & (y + top < 1120) & (a > 0.25 * w * h)
        ok[0] = False
        for i in np.where(ok)[0]:
            x, y, w, h = (int(q) for q in st[i][:4])
            ya, xa = max(0, y - 5), max(0, x - 5)
            comp = (lab[ya:y + h + 5, xa:x + w + 5] == i).astype(np.uint8)
            ring = cv2.dilate(comp, kernel) - comp
            edge = float(dark[ya:y + h + 5, xa:x + w + 5][ring > 0].mean())
            if edge > 0.3:
                out.append(((x + w // 2, y + h // 2 + top), h, edge, color))
    _digit_cache[:] = [img, out]
    return out


def detect_digits(img, edge=0.52, min_h=26):
    """敵人身上的攻擊倒數數字（青／紅／黃字、外面一圈黑邊），回傳中心點。"""
    return [c for c, h, e, _ in digit_parts(img) if h >= min_h and e > edge]


BOSS_TPL = cv2.imread(os.path.join(HERE, "tpl", "boss_text.png"))


def boss_bar(img):
    """畫面右上角有沒有「BOSS」字樣（王的血條）。"""
    return cv2.matchTemplate(img[110:190, 740:895], BOSS_TPL, cv2.TM_CCOEFF_NORMED).max() > 0.7


def detect_obstacles(img):
    """小怪（腳下血條）＋ 王。王的血條在畫面最上方，改用牠身上的倒數數字群定位。"""
    small = detect_enemies(img)
    allies = [p for p in locate_by_order(img).values()]
    left = [d for d in detect_digits(img)
            if not any(_near(d, e, 115) for e in small) and not any(_near(d, p, 80) for p in allies)]
    groups = []
    for d in left:                                   # 相距 270 像素內的數字算同一隻
        hit = [g for g in groups if any(_near(d, q, 270) for q in g)]
        groups = [g for g in groups if g not in hit] + [sum(hit, []) + [d]]
    boss = boss_bar(img)
    for k, g in enumerate(sorted(groups, key=len, reverse=True)):
        x, y = np.mean(g, axis=0)
        wide = max(np.ptp(g, axis=0)) > 100          # 小怪的兩個數字相距約 85，王的散得更開
        small.append((float(x), float(y), BOSS_R if wide or (boss and k == 0) else ENEMY_R))
    return small


BOSS_R = 120


def simulate_all(start, dirs, others, enemies=()):
    """一次模擬所有方向（numpy）。回傳每個方向的
    (撞到幾顆, 碰到敵人之前就撞到幾顆, 第一次撞到的距離, 第一顆的索引, 是否直接撞到)。"""
    n = len(dirs)
    x0, y0, x1, y1 = BOUNDS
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
    # 射手貼著敵人時已經在範圍內：把範圍縮到剛好碰不到，這樣只有往敵人那邊射才算被擋，往外射不算
    er = np.array([min(BALL_R + e[2], max(1.0, math.hypot(e[0] - x[0], e[1] - y[0]) - 4)) for e in enemies],
                  float).reshape(1, -1)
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
    sure = (hit_at < first_enemy[:, None]).sum(axis=1) if m else np.zeros(n, int)
    first = np.where(np.isfinite(first), first, PATH_LEN)
    return hits, sure, first, first_i, direct


DIRS = np.array([(math.cos(math.radians(d)), math.sin(math.radians(d))) for d in range(360)])
SPREAD = 2          # 實際方向可能差幾度：左右這個範圍內都撞得到才算穩


def worst_near(v):
    """每個方向取左右 ±SPREAD 度內最差的值。"""
    return np.min([np.roll(v, k) for k in range(-SPREAD, SPREAD + 1)], axis=0)


def aim(shooters, targets, balls):
    """規則：
    1. 有「直接撞得到隊友、中間沒有敵人擋住」的方向 → 只從這些方向挑（不靠牆壁反彈）。
    2. 都被敵人擋住 → 才用牆壁反彈。
    每個方向都連左右 ±2 度一起模擬，取最差的結果，避免差一點點就擦身而過。
    先比「碰到敵人之前」就撞到幾顆（碰到敵人後反射型會彈開、路線不準），再比整條路線。"""
    global LAST_AIM
    me = shooters[0]
    if not targets:
        return me, None, None, balls
    hits, sure, first, fidx, direct = simulate_all(me, DIRS, targets, ENEMIES)
    safe_hits, safe_sure = worst_near(hits), worst_near(sure)
    safe_direct = worst_near(direct.astype(int)) > 0
    key = safe_sure * 1e7 + safe_hits * 1e5 + hits * 1e4 - first
    if safe_direct.any():
        pool, how = safe_direct, "直接撞"
    elif direct.any():
        pool, how = direct, "直接撞（角度很窄）"
    else:
        pool, how = np.ones(len(DIRS), bool), "被敵人擋住，用反彈"
    i = int(np.argmax(np.where(pool, key, -np.inf)))
    LAST_AIM = f"{how}（撞 {hits[i]} 顆，差 2 度也有 {safe_hits[i]} 顆，碰敵人前 {sure[i]} 顆）"
    return me, (targets[int(fidx[i])] if hits[i] else None), tuple(DIRS[i]), balls


BOUNDS = (42, 200, 858, 1130)   # 彈珠「中心」走得到的範圍：左、上、右、下（2026-12-16 錄影逐格實測）
BALL_R = 48                     # 彈珠半徑
HIT_DIST = 2 * BALL_R           # 中心距離小於這個就算撞到
PATH_LEN = 2600                 # 模擬的移動距離（大約一發會走的長度）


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


NOT_CHARGE = {}            # 每一格連續幾次沒出現集氣條；2 次以上才當作不是集氣型（換隊伍要清掉）
# 集氣曲線（2026-12-15 的 44 次紀錄）：比例 = (經過時間 / CHARGE_T) ** CHARGE_P，越後面漲越快
CHARGE_T, CHARGE_P = 0.50, 3.3
EARLY = 0.015              # 寧可早一點：太早還有約九成力道，太晚直接歸零（81 次太晚，遠多於太早）
LAG_LIMIT = 0.7            # 放開後超過這麼久才讀到兩張畫面：卡頓
GAUGE_LATE = 0.25          # 放開後停在這以下才是太晚歸零；0.25～0.9 是太早（早 0.1 秒放就只有約 50%）
RELEASE_LEAD = -0.04       # 滿格會停約 0.1 秒才歸零，瞄準中間（負數＝滿格之後；常常太晚就調大，不滿就調小）


def predict_full(run):
    """run: [(時間, 比例)]，用集氣曲線推算滿格的時間；樣本不夠（都太低）回傳 None。"""
    pts = [(t, f) for t, f in run if f > 0.05][-3:]
    if not pts:
        return None
    # 畫面只會晚到、不會早到：傳輸頓一下的那張會把滿格時間推晚，所以採信最早的推算
    return float(min(t + CHARGE_T * (1 - f ** (1 / CHARGE_P)) for t, f in pts))


STRIP_Y0, STRIP_ROWS = 100, 60          # 集氣時只串流畫面最上方這一條（約 0.12 秒一張）
FRAME_AGE = 0.08                        # 收到時這張畫面大約已經是 0.08 秒前的
TOUCH_LAT = 0.02                        # 送出放開指令到遊戲收到的延遲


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


def _arrow_colors(before, img, pos, direction):
    """射手前方一小塊裡，拖曳後才出現的紅色、藍色比例；超出畫面太多回傳 None。"""
    ux, uy = direction
    pts = [(int(pos[0] + ux * r - uy * w), int(pos[1] + uy * r + ux * w))
           for r in range(72, 135, 3) for w in range(-27, 28, 3)]
    n = len(pts)
    pts = [(x, y) for x, y in pts if 0 <= x < 900 and 150 < y < 1175]
    if len(pts) < 0.4 * n:
        return None
    xs, ys = np.array(pts).T
    new, old = img[ys, xs].astype(int), before[ys, xs].astype(int)
    b, g, r = new.T
    moved = np.abs(new - old).sum(axis=1) > 90
    return (float((moved & (r > 190) & (r > b + 110) & (r > g + 60)).mean()),
            float((moved & (b > 130) & (b > r + 60)).mean()))


def arrow_type(before, img, pos, direction):
    """拖曳時射手前方的箭頭：紅色＝反射、藍色＝貫通。
    要比左右兩側（±90 度）明顯多才算，免得把射手身上的光圈當成箭頭；看不清楚回傳 None。"""
    c = _arrow_colors(before, img, pos, direction)
    if c is None:
        return None
    ux, uy = direction
    sides = [s for s in (_arrow_colors(before, img, pos, (-uy, ux)),
                         _arrow_colors(before, img, pos, (uy, -ux))) if s]
    red, blue = (c[i] - max([s[i] for s in sides], default=0) for i in (0, 1))
    if max(red, blue) < 0.12 or max(red, blue) < 2 * min(red, blue):
        return None
    return "反射" if red > blue else "貫通"


def learn_type(slot, before, pos, direction):
    """類型還不知道的角色：拖曳中截一張看箭頭顏色，記進角色庫。"""
    name = PARTY[slot]
    t = None
    for _ in range(4):                          # 箭頭要過一下才畫出來，沒看到就再截
        time.sleep(0.15)
        img = adbctl._screenshot_direct()
        t = arrow_type(before, img, pos, direction)
        if t:
            break
    cv2.imwrite(os.path.join(LOG, f"arrow_{name}_{t or 'unknown'}.png"), img)
    if t:
        SLOT_TYPES[slot] = t
    if t and name in CHARS:
        CHARS[name]["type"] = t
        json.dump(CHARS, open(os.path.join(HERE, "chars", "characters.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"    看箭頭顏色：{CHARS[name]['name']} 是{t}", flush=True)


def save_chars():
    json.dump(CHARS, open(os.path.join(HERE, "chars", "characters.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def known_not_charge(slot):
    """這一格確定不用集氣（拖完就能放）：先看角色庫，認不出角色才看這場的紀錄。"""
    if slot is None:
        return False
    if "charge" in who(slot):
        return not who(slot)["charge"]
    return NOT_CHARGE.get(slot, 0) >= 2


def known_charge(slot):
    """這一格確定要集氣（角色庫記過）。"""
    return slot is not None and bool(who(slot).get("charge"))


def remember_charge(slot, charging):
    """把「要不要集氣」記在角色身上，換隊伍也不用重新試。看過一次集氣條就確定要；連續 3 次沒有才算不用。"""
    ch = who(slot)
    if ch.get("charge"):
        return
    ch["charge_miss"] = 0 if charging else ch.get("charge_miss", 0) + 1
    if charging or ch["charge_miss"] >= 3:
        ch["charge"] = bool(charging)
        ch.pop("charge_miss")
        save_chars()
        print(f"    記住：{ch.get('name', f'第 {slot + 1} 格')} {'要集氣' if charging else '不用集氣'}", flush=True)


def fit_gauge(samples):
    """samples: [(拖好之後幾秒, 比例)]，橫跨好幾輪。每個角色的節奏不同：找出最符合的
    起點 s、上升時間 T、滿格停留 H（一輪 = T+H）。回傳 (第一次滿格停留的中間點, 一輪幾秒, 誤差)。"""
    t = np.array([a for a, _ in samples]); f = np.array([b for _, b in samples])
    best = (9.0, None)
    for s in np.arange(-0.16, 0.30, 0.02):
        for T in np.arange(0.24, 0.80, 0.02):
            for H in (0.06, 0.10, 0.14, 0.18):
                u = np.mod(t[:, None] - s - np.array([0.0, 0.03, 0.06])[None], T + H)   # 畫面可能晚到一點
                e = np.abs(np.minimum(1, (u / T) ** CHARGE_P) - f[:, None]).min(axis=1)
                err = np.minimum(e, 0.5).mean()
                if err < best[0]:
                    best = (err, (s + T + H / 2, T + H))
    return best[1][0] + 0.02, best[1][1], best[0]       # +0.02：實測滿格停留約 0.36~0.50 秒，量出來的偏早一點


LEARN_TIME = 2.0        # 第一次遇到的集氣角色：先看這麼久（約 3 輪），量出自己的節奏再放


def adjust_charge(slot, f):
    """依照實際集到的比例修正這個角色的放開時間；連續 3 次沒中就重新量。"""
    ch = who(slot)
    if "full_at" not in ch or f is None:
        return
    if f >= GAUGE_FULL:
        ch["full_miss"] = 0
        ch["full_ok"] = ch["full_at"]                  # 記住成功過的時間
    else:
        ch["full_miss"] = ch.get("full_miss", 0) + 1
        ch["full_at"] = round(ch["full_at"] + (-0.04 if f < GAUGE_LATE else min(0.07, 0.5 * (1 - f ** (1 / CHARGE_P)) + 0.03)), 3)
        ok = ch.get("full_ok")
        if ok is not None:                             # 成功過的角色：只在附近微調，不會越學越歪
            ch["full_at"] = round(min(ok + 0.05, max(ok - 0.05, ch["full_at"])), 3)
            if ch["full_miss"] >= 3:
                ch.update(full_at=ok, full_miss=0)
        elif ch["full_miss"] >= 3:
            ch.pop("full_at"); ch.pop("full_miss")
    save_chars()


def shoot(direction, tag="shot", slot=None, before=None, pos=None):
    """按下 → 拖到瞄準位置 → 上方出現集氣條就一直看著它，算出「下一刻會到 100%」就放開；
    沒有集氣條就直接放開。"""
    global SHOT_AT
    ux, uy = direction
    cx, cy = 450, 620   # 從畫面中間拖，往反方向拉
    adbctl.touch_down(cx, cy)
    for k in (0.35, 0.7, 1.0):
        time.sleep(0.025)
        adbctl.touch_move(cx - ux * DRAG * k, cy - uy * DRAG * k)
    t0 = time.time()                            # 集氣從拖好就開始算，看箭頭花的時間也要算進去
    looked = before is not None and pos is not None and slot is not None and SHOOTER_TYPE == "?"
    if looked:
        learn_type(slot, before, pos, direction)
    if known_not_charge(slot):
        time.sleep(0.03)                             # 這一格已經確認不是集氣型：拖完直接放開
        adbctl.touch_up()
        SHOT_AT = time.time()
        return False
    adbctl.pause_stream()                       # 集氣時先停掉背景全畫面截圖，集氣條讀得更快
    stream = GaugeStream()
    charging, samples, run, reason, missing = False, [], [], "超時", 0
    after, full_seen, full_last = [], 0, False
    up_at = None
    late_skips = 0
    full_at = who(slot).get("full_at") if known_charge(slot) else None
    timed = full_at is not None and not looked         # 看過箭頭就錯過第一輪了，改成看畫面量
    learning = slot is not None and not timed          # 還沒量過這個角色：多看幾輪
    if timed:
        time.sleep(max(0.0, t0 + full_at - EARLY - TOUCH_LAT - time.time()))
        adbctl.touch_up()
        up_at = time.time()
        charging, reason = True, f"照這個角色的時間放開（{time.time() - t0 + TOUCH_LAT:.2f} 秒）"
    try:
        while not timed and time.time() - t0 < HOLD_MAX:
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
            if run and f < run[-1][1] - 0.15:
                run = []                             # 歸零重來，重新記這一輪
            run.append((t, f))
            if learning:
                if time.time() - t0 < LEARN_TIME:
                    continue
                learning = False
                mid, period, err = fit_gauge([(s[0], s[1]) for s in samples])
                if err < 0.12:
                    who(slot).update(full_at=round(mid, 3), full_miss=0)
                    go = t0 + mid - TOUCH_LAT
                    while go < time.time() + 0.02:
                        go += period
                    time.sleep(go - time.time())
                    reason = f"量到這個角色 {mid:.2f} 秒滿格、一輪 {period:.2f} 秒（誤差 {err:.2f}）"
                    break
                print(f"    集氣節奏量不準（誤差 {err:.2f}），改用看畫面預測", flush=True)
                continue
            if f >= GAUGE_FULL:
                # 滿格只停約 0.1 秒就歸零重來（一輪約 0.6 秒）。看到滿格才放通常已經太晚，等下一輪再預測。
                full_seen += 0 if full_last else 1
                full_last = True
                if full_seen >= 4:                   # 一直抓不到上升段才直接放
                    reason = f"看到 {f:.2f}"
                    break
                continue
            full_last = False
            t_full = predict_full(run)
            if t_full is not None:
                wait = t_full - RELEASE_LEAD - TOUCH_LAT - time.time()
                if wait < -0.03 and late_skips < 3:  # 畫面頓到，已經來不及：等歸零後的下一輪
                    late_skips += 1
                    continue
                if wait < 0.2:                       # 下一張畫面（可能頓一下）來之前就會滿：算好時間放開
                    time.sleep(max(0.0, wait))
                    reason = f"預測滿格（最後看到 {f:.2f}，誤差 {(time.time() + TOUCH_LAT - t_full) * 1000:+.0f} 毫秒）"
                    break
    finally:
        if not timed:
            adbctl.touch_up()
            up_at = time.time()
        if charging:                                 # 放開後集氣條會停在最後的位置：再看幾張，確認實際集到多少
            # 等放開那段時間沒有讀，管線裡會積著舊畫面：丟掉，只採用放開 0.2 秒之後才收到的
            for k in range(25):
                t, img = stream.read()
                if img is None:
                    break
                if time.time() - up_at < 0.2 + FRAME_AGE:
                    continue
                if len(after) >= 2:
                    break
                after.append((round(t - t0, 2), round(gauge_fill(img), 2) if gauge_present(img) else None))
        stream.close()
        adbctl.resume_stream()
    SHOT_AT = time.time()
    if slot is not None:
        if not timed:
            NOT_CHARGE[slot] = 0 if charging else NOT_CHARGE.get(slot, 0) + 1
            remember_charge(slot, charging)
    if charging:
        print(f"    集氣：{reason}，按了 {time.time() - t0:.2f} 秒，過程 {samples}，放開後 {after}", flush=True)
        end = next((f for _, f in reversed(after) if f is not None), None)        # 放開後集氣條會停住，最後的值就是實際集到的
        result = "看不清楚" if end is None else "成功 100%" if end >= GAUGE_FULL else \
            "太晚（已歸零重來）" if end < GAUGE_LATE else f"太早（{end:.0%}）"
        print(f"    集氣結果：{result}", flush=True)
        # 正常時放開後 0.35～0.65 秒就讀到兩張；更久代表電腦或模擬器卡頓，這次的誤差不能拿來學
        lag = len(after) < 2 or t0 + after[-1][0] - up_at > LAG_LIMIT
        if lag:
            print("    電腦或模擬器卡頓，這次不調整集氣時間", flush=True)
        elif slot is not None:
            adjust_charge(slot, end)
    return charging


def save_debug(img, n, slot, shooter, target, balls):
    threading.Thread(target=cv2.imwrite, args=(os.path.join(LOG, f"raw{n:03d}.png"), img.copy())).start()   # 沒有標註的原圖
    dbg = img.copy()
    for name, bs in balls.items():
        for x, y, s in bs:
            cv2.circle(dbg, (x, y), 60, (0, 255, 0), 3)
            cv2.putText(dbg, f"{name} {s:.2f}", (x - 60, y - 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    for x, y, r in ENEMIES:
        cv2.circle(dbg, (int(x), int(y)), int(r), (0, 0, 255), 3)
    if shooter and target:
        cv2.arrowedLine(dbg, shooter[:2], target[:2], (0, 0, 255), 5)
    cv2.putText(dbg, f"turn {n} slot {slot + 1}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    threading.Thread(target=cv2.imwrite, args=(os.path.join(LOG, f"turn{n:03d}.png"), dbg)).start()   # 不要擋住出手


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
