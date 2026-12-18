"""怪物彈珠：霸者之塔‧序 自動連打。

流程：首頁 → 冒險 → 霸者之塔 → 序 → 最下面有 NEW 的那層 → 單人 → 好友幫手 → 出擊
戰鬥中每回合彈向隊友；過關後點過結算，再進下一層。
遇到不認得的畫面（體力不足、續關、各種彈窗）就停下來並截圖，絕不按續關或用寶珠。

用法：python auto.py [tower|training|bonus] [最多打幾場]
"""
import os
import sys
import time

import cv2
import numpy as np

import adbctl
import control
import bot
import team
from stages import mikai_9, mikai_10, ruins

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(HERE, "log")


def T(name):
    return cv2.imread(os.path.join(HERE, "tpl", name + ".png"))


TPL = {n: T(n) for n in [
    "ok_clear", "ok_reward", "btn_adventure", "btn_tower", "btn_tower_jo",
    "btn_detail", "badge_new", "btn_solo", "hdr_helper", "btn_sortie", "connecting", "loading", "loading2",
    "dlg_miracle", "dlg_giveup", "dlg_helperteam", "dlg_retry",
    "btn_bulk", "hdr_bulk", "hdr_owned", "btn_decide", "badge_cleared", "dlg_dup_helper",
    "btn_ruins", "btn_training", "hdr_training", "dlg_bonus", "dlg_tip_ok", "dlg_maint", "dlg_reward", "btn_back", "badge_bonus", "btn_mikai", "hdr_cleared_mons", "hdr_ruins", "hdr_mikai", "hdr_tower", "hdr_evolve", "nav_bar", "dlg_resume",
]}

# 開場隊形：四顆彈珠的位置（BATTLE 1 第一回合）
START_POS = [(180, 1015), (360, 1012), (540, 1015), (720, 1015)]


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(SHOTS, "auto.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def hud_visible(img):
    """戰鬥畫面下方的橘色隊伍欄是否存在。"""
    return bot.in_battle_screen(img)


def find_all(img, name, th=0.8):
    tpl = TPL[name]
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    h, w = tpl.shape[:2]
    return [((x + w // 2, y + h // 2), s) for (x, y), s in bot.peaks(res, 12, 40)
            if s >= th]


def find(img, name, th=0.8):
    hits = find_all(img, name, th)
    return hits[0][0] if hits else None


def orange_ok(img):
    """畫面上任何橘色的 OK 按鈕（公告、登入獎勵、日期已改變…），回傳位置。只認橘底白字的「OK」，是／否的視窗不會中。"""
    ok = TPL["ok_clear"][12:58, 62:136]
    p = None
    for (x, y), s in sorted(find_all(img, "ok_clear", 0.6), key=lambda v: -v[1])[:3]:
        roi = img[max(0, y - 45):y + 45, max(0, x - 70):x + 70]
        if roi.shape[0] < 46 or roi.shape[1] < 74 or cv2.matchTemplate(roi, ok, cv2.TM_CCOEFF_NORMED).max() < 0.85:
            continue
        side = np.concatenate([img[y - 8:y + 8, max(0, x - 75):x - 45], img[y - 8:y + 8, x + 45:x + 75]], axis=1).astype(int)
        b, g, r = side[..., 0], side[..., 1], side[..., 2]
        if ((r > 200) & (g > 50) & (g < 170) & (b < 60)).mean() > 0.8:      # 兩側是亮橘色（變暗＝被別的視窗蓋住，不按）
            p = (x, y)
            break
    return p


def learn_party(img):
    """第一回合從開場隊形截出四顆彈珠的模板，同角色會合併成同一個名字。"""
    r = 50
    crops = [img[y - r:y + r, x - r:x + r].copy() for x, y in START_POS]
    names = []
    for i, c in enumerate(crops):
        name = f"p{i}"
        for j in range(i):
            score = cv2.matchTemplate(c, crops[j], cv2.TM_CCOEFF_NORMED).max()
            if score > 0.6:
                name = names[j]
                break
        names.append(name)
    bot.PARTY[:] = names
    bot.TPL.clear()
    for n, c in zip(names, crops):
        bot.TPL.setdefault(n, c)
    log(f"隊伍模板：{names}")


# 一次編組要點的「持有」第一排位置。選到和好友幫手重複時，依序換下一組（跳過重複的那隻）
BULK_VARIANTS = [(112, 275, 438), (112, 275, 601), (112, 438, 601), (275, 438, 601)]

STAMINA_MAX = 289   # 體力上限（畫面上 xxx/289 的 289）
MODE = "tower"      # tower＝霸者之塔、training＝訓練冒險（由命令列決定）
# 每個系列自己的進場流程。新增系列＝加一份完整設定，不可以沿用別的系列（缺項目會直接報錯）。
#   path   : 冒險選單之後要怎麼走到關卡清單
#   title  : 關卡清單左上角的標題；選關前一定核對，標題不對就返回，不會打到別的系列
#   helper : own＝自己的好友幫手（藍色那格）、cleared_top＝「大家的過關怪物」最上面那一個、fixed＝遊戲指定隊伍不用選
#   bulk   : 要不要一次編組（持有的編號前三名）
#   lose   : retry＝放棄後重打同一關、stop＝放棄後停止
#   cost   : 每場體力
FLOWS = {
    "tower":    dict(path="tower",    title="hdr_tower",    helper="own",         bulk=True,  lose="retry", cost=40),
    "mikai":    dict(path="mikai",    title="hdr_mikai",    helper="cleared_top", bulk=True,  lose="stop",  cost=30),
    "training": dict(path="training", title="hdr_training", helper="own",         bulk=False, lose="retry", cost=6),
    "bonus":    dict(path="training", title="hdr_training", helper="own",         bulk=False, lose="retry", cost=1),
    "ruins":    dict(path="ruins",    title="hdr_ruins",    helper="fixed",       bulk=False, lose="stop",  cost=0),    # 歷戰遺址：指定隊伍，不選幫手不編組
    "evolve":   dict(path="evolve",   title="hdr_evolve",   helper="own",         bulk=False, lose="stop",  cost=10),   # 強化進化：走到幫手畫面由 evolve.py 負責
    "custom":   dict(path="custom",   title=None,           helper="own",         bulk=False, lose="stop",  cost=0),    # 自訂關卡：進關由 custom.py 照錄好的路線走，helper 由參數決定
}


KEEP_SHOTS = ("ruins", "mikai")     # 有特殊機制、要檢討打法的系列才每一發存圖；固定流程的只在停下來或打輸時存一張


def flow(key):
    return FLOWS[MODE][key]


def title_is(img, name):
    return find(img[190:290, :700], name, 0.85) is not None


def wrong_series(img):
    """目前的關卡清單是不是別的系列（標題是其他流程的、不是自己的）。"""
    return MODE != "custom" and not title_is(img, flow("title")) and \
        any(title_is(img, t) for t in {f["title"] for f in FLOWS.values()} - {flow("title"), None})


def stamina(img):
    """用畫面最上面的體力條長度估算體力；超過上限時條是滿的，回傳上限。"""
    row = img[128, 112:361].astype(int)
    filled = (row[:, 2] > 150).sum()      # 超過上限時會在橘紅和粉紅之間閃，所以只看紅色亮不亮
    return filled / len(row) * STAMINA_MAX


COIN_MIN_AREA = 50000  # 盤面上金色面積超過這個值才當作「掉金幣」


def collect_coins(img):
    """打倒 Boss 後的「快點擊撿取！」：點盤面上的金色金幣。單純點擊不會射出彈珠。"""
    hsv = cv2.cvtColor(img[150:1170], cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (20, 150, 190), (32, 255, 255))
    if cv2.countNonZero(gold) < COIN_MIN_AREA:
        return False
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(gold)
    pts = [(int(cent[i][0]), int(cent[i][1]) + 150) for i in range(1, n)
           if stats[i][4] > 250]
    if not pts:
        return False
    cmds = "; ".join(f"input swipe {x} {y} {x} {y} 40" for x, y in pts[:20])
    adbctl.adb("shell", cmds)
    return True


def choose_floor(img):
    """下一個還沒過的樓層 = 最上面一個「過關！」標記的上一層；沒有過關標記時才找 NEW。"""
    if MODE == "bonus":           # 獎勵關卡固定在群組展開後的第一列，只有標 NEW 才能打
        rows = [p for p, _ in find_all(img, "badge_new", 0.8) if 480 < p[1] < 580]
        return (380, rows[0][1] + 70) if rows else None
    cleared = [p for p, _ in find_all(img, "badge_cleared", 0.8) if p[1] > 520]
    if cleared:
        y = min(p[1] for p in cleared) - 99
        return (380, y) if y > 580 else None
    news = [p for p, _ in find_all(img, "badge_new", 0.8) if p[1] > 520]
    if not news:
        return None
    x, y = max(news, key=lambda p: p[1])
    return 380, y + 70


BADGE_X = (180, 393, 605, 820)   # 「變更後」那一排四格的類型標籤（最後一格是好友幫手）


def read_team_types(img, decide):
    """讀一次編組畫面「變更後」的類型標籤：藍色＝貫通、紅色＝反射。順序就是戰鬥時的第 1~4 格。"""
    y = decide[1] - 160
    out = []
    for x in BADGE_X:
        roi = img[y - 25:y + 30, x - 28:x + 28].astype(int)
        b, r = roi[..., 0], roi[..., 2]
        blue = ((b > r + 50) & (b > 150)).mean()
        red = ((r > b + 80) & (r > 170)).mean()
        out.append("貫通" if blue > 0.3 and blue > red else "反射" if red > 0.25 else "?")
    cv2.imwrite(os.path.join(SHOTS, "team_types.png"), img[y - 200:y + 60])
    return out


def wait_find(name, th=0.85, timeout=6.0):
    """只盯一個按鈕：出現而且位置停住（連續兩張一樣，動畫結束）就馬上回傳 (畫面, 位置)；等不到回傳 (畫面, None)。"""
    t0, last, img = time.time(), None, None
    while time.time() - t0 < timeout:
        img = adbctl.screenshot(fresh=False)
        p = find(img, name, th)
        if p and last and abs(p[0] - last[0]) <= 3 and abs(p[1] - last[1]) <= 3:
            return img, p
        last = p
    return img, None


def picked(img, before, x, y):
    """一次編組：這隻角色右下角有沒有出現選取編號（跟點之前比，那一小塊變了）。"""
    box = (slice(y + 18, y + 62), slice(x + 8, x + 62))
    return np.abs(img[box].astype(int) - before[box].astype(int)).mean() > 12


def pick_three(before, xs, y):
    """連續點三隻，等「決定」出現；沒出現就只補點沒選到的（重複點會變成取消）。回傳 (畫面, 決定的位置)。"""
    for x in xs:
        adbctl.quick_tap(x, y)
        time.sleep(0.15)
    for _ in range(3):
        img, p = wait_find("btn_decide", 0.9, 1.8)
        if p:
            return img, p
        miss = [x for x in xs if not picked(img, before, x, y)]
        log(f"  還沒出現「決定」，補點 {len(miss)} 隻")
        for x in miss:
            adbctl.quick_tap(x, y)
            time.sleep(0.3)
    return img, None


def own_helper_card(img):
    """選擇幫手畫面：自己的好友幫手那一格是藍色的（別人的是灰色）。回傳要點的位置。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] >= 100) & (hsv[..., 0] <= 125) & (hsv[..., 1] > 120) & (hsv[..., 2] > 110)
    rows = blue[:, 20:880].mean(axis=1) > 0.1
    best, start, gap = None, None, 0
    for y in range(600, 1480):
        if rows[y]:
            start = y if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap > 40:                      # 藍框中間（頭像、文字）會斷一段，容許 40 像素
                end = y - gap
                if 120 <= end - start <= 280 and best is None:
                    best = (start, end)
                start, gap = None, 0
    if best is None:
        return None
    return 300, (best[0] + best[1]) // 2      # 點左半邊，避開右邊的「變更角色」按鈕


def _small(img):
    return cv2.cvtColor(cv2.resize(img, (90, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(int)


def tap_wait(prev, x, y, timeout=6.0):
    """點一下，然後一直看畫面：畫面換了就馬上回去做下一步（不再固定等 3~8 秒）。
    同時避免畫面還沒換就重複點同一個按鈕。"""
    adbctl.tap(x, y)
    t0 = time.time()
    base = _small(prev)
    time.sleep(0.3)
    while time.time() - t0 < timeout:
        cur = adbctl.screenshot()
        if abs(_small(cur) - base).mean() > 6:
            time.sleep(0.4)                 # 換頁動畫收尾
            return True
    return False


_last_state = [None]


def state(name):
    """畫面切換時記一行（用來找哪一段最慢）。"""
    if _last_state[0] != name:
        _last_state[0] = name
        log(f"  [畫面] {name}")


def snapshot(tag):
    path = os.path.join(SHOTS, f"stop_{time.strftime('%H%M%S')}_{tag}.png")
    cv2.imwrite(path, adbctl.screenshot())
    return path


TEAM = None               # 出擊前要確認的隊伍編號 1～10；None＝不檢查
INTRO_TAP = False         # 開場點畫面不會變快（2026-12-16 試過 3.1 對 3.9 秒，差距看不出來）


STAGES = {9: mikai_9, 10: mikai_10}        # 有專屬打法的未開之大地據點


def set_stage(img=None, force=None):
    """這一關有專屬打法就換上，沒有就用共通打法。只看未開之大地的標題「據點N」；force＝直接指定據點。"""
    stage = STAGES.get(force)
    if stage is None and flow("path") == "mikai" and img is not None:
        stage = next((m for m in STAGES.values() if m.is_stage(img)), None)
    bot.STAGE_AIM = stage.aim if stage else None
    if stage:
        log(f"  這一關用專屬打法：{stage.NAME}")


CONNECTED = False         # 呼叫的腳本已經連好線就設 True，每場省幾秒
RESULT = None             # 最近一場的結果：win／lose（給 evolve.py 這類一場一場呼叫的腳本看）


STUCK = False             # 最近一次 main 是不是因為畫面卡住才停
GAME = "jp.co.mixi.monsterstrikeTW"
RESUME_YES = (280, 1012)  # 「要重開中斷的冒險嗎？」的「是」


def game_in_front():
    """遊戲是不是還在最前面（閃退會掉到模擬器的桌面，那裡不能亂點）。讀不到就當作還在。"""
    out = adbctl.adb("shell", "dumpsys window | grep mCurrentFocus", capture=True) or b""
    out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
    return GAME in out or "/" not in out


def restart_game(limit=180):
    """畫面卡住時重開遊戲。打到一半的冒險遊戲會問要不要接著打，按「是」就回到同一關。
    回傳 "battle"（回到戰鬥）、"menu"（回到選單），救不回來回傳 None。"""
    log(f"重開遊戲。截圖：{snapshot('restart')}")
    adbctl.connect()
    adbctl.kill_capture_loops()
    adbctl.adb("shell", f"am force-stop {GAME}")
    time.sleep(2)
    adbctl.adb("shell", f"am start -n {GAME}/jp.co.mixi.monsterstrike.MonsterStrike")
    t0, resumed, title_at = time.time(), False, 0
    while time.time() - t0 < limit:
        time.sleep(1)
        if control.stopping():
            return None
        img = adbctl._screenshot_direct()
        ok = orange_ok(img)
        if find(img, "dlg_resume", 0.85):
            log("  要重開中斷的冒險嗎？→ 是")
            adbctl.quick_tap(*RESUME_YES)
            resumed = True
            time.sleep(3)
        elif ok:
            log(f"  橘色 OK {ok}")
            adbctl.quick_tap(*ok)
            time.sleep(2)
        elif hud_visible(img):
            log("  回到戰鬥，接著打")
            return "battle"
        elif find(img[1480:1600, 600:740], "nav_bar", 0.7):
            log("  回到選單")
            return "menu"
        elif not resumed and img.mean() > 90 and time.time() - title_at > 6:     # 標題畫面（很亮的整張圖）：點中間進遊戲
            adbctl.quick_tap(450, 1150)
            title_at = time.time()
    log(f"  重開後 {limit} 秒還是沒回到遊戲。截圖：{snapshot('restart')}")
    return None


def main(max_runs=99, keep_team=False):
    global RESULT, STUCK
    STUCK = False
    if not CONNECTED:
        adbctl.connect()
        adbctl.kill_capture_loops()
    RESULT, runs = None, 0
    first_turn = False
    last_slot = None
    turn = 0
    unknown_since = None
    battle_view = False
    shot_at, shot_pos = None, None
    odd_slot, odd_since = None, 0
    reward_at = 0
    no_shooter_since = None
    blind_shot = False
    entering_at = 0           # 按下出擊的時間：進關動畫期間不認得的畫面只等，不點
    hud_first = ready_at = intro_tap_at = 0    # 開場計時
    no_enemy_since, ball_moved = None, False
    adv_at, backs = 0, 0      # 上次點「冒險」的時間、連續按返回幾次
    wrong_title_since = None  # 清單標題不是這個系列，從什麼時候開始
    wrong_backs = 0           # 在別的系列清單按返回幾次
    helper_scrolls = 0        # 幫手畫面往下捲了幾次
    lose_check_at = 0         # 上次確認「輸了」視窗的時間
    slow_check_at = 0         # 上次比對彈窗的時間（戰鬥中）
    solo_at = 0               # 上次點「單人」的時間
    scrolls = 0               # 找獎勵關卡時往下捲了幾次
    reshoots = 0              # 同一格連續重射幾次
    is_unknown = False
    in_battle = True   # 啟動時一律當作「可能剛打完」：結算畫面會被點過去，選單畫面本來就認得
    hud_idle_since = None
    gave_up = False
    bulk_done = keep_team or not flow("bulk")   # 從中途接手時不重編；選樓層後才設成 False
    if keep_team:             # 使用者自己編好隊：第一場照用，類型重新看箭頭
        bot.set_slot_types(["?"] * 4)
    bulk_tapped_at = None
    bulk_variant = 0
    bulk_start = time.time()

    while True:
        gone = control.wait_if_paused()
        if gone:                             # 暫停的時間不算進各種「等太久」
            shot_at, unknown_since, hud_idle_since, no_shooter_since, wrong_title_since, entering_at, reward_at, bulk_tapped_at = (
                t + gone if t else t for t in (shot_at, unknown_since, hud_idle_since, no_shooter_since, wrong_title_since,
                                               entering_at, reward_at, bulk_tapped_at))
        if control.stopping():
            max_runs = min(max_runs, runs)   # 打完這場就停
        # 上一張是戰鬥畫面才直接拿最新那張（換人馬上看到）；選單一律等點擊之後拍的新畫面
        img = adbctl.screenshot(fresh=not battle_view)
        now = time.time()
        was_unknown, is_unknown = is_unknown, False
        battle_view = hud_visible(img)
        # 對話框出現時背景會變暗，隊伍欄「輪到誰」就認不出來；
        # 反過來說，認得出輪到誰 ＝ 沒有對話框，可以省掉每輪約 0.3 秒的對話框比對
        no_dialog_possible = bot.active_slot(img) is not None
        # 例外：輸了的視窗背景有時不夠暗，隊伍欄看起來還像輪到某一格。同一格等超過 3 秒就每秒確認一次，
        # 認出視窗就照視窗處理，絕不能在視窗上拖曳（會按到奇蹟罐的「是」）
        lost_dialog = False
        if no_dialog_possible and (not shot_at or (now - shot_at > 3 and now - lose_check_at > 1)):
            lose_check_at = now
            lost_dialog = any(find(img, d, 0.85) for d in ("dlg_miracle", "dlg_giveup", "dlg_helperteam", "dlg_retry"))
            if lost_dialog:
                no_dialog_possible = False

        # ---- 開場：已經進到戰鬥、還在等「輪到第 1 格」。只盯這一件事，不比對彈窗，一能射就射 ----
        if entering_at and battle_view:
            if not hud_first:
                hud_first = now
            if not no_dialog_possible and now - hud_first < 12:
                if INTRO_TAP and runs % 2 and now - intro_tap_at > 0.5:   # 實驗：單數場點畫面，看開場會不會變快
                    adbctl.tap(450, 400)
                    intro_tap_at = now
                time.sleep(0.03)
                continue
            if no_dialog_possible and not ready_at:
                ready_at = now

        if battle_view:
            bot.TRACK.observe(bot.locate_by_order(img))      # 持續記住彈珠停的位置，被敵人蓋住時用

        # ---- 戰鬥中、還沒輪到誰（滾動、換波）：緊盯換人，彈窗和金幣隔 0.8 秒才看一次，免得換人了還在比對 ----
        if battle_view and not no_dialog_possible and not lost_dialog and not entering_at and last_slot is not None:
            if now - slow_check_at < 0.8:
                time.sleep(0.01)
                continue
            slow_check_at = now

        if not battle_view and find(img[560:800], "dlg_maint", 0.85):
            log("遊戲維護中，停止。維護結束後再重新啟動。")
            return

        # ---- 一次編組選到的角色和好友幫手重複，無法出擊 → 換下一組重編 ----
        if no_dialog_possible is False and find(img, "dlg_dup_helper", 0.85):
            adbctl.tap(450, 1045)
            runs -= 1
            bulk_variant += 1
            if bulk_variant >= len(BULK_VARIANTS):
                log(f"每一組都和幫手重複，停止。截圖：{snapshot('dup')}")
                return
            log(f"和好友幫手重複，改用第 {bulk_variant + 1} 組重新編組")
            bulk_done, bulk_tapped_at = False, None
            time.sleep(2)
            continue

        # ---- 打輸了：不用奇蹟罐、放棄，然後停止（不重打同一層浪費體力）----
        # 這段一定要在撿金幣之前：彈窗的橘色按鈕不能被當成金幣去點
        if no_dialog_possible is False and find(img, "dlg_miracle", 0.85):
            log(f"HP 歸零：奇蹟罐 → 否。截圖：{snapshot('lose')}")
            tap_wait(img, 618, 995)
            continue
        if no_dialog_possible is False and find(img, "dlg_retry", 0.85):     # 歷戰遺址輸了會問要不要馬上再打：按否，回選單重新選
            log(f"輸了，再次挑戰？→ 否。截圖：{snapshot('lose')}")
            gave_up = True
            tap_wait(img, 618, 950)
            continue
        if no_dialog_possible is False and find(img, "dlg_giveup", 0.85):
            log("確定放棄 → 是")
            adbctl.tap(280, 972)
            gave_up = True
            time.sleep(5)
            continue
        if no_dialog_possible is False and find(img, "dlg_helperteam", 0.85):
            tap_wait(img, 450, 1140)
            if gave_up and flow("lose") == "stop":
                log(f"第 {runs} 場打輸了，已放棄，停止。")
                RESULT = "lose"
                return
            if gave_up:
                log(f"第 {runs} 場打輸已放棄，回到樓層清單重打同一層（不往回打）。")
                gave_up = False
                in_battle = False
            continue

        # ---- 戰鬥 ----
        slot = bot.active_slot(img)
        if slot is not None:
            unknown_since = hud_idle_since = None
            if slot == last_slot:
                # 射完很久都沒換人：彈珠沒動過（20 秒）或看不出來（60 秒）→ 當作沒射出去，重射
                waited = now - shot_at if shot_at else 0
                # 放開後彈珠有沒有動過：一直停在原地超過 3 秒＝遊戲沒收到這一發（例如換波動畫中），馬上重射
                o = bot.shooter_pos(img, slot)
                if o and shot_pos and not bot._near(o, shot_pos, 30):
                    ball_moved = True
                if o and not ball_moved and not blind_shot and waited > 3:
                    reshoots += 1
                    if reshoots <= 3:
                        log(f"  第 {slot + 1} 格 3 秒沒動，重射（第 {reshoots} 次）")
                        last_slot, shot_at = None, None
                        continue
                o = bot.shooter_pos(img, slot) if waited > 20 else None
                still = o and (blind_shot or (shot_pos and bot._near(o, shot_pos, 25)))
                if still or waited > 60:
                    reshoots += 1
                    if reshoots > 3:
                        STUCK = True
                        log(f"同一格重射 3 次還是沒換人，停止。截圖：{snapshot('stuck')}")
                        return
                    log(f"  第 {slot + 1} 格好像沒射出去，重射（第 {reshoots} 次）")
                    last_slot, shot_at, blind_shot = None, None, False
                    continue
                collect_coins(img)           # 不再額外睡：截圖本身就要 0.6 秒，馬上看下一張
                continue
            # 不是照順序的下一格（例如必殺技「OK」的發光讓別格看起來像輪到）：要連續看到 1.5 秒才相信
            if last_slot is not None and slot != (last_slot + 1) % 4:
                if odd_slot != slot:
                    odd_slot, odd_since = slot, now
                if now - odd_since < 1.5:
                    continue
            odd_slot = None
            if last_slot is not None:
                reshoots = 0
            # 換人了：畫面上已經有這一格的標記就代表可以出手，立刻判斷；
            # 沒有標記（可能還在換人動畫）才再截一張確認
            if bot.shooter_pos(img, slot) is None and not bot.TRACK.get(slot + 1, bot.SHOT_AT):
                time.sleep(0.15)
                img = adbctl.screenshot()
                if bot.active_slot(img) != slot:
                    continue
            # 畫面上一隻敵人都沒有：多半是換波動畫，這時射遊戲不收。等敵人落下（最多 1.5 秒）
            if not bot.detect_enemies(img) and not bot.detect_obstacles(img):
                no_enemy_since = no_enemy_since or now
                if now - no_enemy_since < 1.5:
                    time.sleep(0.05)
                    continue
            no_enemy_since = None
            # 開場自動截模板不可靠（彈珠起始位置每層不同），改用 tpl/ 裡固定的模板
            first_turn = False
            turn += 1
            seen_at = now                    # 看到輪到這一格的時間
            shooter, target, direction, balls = bot.plan(img, slot)
            if MODE in KEEP_SHOTS:
                bot.save_debug(img, turn, slot, shooter, target, balls)
            if MODE == "ruins":                                # 歷戰遺址：時機對就開 SS，改瞄準王
                why = ruins.want_ss(img, slot)
                if why and shooter:
                    d, how = ruins.ss_aim(img, shooter, [p for p in bot.locate_by_order(img).values()
                                                         if not bot._near(p, shooter, 40)], bot.SHOOTER_TYPE == "貫通")
                    if d:
                        on = ruins.open_ss(slot)
                        log(f"  ★ 第 {slot + 1} 格 SS（{why}）：{'已開' if on else '沒看到 GO!，當一般射擊'}，{how}，第 {ruins.STATE['battle']} 小關")
                        if on:
                            direction = d
            log(f"  第 {slot + 1} 格（{bot.SHOOTER_TYPE}）：{bot.LAST_AIM}，敵人 {len(bot.ENEMIES)} 隻")
            for k, (p, how) in bot.HIDDEN.items():
                log(f"    第 {k} 顆的標記被擋住，用「{how}」找到 {tuple(int(v) for v in p)}")
            if direction is None:
                # 找不到射手（多半是開場標記還沒畫出來）：先不射，下一張再判斷
                # 關卡開頭的說明視窗（攻略關卡的關鍵…）擋住盤面：按 OK 關掉
                p = find(img, "dlg_tip_ok", 0.85)
                if p:
                    log(f"  關掉說明視窗 OK {p}")
                    adbctl.tap(*p)
                    turn -= 1
                    time.sleep(0.5)
                    continue
                no_shooter_since = no_shooter_since or now
                # 別顆的標記都看得到＝不是過場動畫，只是這顆被擋住，不用等太久；
                # 都看不到則可能是換波的「NEXT」動畫，多等一下
                limit = 3 if len(bot.locate_by_order(img)) >= 2 else 8
                if now - no_shooter_since < limit:
                    log(f"  第 {slot + 1} 格：找不到射手，等一下再看")
                    turn -= 1
                    time.sleep(0.3)
                    continue
                # 等了一陣子標記和彈珠都看不到（例如射手整顆躲在王後面）：照預設方向射，不要一直卡著
                log(f"  第 {slot + 1} 格：找不到射手超過 {limit} 秒，往預設方向射")
                direction = (0.3, 1)
                blind_shot = True
            else:
                blind_shot = False
            no_shooter_since = None
            shot_pos = bot.shooter_pos(img, slot) or (tuple(shooter[:2]) if shooter else None)
            if bot.shoot(direction, tag=f"{runs:02d}_{turn:03d}", slot=slot,
                         before=img, pos=shooter[:2] if shooter else None):
                log(f"  第 {slot + 1} 格是集氣型，按到集氣條滿才放開")
            if entering_at and ready_at:
                log(f"    開場時間：出擊→進場 {hud_first - entering_at:.1f} 秒，進場→可以射 {ready_at - hud_first:.1f} 秒，"
                    f"可以射→射出 {time.time() - ready_at:.1f} 秒{'（有點畫面）' if INTRO_TAP and runs % 2 else ''}")
            entering_at = 0
            log(f"    看到輪到第 {slot + 1} 格→射出 {time.time() - seen_at:.2f} 秒")
            ball_moved = False
            shot_at = time.time()            # 放開之後才開始算（集氣時按住的時間不算）
            last_slot = slot
            time.sleep(0.8)                  # 等彈珠開始滾，之後持續看畫面，換人就馬上接
            continue

        if hud_visible(img):
            # 過關彈窗
            p = find(img, "ok_clear")
            if p:
                if runs and turn == 0:           # 一發都還沒射：是開場的說明視窗，不是過關
                    log("  關掉開場說明視窗")
                    tap_wait(img, *p)
                    continue
                log(f"第 {runs} 場過關")
                RESULT = "win"
                in_battle = True
                tap_wait(img, *p)
                continue
            # 盤面上但沒輪到誰：過場、敵人回合、Boss 進場…
            hud_idle_since = hud_idle_since or now
            if now - hud_idle_since > 90:
                STUCK = True
                log(f"戰鬥畫面卡住超過 90 秒（可能輸了要續關），停止。截圖：{snapshot('stuck')}")
                return
            collect_coins(img)
            continue
        hud_idle_since = None
        last_slot = None

        # 看到最下面的主選單列（主選單、怪物、商店…）＝已經回到選單：不再點「跳過演出」的位置（那裡是「冒險」按鈕）
        in_menu = find(img[1480:1600, 600:740], "nav_bar", 0.7) is not None
        if in_menu:
            reward_at = 0
            if runs >= max_runs and RESULT and not (find(img, "dlg_bonus", 0.85) or orange_ok(img)):
                log(f"已打 {runs} 場，達到上限，停止。")
                return

        if find(img, "dlg_resume", 0.85):    # 遊戲自己重開過：接著打中斷的那一關
            log("  要重開中斷的冒險嗎？→ 是")
            unknown_since = None
            tap_wait(img, *RESUME_YES)
            continue

        # 過完最後一關會多一個「獲得獎勵」視窗，只有 OK 可以按
        p = find(img, "dlg_reward", 0.85) and find(img, "ok_clear")
        if p:
            log("  獲得獎勵 → OK")
            unknown_since = None
            tap_wait(img, *p)
            continue

        # 停在別的系列的清單：按左上角返回，絕不在別的系列選關
        if wrong_series(img):
            wrong_backs += 1
            if wrong_backs > 3:
                log(f"一直停在別的系列的清單，停止。截圖：{snapshot('wrong')}")
                return
            log("  這是別的系列的清單，返回")
            in_battle = False
            unknown_since = None
            tap_wait(img, 72, 237)
            continue

        # ---- 選單 ----
        if find(img, "connecting", 0.75) or find(img, "loading", 0.8) or find(img, "loading2", 0.8):
            unknown_since = None
            state("載入中")
            time.sleep(0.5)
            continue

        p = find(img, "ok_reward")
        if p:
            state("獎勵 OK")
            in_battle = False
            reward_at = now
            tap_wait(img, *p)
            continue

        p = orange_ok(img)                   # 其他視窗（公告、登入獎勵、日期已改變…）：橘色 OK 都可以按
        if p:
            log(f"  橘色 OK {p}")
            unknown_since = None
            tap_wait(img, *p)
            continue

        # ---- 出擊前確認隊伍編號，不對就切過去（要在一次編組之前，才不會改到別隊）----
        if TEAM and runs < max_runs and find(img, "btn_sortie"):
            try:
                if team.ensure(TEAM, log):
                    bot.set_slot_types(["?"] * 4)        # 換隊伍了，類型和集氣重新認
                    bot.NOT_CHARGE.clear()
                    continue
            except team.TeamError as e:
                log(f"隊伍確認失敗：{e}，沒有出擊，停止。截圖：{snapshot('team')}")
                sys.exit(1)

        # ---- 一次編組：選「持有」裡有編號的前三名（按一次編組 → 點三隻 → 決定，一路接著做）----
        p = find(img, "btn_sortie") if not bulk_done else None
        b = find(img, "btn_bulk", 0.85) if p else None
        if b:
            bulk_start = time.time()
            adbctl.quick_tap(*b)
            bulk_tapped_at = None
            after, h = wait_find("hdr_owned", 0.85, 6)
            if not h:
                continue                     # 編組頁還沒打開：重看畫面，不能拿舊畫面直接出擊
            img = after
        if find(img, "hdr_bulk", 0.9):
            p = find(img, "btn_decide", 0.9)
            if not p and bulk_tapped_at is None and find(img, "hdr_owned", 0.85):
                row_y = find(img, "hdr_owned", 0.85)[1] + 183
                xs = BULK_VARIANTS[bulk_variant]
                log(f"一次編組：點持有第 {[BULK_VARIANTS[0].index(x) + 1 if x in BULK_VARIANTS[0] else 4 for x in xs]} 隻（y={row_y}）")
                bulk_tapped_at = time.time()
                img, p = pick_three(img, xs, row_y)
            if p:
                types = read_team_types(img, p)
                bot.set_slot_types(types)
                bot.NOT_CHARGE.clear()
                log(f"一次編組：類型 {types}")
                log("一次編組：決定")
                adbctl.quick_tap(*p)
                bulk_done = True
                wait_find("btn_sortie", 0.8, 8)
                log(f"一次編組：共 {time.time() - bulk_start:.1f} 秒")
                continue
            if bulk_tapped_at is None:
                h = find(img, "hdr_owned", 0.85)
                if not h:
                    log(f"一次編組畫面找不到「持有」，停止。截圖：{snapshot('bulk')}")
                    return
            if time.time() - bulk_tapped_at > 10:
                log(f"點了前三名後沒有出現「決定」，停止。截圖：{snapshot('bulk')}")
                return
            time.sleep(0.2)
            continue

        p = find(img, "btn_sortie")
        if p:
            if runs >= max_runs:
                log(f"已打 {runs} 場，達到上限，停止。")
                return
            runs += 1
            bot.TRACK.reset()
            bot.new_battle()
            set_stage(img)
            ruins.reset()
            if MODE == "ruins":
                bot.STAGE_AIM = ruins.aim
            if MODE in KEEP_SHOTS:
                snapshot("sortie")           # 記下這場用的隊伍
            adbctl.warm_touch()              # 先接通觸控，第一發不用再等
            hud_first = ready_at = intro_tap_at = 0
            log(f"第 {runs} 場：出擊")
            first_turn, in_battle, turn = True, False, 0
            entering_at, reshoots = now, 0
            tap_wait(img, *p, timeout=10)
            continue

        p = find(img, "btn_solo")
        if p:
            tap_wait(img, 245, 850)    # 單人
            continue

        if find(img, "hdr_helper", 0.85):
            if flow("helper") == "cleared_top":  # 選「大家的過關怪物」最上面那一個
                h = find(img, "hdr_cleared_mons", 0.8)
                if h and 480 < h[1] < 1200:
                    _, h = wait_find("hdr_cleared_mons", 0.8, 3)     # 等捲動停住
                    if h:
                        card = (300, h[1] + 205)
                        log(f"選大家的過關怪物最上面那一個 {card}。截圖：{snapshot('helper')}")
                        tap_wait(img, *card)
                        helper_scrolls = 0
                        continue
                if helper_scrolls >= 8:
                    log(f"幫手畫面找不到「大家的過關怪物」，停止。截圖：{snapshot('nohelper')}")
                    return
                helper_scrolls += 1
                adbctl.adb("shell", "input swipe 450 1250 450 850 600")
                time.sleep(1.0)
                continue
            card = own_helper_card(img)
            if card:
                log(f"選自己的好友幫手（藍色那一格）{card}")
                tap_wait(img, *card)
                continue

        if find(img, "btn_detail"):
            if time.time() - solo_at < 6:        # 剛點過「單人」，畫面還沒換完：再點會點到幫手畫面的搜尋框
                time.sleep(0.3)
                continue
            if MODE == "custom":                     # 打完回到清單：選關由 custom.py 負責
                return
            if not title_is(img, flow("title")):      # 標題不是這個系列：不選關
                wrong_title_since = wrong_title_since or now
                if now - wrong_title_since > 6:
                    log(f"關卡清單的標題不是這個系列，停止。截圖：{snapshot('title')}")
                    return
                time.sleep(0.3)
                continue
            wrong_title_since, wrong_backs = None, 0
            if runs >= max_runs:
                log(f"已打 {runs} 場，達到上限，停止。")
                return
            st = stamina(img)
            if st < flow("cost"):
                time.sleep(1.0)              # 可能截到轉場中的畫面，再看一次確認
                st = max(st, stamina(adbctl.screenshot()))
            if st < flow("cost"):
                log(f"體力約剩 {st:.0f}，不夠打一場（{flow('cost')}），停止。")
                return
            if gave_up and flow("lose") == "stop":
                log(f"第 {runs} 場打輸了，已放棄，停止。")
                return
            pos = choose_floor(img)
            if pos is None:
                log(f"樓層列表上找不到 NEW 的樓層，停止。截圖：{snapshot('nofloor')}")
                return
            log(f"選樓層 {pos}")
            in_battle = False                # 已經在選單裡：之後不認得的畫面不能當結算畫面亂點
            bulk_done = not flow("bulk") or (keep_team and runs == 0)   # keep：第一場沿用上次編好的隊伍
            bulk_variant = 0
            adbctl.tap(*pos)
            # 等「單人/多人」視窗彈出來（彈出動畫中認不出來，所以多等幾張），
            # 等到了就直接點單人，避免動畫中又把底下的關卡列表當成還沒選、再點一次
            t_end = time.time() + 7
            ok = False
            while time.time() < t_end:
                after = adbctl.screenshot()
                if find(after, "btn_solo"):
                    log("  單人")
                    time.sleep(0.4)                  # 等彈出動畫停下來
                    tap_wait(adbctl.screenshot(), 245, 850)   # 單人
                    solo_at = time.time()
                    ok = True
                    break
                if find(after, "hdr_helper", 0.85) or find(after, "btn_sortie"):
                    ok = True
                    break
            if not ok:
                log(f"點樓層後沒有出現單人選項（可能體力不足），停止。截圖：{snapshot('stamina')}")
                return
            continue

        # ---- 訓練冒險過關後跳出「何謂獎勵關卡」→ 挑戰！（每個訓練冒險只能打 1 次）----
        p = find(img, "dlg_bonus", 0.85)
        if p:
            log("獎勵關卡：挑戰！")
            tap_wait(img, 185, p[1] + 1005)    # 「挑戰！」按鈕在標題下方約 1005 像素
            continue

        # ---- 訓練冒險：關卡群組還沒展開（沒有「詳情」）→ 點最下面那個 NEW 的群組 ----
        if MODE == "bonus" and find(img, "hdr_training", 0.85):
            groups = [p for p, _ in find_all(img, "badge_bonus", 0.85) if 320 < p[1] < 1330]
            if groups:
                y = max(p[1] for p in groups)
                scrolls = 0
                log(f"展開有獎勵關卡的群組 (380, {y + 80})")
                tap_wait(img, 380, y + 80)
                time.sleep(0.8)
                continue
            if scrolls >= 12:
                log(f"往下找了 {scrolls} 次都沒有「獎勵關卡出現中」，停止。截圖：{snapshot('nobonus')}")
                return
            scrolls += 1
            adbctl.adb("shell", "input swipe 450 1250 450 650 600")
            time.sleep(1.2)
            continue
        if MODE == "training" and find(img, "hdr_training", 0.85):
            news = [p for p, _ in find_all(img, "badge_new", 0.7) if p[1] > 300]
            if not news:
                log(f"訓練冒險找不到 NEW 的關卡，停止。截圖：{snapshot('notraining')}")
                return
            x, y = max(news, key=lambda p: p[1])
            log(f"展開訓練關卡群組 ({380}, {y + 70})")
            tap_wait(img, 380, y + 70)
            time.sleep(0.8)                  # 等展開動畫停下來再選關，避免點到還在移動的列表
            continue

        p = find(img, "btn_training", 0.8) if flow("path") == "training" else None
        if p:
            state("冒險選單 → 訓練冒險")
            tap_wait(img, *p)
            continue

        # ---- 冒險選單 → 未開之大地（在最下面，看不到就往下捲；用「訓練冒險」圖示確認真的在冒險選單）----
        if flow("path") == "mikai":
            p = find(img, "btn_mikai", 0.8)
            if p and p[1] < 1440:
                state("冒險選單 → 未開之大地")
                scrolls = 0
                tap_wait(img, p[0], p[1] - 70)
                continue
            if find(img, "btn_training", 0.8) and scrolls < 4:
                scrolls += 1
                adbctl.adb("shell", "input swipe 450 1250 450 650 500")
                time.sleep(0.8)
                continue

        p = find(img, "btn_tower_jo") if flow("path") == "tower" else None
        if p:
            tap_wait(img, *p)
            continue

        p = find(img, "btn_tower", 0.75) if flow("path") == "tower" else None
        if p:
            tap_wait(img, *p)
            continue

        p = find(img, "btn_adventure", 0.7)
        if p:
            if runs >= max_runs:
                log(f"已打 {runs} 場，達到上限，停止。")
                return
            state("首頁 → 冒險")
            if time.time() - adv_at < 5:     # 換頁動畫中再點，會點到下一頁同位置的圖示（神獸聖域）
                time.sleep(0.2)
                continue
            adv_at, backs = time.time(), 0
            reward_at = 0                    # 回到選單了，之後不認得的畫面不再亂點
            in_battle = False
            tap_wait(img, *p)
            continue

        # ---- 不認得的畫面（只有「連續」都不認得才計時，中間認出任何畫面就重算）----
        is_unknown = True
        if not was_unknown or unknown_since is None:
            unknown_since = now
        if not game_in_front():
            STUCK = True
            log(f"遊戲不在畫面上（可能閃退了），停止。截圖：{snapshot('crash')}")
            return
        # 走錯頁：左上角有返回箭頭＝在選單裡（不是結算畫面），等 4 秒還是不認得就按返回
        p = find(img, "btn_back", 0.85)
        if p:
            if now - unknown_since > 4 and backs < 3:
                backs += 1
                log(f"  不認得的選單，按返回（第 {backs} 次）。截圖：{snapshot('back')}")
                in_battle, unknown_since = False, None
                tap_wait(img, *p)
                continue
            if now - unknown_since <= 4:
                time.sleep(0.3)
                continue
        if not p and now - entering_at < 60:
            state("進關動畫（等待）")
            time.sleep(0.3)
            continue
        if not p and not in_menu and in_battle and now - unknown_since < 60:
            # 結算畫面（全螢幕、沒有 HUD）：點下方空白處往下走
            state("結算畫面（點擊往下）")
            adbctl.tap(450, 1300)
            time.sleep(0.3)                  # 結算畫面點越快，數字動畫跳越快
            continue
        if now - reward_at < 60 and now - unknown_since < 30:
            # 領完獎勵後的演出（例如掉落怪物「超級稀有」的展示）：點下方空白處跳過
            state("獎勵後演出（點擊跳過）")
            adbctl.tap(450, 1300)
            time.sleep(0.5)
            continue
        if now - unknown_since > 25:
            STUCK = True
            log(f"不認得的畫面超過 25 秒，停止。截圖：{snapshot('unknown')}")
            return
        time.sleep(0.7)


def team_arg(args):
    """參數裡的 team=5：出擊前確認是隊伍 5。沒寫就不檢查。"""
    v = next((a[5:] for a in args if a.startswith("team=")), None)
    if v is None:
        return None
    if not v.isdigit() or not 1 <= int(v) <= 10:
        sys.exit(f"隊伍編號要是 1～10，不是 {v}")
    return int(v)


MODES = {
    "ruins": "歷戰遺址：目前只支援從「選擇隊伍」畫面開始（指定隊伍，直接出擊；輸了就停）",
    "mikai": "未開之大地：冒險 → 未開之大地 → 最上面沒過的據點 → 單人 → 大家的過關怪物最上面那一個 → 一次編組前三名 → 出擊（輸了就停）",
    "bonus": "獎勵關卡：冒險 → 訓練冒險 → 往下找「獎勵關卡出現中」的群組 → 第一列 NEW → 單人 → 自己的幫手 → 出擊",
    "tower": "霸者之塔：冒險 → 霸者之塔 → 霸者之塔‧序 → 最上面沒過的樓層 → 單人 → 自己的幫手 → 一次編組前三名 → 出擊",
    "training": "訓練冒險：冒險 → 訓練冒險 → 最下面 NEW 的關卡 → 單人 → 自己的幫手 → 用目前的隊伍出擊（不做一次編組）",
}

if __name__ == "__main__":
    # 用法：python auto.py [模式] [最多幾場]，例如 python auto.py tower 5
    args = sys.argv[1:]
    TEAM = team_arg(args)
    args = [a for a in args if not a.startswith("team=")]
    mode = args.pop(0) if args and not args[0].isdigit() else "tower"
    if mode not in MODES:
        sys.exit(f"不認得的模式 {mode}，可用：{', '.join(MODES)}")
    globals()["MODE"] = mode
    print(f"模式：{MODES[mode]}")
    for n in STAGES:                # 已經在戰鬥中才啟動時用 stage9、stage10；從選單進場會自己認
        if f"stage{n}" in args:
            set_stage(force=n)
    control.begin()
    if "here" in args:              # here＝使用者已經在遊戲裡點到要打的關卡，只打這一場
        args.remove("here")
        img = adbctl._screenshot_direct()
        if not (find(img, "btn_solo") or find(img, "hdr_helper", 0.85) or find(img, "btn_sortie")):
            sys.exit("請先在遊戲裡點到要打的關卡（停在單人／多人、選擇幫手或出擊的畫面）再開始。")
        args = [a for a in args if not a.isdigit()] + ["1"]
    keep = "keep" in args           # keep＝第一場用畫面上已經編好的隊伍，不重新編組
    args = [a for a in args if a != "keep" and not a.startswith("stage")]
    main(int(args[0]) if args else 99, keep)
    for k in range(3):              # 卡住：重開遊戲接著打，最多救 3 次
        if not STUCK or control.stopping() or not restart_game():
            break
        main(0 if args == ["1"] else int(args[0]) if args else 99)
