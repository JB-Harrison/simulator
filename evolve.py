"""強化進化「追求所有獸神龍」連刷：python evolve.py
火、水、木、光、闇 各 10 次一直輪流，打到體力不夠就停（不用寶珠、不用奇蹟罐）。
進場：冒險 → 強化進化 → 追求所有獸神龍 → 選屬性 → 單人 → 自己的好友幫手 → 用目前的隊伍出擊。打法用共通打法。
進度記在 log/evolve.json，停掉再執行會接著打；python evolve.py reset 從頭算。
只打一種屬性：python evolve.py only=dark 50；每種屬性打幾場：each=10；出擊前確認是隊伍 5：team=5。"""
import json
import os
import subprocess
import sys
import time

import cv2

import adbctl
import auto
import bot
import control

LOOP, EACH = ("fire", "water", "wood", "light", "dark"), 10
NAME = dict(fire="火", water="水", wood="木", light="光", dark="闇")
SAVE = "log/evolve.json"
MAX_LOSE = 3                  # 連輸這麼多場就停
MAX_FAIL = 4                  # 連續救這麼多次都沒打完一場就停
MAX_MEM = 60                  # BlueStacks 記憶體超過幾 GB 就停（會漏記憶體，太高整台會當）
for n in ("btn_evolve", "hdr_evolve", "grp_dragon", *("drg_" + k for k in LOOP)):
    auto.TPL[n] = auto.T(n)


def target(n):
    """已經過關 n 場，下一場打哪個屬性，以及這一輪的第幾場。"""
    return LOOP[n // EACH % len(LOOP)], n % EACH + 1, EACH


class Stuck(Exception):
    """畫面卡住，主迴圈會想辦法恢復。"""


def stop(msg):
    auto.log(f"追求所有獸神龍：{msg}，停止。截圖：{auto.snapshot('evolve')}")
    sys.exit(1)


STEPS = {                     # 每一頁要找的按鈕：(模板, 門檻, 只看畫面的這一塊 y0, y1, x0, x1)
    "首頁": ("btn_adventure", 0.7, 1050, 1400, 250, 650),
    "冒險選單": ("btn_evolve", 0.85, 450, 1450, 0, 900),
    "關卡清單": ("hdr_evolve", 0.85, 190, 290, 0, 700),
    "單人多人": ("btn_solo", 0.8, 600, 1100, 0, 900),
    "選幫手": ("hdr_helper", 0.85, 180, 300, 0, 700),
    "出擊": ("btn_sortie", 0.8, 0, 1600, 0, 900),
}
ORDER = list(STEPS)


def look(img, name):
    t, th, y0, y1, x0, x1 = STEPS[name]
    p = auto.find(img[y0:y1, x0:x1], t, th)
    return (p[0] + x0, p[1] + y0) if p else None


def enter(el):
    """從首頁一路點到「出擊」出現。盯著下一頁的按鈕，一出現而且停住就點，不固定等。體力不夠回傳 False，使用者按停回傳 None。"""
    at, last, tapped, t0, swipes, backs = 0, None, {}, time.time(), 0, 0
    seen = time.time()                                   # 上次認得畫面的時間
    while time.time() - t0 < 90:
        gone = control.wait_if_paused()
        t0, seen = t0 + gone, seen + gone
        if control.stopping():
            return None
        img = adbctl.screenshot(fresh=False)
        now = time.time()
        page = pos = None
        for n in ORDER[at:] + ORDER[:at][::-1]:          # 先找接下來的頁面，大多第一兩個就中
            pos = look(img, n)
            if pos:
                page = n
                break
        if page is None:
            ok = auto.orange_ok(img)
            if ok:                                       # 公告、登入獎勵、日期已改變…：橘色 OK 都按掉，重新計時
                if now - tapped.get("OK", 0) > 1.5:
                    auto.log(f"  橘色 OK {ok}")
                    adbctl.quick_tap(*ok)
                    tapped["OK"] = time.time()
                t0 = seen = now
                continue
            b = auto.find(img[190:290, :200], "btn_back", 0.85)
            if b and now - seen > 3 and backs < 5:       # 停在別的選單：返回
                backs, seen = backs + 1, now
                adbctl.quick_tap(b[0], b[1] + 190)
            if now - seen > 5 and not auto.game_in_front():
                auto.STUCK = True
                raise Stuck("遊戲不在畫面上，可能閃退了")
            last = None
            time.sleep(0.03)
            continue
        seen, at = now, ORDER.index(page)
        if page == "出擊":
            return True
        if page == "關卡清單":
            row = auto.find(img[290:1450, :500], "drg_" + el, 0.95)     # 五個屬性的字很像（認錯最高 0.95），再比一次誰最高
            row = row and (row[0], row[1] + 290)
            if row and max(LOOP, key=lambda k: score(img, k, row)) == el:
                page, pos = "屬性", (300, row[1] + 18)
            elif not any(auto.find(img[290:1450, :500], "drg_" + k, 0.95) for k in LOOP) and auto.find(img[290:1450], "grp_dragon", 0.85):
                page, pos = "展開", (360, auto.find(img[290:1450], "grp_dragon", 0.85)[1] + 305)
            else:                                        # 看不到：先往下捲，再往上捲
                if now - tapped.get("捲", 0) > 1.2 and now - max(tapped.values(), default=0) > 1.5:
                    swipes += 1
                    if swipes > 12:
                        raise Stuck("清單裡找不到追求所有獸神龍")
                    y = (1250, 750) if swipes <= 6 else (750, 1250)
                    adbctl.adb("shell", f"input swipe 450 {y[0]} 450 {y[1]} 400")
                    tapped["捲"] = time.time()
                continue
        elif page == "冒險選單":
            pos = (pos[0], pos[1] - 60)
        elif page == "單人多人":
            pos = (245, 850)
        elif page == "選幫手":
            pos = auto.own_helper_card(img)              # 直接選自己（藍色那一格）
            if pos is None:
                time.sleep(0.05)
                continue
        if not last or last[0] != page or abs(last[1][1] - pos[1]) > 3 or abs(last[1][0] - pos[0]) > 3:
            last = (page, pos)                           # 動畫還在動，等停住
            continue
        if now - tapped.get(page, 0) < 1.5:              # 剛點過，等換頁；1.5 秒還在同一頁才再點
            continue
        if page == "屬性" and auto.stamina(img) < 10:
            time.sleep(0.5)
            if auto.stamina(adbctl.screenshot()) < 10:
                return False
        adbctl.quick_tap(*pos)
        tapped[page] = time.time()
        last = None
    raise Stuck("90 秒都走不到出擊")


def score(img, k, row):
    x, y = row
    roi = img[max(0, y - 34):y + 34, max(0, x - 96):x + 96]
    return cv2.matchTemplate(roi, auto.TPL["drg_" + k], cv2.TM_CCOEFF_NORMED).max()


def memory():
    o = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Process HD-Player | Measure-Object PrivateMemorySize64 -Sum).Sum/1GB"],
                       capture_output=True, text=True).stdout
    try:
        return float(o.strip())
    except ValueError:
        return 0.0


if __name__ == "__main__":
    control.begin()
    auto.MODE, bot.STAGE_AIM = "evolve", None
    auto.TEAM = auto.team_arg(sys.argv[1:])
    opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
    only, EACH = opt.get("only"), int(opt.get("each", EACH))
    if only and only not in NAME:
        sys.exit(f"不認得的屬性 {only}，可用：{', '.join(NAME)}")
    adbctl.connect()
    adbctl.kill_capture_loops()
    auto.CONNECTED = True                              # 之後每場不用重新連線
    done = 0
    if os.path.exists(SAVE) and "reset" not in sys.argv:
        done = json.load(open(SAVE))["done"]
    most = next((int(a) for a in sys.argv[1:] if a.isdigit()), 99999)      # 這次最多打幾場
    lost, t0, played = 0, time.time(), 0
    wins = fails = 0
    resumed = False                                    # 重開遊戲後直接回到打到一半的那一關
    while played < most and not control.stopping():
        el, k, of = (only, wins + 1, "不限" if most == 99999 else most) if only else target(done)
        start = time.time()
        auto.log(f"追求所有獸神龍：第 {(wins if only else done) + 1} 場，上級［{NAME[el]}］{k}/{of}")
        try:
            if not resumed:
                ok = enter(el)
                if ok is None:
                    break
                if not ok:
                    auto.log(f"追求所有獸神龍：體力不夠了，這次過關 {wins} 場，停止。")
                    break
                auto.log(f"  選關＋選幫手 {time.time() - start:.1f} 秒")
            auto.RESULT = None
            auto.main(0 if resumed else 1, True)
            resumed = False
            if auto.RESULT is None and not control.stopping():
                raise Stuck("這場沒有打完")
        except (Stuck, OSError, RuntimeError, subprocess.SubprocessError, cv2.error) as e:
            fails += 1
            auto.log(f"追求所有獸神龍：卡住了（{e}），第 {fails} 次恢復")
            if fails >= MAX_FAIL:
                stop(f"救了 {fails} 次還是卡住")
            # 第一次先自己走回選單；在戰鬥中卡住、或走不回去，就重開遊戲
            if fails > 1 or auto.STUCK:
                try:
                    resumed = auto.restart_game() == "battle"
                except (OSError, RuntimeError, subprocess.SubprocessError, cv2.error) as e2:
                    auto.log(f"  重開失敗（{e2}），30 秒後再試")
                    time.sleep(30)
            continue
        fails = 0
        played += 1
        if auto.RESULT == "win":
            wins, lost = wins + 1, 0
            if not only:                                 # 只打一種屬性時不動輪流的進度
                done += 1
                with open(SAVE, "w") as f:
                    json.dump(dict(done=done), f)
            auto.log(f"追求所有獸神龍：這場 {time.time() - start:.0f} 秒，平均 {(time.time() - t0) / played:.0f} 秒，已過關 {wins if only else done} 場")
        elif auto.RESULT == "lose":
            lost += 1
            auto.log(f"追求所有獸神龍：輸了（連輸 {lost} 場），重打同一個屬性")
            if lost >= MAX_LOSE:
                stop(f"連輸 {lost} 場")
        else:
            break
        if played % 10 == 0 and memory() > MAX_MEM:
            stop(f"BlueStacks 記憶體超過 {MAX_MEM} GB，請重開 BlueStacks 再執行一次，會接著打")
    auto.log(f"追求所有獸神龍：這次過關 {wins} 場，結束。")
