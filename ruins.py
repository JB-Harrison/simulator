"""歷戰遺址自動選關：python ruins.py <關卡> <等級> [...]，例如 python ruins.py 伊邪那岐 2 大和武 1
從首頁、冒險選單或歷戰遺址清單開始；已經過關的跳過，輸了重打，最多 TRIES 次。"""
import os
import sys
import glob
import shutil
import time
import cv2
import adbctl
import auto
import bot
import control
from stages import ruins

TAB, TRIES = "超絕", 1         # 輸了先分析、改好腳本再重打，不連續重試
X = [119, 281, 444, 607, 770]
STAGES = {n: (X[i], 625) for i, n in enumerate(["阿修羅", "佛2", "佛3", "佛4", "佛5"])}
STAGES.update({n: (X[i], 950) for i, n in enumerate(["伊邪那美", "大和武", "櫛田", "伊邪那岐", "月讀"])})
LV_Y = {3: 590, 2: 760, 1: 930}
RECORD = "docs/歷戰遺址_輸掉紀錄.md"
CLEAR = cv2.imread("tpl/badge_ruins_clear.png")


def shot():
    return adbctl._screenshot_direct()


def stop(msg):
    auto.log(f"歷戰遺址：{msg}，停止。截圖：{auto.snapshot('ruins')}")
    sys.exit(1)


def panel_open(img):
    """等級清單（Lv3、Lv2、Lv1）打開了沒：背景的「詳情」按鈕被蓋住，右邊有三個「詳情」。"""
    return len(auto.find_all(img, "btn_detail", 0.8)) >= 3


def to_list():
    for _ in range(14):
        control.wait_if_paused()
        img = shot()
        if auto.title_is(img, "hdr_ruins"):
            if not panel_open(img):
                return
            adbctl.tap(75, 240)                        # 等級清單開著：返回
        elif auto.find(img, "btn_sortie") or auto.find(img, "btn_solo"):
            adbctl.tap(75, 240)                        # 選隊伍、選單人的畫面：返回
        elif auto.find(img, "btn_ruins", 0.85):
            adbctl.tap(*auto.find(img, "btn_ruins", 0.85))
        elif auto.find(img, "btn_adventure"):
            adbctl.tap(*auto.find(img, "btn_adventure"))
        time.sleep(2.5)
    stop("走不到歷戰遺址清單")


def cleared(img, lv):
    y = LV_Y[lv]
    return cv2.matchTemplate(img[y - 110:y - 40, 40:170], CLEAR, cv2.TM_CCOEFF_NORMED).max() > 0.8


def record(name, lv, d):
    """輸了就記一筆：死在第幾小關、最後幾回合的 HP、最後一張畫面。原因看過畫面再補。"""
    adbctl.tap(*STAGES[name])
    time.sleep(2.2)
    won = cleared(shot(), lv)
    to_list()
    fs = sorted(glob.glob("log/raw*.png"), key=os.path.getmtime)
    if won or not fs:
        return
    hp = [f"{ruins.hp_left(cv2.imread(f)):.0%}" for f in fs[-6:]]
    n = next((k for k in map(ruins.battle_no, map(cv2.imread, fs[:-4:-1])) if k), "?")
    with open(RECORD, "a", encoding="utf-8") as o:
        o.write(f"| {time.strftime('%m-%d %H:%M')} | {name} Lv{lv} | 第 {n} 小關 | {len(fs)} | {' → '.join(hp)} | 待分析（{d}） |\n")


def play(name, lv):
    ruins.load(name, lv)
    for k in range(1, TRIES + 2):
        to_list()
        if control.stopping():
            return False
        adbctl.tap(*STAGES[name])
        time.sleep(2.2)
        img = shot()
        if not panel_open(img):
            stop(f"{name} 的等級清單沒打開")
        if cleared(img, lv):
            auto.log(f"歷戰遺址 {name} Lv{lv}：已過關")
            return True
        if k > TRIES:
            auto.log(f"歷戰遺址 {name} Lv{lv}：{TRIES} 次都沒過")
            return False
        adbctl.tap(380, LV_Y[lv] - 25)
        time.sleep(1.8)
        if not auto.find(shot(), "btn_solo"):
            stop("沒看到單人")
        adbctl.tap(245, 850)
        for _ in range(10):
            time.sleep(1)
            if auto.find(shot(), "btn_sortie"):
                break
        else:
            stop("沒看到出擊")
        auto.log(f"歷戰遺址 {name} Lv{lv}：第 {k} 次")
        for f in glob.glob("log/raw*.png"):
            os.remove(f)
        auto.main(1, True)
        keep(name, lv)


def keep(name, lv):
    """存下這場的截圖，回到清單，輸了就記一筆。"""
    d = f"log/ruins/{name}_Lv{lv}_{time.strftime('%H%M')}"
    os.makedirs(d, exist_ok=True)
    for f in glob.glob("log/raw*.png"):
        shutil.copy(f, d)
    to_list()
    record(name, lv, d)


if __name__ == "__main__":
    control.begin()
    auto.MODE = "ruins"
    a = sys.argv[1:]
    bot.STAGE_AIM = ruins.aim
    if a[:1] == ["resume"]:                            # 戰鬥打到一半接手
        ruins.load(a[1], int(a[2]))
        auto.main(0, True)
        keep(a[1], int(a[2]))
        a = a[3:]                                      # 接手的這場打完就好，不自動再開一場
    for n, l in zip(a[::2], a[1::2]):
        if control.stopping():
            break
        play(n, int(l))
    auto.log("歷戰遺址：這批打完，停止。")
