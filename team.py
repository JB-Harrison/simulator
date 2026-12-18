"""出擊前確認隊伍編號：認「選擇隊伍」畫面上的隊伍 1～10，不對就打開清單圖示切換到指定的隊伍。"""
import os
import time

import cv2
import numpy as np

import adbctl

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = 24, 100                       # 字統一縮放到這個高度再比
TPL = {n: cv2.imread(os.path.join(HERE, "tpl", f"team_{n}.png"), 0) for n in range(1, 11)}
PREFIX = 52                          # 「隊伍」兩個字的寬度，後面才是數字
LABEL = (675, 728, 300, 490)         # 出擊畫面上「隊伍N」的位置 y0, y1, x0, x1
LIST_ICON = (526, 703)
LIST_TOP, LIST_BOTTOM = 465, 1275    # 清單看得到的範圍


class TeamError(Exception):
    """隊伍不對而且換不過去，不能出擊。"""


def normalize(roi):
    """白字切出來、縮放成同樣大小。沒有字回傳 None。"""
    g = roi.min(axis=2)
    ys, xs = np.where(g > 190)
    if len(ys) < 50:
        return None
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    w = round(g.shape[1] * H / g.shape[0])
    if not PREFIX < w <= W:
        return None
    out = np.zeros((H, W), np.uint8)
    out[:, :w] = cv2.resize(g, (w, H), interpolation=cv2.INTER_AREA)
    return out


def digits(a):
    """「隊伍」後面的數字，單獨切出來。"""
    cols = np.where(a.max(axis=0) > 130)[0]
    runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
    cols = np.concatenate([r for r in runs if r[0] >= PREFIX - 3] or [[]]).astype(int)
    if not len(cols):
        return None
    d = a[:, cols[0]:cols[-1] + 1]
    ys = np.where(d.max(axis=1) > 130)[0]
    return d[ys[0]:ys[-1] + 1]


def number(roi):
    """這一塊寫的是隊伍幾，認不出來回傳 None。"""
    a = normalize(roi)
    if a is None:
        return None
    head = cv2.copyMakeBorder(a[:, :PREFIX - 2], 1, 1, 2, 2, cv2.BORDER_CONSTANT)
    if cv2.matchTemplate(head, TPL[1][:, :PREFIX - 2], cv2.TM_CCOEFF_NORMED).max() < 0.75:      # 前面不是「隊伍」兩個字
        return None
    d = digits(a)
    if d is None:
        return None
    if d.shape[1] < 11:                                  # 1 很窄、10 很寬，看寬度就知道
        return 1
    size = (34, 24) if d.shape[1] > 24 else (18, 24)
    r = sorted(((cv2.matchTemplate(cv2.resize(d, size), cv2.resize(digits(t), size), cv2.TM_CCOEFF_NORMED)[0, 0], n)
                for n, t in TPL.items() if n > 1 and (n == 10) == (size[0] == 34)), reverse=True)
    if r[0][0] > 0.85 and (len(r) == 1 or r[0][0] - r[1][0] > 0.1):
        return r[0][1]
    return None


def current(img):
    """出擊畫面現在是隊伍幾。"""
    y0, y1, x0, x1 = LABEL
    return number(img[y0:y1, x0:x1])


def headers(img):
    """清單裡每一列標題的 y：開頭都有藍色鉛筆。"""
    blue = img[LIST_TOP:LIST_BOTTOM, 92:132].astype(int)
    on = np.where(((blue[..., 0] > 150) & (blue[..., 2] < 90)).mean(axis=1) > 0.5)[0]
    runs = np.split(on, np.where(np.diff(on) > 25)[0] + 1)        # 中間隔著白色的筆，距離近的算同一個
    return [LIST_TOP + int(r[0] + r[-1]) // 2 for r in runs if len(r) and r[-1] - r[0] > 28]     # 只露出一半的不算


def rows(img):
    """清單畫面上看得到的隊伍：{編號: 標題的 y}。"""
    out = {}
    for y in headers(img):
        n = number(img[y - 17:y + 17, 140:300])
        if n:
            out[n] = y
    return out


def is_empty(img, y):
    """這一隊沒有編角色：三格都是灰色。"""
    cell = cv2.cvtColor(img[y + 60:y + 170, 100:540], cv2.COLOR_BGR2HSV)
    return (cell[..., 1] > 90).mean() < 0.15


def wait_current(want=None, timeout=3.0):
    """等編號顯示清楚（換頁動畫中會認不出來）。有 want 就等到變成那一隊。"""
    t0, n = time.time(), None
    while time.time() - t0 < timeout:
        n = current(adbctl.screenshot())
        if n and (want is None or n == want):
            return n
        time.sleep(0.1)
    return n


def close_list(img):
    adbctl.quick_tap(410, 1360)      # 關閉
    time.sleep(0.8)


def ensure(want, log):
    """確認是指定的隊伍，不是就切過去。有切換回傳 True；換不過去丟 TeamError。"""
    now = wait_current()
    if now == want:
        return False
    log(f"  隊伍不對：現在是{f'隊伍{now}' if now else '認不出來的隊伍'}，切換到隊伍{want}")
    adbctl.quick_tap(*LIST_ICON)
    t0, last, opened = time.time(), None, False
    while time.time() - t0 < 30:
        time.sleep(0.25)
        img = adbctl.screenshot()
        r = rows(img)
        if not r:
            if not opened and time.time() - t0 > 5:
                raise TeamError("隊伍一覽打不開")
            continue
        opened = True
        if r != last:                # 還在動，等停住
            last = r
            continue
        y = r.get(want)
        if y and y + 125 < LIST_BOTTOM:
            if is_empty(img, y):
                close_list(img)
                raise TeamError(f"隊伍{want}是空的")
            adbctl.quick_tap(752, y + 106)              # 選擇
            if wait_current(want, 5) == want:
                log(f"  已切換到隊伍{want}")
                return True
            raise TeamError(f"按了選擇，還是沒有變成隊伍{want}")
        down = y is not None or want > max(r)           # 目標在下面：往上滑
        a, b = (1100, 760) if down else (760, 1100)
        adbctl.adb("shell", f"input swipe 450 {a} 450 {b} 600")
        last = None
    close_list(None)
    raise TeamError(f"清單裡找不到隊伍{want}")
