"""自訂關卡：記住要打的那一關，之後從首頁的 SHORT CUT 進去重複打。
SHORT CUT 會打開上次打的那個系列的關卡清單，所以只要認得清單上的那一關。
新增有兩種：給那一關的截圖（只截那一列，或整個畫面再指定位置，由操作視窗處理），
或錄製：python custom.py record 名稱，在遊戲的關卡清單上點那一關，「單人／多人」出現就自動存好。
重複打：python custom.py 名稱 [場數] [helper=own|top] [lose=retry|stop] [team=5]
存在 custom/名稱/。進關時靠畫面上的圖案找那一關，不是照座標盲點；找不到就停下來，請使用者重新給圖片。"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

import adbctl
import auto
import bot
import control

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTES = os.path.join(HERE, "custom")
TOP = 185                     # 畫面最上面（玩家名稱、體力）不存也不比
MAX_LOSE, MAX_FAIL = 3, 4     # 連輸、連續卡住幾次就停
MAX_MEM = 60
auto.TPL["btn_shortcut"] = auto.T("btn_shortcut")
SHORTCUT = (450, 1185)        # 首頁「冒險」上面的 SHORT CUT（按中間是一般的冒險選單）
END = ("btn_solo", "hdr_helper", "btn_sortie")         # 走到這幾頁，路線就結束了


def names():
    """錄好的路線。"""
    if not os.path.isdir(ROUTES):
        return []
    return sorted(n for n in os.listdir(ROUTES) if os.path.exists(os.path.join(ROUTES, n, "route.json")))


def bad_name(n):
    return not n or n != n.strip(" .") or len(n) > 30 or re.search(r'[\\/:*?"<>|=]', n) or n == "record" or n.isdigit()


def at_end(img):
    """已經走到單人／多人、選幫手或出擊了。"""
    return next((t for t in END if auto.find(img, t, 0.85 if t == "hdr_helper" else 0.8)), None)


def title(img):
    """有返回箭頭的頁面才有標題。"""
    return img[190:290, 130:420] if auto.find(img[190:290, :200], "btn_back", 0.85) else None


def diff(a, b):
    return np.abs(auto._small(a)[19:] - auto._small(b)[19:]).mean()


# ---- 錄製 ----
class Touch(threading.Thread):
    """讀模擬器收到的觸控：放開的時候記下 (按下時間, 按下前的畫面, 起點, 終點)。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.events, self.down = [], None
        self.proc = subprocess.Popen([adbctl.ADB, "-s", adbctl.SERIAL, "exec-out", f"cat {adbctl.TOUCH_DEV}"],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def run(self):
        raw, pressed = [0, 0], False
        while True:
            d = self.proc.stdout.read(24)
            if len(d) < 24:
                return
            _, _, t, c, v = struct.unpack("<qqHHi", d)
            if t == 3 and c == 53:
                raw[0] = v
            elif t == 3 and c == 54:
                raw[1] = v
            elif t == 3 and c == 57:
                pressed = v >= 0
            elif t == 1 and c == 330:
                pressed = v == 1
            elif t == 0:
                p = (raw[1] / 32767 * adbctl.SCREEN_W, adbctl.SCREEN_H - raw[0] / 32767 * adbctl.SCREEN_H)
                if pressed and self.down is None:
                    s = adbctl._stream
                    self.down = (time.time(), s.latest[1].copy() if s and s.latest else None, p)
                    self.last = p
                elif pressed:
                    self.last = p
                elif self.down:
                    self.events.append((*self.down, self.last))
                    self.down = None


def popping(img):
    """單人／多人的視窗正在彈出（大小還在變）：點得快時，按下的那一刻還認不出來。"""
    part = img[600:1150, :480]
    return max(cv2.matchTemplate(part, cv2.resize(auto.TPL["btn_solo"], None, fx=k, fy=k), cv2.TM_CCOEFF_NORMED).max()
               for k in (0.85, 0.9, 0.95, 1.05, 1.1, 1.15)) > 0.6


def note(steps, scroll, frame, a, b):
    """記下使用者的一次點擊或滑動，回傳還沒用掉的滑動方向。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if max(abs(dx), abs(dy)) > 40:
        scroll = [int(np.sign(dx)), 0] if abs(dx) > abs(dy) else [0, int(np.sign(dy))]
        auto.log(f"  滑動：{'左右' if scroll[0] else '往下找' if scroll[1] < 0 else '往上找'}")
        return scroll
    if at_end(frame) or popping(frame):
        return scroll
    if steps and diff(steps[-1]["img"], frame) < 0.6 and not scroll:
        steps.pop()                               # 上一下點了畫面沒變，不算
    x, y = int(a[0]), int(a[1])
    ok = auto.orange_ok(frame)
    if ok and abs(ok[0] - x) < 110 and abs(ok[1] - y) < 50:
        auto.log("  橘色 OK：不用記，平常就會自己按")
        return scroll
    if title(frame) is not None and x < 140 and 190 < y < 290:
        if steps:
            steps.pop()
        auto.log(f"  返回：取消上一步，剩 {len(steps)} 步")
        return None
    if y < TOP or y > 1470:                       # 上面的狀態列、下面的主選單分頁
        auto.log(f"  點到狀態列或下方分頁 ({x}, {y})，不記")
        return scroll
    steps.append(dict(img=frame, x=x, y=y, scroll=scroll))
    auto.log(f"  第 {len(steps)} 步：({x}, {y})")
    return None


def save(name, steps):
    folder = os.path.join(ROUTES, name)
    if os.path.isdir(folder):
        shutil.rmtree(folder)                             # 同名的重錄，蓋掉舊的
    os.makedirs(folder)
    out = []
    for i, s in enumerate(steps):
        s["img"][:TOP] = 0
        cv2.imencode(".png", s["img"])[1].tofile(os.path.join(folder, f"{i + 1}.png"))      # 資料夾是中文，cv2.imwrite 存不了
        out.append({k: s[k] for k in ("x", "y", "scroll")})
    with open(os.path.join(folder, "route.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)


def record(name):
    adbctl.connect()
    adbctl.kill_capture_loops()
    touch = Touch()
    touch.start()
    auto.log(f"錄製「{name}」：開始，請在遊戲裡點要打的那一關，「單人／多人」出現就好")
    steps, scroll, t0, last_up = [], None, time.time(), 0
    while True:
        if control.stopping():
            sys.exit("錄製取消，沒有存。")
        if time.time() - t0 > 300:
            sys.exit("錄了 5 分鐘還沒走到「單人／多人」，錄製取消，沒有存。")
        while touch.events:
            t, frame, a, b = touch.events.pop(0)
            if frame is None or t - last_up < 0.25:       # 連點的第二下
                continue
            last_up = time.time()
            scroll = note(steps, scroll, frame, a, b)
        img = adbctl.screenshot(fresh=False)
        if not touch.down and steps and at_end(img):
            time.sleep(0.5)
            if at_end(adbctl.screenshot()) and not touch.events:
                break
        time.sleep(0.05)
    touch.proc.kill()
    steps = steps[-1:]                                    # SHORT CUT 會直接到關卡清單，前面怎麼走的不用記
    if not steps or title(steps[0]["img"]) is None:
        sys.exit("最後點的那一下不在關卡清單上（看不到左上角的返回），沒有存。請在關卡清單上點那一關。")
    save(name, steps)
    auto.log(f"錄製「{name}」：共 {len(steps)} 步，存好了，結束。")


# ---- 照路線進關 ----
class Step:
    """一步：按鈕附近的小圖（near）和整列的圖（row）都要像，才算找到。"""

    def __init__(self, img, x, y, scroll):
        self.x, self.y, self.scroll = x, y, scroll
        self.title = title(img)
        y0, y1 = max(TOP, y - 45), min(1470, y + 45)
        self.nx0, self.nx1 = max(0, x - 170), min(900, x + 170)
        self.near, self.row, self.dy = img[y0:y1, self.nx0:self.nx1], img[y0:y1, 20:880], y - y0
        # 同一頁有很像的別列（例如只差一個屬性字）時，門檻要高過它們
        r = self.scores(img)
        r[max(0, y0 - TOP - 40):y0 - TOP + 40] = 0
        self.th = min(0.97, max(0.85, (1 + float(r.max())) / 2))

    def scores(self, img):
        """每個高度的分數。左右位置固定，只有上下會捲動。"""
        area = img[TOP:1470]
        a = cv2.matchTemplate(area[:, max(0, self.nx0 - 4):self.nx1 + 4], self.near, cv2.TM_CCOEFF_NORMED).max(axis=1)
        b = cv2.matchTemplate(area[:, 16:884], self.row, cv2.TM_CCOEFF_NORMED).max(axis=1)
        return np.where(b > 0.6, a, 0)

    def find(self, img):
        if self.title is not None:
            p = img[186:294, 126:424]
            if cv2.matchTemplate(p, self.title, cv2.TM_CCOEFF_NORMED).max() < 0.85:
                return None
        r = self.scores(img)
        k = int(r.argmax())
        if r[k] < self.th:
            return None
        now = img[TOP + k:TOP + k + len(self.near), self.nx0:self.nx1]
        if not 0.8 < (now.mean() + 5) / (self.near.mean() + 5) < 1.25:      # 變暗＝前面有視窗，不能點（可能是體力不夠、問要不要用寶珠）
            return None
        return self.x, TOP + k + self.dy


def from_picture(name, path, x, y):
    """用使用者給的截圖新增：整個遊戲畫面、看得到關卡清單，(x, y) 是那一關在截圖上的位置（換算成 900x1600）。
    有問題回傳原因，成功回傳 None。"""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return "讀不到這張圖片"
    h, w = img.shape[:2]
    if not is_full(img):
        return "這張不是整個遊戲畫面（直的 9:16）"
    img = cv2.resize(img, (900, 1600), interpolation=cv2.INTER_AREA)
    if title(img) is None:
        return "截圖上看不到關卡清單（左上角要有返回箭頭）"
    if not TOP < y < 1470:
        return "點的位置不在清單上"
    save(name, [dict(img=img, x=int(x), y=int(y), scroll=None)])
    return None


def is_full(img):
    """整個遊戲畫面的截圖（直的 9:16），不是只截一列。"""
    h, w = img.shape[:2]
    return abs(h / w - 16 / 9) < 0.03


def from_row(name, path):
    """用只截那一關那一列的圖片新增。有問題回傳原因，成功回傳 None。"""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return "讀不到這張圖片"
    h, w = img.shape[:2]
    if w < 120 or h < 25 or w < h:
        return f"圖片是 {w}x{h}，請截關卡那一整列（橫的長條）"
    folder = os.path.join(ROUTES, name)
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)
    cv2.imencode(".png", img)[1].tofile(os.path.join(folder, "row.png"))
    with open(os.path.join(folder, "route.json"), "w", encoding="utf-8") as f:
        json.dump({"row": True, "width": None}, f)
    return None


class RowStep:
    """只有那一列的圖：不知道截圖時的畫面大小，第一次找到時試出縮放，之後記住。
    排版一樣的隔壁列（只差編號）整體看起來很像，所以先找出像的位置，再把畫面縮回截圖的大小逐點比：
    同一列只有分散的小雜訊（差異約 30 以下），隔壁列在數字那一小塊差很多（66 以上）。"""
    NEAR = 0.75               # 先找出長得像的位置
    DIFF = 45                 # 逐點比的差異要在這以下才算同一列

    def __init__(self, folder):
        self.folder, self.scroll = folder, None
        self.pic = cv2.imdecode(np.fromfile(os.path.join(folder, "row.png"), np.uint8), cv2.IMREAD_COLOR)
        self.gray = cv2.cvtColor(self.pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.k = max(3, self.pic.shape[1] // 60)
        with open(os.path.join(folder, "route.json"), encoding="utf-8") as f:
            self.width = json.load(f).get("width")
        self.tpl = self.sized(self.width) if self.width else None

    def sized(self, w):
        h = max(8, round(self.pic.shape[0] * w / self.pic.shape[1]))
        return cv2.resize(self.pic, (w, h), interpolation=cv2.INTER_AREA)

    def diff(self, img, x, y, tpl):
        """畫面上 (x, y) 那一塊縮回截圖的大小，和截圖逐點比，回傳最集中的那一小塊差多少。"""
        h, w = tpl.shape[:2]
        out = 999.0
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                p = img[y + dy:y + dy + h, x + dx:x + dx + w]
                if p.shape[:2] != (h, w):
                    continue
                p = cv2.resize(p, (self.pic.shape[1], self.pic.shape[0]), interpolation=cv2.INTER_AREA)
                d = cv2.blur(np.abs(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32) - self.gray), (self.k, self.k))
                out = min(out, float(np.percentile(d, 99.5)))
        return out

    def match(self, img, tpl):
        """畫面上和 tpl 同一列的位置 (x, y, 差異)，沒有就 None。"""
        res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
        best = None
        for _ in range(6):                                # 最像的幾個位置，一個一個確認
            _, s, _, (x, y) = cv2.minMaxLoc(res)
            if s < self.NEAR:
                break
            res[max(0, y - 20):y + 20, max(0, x - 20):x + 20] = -1
            d = self.diff(img, x, y, tpl)
            if d <= self.DIFF and (best is None or d < best[2]):
                best = (x, y, d)
        return best

    def learn(self, img):
        """試不同寬度，找最像的那個。先在縮小一半的畫面粗找，再一點一點調。"""
        small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        top = sorted(((cv2.matchTemplate(small, self.sized(w)[::2, ::2], cv2.TM_CCOEFF_NORMED).max(), w)
                      for w in range(80, 891, 10)), reverse=True)[:3]
        for s, w0 in top:
            if s < 0.7:
                break
            fine = max((cv2.matchTemplate(img, self.sized(w), cv2.TM_CCOEFF_NORMED).max(), w)
                       for w in range(max(40, w0 - 12), min(900, w0 + 13)))
            tpl = self.sized(fine[1])
            m = self.match(img, tpl)
            if m:
                self.width, self.tpl = fine[1], tpl
                with open(os.path.join(self.folder, "route.json"), "w", encoding="utf-8") as f:
                    json.dump({"row": True, "width": self.width}, f)
                auto.log(f"  認出那一列了（寬 {self.width}，差異 {m[2]:.0f}）")
                return

    def find(self, img):
        if not auto.find(img, "btn_detail", 0.8):        # 不是關卡清單就不用找（試縮放很花時間）
            return None
        area = img[TOP:1470]
        if self.tpl is None:
            self.learn(area)
            if self.tpl is None:
                return None
        m = self.match(area, self.tpl)
        if not m:
            return None
        h, w = self.tpl.shape[:2]
        return min(m[0] + w // 2, 600), TOP + m[1] + h // 2      # 太右邊是「詳情」，不能點


def load(name):
    folder = os.path.join(ROUTES, name)
    if os.path.exists(os.path.join(folder, "row.png")):
        return [RowStep(folder)]
    with open(os.path.join(folder, "route.json"), encoding="utf-8") as f:
        route = json.load(f)
    return [Step(cv2.imdecode(np.fromfile(os.path.join(folder, f"{i + 1}.png"), np.uint8), 1), **s) for i, s in enumerate(route)]


class Stuck(Exception):
    """走不進去，主迴圈會想辦法恢復。"""


class Halt(Exception):
    """不能自己處理，停下來。"""


def enter(steps):
    """首頁按 SHORT CUT 到關卡清單，點錄好的那一關，點到「單人／多人」出現。使用者按停回傳 False。"""
    step = steps[-1]
    last, tapped, shortcuts, swipes, times, backs = None, 0, 0, 0, 0, 0
    t0 = seen = time.time()
    while time.time() - t0 < 120:
        gone = control.wait_if_paused()
        t0, seen, tapped = t0 + gone, seen + gone, tapped + gone
        if control.stopping():
            return False
        img = adbctl.screenshot(fresh=False)
        now = time.time()
        if at_end(img):
            return True
        pos = step.find(img)
        if pos:
            seen = now
            if last is None or abs(last[1] - pos[1]) > 3:
                last = pos                                # 還在捲動，等停住
                continue
            if now - tapped < 2:
                continue
            times += 1
            if times > 4:
                raise Halt(f"那一關點了 4 次都沒有反應。截圖：{auto.snapshot('custom')}")
            adbctl.quick_tap(*pos)
            tapped, last = time.time(), None
            continue
        last = None
        if times and now - tapped < 8:                    # 剛點了那一關：等單人／多人出現，這時跳出別的視窗（體力不夠）不能亂按
            time.sleep(0.05)
            continue
        if times:
            raise Halt(f"點了那一關卻沒有出現單人／多人，可能體力不夠。截圖：{auto.snapshot('custom')}")
        if auto.find(img[1050:1400, 250:650], "btn_shortcut", 0.8):
            if now - tapped > 3:
                shortcuts += 1
                if shortcuts > 3:
                    raise Halt(f"找不到這一關，請重新給圖片（SHORT CUT 帶到的清單裡沒有它）。截圖：{auto.snapshot('custom')}")
                auto.log("  首頁 → SHORT CUT")
                adbctl.quick_tap(*SHORTCUT)
                tapped, seen, swipes = time.time(), time.time(), 0
            time.sleep(0.03)
            continue
        if auto.find(img[1050:1400, 250:650], "btn_adventure", 0.7) and now - seen > 3:
            raise Halt("首頁的冒險按鈕不是 SHORT CUT 模式，請按冒險右上角的切換圖示換成 SHORT CUT")
        ok = auto.orange_ok(img)
        if ok:
            if now - tapped > 1.5:
                auto.log(f"  橘色 OK {ok}")
                adbctl.quick_tap(*ok)
                tapped = time.time()
            t0 = seen = now
            continue
        back = auto.find(img[190:290, :200], "btn_back", 0.85)
        if back and shortcuts and now - tapped > 2 and now - max(seen, tapped) > 0:
            # SHORT CUT 打開的清單上看不到：照錄製時的方向捲，找不到再往回捲
            if swipes < 16 and auto.find(img, "btn_detail", 0.8):
                d = step.scroll or [0, -1]
                k = 1 if swipes < 8 else -1
                dx, dy = d[0] * k, d[1] * k
                adbctl.adb("shell", f"input swipe {450 - dx * 250} {900 - dy * 225} {450 + dx * 250} {900 + dy * 225} 450")
                swipes += 1
                tapped = time.time() - 1                  # 停下來再看
                continue
            if swipes >= 16:
                raise Halt(f"找不到這一關，請重新給圖片（清單上下都找過了，也可能活動已經結束）。截圖：{auto.snapshot('custom')}")
        listing = shortcuts and auto.find(img, "btn_detail", 0.8)
        if back and not listing and now - seen > 4 and now - tapped > 2 and backs < 8:     # 停在別的選單：一路返回首頁（SHORT CUT 打開的清單只捲不退）
            backs += 1
            adbctl.quick_tap(back[0], back[1] + 190)
            tapped = time.time()
            continue
        if now - seen > 5 and not auto.game_in_front():
            auto.STUCK = True
            raise Stuck("遊戲不在畫面上，可能閃退了")
        time.sleep(0.03)
    raise Stuck("2 分鐘都走不到單人／多人")


def play(name, most, lose):
    import evolve
    steps = load(name)
    adbctl.connect()
    adbctl.kill_capture_loops()
    auto.CONNECTED = True
    wins = lost = fails = played = 0
    resumed, t0, tag = False, time.time(), f"自訂「{name}」"
    while played < most and not control.stopping():
        start = time.time()
        auto.log(f"{tag}：第 {played + 1} 場")
        try:
            if not resumed:
                if not enter(steps):
                    break
                auto.log(f"  選關 {time.time() - start:.1f} 秒")
            auto.RESULT = None
            auto.main(0 if resumed else 1, True)
            resumed = False
            if auto.RESULT is None and not control.stopping():
                raise Stuck("這場沒有打完")
        except Halt as e:
            auto.log(f"{tag}：{e}，停止。")
            sys.exit(1)
        except (Stuck, OSError, RuntimeError, subprocess.SubprocessError, cv2.error) as e:
            fails += 1
            auto.log(f"{tag}：卡住了（{e}），第 {fails} 次恢復。截圖：{auto.snapshot('custom')}")
            if fails >= MAX_FAIL:
                auto.log(f"{tag}：救了 {fails} 次還是卡住，停止。")
                sys.exit(1)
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
            auto.log(f"{tag}：這場 {time.time() - start:.0f} 秒，平均 {(time.time() - t0) / played:.0f} 秒，已過關 {wins} 場")
        elif auto.RESULT == "lose":
            lost += 1
            auto.log(f"{tag}：輸了（連輸 {lost} 場）")
            if lose == "stop" or lost >= MAX_LOSE:
                auto.log(f"{tag}：輸了 {lost} 場，停止。")
                sys.exit(1)
        else:
            break
        if played % 10 == 0 and evolve.memory() > MAX_MEM:
            auto.log(f"{tag}：BlueStacks 記憶體超過 {MAX_MEM} GB，請重開 BlueStacks 再執行，停止。")
            sys.exit(1)
    auto.log(f"{tag}：這次過關 {wins} 場，結束。")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if "=" not in a]
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if not args:
        sys.exit(__doc__ + f"\n錄好的路線：{'、'.join(names()) or '還沒有'}")
    rec = args[0] == "record"
    name = args[1] if rec and len(args) > 1 else "" if rec else args[0]
    if rec and bad_name(name):
        sys.exit("名稱不能空白、不能全是數字，也不能有 \\ / : * ? \" < > | =")
    if not rec and name not in names():
        sys.exit(f"沒有「{name}」這條路線，錄好的有：{'、'.join(names()) or '還沒有'}")
    if opt.get("helper", "own") not in ("own", "top") or opt.get("lose", "retry") not in ("retry", "stop"):
        sys.exit("helper 只能是 own 或 top，lose 只能是 retry 或 stop")
    control.begin()
    auto.MODE, bot.STAGE_AIM = "custom", None
    auto.FLOWS["custom"]["helper"] = "cleared_top" if opt.get("helper") == "top" else "own"
    auto.TEAM = auto.team_arg(sys.argv[1:])
    if rec:
        record(name)
    else:
        play(name, int(args[1]) if len(args) > 1 else 99999, opt.get("lose", "retry"))
