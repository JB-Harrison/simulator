"""adb 操作 BlueStacks 的小工具：截圖、點擊、拖曳。"""
import gzip
import socket
import struct
import shutil
import subprocess
import time

import cv2
import numpy as np

ADB = r"C:\Users\a0989\AppData\Local\Android\Sdk\platform-tools\adb.exe"


def _serial():
    """BlueStacks 重開後代號可能變：哪個連得上就用哪個，都沒有就重新連線。"""
    for _ in range(2):
        out = subprocess.run([ADB, "devices"], capture_output=True, text=True).stdout
        up = [x.split()[0] for x in out.splitlines()[1:] if x.split()[1:2] == ["device"]]
        for s in ("emulator-5554", "127.0.0.1:5555"):
            if s in up:
                return s
        subprocess.run([ADB, "connect", "127.0.0.1:5555"], capture_output=True)
    return "emulator-5554"


SERIAL = _serial()


def adb(*args, capture=False):
    cmd = [ADB, "-s", SERIAL, *args]
    if capture:
        return subprocess.run(cmd, capture_output=True, check=True).stdout
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def connect():
    subprocess.run([ADB, "connect", SERIAL], capture_output=True)


class _FrameStream:
    """背景持續截圖：模擬器裡一直 screencap | gzip -1，這裡一直解壓，隨時保留最新一張。"""
    NEED = 900 * 1600 * 4 + 16

    def __init__(self):
        import threading
        self.lock = threading.Condition()
        self.latest = None          # (收到的時間, 影像)
        self.alive = True
        self.paused = False
        self.proc = self.conn = None
        self.use_net = True
        threading.Thread(target=self._run, daemon=True).start()

    def pause(self):
        """集氣時暫停，讓集氣條的串流跑得更快。"""
        self.paused = True
        self._close()

    def _close(self):
        for x, f in ((self.conn, "close"), (self.proc, "kill")):
            try:
                if x:
                    getattr(x, f)()
            except OSError:
                pass

    def _open(self):
        """開始連續截圖，回傳「讀一段資料」的函式。
        優先讓模擬器走本機網路直接傳（只綁 127.0.0.1，每張約 0.20 秒），連不上才用 adb（約 0.26 秒）。"""
        loop = "while screencap | gzip -1; do :; done"
        self.conn = None
        if self.use_net:
            srv = socket.socket()
            try:
                srv.bind(("127.0.0.1", 0))
                srv.listen(1)
                srv.settimeout(3)
                self.proc = subprocess.Popen([ADB, "-s", SERIAL, "shell", f"{loop} | nc 10.0.2.2 {srv.getsockname()[1]}"],
                                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.conn, _ = srv.accept()
                self.conn.settimeout(4)
                return lambda: self.conn.recv(1 << 18)
            except OSError:
                self.use_net = False
                self._close()
                self.conn = None
            finally:
                srv.close()
        self.proc = subprocess.Popen([ADB, "-s", SERIAL, "exec-out", loop],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return lambda: self.proc.stdout.read1(1 << 18)

    def resume(self):
        self.paused = False

    def _run(self):
        import zlib
        while self.alive:
            if self.paused:
                time.sleep(0.05)
                continue
            read = self._open()
            d, buf = zlib.decompressobj(31), bytearray()
            try:
                while self.alive:
                    data = read()
                    if not data:
                        break
                    while data:
                        buf += d.decompress(data)
                        if d.eof:
                            data, d = d.unused_data, zlib.decompressobj(31)
                        else:
                            data = b""
                    while len(buf) >= self.NEED:
                        raw = bytes(buf[:self.NEED]); del buf[:self.NEED]
                        px = np.frombuffer(raw, np.uint8, offset=16).reshape(1600, 900, 4)
                        img = cv2.cvtColor(px, cv2.COLOR_RGBA2BGR)
                        with self.lock:
                            self.latest = (time.time(), img)
                            self.lock.notify_all()
            except Exception:
                pass
            finally:
                self._close()
            if not self.paused:
                time.sleep(0.2)

    def get(self, newer_than, timeout=3.0):
        end = time.time() + timeout
        with self.lock:
            while self.latest is None or self.latest[0] <= newer_than:
                left = end - time.time()
                if left <= 0:
                    return None
                self.lock.wait(left)
            self.last_given = self.latest[0]
            return self.latest[1]

    last_given = 0.0


class _VideoStream(_FrameStream):
    """背景錄影串流：模擬器用 screenrecord 一直送 H.264 影片，電腦這邊用 ffmpeg 解開，隨時保留最新一張。
    每秒約 40 張、延遲約 0.15 秒。一直 screencap 每張會讓 BlueStacks 漏約 1.6 MB（每小時 23 GB），這樣幾乎不會。"""
    FRAME = 900 * 1600 * 3
    GAP = 0.15                  # 兩次給的畫面至少隔這麼久，「連續兩張沒動＝停住」的判斷才有意義
    REC = "screenrecord --output-format=h264 --bit-rate 12M --size 900x1600 -"
    # 不能加 -fflags nobuffer：會把開頭的關鍵影格丟掉，要等十幾秒才有第一張
    DEC = ("ffmpeg -loglevel quiet -flags low_delay -threads 1 -probesize 32 -analyzeduration 0 -f h264 -i pipe:0 "
           "-fps_mode passthrough -f rawvideo -pix_fmt bgr24 pipe:1").split()
    given_at = 0.0

    def _run(self):
        import threading
        while self.alive:
            if self.paused:
                time.sleep(0.02)
                continue
            rec = dec = None
            try:
                rec = self.proc = subprocess.Popen([ADB, "-s", SERIAL, "exec-out", self.REC], stdin=subprocess.DEVNULL,
                                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                dec = subprocess.Popen(self.DEC, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                threading.Thread(target=self._feed, args=(rec, dec), daemon=True).start()
                while self.alive and not self.paused:
                    buf = dec.stdout.read(self.FRAME)
                    if len(buf) < self.FRAME:
                        break                            # screenrecord 最多錄 3 分鐘，結束就重開
                    img = np.frombuffer(buf, np.uint8).reshape(1600, 900, 3).copy()
                    with self.lock:
                        self.latest = (time.time(), img)
                        self.lock.notify_all()
            except Exception:
                time.sleep(0.2)
            finally:
                for x in (rec, dec):
                    if x:
                        x.kill()
                        x.wait()

    @staticmethod
    def _feed(rec, dec):
        """把影片餵給 ffmpeg。解碼器要看到下一張的開頭才會吐出這一張，
        所以畫面靜止（沒有新資料）時補一個分隔記號，把最後一張推出來。"""
        import threading
        lock, last = threading.Lock(), [0.0, False]

        def flush():
            while dec.poll() is None:
                time.sleep(0.01)
                with lock:
                    if last[1] and time.time() - last[0] > 0.04:
                        last[1] = False
                        try:
                            dec.stdin.write(b"\0\0\0\1\x09\xf0" * 2)
                            dec.stdin.flush()
                        except (OSError, ValueError):
                            return
        threading.Thread(target=flush, daemon=True).start()
        try:
            while True:
                data = rec.stdout.read1(1 << 16)
                if not data:
                    break
                with lock:
                    dec.stdin.write(data)
                    dec.stdin.flush()
                    last[:] = [time.time(), True]
        except (OSError, ValueError):
            pass
        with lock:
            try:
                dec.stdin.close()
            except OSError:
                pass

    def get(self, newer_than, timeout=0.8):
        """畫面靜止時不會有新的一張，0.8 秒沒有就回傳 None（由 screenshot 另外拍一張確認）。"""
        time.sleep(max(0.0, self.given_at + self.GAP - time.time()))
        img = super().get(newer_than, timeout)
        self.given_at = time.time()
        return img


_stream = None


def screenshot(fresh=True):
    """fresh=True：等一張「呼叫之後才拍」的畫面（點了按鈕之後要看結果時用）。
    fresh=False：拿手上最新的一張（戰鬥中一直看畫面時用，幾乎不用等）。"""
    global _stream
    if _stream is None:
        _stream = (_VideoStream if shutil.which("ffmpeg") else _FrameStream)()      # 沒裝 ffmpeg 才用舊的
        _stream.get(time.time() - 1, 3)                                              # 等第一張
    now = time.time()
    # fresh=False 也不重複給同一張：至少要比上次給的新
    img = _stream.get(now + 0.25 if fresh else max(now - 0.6, _stream.last_given))
    if img is not None:
        return img
    return _screenshot_direct()


def _screenshot_direct():
    """回傳 BGR 影像（900x1600）。
    用原始畫面 + gzip -1 壓縮傳回來（約 0.5 秒），比 PNG（約 0.75 秒）快；失敗時退回 PNG。"""
    try:
        raw = gzip.decompress(adb("exec-out", "screencap | gzip -1", capture=True))
        w, h = struct.unpack_from("<II", raw, 0)
        px = np.frombuffer(raw, np.uint8, count=w * h * 4, offset=len(raw) - w * h * 4)
        return cv2.cvtColor(px.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
    except Exception:
        raw = adb("exec-out", "screencap", "-p", capture=True)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("截圖失敗")
        return img


def tap(x, y):
    # 遊戲吃不到瞬間的 tap，改成按住約 0.15 秒
    swipe(x, y, x + 1, y + 1, 150)


def quick_tap(x, y, hold=0.07):
    """直接寫觸控裝置的點擊：不用等 input 指令啟動（約 0.5 秒），按住 0.07 秒就放開。"""
    touch_down(x, y)
    time.sleep(hold)
    touch_up()


def swipe(x1, y1, x2, y2, ms=400):
    adb("shell", "input", "swipe", str(int(x1)), str(int(y1)),
        str(int(x2)), str(int(y2)), str(int(ms)))


# ---- 直接對 BlueStacks Virtual Touch 送觸控事件，可以自己決定何時放開 ----
TOUCH_DEV = "/dev/input/event4"
SCREEN_W, SCREEN_H = 900, 1600


def _raw(x, y):
    # 實測：畫面 X ↔ 原始 Y（同向），畫面 Y ↔ 原始 X（反向），範圍 0..32767
    rx = int((SCREEN_H - y) / SCREEN_H * 32767)
    ry = int(x / SCREEN_W * 32767)
    return rx, ry


_pipe = None


def _send(events):
    """觸控事件直接寫進觸控裝置（常駐的 cat 通道），約 4 毫秒就到。
    以前用 sendevent，每個事件要另開一個程式（約 55 毫秒），放開會晚 0.15 秒以上，集氣常常錯過滿格。"""
    global _pipe
    data = b"".join(struct.pack("<qqHHi", 0, 0, t, c, v) for t, c, v in events)     # 64 位元的 input_event
    for _ in range(2):
        if _pipe is None or _pipe.poll() is not None:
            _pipe = subprocess.Popen([ADB, "-s", SERIAL, "exec-in", f"cat > {TOUCH_DEV}"],
                                     stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.3)                     # 等通道接好
        try:
            _pipe.stdin.write(data)
            _pipe.stdin.flush()
            return
        except OSError:
            _pipe = None


def warm_touch():
    """先把觸控通道接好（第一次要 0.3 秒）。"""
    _send([])


def touch_down(x, y):
    rx, ry = _raw(x, y)
    _send([(3, 57, 9), (3, 53, rx), (3, 54, ry), (1, 330, 1), (0, 0, 0)])


def touch_move(x, y):
    rx, ry = _raw(x, y)
    _send([(3, 53, rx), (3, 54, ry), (0, 0, 0)])


def touch_up():
    _send([(3, 57, -1), (1, 330, 0), (0, 0, 0)])


def circle(cx=450, cy=640, r=260, steps=10, ms=70):
    """在畫面上畫一圈（用一串連續的短拖曳近似），撿掉落的金幣。"""
    import math
    pts = [(cx + r * math.cos(2 * math.pi * i / steps),
            cy + r * math.sin(2 * math.pi * i / steps)) for i in range(steps + 1)]
    cmds = "; ".join(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {ms}"
                     for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
    adb("shell", cmds)


def find(img, template, threshold=0.8):
    """模板比對，找到回傳中心點 (x, y)，否則 None。"""
    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < threshold:
        return None
    h, w = template.shape[:2]
    return loc[0] + w // 2, loc[1] + h // 2


def wait_and_tap(template, timeout=30, threshold=0.8, interval=1.0):
    end = time.time() + timeout
    while time.time() < end:
        pos = find(screenshot(), template, threshold)
        if pos:
            tap(*pos)
            return True
        time.sleep(interval)
    return False


def pause_stream():
    if _stream:
        _stream.pause()


def resume_stream():
    if _stream:
        _stream.resume()


def kill_capture_loops():
    """清掉模擬器裡殘留的連續截圖迴圈（以前的版本關不乾淨，會越積越多拖慢截圖）。"""
    try:
        adb("shell", "pkill -9 -f 'screencap' ; pkill -9 screenrecord ; true", capture=True)
    except Exception:
        pass
