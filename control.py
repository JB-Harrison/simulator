"""操作視窗（gui.pyw）和打關腳本之間的控制：暫停、打完這場就停、目前是誰在跑。都用 log/ 裡的小檔案溝通。"""
import atexit
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PAUSE = os.path.join(HERE, "log", "pause")
STOP = os.path.join(HERE, "log", "stop_after")
RUN = os.path.join(HERE, "log", "run.json")


def flag(path, on):
    if on:
        open(path, "w").close()
    elif os.path.exists(path):
        os.remove(path)


def alive(pid):
    """這個編號的程式還在跑，而且是 python（編號可能被別的程式撿去用）。"""
    import ctypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.OpenProcess(0x1000, False, int(pid)))
    if not h.value:
        return False
    code, n = ctypes.c_ulong(), ctypes.c_ulong(500)
    name = ctypes.create_unicode_buffer(500)
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(n))
    k.CloseHandle(h)
    return code.value == 259 and "python" in os.path.basename(name.value).lower()


def running():
    """正在跑的腳本：dict(pid, args, start, log)，沒有就 None。"""
    try:
        with open(RUN, encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, ValueError):
        return None
    return r if alive(r["pid"]) else None


def begin():
    """腳本開始時呼叫：登記自己，同時只准一個腳本在操作遊戲。"""
    r = running()
    if r and r["pid"] != os.getpid():
        sys.exit(f"已經有腳本在跑（{' '.join(r['args'])}），先停掉它再開始。")
    flag(PAUSE, False)
    flag(STOP, False)
    with open(RUN, "w", encoding="utf-8") as f:
        json.dump(dict(pid=os.getpid(), args=[os.path.basename(sys.argv[0])] + sys.argv[1:], start=time.time(),
                       log=os.environ.get("RUN_LOG", "")), f, ensure_ascii=False)
    atexit.register(end)


def end():
    flag(RUN, False)
    flag(PAUSE, False)
    flag(STOP, False)


def stopping():
    """使用者按了「打完這場停」。"""
    return os.path.exists(STOP)


def wait_if_paused():
    """暫停中就在這裡等，回傳停了幾秒（沒暫停是 0）。只在兩發之間呼叫，不會停在拖曳到一半。"""
    if not os.path.exists(PAUSE):
        return 0.0
    import adbctl
    t = time.time()
    print(time.strftime("%H:%M:%S"), "⏸ 暫停", flush=True)
    adbctl.pause_stream()
    while os.path.exists(PAUSE):
        time.sleep(0.2)
    adbctl.resume_stream()
    print(time.strftime("%H:%M:%S"), "▶ 繼續", flush=True)
    return time.time() - t
