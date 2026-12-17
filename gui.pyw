"""操作視窗：選腳本、選關卡、開始／暫停／停止。點兩下 gui.pyw 就會打開。
關掉視窗不會停掉正在打的腳本，重新打開會接回來。"""
import ctypes
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import control  # noqa: E402

NO_WINDOW = 0x08000000
PY = os.path.join(os.path.dirname(sys.executable), "python.exe")
FONT = "Microsoft JhengHei UI"
RUINS = ["伊邪那岐", "伊邪那美", "櫛田", "月讀", "大和武"]
ELEMENTS = {"火": "fire", "水": "water", "木": "wood", "光": "light", "闇": "dark"}
NEW, HERE_MODE = "new", "here"
# 每個腳本：名稱、說明、關卡選項
SERIES = {
    "evolve": ("強化進化", "追求所有獸神龍，用目前的隊伍，幫手選自己"),
    "tower": ("霸者之塔", "一次編組前三名，幫手選自己，輸了重打同一層"),
    "mikai": ("未開之大地", "一次編組前三名，幫手選過關怪物最上面那一個，輸了就停"),
    "training": ("訓練冒險", "用目前的隊伍，幫手選自己，輸了重打"),
    "bonus": ("獎勵關卡", "訓練冒險裡的獎勵關卡，用目前的隊伍，輸了重打"),
    "ruins": ("歷戰遺址", "遊戲指定隊伍，已經過關的會跳過，輸了換下一個"),
}


def command(series, v):
    """把畫面上的選擇變成要執行的指令（不含 python）。"""
    n = [str(v["most"])] if v["most"] else []
    if series == "evolve":
        if v["mode"] == "cycle":
            return ["evolve.py", f"each={v['each']}"] + (["reset"] if v["reset"] else []) + n
        return ["evolve.py", f"only={ELEMENTS[v['element']]}"] + n
    if series == "ruins":
        pairs = [(v["stage"], v["lv"])] if v["mode"] == "pick" else [(s, lv) for lv in (1, 2, 3) for s in RUINS]
        return ["ruins.py"] + [str(x) for p in pairs for x in p]
    keep = ["keep"] if series in ("tower", "mikai") and v["keep"] else []
    if v["mode"] == HERE_MODE:
        return ["auto.py", series, "here"] + keep
    return ["auto.py", series] + (n or ["9999"]) + keep


class App:
    def __init__(self, root):
        self.root, self.log_path, self.log_pos = root, None, 0
        self.wins = self.losses = 0
        self.now, self.memory, self.proc = "", "", None
        self.trouble, self.was_running = "", False          # 不是正常結束時的原因
        root.title("怪物彈珠自動打關")
        root.minsize(760, 640)
        st = ttk.Style()
        for w in ("TLabel", "TButton", "TRadiobutton", "TCheckbutton", "TLabelframe.Label", "TCombobox", "TSpinbox"):
            st.configure(w, font=(FONT, 10))
        st.configure("Big.TLabel", font=(FONT, 15, "bold"))
        st.configure("Hint.TLabel", foreground="#666")
        st.configure("Go.TButton", font=(FONT, 11, "bold"), padding=(14, 7))
        st.configure("Act.TButton", font=(FONT, 11), padding=(14, 7))
        body = ttk.Frame(root, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(3, weight=1)

        # 狀態
        top = ttk.Frame(body)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self.state = ttk.Label(top, style="Big.TLabel")
        self.state.pack(anchor="w")
        self.detail = ttk.Label(top)
        self.detail.pack(anchor="w", pady=(3, 0))

        # 腳本
        box = ttk.Labelframe(body, text="腳本", padding=10)
        box.grid(row=1, column=0, sticky="ns", padx=(0, 10))
        self.series = tk.StringVar(value="evolve")
        self.inputs = []
        for k, (name, _) in SERIES.items():
            b = ttk.Radiobutton(box, text=name, value=k, variable=self.series, command=self.show_options)
            b.pack(anchor="w", pady=3)
            self.inputs.append(b)

        # 關卡
        self.opt = ttk.Labelframe(body, text="關卡", padding=10)
        self.opt.grid(row=1, column=1, sticky="nsew")
        self.mode = tk.StringVar()
        self.each, self.most = tk.StringVar(value="10"), tk.StringVar(value="")
        self.element, self.stage, self.lv = tk.StringVar(value="闇"), tk.StringVar(value=RUINS[0]), tk.StringVar(value="1")
        self.reset, self.keep = tk.BooleanVar(), tk.BooleanVar()

        # 按鈕
        bar = ttk.Frame(body)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=12)
        self.b_go = ttk.Button(bar, text="開始", style="Go.TButton", command=self.start)
        self.b_pause = ttk.Button(bar, text="暫停", style="Act.TButton", command=self.pause)
        self.b_after = ttk.Button(bar, text="打完這場停", style="Act.TButton", command=self.stop_after)
        self.b_kill = ttk.Button(bar, text="立刻停止", style="Act.TButton", command=self.kill)
        for b in (self.b_go, self.b_pause, self.b_after, self.b_kill):
            b.pack(side="left", padx=(0, 8))

        # 紀錄
        logs = ttk.Labelframe(body, text="紀錄", padding=6)
        logs.grid(row=3, column=0, columnspan=2, sticky="nsew")
        self.text = tk.Text(logs, height=14, font=(FONT, 9), wrap="none", state="disabled", relief="flat", background="#fafafa")
        bar2 = ttk.Scrollbar(logs, command=self.text.yview)
        self.text.configure(yscrollcommand=bar2.set)
        bar2.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)

        self.show_options()
        threading.Thread(target=self.watch_memory, daemon=True).start()
        self.tick()

    # ---- 關卡選項 ----
    def show_options(self):
        for w in self.opt.winfo_children():
            w.destroy()
        self.opts, s = [], self.series.get()
        ttk.Label(self.opt, text=SERIES[s][1], style="Hint.TLabel").pack(anchor="w", pady=(0, 8))
        if s == "evolve":
            self.mode.set("cycle")
            r = self.radio("火水木光闇輪流，每種打", "cycle")
            self.add(ttk.Spinbox(r, from_=1, to=999, width=5, textvariable=self.each))
            ttk.Label(r, text="場").pack(side="left")
            r = self.radio("只打一種屬性", "pick")
            self.add(ttk.Combobox(r, values=list(ELEMENTS), width=4, state="readonly", textvariable=self.element))
            self.check("輪流的進度從頭算（不勾＝接著上次打）", self.reset)
            self.limit()
        elif s == "ruins":
            self.mode.set("pick")
            r = self.radio("指定關卡", "pick")
            self.add(ttk.Combobox(r, values=RUINS, width=10, state="readonly", textvariable=self.stage))
            ttk.Label(r, text="等級").pack(side="left", padx=(6, 0))
            self.add(ttk.Combobox(r, values=["1", "2", "3"], width=3, state="readonly", textvariable=self.lv))
            self.radio("沒過的全部打一遍（Lv1 → Lv2 → Lv3）", NEW)
        else:
            self.mode.set(NEW)
            self.radio("NEW 的一直打，打到破完", NEW)
            self.radio("指定關卡：我先在遊戲裡點到那一關，打這一場", HERE_MODE)
            ttk.Label(self.opt, text="停在單人／多人、選擇幫手或出擊的畫面，再按開始", style="Hint.TLabel").pack(anchor="w", padx=(22, 0))
            if s in ("tower", "mikai"):
                self.check("第一場用現在編好的隊伍，不重新編組", self.keep)
            self.limit()
        self.refresh()

    def radio(self, text, value):
        r = ttk.Frame(self.opt)
        r.pack(anchor="w", pady=2)
        b = ttk.Radiobutton(r, text=text, value=value, variable=self.mode)
        b.pack(side="left")
        self.opts.append(b)
        return r

    def add(self, w):
        w.pack(side="left", padx=4)
        self.opts.append(w)

    def check(self, text, var):
        b = ttk.Checkbutton(self.opt, text=text, variable=var)
        b.pack(anchor="w", pady=(6, 2))
        self.opts.append(b)

    def limit(self):
        r = ttk.Frame(self.opt)
        r.pack(anchor="w", pady=(6, 0))
        ttk.Label(r, text="最多打").pack(side="left")
        self.add(ttk.Spinbox(r, from_=1, to=9999, width=6, textvariable=self.most))
        ttk.Label(r, text="場（空白＝不限，打到體力不夠）").pack(side="left")

    # ---- 按鈕 ----
    def start(self):
        try:
            v = dict(mode=self.mode.get(), each=int(self.each.get() or 10), most=int(self.most.get() or 0),
                     element=self.element.get(), stage=self.stage.get(), lv=self.lv.get(),
                     reset=self.reset.get(), keep=self.keep.get())
            if v["each"] < 1 or v["most"] < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("場數不對", "場數請填正整數，或留空白。")
            return
        if control.running():
            return
        self.reset.set(False)
        os.makedirs("log", exist_ok=True)
        path = os.path.join(HERE, "log", "gui_run.log")
        env = dict(os.environ, RUN_LOG=path, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with open(path, "wb") as out:
            self.proc = subprocess.Popen([PY] + command(self.series.get(), v), stdout=out, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env, creationflags=NO_WINDOW)
        self.follow(path)
        self.refresh()

    def pause(self):
        control.flag(control.PAUSE, not os.path.exists(control.PAUSE))
        self.refresh()

    def stop_after(self):
        control.flag(control.STOP, not os.path.exists(control.STOP))
        self.refresh()

    def kill(self):
        r = control.running()
        if not r or not messagebox.askyesno("立刻停止", "現在就停掉腳本？\n遊戲會留在目前的畫面，打到一半的關卡不會放棄。"):
            return
        subprocess.run(["taskkill", "/PID", str(r["pid"]), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
        control.end()
        self.was_running = False
        # 可能停在拖曳到一半：把手指放開，並清掉模擬器裡的錄影
        subprocess.Popen([PY, "-c", "import adbctl; adbctl.touch_up(); adbctl.kill_capture_loops()"], creationflags=NO_WINDOW)
        self.refresh()

    # ---- 狀態 ----
    def follow(self, path):
        self.log_path, self.log_pos, self.wins, self.losses, self.now = path, 0, 0, 0, ""
        self.trouble = ""
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def read_log(self):
        try:
            with open(self.log_path, "rb") as f:
                f.seek(self.log_pos)
                data = f.read()
        except (OSError, TypeError):
            return
        data = data[:data.rfind(b"\n") + 1]              # 只拿完整的行
        if not data:
            return
        self.log_pos += len(data)
        lines = data.decode("utf-8", "replace").splitlines()
        for s in lines:
            self.wins += bool(re.search(r"第 \d+ 場過關", s))
            self.losses += "HP 歸零" in s or "再次挑戰？" in s
            m = re.search(r"(上級［.］\S+|歷戰遺址 \S+ Lv\d)", s)
            if m:
                self.now = m[1]
        bottom = self.text.yview()[1] > 0.99
        self.text.configure(state="normal")
        self.text.insert("end", "\n".join(lines) + "\n")
        extra = int(self.text.index("end").split(".")[0]) - 1500
        if extra > 0:
            self.text.delete("1.0", f"{extra}.0")
        self.text.configure(state="disabled")
        if bottom:
            self.text.see("end")

    def refresh(self):
        r = control.running()
        starting = not r and self.proc is not None and self.proc.poll() is None
        paused, after = os.path.exists(control.PAUSE), os.path.exists(control.STOP)
        if r:
            name = {"evolve.py": "強化進化", "ruins.py": "歷戰遺址"}.get(r["args"][0]) or SERIES.get((r["args"] + ["tower"])[1], ("",))[0]
            what = f"{name} {self.now}".strip()
            self.state.configure(text=("已暫停：" if paused else "這場打完就停：" if after else "執行中：") + what,
                                 foreground="#b36b00" if paused or after else "#0a7a34")
            m = int(time.time() - r["start"]) // 60
            count = f"過關 {self.wins} 場，輸 {self.losses} 場" if r["log"] else "不是從這裡啟動的，看不到紀錄"
            self.detail.configure(text=f"{count}　已執行 {m // 60} 小時 {m % 60} 分{self.memory}")
        else:
            self.state.configure(text="啟動中…" if starting else f"停下來了：{self.trouble}" if self.trouble else "沒有在跑",
                                 foreground="#c0392b" if self.trouble and not starting else "#333")
            self.detail.configure(text=(f"上次過關 {self.wins} 場，輸 {self.losses} 場" if self.log_path else "選好腳本和關卡，按開始") + self.memory)
        busy = bool(r or starting)
        for w in self.inputs + self.opts:
            on = "readonly" if isinstance(w, ttk.Combobox) else "normal"
            w.configure(state="disabled" if busy else on)
        self.b_go.configure(state="disabled" if busy else "normal")
        for b in (self.b_pause, self.b_after, self.b_kill):
            b.configure(state="normal" if r else "disabled")
        self.b_pause.configure(text="繼續" if paused and r else "暫停")
        self.b_after.configure(text="取消打完停" if after and r else "打完這場停")

    def tick(self):
        r = control.running()
        if r and r["log"] and r["log"] != self.log_path:     # 視窗重開：接回正在跑的
            self.follow(r["log"])
        self.read_log()
        busy = bool(r) or (self.proc is not None and self.proc.poll() is None)
        if self.was_running and not busy:
            self.finished()
        self.was_running = busy
        self.refresh()
        self.root.after(1000, self.tick)

    def finished(self):
        """腳本結束：正常打完就算了，出問題停下來的話用紅字寫原因、響一聲、工作列閃爍。"""
        lines = [s for s in self.text.get("1.0", "end").splitlines() if s.strip()]
        last = lines[-1] if lines else "沒有留下紀錄"
        if re.search(r"，結束。|這批打完|體力|達到上限|找不到 NEW", last):
            return
        self.trouble = re.sub(r"^[\d:]+ |截圖：.*", "", last)[:60]
        self.root.bell()
        ctypes.windll.user32.FlashWindow(ctypes.windll.user32.GetParent(self.root.winfo_id()), True)

    def watch_memory(self):
        while True:
            try:
                o = subprocess.run(["powershell", "-NoProfile", "-Command",
                                    "(Get-Process HD-Player -EA Stop | Measure-Object PrivateMemorySize64 -Sum).Sum/1GB"],
                                   capture_output=True, text=True, creationflags=NO_WINDOW).stdout.strip()
                self.memory = f"　BlueStacks 記憶體 {float(o):.0f} GB"
            except ValueError:
                self.memory = "　BlueStacks 沒有開"
            time.sleep(30)


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except OSError:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()
