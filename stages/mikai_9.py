"""未開之大地 據點 9 專屬瞄準（只有這一關用，共通打法不受影響）。依據見 docs/未開之大地_據點9.md。

- 同一發要先撞骷髏小怪加攻擊力，再自己去撞大怪；隊友的友情技打不死大怪（使用者說明）。
- 大怪身體中間的倒數歸零會全滅，所以要優先打牠。
"""
import os
import cv2
import numpy as np
import bot

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITLE = cv2.imread(os.path.join(HERE, "tpl", "m9_title.png"))
SKULL = cv2.imread(os.path.join(HERE, "tpl", "skull.png"))
NAME = "據點 9（先撞骷髏小怪加攻擊力，再撞大怪）"
INFO = {}                  # 最近一次辨識結果


def is_stage(img):
    """選擇隊伍畫面的標題是不是「據點9」。"""
    return cv2.matchTemplate(img[330:720], TITLE, cv2.TM_CCOEFF_NORMED).max() > 0.97          # 據點 7 的相似度有 0.93


def find_enemies(img, allies):
    """回傳 (所有敵人, 大怪)。大怪腳下沒有血條、身上有 3～4 個倒數數字，用數字群定位。"""
    small = bot.detect_enemies(img)
    left = [d for d in bot.detect_digits(img)
            if not any(bot._near(d, e, 115) for e in small) and not any(bot._near(d, p, 80) for p in allies)]
    groups = []
    for d in left:                                   # 相距 270 像素內的數字算同一隻
        hit = [g for g in groups if any(bot._near(d, q, 270) for q in g)]
        groups = [g for g in groups if g not in hit] + [sum(hit, []) + [d]]
    boss, main = bot.boss_bar(img), []
    # 壓在身體上的數字黑邊認不全：放寬標準再數一次，附近有 2 個以上就當大怪
    loose = [d for d in bot.detect_digits(img, 0.3, 14) if not any(bot._near(d, p, 80) for p in allies)] if groups else []
    for k, g in enumerate(sorted(groups, key=len, reverse=True)):
        x, y = np.mean(g, axis=0)
        wide = max(np.ptp(g, axis=0)) > 100
        e = (float(x), float(y), bot.BOSS_R if wide or (boss and k == 0) else bot.ENEMY_R)
        small.append(e)
        if sum(bot._near(d, (x, y), 150) for d in loose) >= 2 or (boss and k == 0):
            main.append(e)
    return small, main


def skull_mobs(img, enemies):
    """身上有骷髏標記的小怪：撞到會加攻擊力。"""
    res = cv2.matchTemplate(img[180:1150], SKULL, cv2.TM_CCOEFF_NORMED)
    h, w = SKULL.shape[:2]
    marks = [(x + w // 2, y + h // 2 + 180) for (x, y), s in bot.peaks(res, 10, 40) if s > 0.7]
    return [e for e in enemies if any(bot._near(m, e, 85) for m in marks)]


def urgent_enemies(img, enemies, allies):
    """倒數剩 1（紅字）的敵人。數字可能被骷髏標記遮住一半，所以只看有沒有紅字。"""
    ones = [c for c, h, e, color in bot.digit_parts(img)
            if color == "紅" and h >= 26 and e > 0.35 and not any(bot._near(c, p, 75) for p in allies)]
    return [e for e in enemies if any(bot._near(c, e, e[2] + 35) for c in ones)]


def attack_value(start, dirs, enemies, main, urgent, pierce, buff):
    """每個方向對敵人的價值：先撞過骷髏小怪再撞大怪 4.5 分，沒加攻擊力就撞大怪 0.8 分（場上沒有骷髏小怪時 1.5 分），
    倒數 1 的小怪各 0.3 分。反射型撞到敵人會彈開，每彈一次路線越不準，打 7 折。"""
    out = np.zeros(len(dirs))
    if not enemies:
        return out
    x0, y0, x1, y1 = bot.BOUNDS
    lo, hi = np.array([x0, y0], float), np.array([x1, y1], float)
    pos = np.tile(np.clip(np.array(start[:2], float), lo, hi), (len(dirs), 1))
    d = np.array(dirs, float)
    c = np.array([e[:2] for e in enemies], float)
    is_main, is_buff = np.array([e in main for e in enemies]), np.array([e in buff for e in enemies])
    val = np.where(is_main, 1.5, np.where([e in urgent for e in enemies], 0.3, 0.0))
    r = np.array([bot.BALL_R + (max(e[2], 75) if m else e[2]) for e, m in zip(enemies, is_main)])
    r = np.minimum(r, np.maximum(1.0, np.hypot(*(c - pos[0]).T) - 4))
    seen, conf = np.zeros((len(dirs), len(enemies)), bool), np.ones(len(dirs))
    for _ in range(bot.PATH_LEN // 12):
        pos += d * 12
        over = (pos < lo) | (pos > hi)
        d[over] *= -1
        np.clip(pos, lo, hi, out=pos)
        rel = pos[:, None] - c[None]
        inside = (rel ** 2).sum(2) < r ** 2
        new = inside & ~seen
        out += (new * val).sum(1) * conf
        if is_buff.any():                                  # 大怪的分數看之前有沒有撞過骷髏小怪
            powered = (seen & is_buff).any(1)
            out += (new & is_main).any(1) * conf * np.where(powered, 3.0, -0.7)
        seen |= inside
        if not pierce:
            for j in np.where(inside.any(0))[0]:
                k = np.where(inside[:, j])[0]
                nrm = rel[k, j] / np.maximum(1e-6, np.linalg.norm(rel[k, j], axis=1))[:, None]
                dot = (d[k] * nrm).sum(1)
                hit = dot < 0                              # 正往敵人裡面走才彈開
                d[k[hit]] -= 2 * dot[hit][:, None] * nrm[hit]
                conf[k[hit]] *= 0.7
    return out


def aim(img, me, targets, balls):
    """和 bot.aim 一樣回傳 (射手, 目標, 方向, balls)。"""
    if not targets:
        return me, None, None, balls
    allies = [p[:2] for p in bot.locate_by_order(img).values()]
    enemies, main = find_enemies(img, allies)
    buff = skull_mobs(img, enemies) if main else []
    urgent = urgent_enemies(img, enemies, allies)
    pierce = bot.SHOOTER_TYPE == "貫通"
    INFO.update(enemies=enemies, main=main, buff=buff, urgent=urgent)
    value = attack_value(me, bot.DIRS, enemies, main, urgent, pierce, buff)
    attack = np.mean([np.roll(value, k) for k in range(-bot.SPREAD, bot.SPREAD + 1)], axis=0)    # 左右差 2 度的平均
    hits, sure, first, fidx, direct = bot.simulate_all(me, bot.DIRS, targets, [] if pierce else enemies)
    safe_hits, safe_sure = bot.worst_near(hits), bot.worst_near(sure)
    safe_direct = bot.worst_near(direct.astype(int)) > 0
    score = safe_sure + 0.3 * (safe_hits - safe_sure) + np.where((safe_hits >= 1) | (attack >= 1.5), attack, 0)
    key = score * 1e7 + hits * 1e4 - first
    if safe_direct.any():
        pool, how = safe_direct, "直接撞"
    elif direct.any():
        pool, how = direct, "直接撞（角度很窄）"
    else:
        pool, how = np.ones(len(bot.DIRS), bool), "被敵人擋住，用反彈"
    if main:       # 打得到大怪的反彈路線也一起比
        both = ((safe_hits >= 1) & (attack >= 0.7)) | (attack >= 1.5)
        if not pool[int(np.argmax(np.where(pool | both, key, -np.inf)))]:
            pool, how = pool | both, "反彈打大怪"
    i = int(np.argmax(np.where(pool, key, -np.inf)))
    big = "" if not main else "，大怪" + ("先撞小怪再打" if buff and attack[i] >= 1.5 else "打得到" if attack[i] >= 0.7 else "打不到")
    bot.LAST_AIM = f"據點9：{how}（撞 {hits[i]} 顆，差 2 度也有 {safe_hits[i]} 顆）{big}（{attack[i]:.1f}）"
    return me, (targets[int(fidx[i])] if hits[i] else None), tuple(bot.DIRS[i]), balls
