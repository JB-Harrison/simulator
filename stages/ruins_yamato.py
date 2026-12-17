"""歷戰遺址 大和武。依據：docs/歷戰遺址_大和武.md，Lv1 照通關影片的打法（YouTube cz6ntk_77IY）。"""
from stages.ruins import INFO, Stage, find_enemies

WIPE = {1: 6, 2: 8, 3: 8, 4: 5}    # 青鬼倒數歸零就全滅：每一小關最多幾發


class Play(Stage):
    again = 0.35
    jam = 60                       # 影片：斜射進青鬼和藍帽小怪之間，卡在原地打到兩隻都倒。126 發實測：直接進縫平均 1.37 隻、沒卡到 0.71 隻
    jam_wall = (4,)                # 第 4 小關青鬼落單，卡牠和牆之間
    jam_last = True                # 只剩一隻青鬼時沒有另一隻可以夾，卡牠和牆之間（23:55 輸在這裡）
    wall_gap = False               # 使用者指示：卡在兩隻怪之間就好，不用特別撞牆
    boss_jam = 70                  # 使用者：卡王的縫、打王的弱點扣很多血。影片王第 2 戰也是卡王和右牆，一發 23～42 下
    weak_w = 3.0
    weak_r = 110                   # 王是方形，球心碰到邊時離標記比較遠
    finish = 0.4                   # 實測一發打掉王 24～45% 的血
    ally = 0.15                    # 33 發實測：整體看撞隊友和傷害無關（要看撞誰，見 ally_by）
    first_box = (87, 94, 134, -6, -18)      # 青鬼比一般小怪小一圈（22 發錄影擬合，99 發實際傷害驗證）
    spread = 4                     # 99 發實測：預測和實際傷害的相關 0.71
    kill = 1.0                     # 第 3 小關 8 隻同時攻擊一次掉 4～5 成血：要先打倒幾隻，不要平均打
    hit_dmg = 0.1                  # 33 發實測：打一下約掉 0.1 隻的血

    first = ["first_aooni"]        # 青鬼右下倒數歸零會全滅（HP 9 成也一樣），一定要先打倒
    first_again = 0.7

    def __init__(self, lv):
        super().__init__(lv)
        # Lv1 的第 1、2 格（成吉思汗）沒有反傷害壁；Lv3 全隊都沒有
        if lv == 1:
            # 58 發實測：撞到第 3、4 格平均多 0.08 隻的傷害，第 1、2 格沒有差
            self.ally_by = (0.05, 0.05, 0.6, 0.6)
        self.wall_cost = {1: (5, 5, 0, 0), 3: (2.5,) * 4}.get(lv, (3,) * 4)      # 錄影：碰一次掉 7%

    def rush(self, n, shot):
        left = WIPE.get(n, 99) - shot + 1                      # 青鬼倒數歸零前還剩幾發（含這一發）
        if left <= 1:
            return 8.0
        # 只有青鬼倒數會全滅，藍帽小怪不會：青鬼剩的血來不及打完時，提早集中打青鬼
        tight = INFO.get("rev_hp", 0) / 0.5 / left             # 一發大約能打掉青鬼 0.5 隻份
        if left <= 2:
            return 5.0                                         # 倒數剩兩發：先打青鬼，藍帽小怪不會全滅
        return 3.4 if tight >= 0.9 or left <= 3 else 2.8 if tight >= 0.5 else 2.0

    def wall(self, b, g, r):
        return (b > 200) & (r < 190) & (b - r > 70)    # 水藍色

    def cross(self, n, main):
        # 攻略：王左下的倒數是十字雷射，每 3 回合一次。中心比王的中心偏左下（攻略圖和第 6 小關截圖量的）
        if n >= 6:
            x, y = main[-1][:2]                        # 第 7 小關有大鬼和王兩隻，王在最後
            return (x - 108, y + 25, 110, 120)

    def boss_boxes(self, n):
        # 19 發錄影擬合：王是方形，比原本以為的圓 130 大很多，離牆只剩 20～30 像素，球進去就卡住
        ogre, mid, boss = (168, 172, 204, 8, -16), (155, 192, 245, -28, -5), (192, 180, 248, -14, 12)
        return {4: (ogre,), 5: (mid,), 6: (boss,), 7: (ogre, boss), 8: (boss,)}.get(n, ())

    def weak_slots(self, n):
        # 34 張實戰截圖量的
        return {4: ((-58, -132),), 5: ((-83, -88), (-85, 123), (118, 14)),
                6: ((76, -141), (91, 146), (-144, 0)), 7: ((76, -141), (91, 146), (-144, 0)), 8: ((76, -141), (91, 146), (-144, 0))}.get(n, ())

    def stay(self, n, slot):
        if self.lv == 1 and n == 4:
            return (0, 800, 450, 1150)                 # 攻略、影片：收在左下，下一關從中王下方夾進王和下牆之間
        if self.lv == 1 and n == 5:
            return (0, 1000, 500, 1150)                # 影片：停在中王正下方，往上打就夾住連打
        if self.lv == 1 and n == 6:
            return (0, 750, 900, 1150)                 # 影片：停在下方，下一戰從左下斜射進王和右上牆角
        if self.lv == 1 and n == 7:
            return (0, 150, 900, 650)                  # 影片：停在上方，最後一戰王在下面
        if n == 6 or (n == 7 and self.lv < 3):
            return (490, 150, 900, 425)                # 攻略：停在右上，十字雷射打不到的那一塊
        if n == 5 and self.lv > 1:
            return (0, 800, 900, 1200)                 # 中王從下方打

    def ss(self, n, shot, hp, img, slot):
        if n == 4:
            # 影片第 4 小關沒放 SS，4 個都留到王第 2、3 戰。只有快來不及打倒青鬼時才放
            late = shot >= WIPE[4] - 1 and find_enemies(img, [])[2]
            return "青鬼快全滅倒數，再不打倒就輸" if late else ""
        if n < 4:
            return ""
        if n == 7 and slot == 3 and self.lv == 1:
            return "影片：王第 2 戰放第 4 格"
        return super().ss(n, shot, hp, img, slot)
