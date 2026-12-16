"""歷戰遺址 大和武。依據：docs/歷戰遺址_大和武.md"""
from stages.ruins import INFO, Stage


class Play(Stage):
    again = 0.35                   # 攻略：卡進青鬼和ハンシャイン之間連打，是主要傷害來源
    wall_gap = False               # 使用者指示：卡在兩隻怪之間就好，不用特別撞牆
    wedge = 0.3
    ally = 0.15                    # 33 發實測：整體看撞隊友和傷害無關（要看撞誰，見 ally_by）
    first_box = (87, 94, 134, -6, -18)      # 青鬼比一般小怪小一圈（22 發錄影擬合，99 發實際傷害驗證）
    spread = 4                     # 99 發實測：預測和實際傷害的相關 0.71
    kill = 1.0                     # 第 3 小關 8 隻同時攻擊一次掉 4～5 成血：要先打倒幾隻，不要平均打
    hit_dmg = 0.1                  # 33 發實測：打一下約掉 0.1 隻的血，預測下數和實際傷害相關 0.65～0.91

    first = ["first_aooni"]        # 實戰：青鬼右下倒數歸零會全滅（HP 9 成也一樣），一定要先打倒
    first_again = 0.7

    def __init__(self, lv):
        super().__init__(lv)
        # Lv1 的第 1、2 格（成吉思汗）沒有反傷害壁；Lv3 全隊都沒有
        if lv == 1:
            # 58 發實測：撞到第 3、4 格平均多 0.08 隻的傷害，第 1、2 格沒有差
            self.ally_by = (0.05, 0.05, 0.6, 0.6)
        self.wall_cost = {1: (5, 5, 0, 0), 3: (2.5,) * 4}.get(lv, (3,) * 4)      # 錄影：碰一次掉 7%，實際次數約是預測的 1.7 倍

    def rush(self, n, shot):
        left = {1: 6, 2: 8, 3: 8, 4: 5}.get(n, 99) - shot + 1      # 青鬼倒數歸零前還剩幾發（含這一發）
        if left <= 1:
            return 8.0
        # 只有青鬼倒數會全滅，藍帽小怪不會：青鬼剩的血來不及打完時，提早集中打青鬼
        tight = INFO.get("rev_hp", 0) / 0.5 / left             # 一發大約能打掉青鬼 0.5 隻份
        return 3.4 if tight >= 0.9 else 2.8 if tight >= 0.5 or left <= 3 else 1.5

    def wall(self, b, g, r):
        return (b > 200) & (r < 190) & (b - r > 70)    # 水藍色

    def stay(self, n, slot):
        if n == 6 or (n == 7 and self.lv < 3):
            return (450, 150, 900, 600)                # 王第 1、2 戰停在右上
        if n == 5 and self.lv > 1:
            return (0, 800, 900, 1200)                 # 中王從下方打

    def ss(self, n, shot, hp, img, slot):
        if n == 4:
            return "青鬼 5 回合就全滅，好了就放"
        return super().ss(n, shot, hp, img, slot)
