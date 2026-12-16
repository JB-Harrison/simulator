"""歷戰遺址 月讀。依據：docs/歷戰遺址_月讀.md"""
from stages.ruins import LAST, Stage


class Play(Stage):
    wall_gap = False               # 這關不適合卡牆縫（2026-12-16 實戰）：小怪一直復活，要四處跑

    clear_bonus = 4.0              # 小怪一碰就死，但沒一發全清，剩下的會把其他的全部復活

    def __init__(self, lv):
        super().__init__(lv)
        if lv == 1:                # 錄影：一發全清都是撞滿隊友、靠友情技清的。第 1 格烏列爾撞到會加速
            self.speed_ally, self.fast_reach, self.ally, self.ally_bonus = 0, 6000, 2.0, 3.0

    def reach(self, slot):
        return 3500 if self.lv == 1 else 6000      # 錄影實測：Lv1 沒加速時約 3000

    def ss(self, n, shot, hp, img, slot):
        if n in (4, 5):
            return "這關 SS 充得快，中王戰就放"
        return super().ss(n, shot, hp, img, slot)

    def wall(self, b, g, r):
        return (b > 190) & (r > 130) & (b - g > 90)    # 紫色

    def fixed(self, n, shot, slot):
        if n == 1 and shot == 1:                       # 第 1 手照攻略圖的角度，瞄準上牆的這一點
            return (450, 165) if self.lv == 1 else (322, 165)
