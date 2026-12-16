"""歷戰遺址 伊邪那岐。依據：docs/歷戰遺址_伊邪那岐.md"""
from stages.ruins import LAST, Stage


class Play(Stage):
    again = 0.25                   # 攻略：卡進ハンシャイン和鬼之間連打

    def wall(self, b, g, r):
        return (r > 225) & (g > 215) & (b > 60)        # 黃白色

    def stay(self, n, slot):
        if self.lv > 1 and n >= 7:
            return (0, 800, 900, 1200)                 # 停在下方，避開王的白色爆炸
