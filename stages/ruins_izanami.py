"""歷戰遺址 伊邪那美。依據：docs/歷戰遺址_伊邪那美.md"""
from stages.ruins import LAST, Stage


class Play(Stage):
    def stay(self, n, slot):
        if self.lv > 1 and n == 4:
            return (0, 150, 450, 600)                  # 過關前停在左上，下一關開場就在王的頭上
        if self.lv > 1 and n == 5:
            return (450, 700, 900, 1200)               # 過關前右下至少要有 2 隻
        if self.lv > 1 and n == 7:
            return (0, 150, 900, 550)                  # 過關前停到最上面，最終戰在王的頭上
