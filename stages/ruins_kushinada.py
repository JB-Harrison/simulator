"""歷戰遺址 櫛田。依據：docs/歷戰遺址_櫛田.md"""
from stages.ruins import LAST, Stage


class Play(Stage):
    def stay(self, n, slot):
        if self.lv == 1 and slot in (2, 3):
            return (0, 800, 900, 1200)                 # 龍舌蘭α橫向來回打，留在下方
        if self.lv == 3 and n == 5:
            return (0, 800, 900, 1200)                 # 集中在下方，下一關較輕鬆
