"""从主仓加载纯标准库组成的预算原型，独立运行时不初始化游戏测试夹具。"""

import importlib.util
import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

_SOURCE = Path(__file__).resolve().parents[4] / 'src/zzz_od/macos/action_budget.py'
_spec = importlib.util.spec_from_file_location('mac_action_budget', _SOURCE)
budget = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(budget)

MAIL = budget.Step('邮件', '日常')
BATTLE = budget.Step('刷本', '关卡 A', charge=60)
RESTORE = budget.Step('补给', '以太电池', batteries=1)
STOP = budget.BudgetStop
APPLIED = budget.Result.APPLIED
NO_EFFECT = budget.Result.NOT_APPLIED


class TestActionBudget(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'run.db'
        self.now = (1, 1)
        self.limits = budget.Limits(seconds=30, submissions=4, charge=60)
        self.plan = (MAIL, BATTLE)

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=2)

    def reopen(self) -> budget.ActionBudget:
        return budget.ActionBudget(self.connect, self.limits, self.plan, lambda: self.now)

    def test_receipt_loss_blocks_all_routes_and_survives_restart(self) -> None:
        run = self.reopen()
        run.start()
        first = run.reserve(0, MAIL, '免费')
        resumed = self.reopen()
        with self.assertRaises(sqlite3.OperationalError):
            resumed.start()
        with self.assertRaises(STOP):
            resumed.resolve(first, None)
        with self.assertRaises(STOP):
            resumed.reserve(0, MAIL, '免费')
        with self.assertRaises(STOP):
            resumed.reserve(1, BATTLE, '仅扣电量')
        self.assertEqual(resumed.history(), [budget.Attempt(first, 0, None)])
        resumed.resolve(first, NO_EFFECT)
        second = resumed.reserve(0, MAIL, '免费')
        with self.assertRaises(STOP):
            resumed.resolve(first, APPLIED)
        resumed.resolve(second, APPLIED)
        with self.assertRaises(STOP):
            run.reserve(0, MAIL, '免费')
        third = resumed.reserve(1, BATTLE, '仅扣电量')
        self.assertEqual(
            run.history(),
            [
                budget.Attempt(first, 0, NO_EFFECT),
                budget.Attempt(second, 0, APPLIED),
                budget.Attempt(third, 1, None),
            ],
        )

    def test_battle_and_restore_share_one_retry(self) -> None:
        self.limits = budget.Limits(30, 5, 60, 1, '使用以太电池')
        self.plan = (budget.Step('补给', '储蓄电量', batteries=1),)
        with self.assertRaises(STOP):
            self.reopen()
        self.plan = (RESTORE, BATTLE)
        run = self.reopen()
        run.start()
        for stock in (None, 0, True):
            with self.assertRaises(STOP):
                run.reserve(0, RESTORE, '仅用库存以太电池', stock)
        for cost in ('购买', '兑换', '未知', '免费'):
            with self.assertRaises(STOP):
                run.reserve(0, RESTORE, cost, 1)
        run.resolve(run.reserve(0, RESTORE, '仅用库存以太电池', 1), NO_EFFECT)
        run.resolve(run.reserve(0, RESTORE, '仅用库存以太电池', 1), APPLIED)
        run.resolve(run.reserve(1, BATTLE, '仅扣电量'), NO_EFFECT)
        with self.assertRaises(STOP):
            run.reserve(1, BATTLE, '仅扣电量')
        self.assertEqual(len(run.history()), 3)

    def test_disallow_escalation_and_unsupported_costs(self) -> None:
        for self.plan in (
            (MAIL, MAIL),
            (RESTORE,),
            (BATTLE, BATTLE),
            (budget.Step('合成电池', '以太电池'),),
            (budget.Step('刷本', '关卡 A', charge=-20),),
        ):
            with self.assertRaises(STOP):
                self.reopen()
        self.plan = (budget.Step('咖啡', '特调'),)
        run = self.reopen()
        run.start()
        with self.assertRaises(STOP):
            run.reserve(0, self.plan[0], '丁尼')
        with self.assertRaises(STOP):
            run.reserve(0, budget.Step('咖啡', '额外'), '免费')
        self.limits = budget.Limits(40, 4, 60)
        with self.assertRaises(STOP):
            self.reopen().reserve(0, self.plan[0], '免费')
        for mode in ('使用储蓄电量', '同时使用储蓄电量和以太电池', '未知'):
            self.limits = budget.Limits(30, 4, 60, restore_charge=mode)
            with self.assertRaises(STOP):
                self.reopen()
        self.assertEqual(run.history(), [])

    def test_timeout_is_not_refreshed_by_reopen(self) -> None:
        run = self.reopen()
        run.start()
        ticket = run.reserve(0, MAIL, '免费')
        deadline = 30_000_000_001
        self.now = (deadline, deadline)
        self.reopen().resolve(ticket, APPLIED)
        for self.now in ((1, deadline), (deadline, 1), (1, 0), (0, 1)):
            with self.assertRaises(STOP):
                self.reopen().reserve(1, BATTLE, '仅扣电量')

    def test_total_attempt_cap_counts_confirmed_failures(self) -> None:
        self.limits = budget.Limits(30, 2, 60)
        run = self.reopen()
        run.start()
        run.resolve(run.reserve(0, MAIL, '免费'), NO_EFFECT)
        run.resolve(run.reserve(0, MAIL, '免费'), APPLIED)
        with self.assertRaises(STOP):
            run.reserve(1, BATTLE, '仅扣电量')

    def test_simultaneous_claimants_only_one_reservation(self) -> None:
        self.reopen().start()
        barrier = threading.Barrier(2, timeout=3)

        def attempt() -> bool:
            run = self.reopen()
            barrier.wait()
            try:
                run.reserve(0, MAIL, '免费')
            except STOP:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            workers = [pool.submit(attempt) for _ in range(2)]
            self.assertCountEqual([job.result(timeout=5) for job in workers], [True, False])
        self.assertEqual(len(self.reopen().history()), 1)


if __name__ == '__main__':
    unittest.main()
