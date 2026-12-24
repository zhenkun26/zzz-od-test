"""Phase 5 一条龙重构：纯数据目录、执行顺序计算与视图模型单元测试。"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from zzz_od.gui.view.one_dragon.one_dragon_catalog import (
    APP_META,
    GROUP_ORDER,
    HIDDEN_LEGACY_APP_IDS,
    ONE_DRAGON_TASKS,
    TASKS_BY_ID,
    all_catalog_default_app_ids,
    app_display_info,
    charge_order,
)
from zzz_od.gui.view.one_dragon.one_dragon_task_model import OneDragonTaskModel


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_DIR = REPO_ROOT / 'src' / 'zzz_od' / 'application'


def _scan_default_group_app_ids() -> set[str]:
    found: set[str] = set()
    for path in APP_DIR.rglob('*_const.py'):
        text = path.read_text(encoding='utf-8')
        if not re.search(r'^DEFAULT_GROUP\s*=\s*True\b', text, re.MULTILINE):
            continue
        match = re.search(r'^APP_ID\s*=\s*[\'"]([^\'"]+)[\'"]', text, re.MULTILINE)
        if match:
            found.add(match.group(1))
    return found


def test_all_default_group_apps_covered_without_duplicates() -> None:
    repo_default_apps = _scan_default_group_app_ids()
    catalog_default_apps = all_catalog_default_app_ids()
    covered = set(catalog_default_apps) | set(HIDDEN_LEGACY_APP_IDS)

    assert repo_default_apps == covered, (
        f'缺失: {repo_default_apps - covered}, 多余: {covered - repo_default_apps}'
    )

    seen: list[str] = []
    for task in ONE_DRAGON_TASKS:
        seen.extend(task.app_ids)
    assert len(seen) == len(set(seen)), '任务目录存在重复 app_id'


def test_confirmed_decisions_preserved() -> None:
    # 1. 恶名狩猎独立成页，「电量与养成」仅含 coffee + charge_plan
    assert TASKS_BY_ID['charge_and_growth'].app_ids == ('coffee', 'charge_plan')
    assert TASKS_BY_ID['notorious_hunt'].app_ids == ('notorious_hunt',)

    # 2. 零号空洞合并为 1 页，枯萎之都默认折叠
    hollow = TASKS_BY_ID['hollow_zero']
    assert set(hollow.app_ids) == {'lost_void', 'hollow_eval_speed', 'withered_domain'}
    assert hollow.collapsed_app_ids == ('withered_domain',)

    # 3. 刮刮卡已合并进「每日抽签」（daily_signin），不再单独占一行
    daily = TASKS_BY_ID['daily_routine']
    assert 'daily_signin' in daily.app_ids
    assert 'scratch_card' not in daily.app_ids
    assert APP_META['daily_signin'][0] == '每日抽签'

    # 4. life_on_line 仅在隐藏兼容集合中
    assert 'life_on_line' in HIDDEN_LEGACY_APP_IDS
    assert 'life_on_line' not in all_catalog_default_app_ids()

    # 5. 所有任务分组均在 GROUP_ORDER 中
    for task in ONE_DRAGON_TASKS:
        assert task.group in GROUP_ORDER


def test_charge_order_states() -> None:
    # 全部关闭
    s_coffee, s_double, s_plan = charge_order(
        coffee_enabled=False,
        charge_plan_enabled=False,
        double_reward=True,
        plan_list=[],
    )
    assert s_coffee.kind == 'skip'
    assert s_double.kind == 'skip'
    assert s_plan.kind == 'skip'

    # 咖啡 + 多倍 + 待执行计划
    plans = [
        SimpleNamespace(run_times=0, plan_times=2),
        SimpleNamespace(run_times=1, plan_times=1),
    ]
    s_coffee, s_double, s_plan = charge_order(
        coffee_enabled=True,
        charge_plan_enabled=True,
        double_reward=True,
        plan_list=plans,
    )
    assert (s_coffee.kind, s_double.kind, s_plan.kind) == ('first', 'then', 'then')
    assert '1' in s_plan.text

    # 仅体力计划，无计划项
    s_coffee, s_double, s_plan = charge_order(
        coffee_enabled=False,
        charge_plan_enabled=True,
        double_reward=False,
        plan_list=[],
    )
    assert s_plan.kind == 'warning'

    # 全部完成但开启循环
    done_plans = [SimpleNamespace(run_times=2, plan_times=2)]
    _, _, s_plan = charge_order(
        coffee_enabled=False,
        charge_plan_enabled=True,
        double_reward=False,
        plan_list=done_plans,
        loop=True,
    )
    assert s_plan.kind == 'then'
    assert '循环' in s_plan.text


def test_task_model_with_mock_context() -> None:
    apps = {
        'coffee': SimpleNamespace(app_id='coffee', enabled=True),
        'charge_plan': SimpleNamespace(app_id='charge_plan', enabled=False),
        'notorious_hunt': SimpleNamespace(app_id='notorious_hunt', enabled=True),
    }

    class FakeManager:
        def get_one_dragon_group_config(self, _instance_idx: int):
            return SimpleNamespace(app_list=list(apps.values()))

        def set_one_dragon_app_enable(self, config, app_id: str, enabled: bool):
            apps[app_id].enabled = enabled

    ctx = SimpleNamespace(
        ready_for_application=True,
        current_instance_idx=0,
        app_group_manager=FakeManager(),
        run_context=SimpleNamespace(
            get_config=lambda app_id, instance_idx, group_id: SimpleNamespace(
                double_reward=True,
                loop=False,
                plan_list=[SimpleNamespace(run_times=0, plan_times=1)],
            )
        ),
    )

    model = OneDragonTaskModel(ctx)
    assert model.task_status('charge_and_growth') == ('partial', '1/2 已启用')
    assert model.task_status('notorious_hunt') == ('enabled', '已启用')
    assert model.task_status('one_dragon_run') == ('runner', '总控')
    assert model.task_status('predefined_team') == ('tool', '工具')

    assert model.set_task_enabled('charge_and_growth', True) is True
    assert model.task_status('charge_and_growth') == ('enabled', '已启用')
    assert model.charge_order()[0].kind == 'first'
    assert model.charge_order()[1].kind == 'then'
    assert model.charge_order()[2].kind == 'then'


def test_all_apps_have_human_readable_meta() -> None:
    for task in ONE_DRAGON_TASKS:
        for app_id in task.app_ids:
            assert app_id in APP_META, f'缺少 APP_META 中文名与说明: {app_id}'
            name, desc = app_display_info(app_id)
            assert name and name != app_id, f'{app_id} 的显示名称不能为原始 app_id'
            assert desc, f'{app_id} 缺少面向用户的说明'


def test_charge_order_follows_group_order_and_runtime_rules() -> None:
    plans = [SimpleNamespace(run_times=1, plan_times=1)]
    base = {'coffee_enabled': True, 'charge_plan_enabled': True, 'double_reward': False, 'plan_list': plans}

    # 咖啡店排在体力计划之后时，顺序条也要排在最后
    steps = charge_order(**base, coffee_first=False, loop=True)
    assert [step.id for step in steps] == ['double_reward', 'charge_plan', 'coffee']
    assert steps[-1].kind == 'then'

    # 每日重置会在运行开始时清零次数，已完成的计划仍会执行
    assert charge_order(**base)[2].kind == 'skip'
    assert '1' in charge_order(**base, reset_pending=True)[2].text

    # 体力计划未启用，但咖啡店设置了结束后运行体力计划
    steps = charge_order(
        coffee_enabled=True, charge_plan_enabled=False, double_reward=True, plan_list=plans,
        coffee_first=False, coffee_runs_charge_plan=True,
    )
    assert [(step.id, step.kind) for step in steps[:2]] == [('coffee', 'first'), ('double_reward', 'then')]


def test_group_switch_and_progress() -> None:
    apps = {
        app_id: SimpleNamespace(app_id=app_id, enabled=False)
        for app_id in ('lost_void', 'hollow_eval_speed', 'withered_domain')
    }
    manager = SimpleNamespace(
        get_one_dragon_group_config=lambda _idx: SimpleNamespace(app_list=list(apps.values())),
        set_one_dragon_app_enable=lambda config, app_id, enabled: setattr(apps[app_id], 'enabled', enabled),
    )
    status = {'lost_void': 1, 'hollow_eval_speed': 0, 'withered_domain': 0}
    ctx = SimpleNamespace(
        ready_for_application=True, current_instance_idx=0, app_group_manager=manager,
        run_context=SimpleNamespace(
            get_run_record=lambda app_id, instance_idx: SimpleNamespace(run_status_under_now=status[app_id]),
        ),
    )
    model = OneDragonTaskModel(ctx)

    # 打开整组不会带上折叠的旧版玩法，关闭整组则全部关闭
    model.set_task_enabled('hollow_zero', True)
    assert [app.enabled for app in apps.values()] == [True, True, False]
    assert model.task_status('hollow_zero') == ('enabled', '已启用')
    assert model.progress(('hollow_zero',)) == [('lost_void', True), ('hollow_eval_speed', False)]
    apps['withered_domain'].enabled = True
    model.set_task_enabled('hollow_zero', False)
    assert not any(app.enabled for app in apps.values())
