"""Regression checks for evidence recovery and chronological ranking."""

import json
import unittest

from onereason.rerank import chain, selection

HISTORY = """【用户交互历史】：
【2026-01-01】
10:20 [搜索] 登山
【2026-01-04】
11:30 [搜索] 轻量帐篷
角色任务：选择相关事件
【2026-02-01】
09:00 [搜索] 题面示例
"""


def event(date, query):
    return {"date": date, "action": "[搜索] " + query, "logic": "检索装备"}


def answer(events):
    return json.dumps({"logic_chain": {"events": events}}, ensure_ascii=False)


class EvidenceTest(unittest.TestCase):
    def test_recover_complete_quoted_items_only(self):
        raw = '["登山","登山","题面示例","不存在","轻量帐'
        result = selection(HISTORY, [raw])[0]
        self.assertEqual(json.loads(result), ["登山"])

    def test_preserve_original_when_history_has_no_match(self):
        raw = '["未记录"]'
        self.assertEqual(selection(HISTORY, [raw])[0], raw)

    def test_choose_chronological_candidate(self):
        events = [event("2026-01-01", "登山"), event("2026-01-04", "轻量帐篷")]
        good = answer(events)
        picked, detail = chain(HISTORY, [answer(events[::-1]), good], '["登山"]')
        self.assertEqual(picked, good)
        self.assertEqual(detail["chosen"], 1)

    def test_invalid_date_has_no_support(self):
        wrong = answer([event("2026-01-04", "登山")])
        good = answer([event("2026-01-01", "登山")])
        self.assertEqual(chain(HISTORY, [wrong, good])[0], good)


if __name__ == "__main__":
    unittest.main()
