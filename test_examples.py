from pathlib import Path
import unittest

from aglang import AgError, run
from examples.engine.engine_demo import bind_decide
from examples.react.react_demo import create_react_module, scripted_model


class ExampleTests(unittest.TestCase):
    react_source = (Path(__file__).parent / "examples" / "react" / "react.ag").read_text(encoding="utf-8")

    def run_react(self, model):
        trace = []
        status = run(self.react_source, modules={
            "react": create_react_module(model, report=trace.append),
        })
        return status, trace

    def test_react_uses_both_observations(self):
        status, trace = self.run_react(scripted_model)
        self.assertEqual(status, 0)
        self.assertEqual(trace[::2], [
            "Action: lookup: hours",
            "Action: lookup: price",
            "Answer: The museum is open Tuesday from 10:00 to 17:00. Entry costs $8.",
        ])

    def test_react_stops_at_step_limit(self):
        calls = []

        def repeat(messages):
            calls.append(len(messages))
            return '{"action":"lookup","argument":"hours"}'

        status, trace = self.run_react(repeat)
        self.assertEqual(status, 1)
        self.assertEqual(calls, [2, 4, 6])
        self.assertEqual(trace[-1], "Error: Step limit reached without an answer")

    def test_react_rejects_malformed_and_unknown_actions(self):
        with self.assertRaisesRegex(AgError, "did not return a JSON action"):
            self.run_react(lambda messages: "not JSON")
        self.assertEqual(
            self.run_react(lambda messages: '{"action":"unknown","argument":"hours"}'),
            (1, ["Error: Unknown action"]),
        )

    def test_engine_calls_host_only_before_moving(self):
        queried = []

        def can_move(position):
            queried.append(position)
            return position != -1

        decide = bind_decide(can_move)
        self.assertEqual(decide({"position": 2}), {"movement": -1, "recharge": False})
        self.assertEqual(decide({"position": -2}), {"movement": 0, "recharge": False})
        self.assertEqual(decide({"position": 0}), {"movement": 0, "recharge": True})
        self.assertEqual(queried, [1, -1])
