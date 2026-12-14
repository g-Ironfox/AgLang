from pathlib import Path
import unittest

from aglang import AgError, run
from examples.engine.engine_demo import compile_engine
from examples.react.react_demo import create_react_module, scripted_model


class ExampleTests(unittest.TestCase):
    react_source = (Path(__file__).resolve().parents[1] / "examples" / "react" / "react.ag").read_text(encoding="utf-8")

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

        with compile_engine(can_move).create_vm() as vm:
            decide = vm.function("decide")
            state = vm.alloc("AgentState")
            obs = vm.alloc("Observation")
            for frame, (position, movement, recharge) in enumerate([
                (2, -1, False), (-2, 0, False), (0, 0, True),
            ], start=1):
                obs.write({"position": position})
                self.assertEqual(decide(state, obs), {"movement": movement, "recharge": recharge})
                self.assertEqual(state.read(), {"frame_count": frame, "last_position": position})
        self.assertFalse(state.valid)
        self.assertFalse(obs.valid)
        self.assertEqual(queried, [1, -1])
