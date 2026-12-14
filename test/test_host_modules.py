import unittest
from unittest.mock import Mock

from aglang import AgError, Checker, HostFunction, HostModule, Interpreter, Parser, AgProgram, AgType, compile, run


class HostModuleTests(unittest.TestCase):
    def module(self, implementation, returns=None):
        return HostModule(
            {"Point": {"x": AgType("int")}},
            {"move": HostFunction((AgType("Point"),), returns or AgType("Point"), implementation)},
        )

    def test_structs_round_trip_and_argument_isolation(self):
        def move(point):
            self.assertIsInstance(point, dict)
            point["x"] += 1
            return point
        self.assertEqual(run('''import demo;
            Point advance(Point p) { return move(p); }
            int main() {
                Point p = (Point){ .x = 2 };
                Point q = advance(p);
                if (q.x == 3) { return p.x + q.x; }
                return 0;
            }''', modules={"demo": self.module(move)}), 5)

    def test_import_and_static_errors_never_call_host(self):
        callback = Mock()
        modules = {"demo": self.module(callback)}
        for source in [
            'import missing; int main() { return 0; }',
            'import demo; import demo; int main() { return 0; }',
            'int main() { return move(1); }',
            'import demo; int main() { move(1); return 0; }',
            'import demo; int main() { move(); return 0; }',
            'import demo; struct Point { int x; } int main() { return 0; }',
            'import demo; int move() { return 0; } int main() { return 0; }',
            'int main() { move(1); return 0; } import demo;',
            'import demo; int main() { move((Point){ .x = 1 }); return true; }',
        ]:
            with self.subTest(source=source), self.assertRaises(AgError): run(source, modules=modules)
        callback.assert_not_called()

    def test_unimported_registration_does_not_reserve_names(self):
        self.assertEqual(run('int move() { return 7; } int main() { return move(); }',
                             modules={"demo": self.module(Mock())}), 7)

    def test_reject_invalid_host_results(self):
        for value in [{"x": 1, "extra": 1}, {}, {"x": True}, {"x": 2**63}, None]:
            with self.subTest(value=value), self.assertRaises(AgError):
                run('import demo; int main() { move((Point){ .x = 1 }); return 0; }',
                    modules={"demo": self.module(Mock(return_value=value))})

    def test_host_failures_and_resource_limits(self):
        for callback, pattern in [(Mock(side_effect=ValueError("private")), "host function move failed"),
                                  (Mock(return_value=256), "0..255")]:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(AgError, pattern):
                run('import demo; int main() { move((Point){ .x = 1 }); return 0; }',
                    modules={"demo": self.module(callback, AgType("char"))})

    def test_void_and_array_arguments(self):
        def change(values):
            values[0] = 9
        module = HostModule({}, {
            "change": HostFunction((AgType("Pointer", AgType("int")),), AgType("void"), change),
            "noop": HostFunction((), AgType("void"), lambda: None),
        })
        self.assertEqual(run('''import demo; int main() {
            int xs[] = {1}; change(xs);
            noop(); return xs[0]; }''', modules={"demo": module}), 9)

    def test_embedding_round_trip(self):
        received = []

        def query(obs):
            received.append(obs)
            obs['ids'][0] += 1
            return obs

        integer = AgType('int')
        observation = AgType('Observation')
        engine = HostModule({'Observation': {'ids': AgType('Array', integer, 1)}}, {
            'query': HostFunction((observation,), observation, query),
        })
        source = '''import engine;
            struct Decision { int original; Observation result; }
            Decision decide(Observation obs) {
                return (Decision){ .original = obs.ids[0], .result = query(obs) };
            }'''
        program = compile(source, modules={'engine': engine})
        decide = program.function('decide', params=(observation,), returns=AgType('Decision'))
        request = {'ids': [41]}
        first = decide(request)
        self.assertEqual(first, {'original': 41, 'result': {'ids': [42]}})
        first['result']['ids'][0] = 0
        self.assertEqual(received[0], {'ids': [42]})
        self.assertEqual(decide(request), {'original': 41, 'result': {'ids': [42]}})
        self.assertEqual(request, {'ids': [41]})
        for bad in ({}, {'ids': [True]}, {'ids': [2**63]}, {'ids': [1], 'extra': 0}):
            with self.subTest(bad=bad), self.assertRaises(AgError):
                decide(bad)
        self.assertEqual(len(received), 2)
        with self.assertRaisesRegex(AgError, 'expects 1 arguments'): decide()
        with self.assertRaisesRegex(AgError, 'signature mismatch'):
            program.function('decide', returns=integer)
        with self.assertRaisesRegex(AgError, 'no AgLang source function'):
            program.function('query')
        with self.assertRaisesRegex(AgError, 'define int main'):
            run(source, modules={'engine': engine})

    def test_embedding_budget_resets_after_failure(self):
        work = compile('int work(bool spin) { while (spin) {} return 7; }').function('work')
        with self.assertRaisesRegex(AgError, 'limit'): work(True)
        self.assertEqual(work(False), 7)

    def test_calls_are_bound_to_function_ids(self):
        source = '''import demo; int wrapped(Point p) { return move(p).x; }
            int main() { return wrapped((Point){ .x = 8 }) + strlen("a"); }'''
        parser = Parser(source, {"demo": self.module(lambda point: point)})
        structs, funcs = parser.program()
        Checker(structs, funcs).check()
        main_return = funcs["main"].body.children[0].children[0]
        wrapped_call = main_return.children[0]
        length_call = main_return.children[1]
        self.assertEqual(wrapped_call.function_id, funcs["wrapped"].id)
        self.assertEqual(length_call.function_id, funcs["strlen"].id)
        host_call = funcs["wrapped"].body.children[0].children[0].children[0]
        self.assertEqual(host_call.function_id, funcs["move"].id)
        self.assertEqual(len({function.id for function in funcs.values()}), len(funcs))
        interpreter = Interpreter(AgProgram(structs, funcs).create_vm())
        main_id = funcs["main"].id
        wrapped_call.value.value = "missing_source_name"
        host_call.value.value = "missing_host_name"
        length_call.value.value = "missing_builtin_name"
        funcs.clear()
        self.assertEqual(interpreter.call(main_id, []), 9)
        with self.assertRaisesRegex(AgError, "unbound function ID"):
            interpreter.call(-1, [])
        wrapped_call.function_id = None
        with self.assertRaisesRegex(AgError, "unbound function call"):
            interpreter.call(main_id, [])
        self.assertEqual(run(source, modules={"demo": self.module(lambda point: point)}), 9)


if __name__ == '__main__':
    unittest.main()
