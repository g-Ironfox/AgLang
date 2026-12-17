from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aglang import AgError, run


ROOT = Path(__file__).resolve().parents[1]


class InterpreterTests(unittest.TestCase):
    def test_guide_program(self):
        self.assertEqual(run((ROOT / "examples" / "basics" / "energy.ag").read_text(encoding="utf-8")), 70)

    def test_arithmetic(self):
        for expression, expected in [("2 + 3 * 4", 14), ("-7 / 3", -2),
                                     ("-7 % 3", -1), ("7 % -3", 1),
                                     ("-2147483648", -(2**31))]:
            with self.subTest(expression=expression):
                self.assertEqual(run(f"int main() {{ return {expression}; }}"), expected)

    def test_scopes_loops_recursion_and_void(self):
        self.assertEqual(run("""
            void noop() { return; }
            int fact(int n) { if (n <= 1) { return 1; } else { return n * fact(n - 1); } }
            int main() {
                noop(); int i = 0; int sum = 0;
                while (i < 4) { { int n = i; sum += n; } i++; }
                return sum + fact(5);
            }
        """), 126)

    def test_c_style_declarations_arrays_and_control_flow(self):
        self.assertEqual(run('''
            struct Point { int x; int y; }
            int sum(int values[], int count) {
                int total = 0;
                for (int i = 0; i < count; i++) {
                    if (i == 1) continue;
                    total += values[i];
                }
                return total;
            }
            int main() {
                int values[] = {1, 2, 3, 4};
                Point point = { .x = sum(values, sizeof(values) / sizeof(values[0])), .y = values[0] };
                values[0] = 9;
                point.y++;
                return point.x + point.y;
            }
        '''), 10)

    def test_c_style_const_and_break(self):
        self.assertEqual(run('''
            int main() {
                const int limit = 4;
                int i = 0;
                for (;;) {
                    i++;
                    if (i >= limit) break;
                }
                return i;
            }
        '''), 4)

    def test_arrays_strings_and_short_circuit(self):
        self.assertEqual(run('''
            int main() {
                int *empty = NULL;
                int values[] = {10, 20,};
                char text[] = "中" "\\n";
                if (empty != NULL && empty[0] == 0) { return 99; }
                if (true || 1 / 0 == 0) { return values[1] + strlen(text); }
                return 0;
            }
        '''), 24)

    def test_value_semantics_and_struct_equality(self):
        self.assertEqual(run('''
            struct Point { int x; int y; }
            Point move(Point p) { return (Point){ .y = p.y, .x = p.x + 1, }; }
            int main() {
                Point a = { .x = 1, .y = 2 };
                const Point b = a;
                a = move(a);
                if (b.x == 1 && b.y == 2) { return a.x + b.x; }
                return 0;
            }
        '''), 3)

    def test_main_is_a_fixed_engine_entry_point(self):
        self.assertEqual(run('int main() { return 0; }'), 0)
        for source in [
            'void main() {}',
            'bool main() { return true; }',
            'struct State { int value; } State main(State state) { return state; }',
            'int main(int state) { return state; }',
        ]:
            with self.subTest(source=source), self.assertRaisesRegex(AgError, r'int main\(\)'):
                run(source)

    def test_static_errors_even_in_unexecuted_code(self):
        programs = [
            'int main() { if (false) { int x = "bad"; } return 1; }',
            'int main() { return 1; int x = NULL; }',
            'int main() { const int x = 1; x = 2; return x; }',
            'int main() { int x = 1; int x = 2; return x; }',
            'int main() { if (missing) { return 1; } return 0; }',
            'int main() { return later(); } int later() { return 3; }',
            'int main() { while (true) { return 1; } }',
            'void f() {} int main() { int x = f(); return x; }',
            'int f(const int n) { n = 1; return n; } int main() { return f(2); }',
            'int f(int n, int n) { return n; } int main() { return 0; }',
            'int main() { int a[] = {NULL, true}; return 0; }',
            'int main() { int a[] = {1}; if (a == 1) { return 1; } return 0; }',
            'struct A { int a[1]; } int main() { A a = { .a = {1} }; if (a == a) { return 1; } return 0; }',
            'struct A { int x; } int main() { A a = { .x = 1, .x = 2 }; return 0; }',
            'struct A { int x; } int main() { A a = {1, 2}; return 0; }',
            'struct A { A x; } int main() { return 0; }',
            'int main() { str a = "abc"; return a[0]; }',
            'int main() { return 9223372036854775808; }',
            'int main() { return 1; } /* unterminated',
            'int main() { str a = "\\q"; return 0; }',
            'int main() { 1 + NULL; return 0; }',
        ]
        for program in programs:
            with self.subTest(program=program), self.assertRaises(AgError): run(program)

    def test_runtime_errors(self):
        for expression in ['1 / 0', '1 % 0', '9223372036854775807 + 1',
                           '-(-9223372036854775808)', '-9223372036854775808 / -1',
                           '-9223372036854775808 % -1', '[1][-1]', '[1][1]']:
            with self.subTest(expression=expression), self.assertRaises(AgError):
                run(f'int main() {{ return {expression}; }}')

    def test_limits(self):
        for program in ['int main() { return main(); }',
                        'int main() { while (true) {} return 0; }',
                        'int main() { for (int i = 0; i < 9; i++) free(alloc(char[1000000])); return 0; }']:
            with self.subTest(program=program), self.assertRaisesRegex(AgError, 'limit'):
                run(program)

    def test_malformed_and_reserved_names(self):
        for program in ['int main() {', 'int main() { return',
                        'int main() { int int = 1; return 0; }',
                        'int main() { void x = 1; return 0; }',
                        'void f() {} void g() { return f(); } int main() { return 0; }',
                        'int main() { return 0; } struct A { void field; }',
                        'int main() { return 0; } int f() { return "bad"; }']:
            with self.subTest(program=program), self.assertRaises(AgError): run(program)

    def test_removed_legacy_syntax_is_rejected(self):
        programs = [
            'int main() { let value: int = 1; return value; }',
            'int main() { var value: int = 1; return value; }',
            'int main() { List<int> values = {1}; return 0; }',
            'int main() { int values[] = [1, 2]; return 0; }',
            'struct Point { int x; } int main() { Point p = Point { .x = 1 }; return 0; }',
        ]
        for program in programs:
            with self.subTest(program=program), self.assertRaises(AgError):
                run(program)

    def test_diagnostic_phase_and_call_context(self):
        with self.assertRaisesRegex(AgError, 'static semantic error'):
            run('int main() { return NULL; }')
        with self.assertRaisesRegex(AgError, 'syntax error'):
            run('int main() { return 0 }')
        with self.assertRaisesRegex(AgError, 'lexical error'):
            run('int main() { return @; }')
        with self.assertRaises(AgError) as caught:
            run('int fail() { return 1 / 0; } int main() { return fail(); }')
        self.assertIn('in fail()', str(caught.exception))
        self.assertIn('in main()', str(caught.exception))
        self.assertIn('line 1', str(caught.exception))

    def test_package_entry_points(self):
        from aglang.arena import Arena
        from aglang_arena import Arena as StandaloneArena
        self.assertIs(Arena, StandaloneArena)
        result = subprocess.run([sys.executable, '-m', 'aglang', 'examples/basics/energy.ag'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, '70\n', ''))

    def test_cli(self):
        result = subprocess.run([sys.executable, str(ROOT / 'aglang.py'),
                                 str(ROOT / 'examples' / 'basics' / 'energy.ag')], capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, '70\n', ''))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.ag'
            path.write_text('int main() { return 1 / 0; }', encoding='utf-8-sig')
            result = subprocess.run([sys.executable, str(ROOT / 'aglang.py'), str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, '')
            self.assertIn('in main()', result.stderr)
            self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
