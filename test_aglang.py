from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aglang import AgError, run


ROOT = Path(__file__).resolve().parent


class InterpreterTests(unittest.TestCase):
    def test_guide_program(self):
        self.assertEqual(run((ROOT / "examples" / "energy.ag").read_text(encoding="utf-8")), 70)

    def test_arithmetic(self):
        for expression, expected in [("2 + 3 * 4", 14), ("-7 / 3", -2),
                                     ("-7 % 3", -1), ("7 % -3", 1),
                                     ("-9223372036854775808", -(2**63))]:
            with self.subTest(expression=expression):
                self.assertEqual(run(f"int main() {{ return {expression}; }}"), expected)

    def test_scopes_loops_recursion_and_void(self):
        self.assertEqual(run("""
            void noop() { return; }
            int fact(int n) { if (n <= 1) { return 1; } else { return n * fact(n - 1); } }
            int main() {
                noop(); var i: int = 0; var sum: int = 0;
                while (i < 4) { { let n: int = i; sum = sum + n; } i = i + 1; }
                return sum + fact(5);
            }
        """), 126)

    def test_lists_strings_and_short_circuit(self):
        self.assertEqual(run('''
            int main() {
                let empty: List<int> = List<int>[];
                let values: List<int> = [10, 20,];
                let text: str = "中" + "\\n";
                if (list_len(empty) > 0 && empty[0] == 0) { return 99; }
                if (true || 1 / 0 == 0) { return values[1] + str_len(text); }
                return 0;
            }
        '''), 24)

    def test_value_semantics_and_struct_equality(self):
        self.assertEqual(run('''
            struct Point { int x; int y; }
            Point move(Point p) { return Point { y: p.y, x: p.x + 1, }; }
            int main() {
                var a: Point = Point { x: 1, y: 2 };
                let b: Point = a;
                a = move(a);
                if (b == Point { x: 1, y: 2 }) { return a.x + b.x; }
                return 0;
            }
        '''), 3)

    def test_static_errors_even_in_unexecuted_code(self):
        programs = [
            'int main() { if (false) { let x: int = "bad"; } return 1; }',
            'int main() { return 1; let x: bool = 3; }',
            'int main() { let x: int = 1; x = 2; return x; }',
            'int main() { let x: int = 1; { let x: int = 2; } return x; }',
            'int main() { if (1) { return 1; } return 0; }',
            'int main() { return later(); } int later() { return 3; }',
            'int main() { while (true) { return 1; } }',
            'void f() {} int main() { let x: int = f(); return x; }',
            'int f(int n) { n = 1; return n; } int main() { return f(2); }',
            'int f(int n, int n) { return n; } int main() { return 0; }',
            'int main() { let a: List<int> = []; return 0; }',
            'int main() { let a: List<int> = [1, true]; return 0; }',
            'int main() { let a: List<int> = [1]; if (a == a) { return 1; } return 0; }',
            'struct A { List<int> a; } int main() { let a: A = A {a: [1]}; if (a == a) { return 1; } return 0; }',
            'struct A { int x; } int main() { let a: A = A {x: 1, x: 2}; return 0; }',
            'struct A { int x; } int main() { let a: A = A {}; return 0; }',
            'struct A { A x; } int main() { return 0; }',
            'int main() { let x: List<List<int>> = [[1]]; return 0; }',
            'int main() { let a: str = "abc"; return a[0]; }',
            'int main() { return 9223372036854775808; }',
            'int main() { return 1; } /* unterminated',
            'int main() { let a: str = "\\q"; return 0; }',
            'int main() { 1 + 2; return 0; }',
            'int main() { if (false) {} else return 0; return 1; }',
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
                        'int main() { var s: str = "a"; while (true) { s = s + s; } return 0; }']:
            with self.subTest(program=program), self.assertRaisesRegex(AgError, 'limit'):
                run(program)

    def test_malformed_and_reserved_names(self):
        for program in ['int main() {', 'int main() { return',
                        'int main() { let int: int = 1; return 0; }',
                        'int main() { let x: void = 1; return 0; }',
                        'void f() {} void g() { return f(); } int main() { return 0; }',
                        'int main() { return 0; } struct A { void field; }',
                        'int main() { return 0; } int f() { return "bad"; }']:
            with self.subTest(program=program), self.assertRaises(AgError): run(program)

    def test_diagnostic_phase_and_call_context(self):
        with self.assertRaisesRegex(AgError, 'static semantic error'):
            run('int main() { return true; }')
        with self.assertRaisesRegex(AgError, 'syntax error'):
            run('int main() { return 0 }')
        with self.assertRaisesRegex(AgError, 'lexical error'):
            run('int main() { return @; }')
        with self.assertRaises(AgError) as caught:
            run('int fail() { return 1 / 0; } int main() { return fail(); }')
        self.assertIn('in fail()', str(caught.exception))
        self.assertIn('in main()', str(caught.exception))
        self.assertIn('line 1', str(caught.exception))

    def test_cli(self):
        result = subprocess.run([sys.executable, str(ROOT / 'aglang.py'),
                                 str(ROOT / 'examples' / 'energy.ag')], capture_output=True, text=True)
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
