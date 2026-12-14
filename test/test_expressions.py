import unittest

from aglang import AgError, HostFunction, HostModule, AgType, compile, run


class ExpressionTests(unittest.TestCase):
    def test_assignment_associativity_and_results(self):
        self.assertEqual(run('''int main() {
            int x = 0;
            int y = 2;
            int z = x = y += 3 * 4;
            return x + y + z;
        }'''), 42)
        self.assertEqual(run('''int main() {
            char c = 0;
            int stored = (c = 511);
            int old = c++;
            if (stored != 255 || old != 255 || c != 0) return 0;
            return c += 298;
        }'''), 42)

    def test_prefix_postfix_and_dereference(self):
        self.assertEqual(run('''int main() {
            int a[] = {10, 20};
            int *p = a;
            int x = *p++;
            int y = (*p)++;
            int z = ++*p;
            if (y != 20 || z != 22 || *--p != 10) return 0;
            return x + z + *p;
        }'''), 42)

    def test_target_computed_once_and_before_rhs(self):
        calls = []
        def mark(v):
            calls.append(v)
            return v
        t = AgType('int')
        host = HostModule({}, {'mark': HostFunction((t,), t, mark)})
        self.assertEqual(run('''#include <api.h>
            int main() {
            int a[] = {1, 20};
            int i = 0;
            a[mark(i++)] = mark(10);
            int x = (a[mark(i++)] += mark(12));
            if (i != 2 || x != a[1]) return 0;
            return a[0] + x;
        }''', modules={'api': host}), 42)
        self.assertEqual(calls, [0, 10, 1, 12])

    def test_conditional_and_short_circuit(self):
        self.assertEqual(run('''int main() {
            int a[] = {42};
            int i = 0;
            bool skip = false && ++i > 0 || true || ++i > 0;
            int *p = skip ? a : NULL;
            int n = false ? 1 / 0 : true ? *p : ++i;
            return i == 0 ? n : 0;
        }'''), 42)

    def test_comma_arguments_initializers_and_loop(self):
        self.assertEqual(run('''
            int add(int a, int b) { return a + b; }
            int main() {
                int i = 0;
                int j = 0;
                for (i = 1, j = 2; i < 4; ++i, j += 2) ;
                int a[] = {(j += 2, j), i};
                1 + 2;
                return add((i = 28, i), a[0] + a[1]);
            }
        '''), 42)

    def test_bitwise_and_shift_precedence(self):
        self.assertEqual(run('''int main() {
            int a[1 << 2];
            int n = 1 << 2 + 1;
            n <<= 2;
            n |= 15;
            n &= ~1;
            n ^= 4;
            n >>= 1;
            return +n * 2 + sizeof(a) / sizeof(int) - 4;
        }'''), 42)

    def test_sizeof_and_discarded_expressions(self):
        self.assertEqual(run('''int main() {
            int x = 42;
            sizeof(x++);
            sizeof(x = 1 / 0);
            return x;
        }'''), 42)
        with self.assertRaisesRegex(AgError, 'division by zero'):
            run('int main() { 1 / 0; return 0; }')

    def test_invalid_operands(self):
        for code in ('1++;', 'int i = 0; (i++)++;', 'int i = 0; (i = 2) = 3;',
                     'const int x = 0; ++x;', 'bool b = true; b++;', 'int a[2]; a++;',
                     'int *p = NULL; p <<= 1;', 'true ? 1 : NULL;', 'NULL ? 2 : NULL;',
                     'true ? 1 : missing;', 'int n = 1.0 & false;'):
            with self.subTest(code=code), self.assertRaisesRegex(AgError, 'static semantic'):
                compile('int main() {' + code + 'return 0; }')

    def test_direct_local_pointer_escape(self):
        for result in ('true ? &x : NULL', '(x++, &x)', 'p = &x', 'false ? NULL : (int[]){1}'):
            with self.subTest(result=result), self.assertRaisesRegex(AgError, 'address of local'):
                compile('int *f() { int x = 1; int *p = NULL; return ' + result + '; }')

    def test_runtime_errors(self):
        for code in ('int i = 9223372036854775807; ++i;', 'int n = 1; n /= 0;',
                     '1 << -1;', '1 >> 64;', '1 << 63;', 'int a[1]; int *p = a + 1; p++;'):
            with self.subTest(code=code), self.assertRaisesRegex(AgError, 'runtime error'):
                run('int main() {' + code + 'return 0; }')
