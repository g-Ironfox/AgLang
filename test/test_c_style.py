import unittest

from aglang import AgError, AgType, HostFunction, HostModule, compile, run


class CStyleTests(unittest.TestCase):
    def test_declarators_and_shadowing(self):
        self.assertEqual(run('''int main(void) {
            int a, *p = &a, b = 40, c[2];
            { int b = 2; *p += b; }
            for (int i = 0, j = 1; i < j; i++) a += c[i];
            return a + b;
        }'''), 42)

    def test_struct_aliases_and_partial_initialization(self):
        self.assertEqual(run('''
            typedef int ID;
            typedef struct Node Node;
            struct Node { ID id, count; Node *next; };
            typedef struct { int x, y; } Pair;
            int main() {
                Node n = {40}; struct Node empty = {0};
                Pair a = {.y = 2}, b = {1, 2};
                if (n.next || empty.id || n.count || a.x) return -1;
                return n.id + a.y + b.x - 1;
            }
        '''), 42)

    def test_scalar_conditions(self):
        self.assertEqual(run('''int main() {
            const char *p = "abc"; int n = 0, count = 3;
            while (p && *p++) ++n;
            while (count--) ++n;
            bool ok = n; int result = (n == 6);
            return !NULL && ok && result && 0.25 ? 42 : 0;
        }'''), 42)

    def test_prototype_and_recursion(self):
        self.assertEqual(run('''
            bool odd(int);
            bool even(int n) { return n ? odd(n-1) : true; }
            bool odd(int n) { return n ? even(n-1) : false; }
            int main(void) { return even(10); }
        '''), 1)

    def test_enum_switch_fallthrough(self):
        self.assertEqual(run('''
            typedef enum { OFF, READY = 0x10, ACTIVE, MASK = 1 << 5 } Mode;
            int main() {
                Mode mode = ACTIVE; int score = 0;
                switch (mode) {
                    default: return -1;
                    case READY + 1: score += MASK;
                    case OFF: score += 0X0a; break;
                }
                return score;
            }
        '''), 42)

    def test_do_continue_and_switch_break(self):
        self.assertEqual(run('''int main() {
            int i = 0, sum = 0;
            do {
                switch (++i) { case 1: continue; case 2: break; default: return -1; }
                sum += i;
            } while (i < 2);
            return sum;
        }'''), 2)

    def test_real_types_casts_and_rounding(self):
        self.assertEqual(run('''int main() {
            float x = 16777217.0f; double d = 1.25e1;
            if (sizeof(x) != 4 || sizeof(double) != 8 || x != 16777216) return 0;
            d *= 4; d -= .25;
            return (int)d + (int)(-7.9f);
        }'''), 42)

    def test_float_python_boundary(self):
        host = HostModule({}, {'twice': HostFunction((AgType.float(),), AgType.double(), lambda x: x*2)})
        program = compile('#include <api.h>\ndouble f(float *x) { return twice(*x); }', modules={'api': host})
        with program.create_vm() as vm:
            data = vm.array('float', [1.25])
            self.assertEqual(vm.function('f')(data), 2.5)
            with self.assertRaises(AgError): data.write(float('inf'))

    def test_errors(self):
        for source in ['int f(double); int f(int a){return a;}', 'int f(int);',
                       'void f(){switch(1){case 1: break; case 1: break;}}',
                       'void f(){switch(1.0){default:break;}}', 'void f(){int a; int a;}',
                       'void f(){int *a = (int *)42;}', 'void f(){1.5 % 2;}',
                       'void f(){switch(1){case 1: continue;}}', 'void f(){int a = 0x;}',
                       'void f(){double x = 1e999;}', 'void f(){struct S {int x;} s; if(s) return;}']:
            with self.subTest(source=source), self.assertRaises(AgError): compile(source)
        with self.assertRaises(AgError): run('int main(){return (int)(1.0/0.0);}')
