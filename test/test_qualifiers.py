import unittest

from aglang import AgError, HostFunction, HostModule, AgType, compile, run


class QualifierTests(unittest.TestCase):
    def test_const_at_each_pointer_level(self):
        self.assertEqual(run('''int main() {
            int a[] = {20, 1};
            int const *p = a;
            int *const fixed = &a[1];
            const int *const both = fixed;
            *fixed = 22;
            int first = *p++;
            if (p != fixed || both - a != 1) return 0;
            return first + *both;
        }'''), 42)

    def test_parameter_copies_and_array_adjustment(self):
        self.assertEqual(run('''
            int sum(const int *p, int n) {
                int total = 0;
                while (n-- > 0) total += *p++;
                return total;
            }
            void set(int a[const 2]) { a[0] = 20; }
            int main() {
                int a[] = {0, 20};
                int n = 2;
                set(a);
                return sum(a, n) + n;
            }
        '''), 42)
        with self.assertRaises(AgError): compile('void bad(int a[const]) { a++; }')

    def test_array_decay_and_type_names(self):
        self.assertEqual(run('''
            int read(const int (*p)[2]) { return p[0][1]; }
            int main() {
                int a[][2] = {0, 20};
                const int b[][2] = {0, 20};
                const char text[] = "ok";
                if (sizeof(const int *const) != sizeof(int *)) return 0;
                return read(a) + read(b) + strlen(text);
            }
        '''), 42)

    def test_const_is_shallow_for_pointer_members(self):
        self.assertEqual(run('''
            struct View { int *p; int a[2]; }
            int main() {
                int n = 0;
                const View v = {.p = &n, .a = {42}};
                const int *p = v.a;
                *v.p = *p;
                return n;
            }
        '''), 42)

    def test_reject_qualifier_loss(self):
        for code in ('int *p = &n;', 'int *p = ro;', 'int *p = true ? &x : ro;',
                     'int *p = false ? ro : &x;', 'ro[0]++;', '*ro += 1;', 'free(ro);',
                     'int *const p = &x; p++;', 'int *const p = &x; p = NULL;',
                     'int *p = &x; const int **q = &p;', 'int **p = &ro;',
                     'const S s = {.a = {1}}; int *p = s.a;',
                     'const S s = {.a = {1}}; s.a[0] = 2;',
                     'T t = {.x = 0}; t.x = 2;', 'T t = {.x = 0}; t = t;'):
            with self.subTest(code=code), self.assertRaisesRegex(AgError, 'static semantic'):
                compile('struct S { int a[2]; } struct T { const int x; } '
                        'void f() { int x = 1; const int n = 2; const int *ro = &n; ' + code + '}')

    def test_python_readonly_aliases_and_fields(self):
        program = compile('''
            struct Item { int x; }
            const Item *view(const Item *items) { return items; }
            void update(Item *p) { p->x++; }
        ''')
        with program.create_vm() as vm:
            data = vm.array('Item', [{'x': 1}, {'x': 2}])
            view = vm.function('view')(data)
            self.assertEqual(view.type, AgType('Item', const=True))
            with self.assertRaises(AgError): view[1] = {'x': 0}
            with self.assertRaises(AgError): view.field('x').write(0)
            with self.assertRaises(AgError): vm.function('update')(view)
            vm.function('update')(data)
            self.assertEqual(view[0], {'x': 2})

    def test_readonly_callback_and_result_validation(self):
        text = AgType('Pointer', AgType('char', const=True))
        output = AgType('Pointer', AgType('char'))
        seen = []
        host = HostModule({}, {
            'inspect': HostFunction((text,), AgType('void'), seen.append),
            'strip': HostFunction((text,), output, lambda p: p),
        })
        program = compile('''#include <api.h>
            void read(char *p) { inspect(p); }
            void bad(char *p) { strip(p); }
        ''', modules={'api': host})
        with program.create_vm() as vm:
            buf = vm.array('char', [65, 0])
            vm.function('read')(buf)
            self.assertEqual(seen[0].read_cstr(), 'A')
            with self.assertRaises(AgError): seen[0].write_cstr('B')
            with self.assertRaises(AgError): seen[0][0] = 0
            with self.assertRaises(AgError): vm.function('bad')(buf)
