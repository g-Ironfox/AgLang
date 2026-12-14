import unittest

from aglang import AgError, AgType, HostFunction, HostModule, compile, run


class LibraryTests(unittest.TestCase):
    def test_shared_program_and_storage(self):
        program = compile('''#include "state.h"
            int step(State *s) { advance(s); return s->value; }
        ''', libraries={'state': '''
            struct State { int value; };
            void advance(State *s) { s->value++; }
        '''})
        with program.create_vm() as vm:
            state = vm.alloc('State')
            vm.function('advance')(state)
            self.assertEqual(vm.function('step')(state), 2)

    def test_nested_includes_share_symbols_and_deduplicate(self):
        integer = AgType.int()
        host = HostModule({}, {'inc': HostFunction((integer,), integer, lambda x: x + 1)})
        libraries = {
            'math': '#include <math.h>\nint add(int x) { return inc(x); }',
            'a': '#include "math.h"\nint first() { return add(40); }',
            'b': '#include "math.h"\nint second(int x) { return add(x); }',
        }
        self.assertEqual(run('''#include "a.h"
            #include "b.h"
            #include "a.h"
            int main() { return second(first()); }
        ''', modules={'math': host}, libraries=libraries), 42)

    def test_rejected_libraries(self):
        for libraries, error in [
            ({}, 'unknown AgLang library'),
            ({'a': 'int main() { return 0; }'}, 'cannot define main'),
            ({'a': '#include "b.h"', 'b': '#include "a.h"'}, 'a -> b -> a'),
            ({'a': 'int f() { return true; }'}, 'a.h'),
            ({'a': 'int f() { return 0; } int f() { return 1; }'}, 'duplicate'),
            ({'a': 10}, 'source text'),
            ({'a': ' ' * 1_000_000}, 'combined source'),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(AgError, error):
                compile('#include "a.h"', libraries=libraries)

    def test_visibility_and_entry_point(self):
        libs = {'a': 'int f() { return 42; }'}
        with self.assertRaises(AgError): compile('int g() { return f(); }', libraries=libs)
        with self.assertRaises(AgError): compile('int g() { return f(); }\n#include "a.h"', libraries=libs)
        with self.assertRaises(AgError): run('#include "a.h"', libraries=libs)
        self.assertEqual(compile('#include "a.h"', libraries=libs).function('f')(), 42)
