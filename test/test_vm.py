import unittest

from aglang import AgError, AgRef, HostFunction, HostModule, AgType, compile, run
from aglang_arena import Arena


INT = AgType('int')
PTR = AgType('Pointer', INT)


class VMTests(unittest.TestCase):
    def test_shared_buffer_and_nested_field(self):
        program = compile('''
            struct Item { int n; }
            struct Input { Item *items; int count; }
            int *update(Input *data) {
                for (int i = 0; i < data->count; i++) { data->items[i].n++; }
                return &data->items[1].n;
            }
        ''')
        with program.create_vm() as vm:
            update = vm.function('update')
            items = vm.array('Item', [{'n': 1}, {'n': 2}])
            data = vm.alloc('Input')
            data.write({'items': items, 'count': len(items)})
            field = update(data)
            self.assertEqual(field, items.offset(1).field('n'))
            self.assertEqual(field.type, INT)
            field.write(40)
            self.assertEqual(update(data).read(), 41)
            self.assertEqual(list(data.read()['items']), [{'n': 3}, {'n': 41}])
            self.assertEqual(len(field), 1)
            vm.free(items)
            self.assertFalse(field.valid)
            with self.assertRaises(AgError): update(data)
        self.assertFalse(data.valid)
        with self.assertRaises(AgError): update(data)

    def test_vm_isolation_types_and_bounds(self):
        program = compile('int *get(int *a, int i) { return &a[i]; }')
        with program.create_vm() as vm, program.create_vm() as other:
            get = vm.function('get')
            a = vm.alloc(INT, 3)
            a[1] = 42
            self.assertEqual(get(a, 1).read(), 42)
            self.assertEqual(len(get(a, 1)), 2)
            for bad in (0, [1], vm.alloc('bool'), other.alloc('int')):
                with self.assertRaises(AgError): get(bad, 0)
            end = get(a, 3)
            self.assertEqual(len(end), 0)
            with self.assertRaises(AgError): end.read()
            with self.assertRaises(AgError): a[3] = 0
            for index in (-1, 4, True):
                with self.assertRaises(AgError): get(a, index)
                with self.assertRaises(AgError): a[index] = 0
            with self.assertRaises(AgError): a.write(False)
            with self.assertRaises(AgError): vm.free(a.offset(1))
            vm.free(a)
            with self.assertRaises(AgError): get(a, 0)
            with self.assertRaises(AgError): vm.free(a)

    def test_ownership_and_lifetime(self):
        program = compile('''
            int *make() { return alloc(int); }
            void drop(int *p) { free(p); }
            int read(int *p) { return *p; }
        ''')
        with program.create_vm() as vm:
            drop = vm.function('drop')
            p = vm.function('make')()
            p.write(7)
            self.assertEqual(vm.function('read')(p), 7)
            with self.assertRaises(AgError): vm.free(p)
            drop(p)
            self.assertFalse(p.valid)
            with self.assertRaises(AgError): p.read()
            state = vm.alloc('int')
            with self.assertRaises(AgError): drop(state)
            with Arena(vm) as frame:
                tmp = frame.array('int', [3, 4])
                with self.assertRaises(AgError): drop(tmp)
                state.write(tmp[1])
            self.assertFalse(tmp.valid)
            with self.assertRaises(AgError): frame.alloc('int')
            self.assertEqual(state.read(), 4)
        self.assertFalse(state.valid)

    def test_callback_borrows_stack_and_returns_pointer(self):
        captured = []

        def change(ref):
            self.assertIsInstance(ref, AgRef)
            captured.append(ref)
            ref.write(ref.read() + 1)
            return ref

        host = HostModule({}, {'change': HostFunction((PTR,), PTR, change)})
        source = '#include <host.h>\nint main() { int x = 40; (*change(&x))++; return x; }'
        self.assertEqual(run(source, modules={'host': host}), 42)
        self.assertFalse(captured[0].valid)
        with self.assertRaises(AgError): captured[0].read()

    def test_nested_host_signatures_and_null(self):
        host = HostModule({'Box': {'refs': AgType('Array', PTR, 2)}}, {
            'echo': HostFunction((AgType('Box'),), AgType('Box'), lambda box: box),
        })
        program = compile('#include <host.h>\nBox pass_box(Box b) { return echo(b); }', modules={'host': host})
        with program.create_vm() as vm:
            echo = vm.function('pass_box')
            data = {'refs': [vm.alloc('int'), None]}
            self.assertEqual(echo(data), data)
            with self.assertRaises(AgError): echo({'refs': [1, None]})

    def test_arena_cleanup_on_error_and_early_free(self):
        with compile('').create_vm(memory_limit=3) as vm:
            with self.assertRaisesRegex(ValueError, 'interrupted'):
                with Arena(vm) as arena:
                    early = arena.alloc('int')
                    vm.free(early)
                    buffer = arena.array('int', [1, 2, 3])
                    alias = buffer.offset(2)
                    raise ValueError('interrupted')
            self.assertFalse(alias.valid)
            arena.close()
            self.assertEqual(len(vm.alloc('int', 3)), 3)

    def test_arena_outlives_vm(self):
        with compile('').create_vm() as vm:
            arena = Arena(vm)
            ref = arena.alloc('int')
        self.assertFalse(ref.valid)
        arena.close()

    def test_memory_budget_tracks_live_storage(self):
        program = compile('struct Text { char data[3]; } Text *make() { return alloc(Text); } void drop(Text *p) { free(p); }')
        with program.create_vm(memory_limit=5) as vm:
            p = vm.function('make')()
            p.write({'data': [97, 98, 99]})
            spare = vm.alloc('int', 2)
            self.assertEqual(len(spare), 2)
            vm.free(spare)
            with self.assertRaises(AgError): vm.alloc('int', 3)
            with self.assertRaises(AgError): p.write({'data': [1, 2, 3, 4]})
            self.assertEqual(p.read(), {'data': [97, 98, 99]})
            vm.function('drop')(p)
            with Arena(vm) as arena:
                arena.alloc('int', 5)
                with self.assertRaises(AgError): vm.function('make')()
            self.assertEqual(vm.function('make')().read(), {'data': [0, 0, 0]})
