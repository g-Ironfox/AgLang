import unittest

from aglang import AgError, HostFunction, HostModule, Type, compile, run


class ArrayTests(unittest.TestCase):
    def test_dimensions_initializers_and_sizeof(self):
        self.assertEqual(run('''
            int main() {
                int matrix[][3] = {{1, 2}, {3}};
                int blank[4];
                if (sizeof(matrix) != sizeof(int[2][3])) { return 0; }
                if (sizeof(matrix) / sizeof(matrix[0]) != 2) { return 0; }
                if (sizeof(matrix[1]) != 3 * sizeof(int)) { return 0; }
                return matrix[0][1] + matrix[1][0] + matrix[1][2] + blank[3];
            }
        '''), 5)

    def test_sizeof_does_not_evaluate_operand(self):
        self.assertEqual(run('''
            int main() {
                int *p = NULL;
                int a[3];
                return sizeof(*p) + sizeof(a[1 / 0]);
            }
        '''), 16)

    def test_multidimensional_parameter_aliases_row(self):
        self.assertEqual(run('''
            void fill(int rows[][3]) {
                int *row = rows[1];
                row[2] = 42;
            }
            int main() { int m[2][3]; fill(m); return m[1][2]; }
        '''), 42)

    def test_pointer_traversal_and_difference(self):
        self.assertEqual(run('''
            int main() {
                int a[] = {10, 12, 20};
                int *p = a;
                int *end = a + 3;
                if (p != &a[0] || end - p != 3) { return 0; }
                int sum = 0;
                while (p < end) { sum += *p; p++; }
                p -= 2;
                if (p[-1] != 10 || *(1 + p) != 20) { return 0; }
                return sum;
            }
        '''), 42)

    def test_fields_copy_and_pointers_alias(self):
        self.assertEqual(run('''
            struct S { int values[2]; }
            int main() {
                S first = { .values = {1} };
                S copy = first;
                int *refs[2] = {&first.values[0]};
                if (refs[1] != NULL) { return 0; }
                *refs[0] = 41;
                return first.values[0] + copy.values[0];
            }
        '''), 42)

    def test_host_borrows_array_and_offset(self):
        seen = []
        def mutate(p):
            seen.append(p)
            p[1] = 42
            return p.offset(1)
        ptr = Type('Pointer', Type('int'))
        host = HostModule({}, {'mutate': HostFunction((ptr,), ptr, mutate)})
        self.assertEqual(run('''import api; int main() {
            int a[3]; int *p = mutate(a + 1);
            if (p != &a[2]) { return 0; }
            return a[2];
        }''', modules={'api': host}), 42)
        self.assertFalse(seen[0].valid)

    def test_python_array_parameter_and_fixed_field(self):
        program = compile('''
            struct Pair { int items[2]; }
            int sum(Pair x) { return x.items[0] + x.items[1]; }
            void set_first(int values[10]) { values[0] = 42; }
        ''')
        total = program.function('sum')
        self.assertEqual(total({'items': [20, 22]}), 42)
        for bad in ([], [1], [1, 2, 3]):
            with self.assertRaises(AgError): total({'items': bad})
        with program.create_vm() as vm:
            data = vm.array('int', [0])
            vm.function('set_first')(data)
            self.assertEqual(data[0], 42)

    def test_python_rows_preserve_dimensions(self):
        program = compile("""
            void set_cell(int rows[][3], int col) { rows[1][col] = 42; }
        """)
        row = Type('Array', Type('int'), 3)
        with program.create_vm() as vm:
            matrix = vm.array(row, [[1, 2, 3], [4, 5, 6]])
            set_cell = vm.function('set_cell')
            set_cell(matrix, 2)
            self.assertEqual(matrix[1], [4, 5, 42])
            with self.assertRaises(AgError): set_cell(matrix, 3)
            with self.assertRaises(AgError): set_cell(vm.alloc('int', 6), 0)

    def test_invalid_declarations_and_removed_apis(self):
        for code in ['int a[0];', 'int a[] = {};', 'int a[1] = {1, 2};',
                     'int n = 2; int a[n];', 'int a[2][];', 'int[] a = {1};',
                     'int a[2]; int b[2]; a = b;', 'int a[2]; int b[] = a;',
                     'int a[2]; int n = array_len(a);', 'const int a[2]; int *p = a;']:
            with self.subTest(code=code), self.assertRaises(AgError):
                compile('int main() {' + code + 'return 0; }')
        with self.assertRaises(AgError): compile('struct S { int a[]; }')
        with self.assertRaises(AgError): compile('int *f() { int a[2]; return a; }')
        with compile('').create_vm() as vm:
            with self.assertRaises(AgError): vm.alloc(Type('List', Type('int')))

    def test_runtime_bounds_and_provenance(self):
        for code in ['return *(a + 2);', 'return *(a - 1);', 'return a[-1];',
                     'int *p = a + 2; *p = 1; return 0;', 'return a - b;',
                     'int m[2][2]; int *row = m[0]; return row[2];',
                     'int *p = NULL; { int x[2]; p = x; } return p[0];']:
            with self.subTest(code=code), self.assertRaisesRegex(AgError, 'runtime error'):
                run('int main() { int a[2]; int b[2];' + code + '}')

    def test_writes_do_not_copy_a_whole_local_buffer(self):
        self.assertEqual(run('''int main() {
            int a[4096];
            for (int i = 0; i < 4096; i++) { a[i] = i; }
            return a[4095];
        }'''), 4095)
