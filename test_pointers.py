from pathlib import Path
import unittest

from aglang import AgError, HostFunction, HostModule, Type, compile, run


class PointerTests(unittest.TestCase):
    def test_linked_list(self):
        source = Path(__file__).parent / "examples" / "basics" / "linked_list.ag"
        self.assertEqual(run(source.read_text(encoding="utf-8")), 42)

    def test_local_and_field_addresses_and_value_copies(self):
        self.assertEqual(run('''
            struct Box { int value; int *ref; }
            void increment(int *p) { ++*p; }
            int main() {
                int count = 0;
                Box box = { .value = 10, .ref = &count };
                Box other = box;
                int *field = &box.value;
                int **alias = &field;
                if (*alias != &box.value || field == &other.value) { return 0; }
                box = (Box){ .value = 20, .ref = NULL };
                increment(*alias);
                increment(other.ref);
                return box.value + other.value + count;
            }
        '''), 32)

    def test_array_values_are_copied_on_write(self):
        self.assertEqual(run('''
            int main() {
                int items[] = {10, 20};
                int other[] = items;
                items[0] = 22;
                return items[0] + other[0];
            }
        '''), 32)

    def test_null_and_zero_initialization(self):
        self.assertEqual(run('''
            struct Value { int n; bool b; str text; int items[]; Value *next; }
            Value *nothing() { return NULL; }
            int main() {
                Value *v = alloc(Value);
                if (v->n != 0 || v->b || v->text != "" || array_len(v->items) != 0
                    || NULL != v->next || nothing() != NULL) { return 1; }
                free(v);
                free(NULL);
                return 0;
            }
        '''), 0)

    def test_invalid_pointer_operations(self):
        cases = [
            ('int main() { int *p = NULL; return *p; }', 'null pointer'),
            ('int main() { int *p = NULL; { int x = 1; p = &x; } *p = 2; return 0; }', 'dangling'),
            ('int *f() { int x = 1; int *p = &x; return p; } int main() { return *f(); }', 'dangling'),
            ('int main() { int *p = NULL; for (int i = 0; i < 1; i++) { p = &i; } return *p; }', 'dangling'),
            ('int main() { int *p = alloc(int); int *q = p; free(p); int *r = alloc(int); return *q; }', 'dangling'),
            ('int main() { int *p = alloc(int); free(p); free(p); return 0; }', 'double free'),
            ('int main() { int x = 1; free(&x); return 0; }', 'heap base pointer'),
            ('struct S { int n; } int main() { S *p = alloc(S); free(&p->n); return 0; }', 'heap base pointer'),
            ('int *f() { int x = 1; return &x; }', 'cannot return address of local'),
            ('struct S { S field; }', 'recursive value field'),
            ('int main() { const int x = 1; int *p = &x; return 0; }', 'immutable'),
            ('int main() { int a[] = {1}; int *p = &a[0]; return 0; }', 'not addressable'),
            ('int main() { int *p = 0; return 0; }', r'expected int\*'),
            ('int main() { int *p = NULL; p++; return 0; }', 'expected int'),
        ]
        for source, message in cases:
            with self.subTest(source=source), self.assertRaisesRegex(AgError, message):
                compile(source) if 'main' not in source else run(source)

    def test_python_boundary_rejects_pointers_recursively(self):
        pointer = Type("Pointer", Type("int"))
        for params, result in [((pointer,), Type("void")), ((), pointer)]:
            module = HostModule({}, {"callback": HostFunction(params, result, lambda *args: None)})
            with self.assertRaisesRegex(AgError, "Python boundary"):
                compile("import host;", modules={"host": module})

        program = compile('''
            struct Inner { int *p; }
            struct Outer { Inner items[]; }
            void consume(Outer input) {}
            Outer produce() { return (Outer){ .items = {} }; }
        ''')
        for name in ("consume", "produce"):
            with self.subTest(name=name), self.assertRaisesRegex(AgError, "Python boundary"):
                program.function(name)
