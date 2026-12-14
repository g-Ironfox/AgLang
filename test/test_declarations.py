import unittest

from aglang import AgError, AgType, compile, run


class DeclarationTests(unittest.TestCase):
    def test_opaque_pointer_and_vm(self):
        program = compile('''typedef struct Handle Handle;
            struct Holder { Handle *ptr; };
            Handle *identity(Handle *p) { return p; }
            int main(){ Holder h; return identity(h.ptr) == NULL && sizeof(Handle *) == 8; }''')
        self.assertEqual(program.function('main')(), 1)
        with program.create_vm() as vm:
            ty = AgType.parse('struct Handle *')
            self.assertIsNone(vm.function('identity', params=(ty,), returns=ty)(None))
            self.assertIsNone(vm.alloc(ty).read())
            with self.assertRaises(AgError): vm.alloc('Handle')

    def test_opaque_pointer_function_before_layout(self):
        self.assertEqual(run('''struct O;
            O *identity(O *p){return p;}
            struct O {int n;};
            int main(){struct O o={42}; return identity(&o)->n;}'''), 42)

    def test_layout_must_be_available_at_use(self):
        for expr in ('S x;', 'sizeof(S);', 'sizeof(*p);', 'alloc(S);', 'p->x;',
                     'p[0];', 'p[0].x = 3;', 'p++;', 'p += 1;', 'p+1;', 'p-p;'):
            with self.subTest(expr=expr), self.assertRaisesRegex(AgError, 'incomplete'):
                compile('struct S; void f(S *p){' + expr + '} struct S {int x;};')

    def test_mutual_tags_and_prototypes(self):
        self.assertEqual(run('''struct A; struct B;
            int get(A); struct A { B *b; }; struct B { int x; A *a; };
            int get(A a){return a.b->x;} int get(A);
            int main(){ B b = {42}; A a = {&b}; b.a = &a; return get(*b.a); }'''), 42)
        with self.assertRaises(AgError): compile('int f(int x){return x;} int f(double);')

    def test_local_tag_shadowing(self):
        self.assertEqual(run('''struct Item {int n;};
            int f(){struct Item; struct Item *p; struct Item {int x;};
                Item a={40}; p=&a; return p->x;}
            int main(){ Item a={2}; {struct Item {double z;} b;} return f()+a.n; }'''), 42)
        with self.assertRaises(AgError): compile('void f(){struct X; X x; struct X {int n;};}')

    def test_row_return_and_abstract_alloc(self):
        self.assertEqual(run('''int (*row(int (*)[2]))[1+1];
            int (*row(int a[][2]))[2] {return a;}
            int main(){int (*p)[2]=alloc(int[2]); (*row(p))[1]=42;
                int x=(*p)[1]; free(p); return x;}'''), 42)
        for code in ('int f()[3]{}', 'int (*f)(int);', 'int (*f())[2]; int (*f())[3]{return NULL;}'):
            with self.subTest(code=code), self.assertRaises(AgError): compile(code)
