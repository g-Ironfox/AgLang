import unittest

from aglang import AgError, compile, run


class ControlFlowTests(unittest.TestCase):
    def test_backedge_reuses_storage_and_reruns_initializer(self):
        self.assertEqual(run('''int main(){ int n=0, *p;
            again: int x=++n; if(n==1){p=&x; goto again;} return *p+40; }'''), 42)

    def test_jump_past_shadowing_initializer(self):
        self.assertEqual(run('''int main(){int x=42; goto inner;
            if(0){int x=1/0; inner: if(x) return -1; goto done;}
            return 0; done: return x;}'''), 42)

    def test_jump_into_for_and_out_of_block(self):
        self.assertEqual(run('''int main(){goto enter;
            for(int i=10;i<3;i++){enter: if(i==2) return 42; continue;} return 0;}'''), 42)
        with self.assertRaisesRegex(AgError, 'dangling'):
            run('int main(){int *p; {int x=1;p=&x;goto done;}done:return *p;}')

    def test_labels_and_reachable_exit(self):
        for code in ('void f(){goto missing;}', 'void f(){label:; label:;}',
                     'void f(){goto x;} void g(){x:;}', 'int f(){goto end;return 1;end:;}',
                     'void f(){case 1:;}', 'void f(){switch(0){default:;default:;}}',
                     'int f(int x){switch(x){case 1:break;default:return 2;}}'):
            with self.subTest(code=code), self.assertRaises(AgError): compile(code)
        self.assertEqual(run('int main(){goto end; start:return 42; end:goto start;}'), 42)

    def test_switch_has_shared_scope_and_skips_initializers(self):
        f = compile('''int f(int n){switch(n){int y=1/0;
            case 1: int x=40; case 2: return x+y+2; default:return 0;}}''').function('f')
        self.assertEqual([f(1), f(2), f(3)], [42, 2, 0])
        with self.assertRaises(AgError): compile('void f(){switch(1){case 1:int x;case 2:int x;}}')
        with self.assertRaises(AgError): compile('void f(){switch(1){case 1:typedef int X;} X x;}')

    def test_nested_case_and_loop_continue(self):
        self.assertEqual(run('''int main(){int sum=0;
            for(int i=0;i<3;i++) switch(i){
                case 0: continue;
                if(0){case 1: sum+=40;break;}
                default:switch(1){case 1:sum+=2;break;} }
            return sum;}'''), 42)

    def test_goto_budget(self):
        with self.assertRaisesRegex(AgError, 'execution limit'):
            run('int main(){loop:goto loop;}')
