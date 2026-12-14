import unittest

from aglang import AgError, AgType, compile, run


class CharTests(unittest.TestCase):
    def test_utf8_and_literals(self):
        self.assertEqual(run(r'''
            int main() {
                char text[] = "\xe4\xb8\xad" "!";
                if (sizeof(text) != 5 || text[4] != '\0') { return 0; }
                if ("abc"[1] != 'b' || sizeof("abc") != 4) { return 0; }
                text[3] = '?';
                return strlen(text);
            }
        '''), 4)

    def test_byte_promotion_and_wrapping(self):
        self.assertEqual(run(r'''
            char byte(int n) { return n; }
            int main() {
                char ch = '\377';
                ch++;
                ch += 65;
                if (sizeof(char) != 1 || ch != 'A') { return 0; }
                return byte(-1) + ch - 'A';
            }
        '''), 255)

    def test_comparison_and_terminator(self):
        self.assertEqual(run(r'''
            int main() {
                char a[8] = "abc\0def";
                char b[] = "abc";
                if (a == b || strcmp(a, b) != 0 || strcmp(a, "abd") >= 0) { return 0; }
                return strlen(a + 1);
            }
        '''), 2)

    def test_python_buffer_and_read_only_storage(self):
        with compile('''
            char *name() { return "agent"; }
            int size(char *p) { return strlen(p); }
            void replace(char *p) { p[0] = 'A'; }
        ''').create_vm() as vm:
            text = vm.alloc('char', 5)
            self.assertEqual(text.write_cstr('a\u4e2d'), 4)
            self.assertEqual(vm.function('size')(text), 4)
            vm.function('replace')(text)
            self.assertEqual(text.read_cstr(), 'A\u4e2d')
            with self.assertRaises(AgError): text.write_cstr('ab\u4e2d')
            self.assertEqual(text.read_cstr(), 'A\u4e2d')
            literal = vm.function('name')()
            with self.assertRaises(AgError): literal.write_cstr('x')
            with self.assertRaises(AgError): vm.function('replace')(literal)
            self.assertEqual(literal.read_cstr(), 'agent')
            with self.assertRaises(AgError): text.write(256)
            with self.assertRaises(AgError): text.write_cstr('a\0b')
            with self.assertRaises(AgError): vm.array('char', [255, 0]).read_cstr()
            with self.assertRaises(AgError): vm.alloc(AgType('str'))
        self.assertFalse(literal.valid)

    def test_invalid_buffers_and_removed_syntax(self):
        for statement in ['char a[3] = "abc"; return strlen(a);',
                          'char a[2] = "abc"; return 0;',
                          'return strlen(NULL);', 'char c = \'ab\'; return c;',
                          'str s = "old"; return 0;', 'return str_len("old");']:
            with self.subTest(statement=statement), self.assertRaises(AgError):
                run('int main() {' + statement + '}')
