import unittest

from aglang import AgError, AgType, HostFunction, HostModule, compile, run


class IntegerTests(unittest.TestCase):
    def test_widths_and_aliases(self):
        for bits, spelling in [(8, 'signed char'), (16, 'short'), (32, 'int'), (64, 'long')]:
            with self.subTest(bits=bits):
                self.assertEqual(AgType.parse(spelling), AgType.integer(bits))
                self.assertEqual(AgType.parse(f'uint{bits}_t'), AgType.integer(bits, signed=False))
                self.assertEqual(run(f'int main() {{ return sizeof({spelling}); }}'), bits // 8)
        self.assertEqual(AgType.parse('size_t'), AgType.parse('long unsigned int'))
        self.assertEqual(AgType.parse('ptrdiff_t'), AgType.parse('signed long'))
        self.assertNotEqual(AgType.parse('long'), AgType.parse('long long'))
        self.assertEqual(AgType.parse('unsigned const short *'), AgType.parse('const uint16_t *'))

    def test_literal_selection_and_promotions(self):
        for expr in ['sizeof(0xffffffff) == 4', 'sizeof(2147483648) == 8',
                     'sizeof(1U << 1LL) == 4', 'sizeof(1ul) == 8', 'sizeof(1LLU) == 8',
                     'sizeof(+(uint8_t)1) == 4', 'sizeof(sizeof(int)) == 8',
                     'sizeof(strlen("a")) == 8', '077 == 63', '-1 > 1U', '-1L < 1U',
                     '-1LL > 1UL', '0xffffffff + 1 == 0', '~0U == 4294967295U',
                     '(uint16_t)65535 + 1 == 65536', '(1ULL << 63) >> 63 == 1']:
            with self.subTest(expr=expr): self.assertEqual(run('int main(){return ' + expr + ';}'), 1)

    def test_updates_and_constant_folding(self):
        self.assertEqual(run('''int main() {
            int a[(0xffffffffU + 3U)];
            uint8_t b = 255; unsigned int x = 0; unsigned long long y = 0;
            if (b++ != 255 || b != 0 || --x != 0xffffffffU) return 0;
            y -= 1; y >>= 63; x += 2;
            return sizeof(a) + x + y;
        }'''), 10)
        self.assertEqual(run('''int main(){unsigned x = -1;
            switch(x){case -1: return 42; default: return 0;}}'''), 42)

    def test_signed_limits_and_invalid_types(self):
        self.assertEqual(compile('long f(){return -9223372036854775808;}').function('f')(), -(2**63))
        for code in ('2147483647 + 1;', '1U << 32;', '1LL << 63;', 'int16_t n = 32768;',
                     'int x = -2147483648; x /= -1;', 'int x = 2147483647; x++;',
                     'int a[2147483647+1];', '18446744073709551616ULL;', '1uu;', '1lL;', '09;'):
            with self.subTest(code=code), self.assertRaises(AgError): run('int main(){'+code+'return 0;}')
        for text in ('unsigned signed', 'long short', 'unsigned float', 'int char', 'long long long'):
            with self.subTest(text=text), self.assertRaises(AgError): AgType.parse(text)

    def test_python_boundaries(self):
        api = HostModule({'Box': {'n': AgType.parse('uint64_t')}}, {
            'read': HostFunction((AgType.struct('Box'),), AgType.parse('uint64_t'), lambda box: box['n'])})
        program = compile('#include <api.h>\nuint64_t f(Box b){return read(b);}', modules={'api': api})
        f = program.function('f')
        self.assertEqual(f({'n': 2**64-1}), 2**64-1)
        for value in [-1, 2**64, True]:
            with self.assertRaises(AgError): f({'n': value})
        with program.create_vm() as vm:
            ref = vm.alloc('uint8_t')
            with self.assertRaises(AgError): ref.write(256)
            with self.assertRaises(AgError): vm.alloc('int').write(2**31)

    def test_hex_float_and_lp64_mappings(self):
        self.assertEqual(run('int main(){_Bool b=1; return b ? 0x1.5p+5f : 0;}'), 42)
        self.assertEqual(compile('double f(){return 0X.8P-1;}').function('f')(), .25)
        for name in ('intptr_t', 'uintptr_t', 'intmax_t', 'uintmax_t'):
            self.assertEqual(AgType.parse(name), AgType.integer(64, signed=not name.startswith('u')))
        self.assertEqual(run('int main(){return (unsigned char)256.0;}'), 0)
        for expr in ('0x1p9999', '0x1.2', '(-1)<<2'):
            with self.subTest(expr=expr), self.assertRaises(AgError): run('int main(){return '+expr+';}')

    def test_short_circuit_constant_expressions(self):
        self.assertEqual(run('''enum Mode {N = (1U < -1) ? 40 : 1/0, M = !0 && (1 || 1/0)};
            int main(){ int a[(int)(-0x1p1)+4];
                switch(1){case 3>2: return N+M+sizeof(a)/sizeof(int)-1; default:return 0;} }'''), 42)
        self.assertEqual(AgType.parse('int[(2>1)?4:1/0]'), AgType.array(AgType.int(), 4))
        with self.assertRaises(AgError): compile('enum X { A = 0 ? 1 : 1/0 };')
