import unittest
from typing import get_type_hints

import aglang
from aglang import AgError, AgProgram, AgType, AgVM, HostFunction, HostModule


class AgTypeTests(unittest.TestCase):
    def test_public_names_and_annotations(self):
        program = aglang.compile('')
        self.assertIsInstance(program, AgProgram)
        with program.create_vm() as vm:
            self.assertIsInstance(vm, AgVM)
        for old in ('Type', 'Program', 'VM'):
            self.assertFalse(hasattr(aglang, old))
        self.assertIs(get_type_hints(AgType)['const'], bool)
        self.assertIs(get_type_hints(aglang.compile)['return'], AgProgram)

    def test_constructors_and_type_names(self):
        integer = AgType.int()
        for source, expected in [
            ('void', AgType.void()), ('bool', AgType.bool()),
            ('char const *', AgType.pointer(AgType.char(const=True))),
            ('int *const', AgType.pointer(integer, const=True)),
            ('const Observation *', AgType.pointer(AgType.struct('Observation', const=True))),
            ('int *[4]', AgType.array(AgType.pointer(integer), 4)),
            ('const int (*)[2 + 2]', AgType.pointer(AgType.array(AgType.int(const=True), 4))),
            ('int[sizeof(int)][1 << 2]', AgType.array(AgType.array(integer, 4), 8)),
        ]:
            with self.subTest(source=source):
                self.assertEqual(AgType.parse(source), expected)
                self.assertEqual(AgType.parse(str(expected)), expected)
        for source in ('int (*const [3])[4]', 'const char *const *', 'int (**)[3][2]'):
            ty = AgType.parse(source)
            self.assertEqual(AgType.parse(str(ty)), ty)

    def test_invalid_type_names_and_builders(self):
        for text in ('', None, 'const', 'int a', 'int;', 'int **p', 'int()', 'int (*)(int)',
                     'int[]', 'int[0]', 'int[-1]', 'int[1/0]', 'int[n]', 'int[1000001]',
                     'void *', 'void[3]', 'Array', 'Pointer', 'int *; int main() {}'):
            with self.subTest(text=text), self.assertRaises(AgError): AgType.parse(text)
        with self.assertRaises(AgError): AgType.struct('int')
        with self.assertRaises(AgError): AgType.pointer('int')
        with self.assertRaises(AgError): AgType.array(AgType.char(), True)
        with self.assertRaises(AgError): AgType.array(AgType.void(), 1)

    def test_binding_and_vm_storage(self):
        rows = AgType.parse('const int (*)[2]')
        host = HostModule({}, {'read': HostFunction((rows,), AgType.int(), lambda p: p[0][1])})
        program = aglang.compile('#include <api.h>\nint f(const int a[][2]) { return read(a); }',
                                 modules={'api': host})
        with program.create_vm() as vm:
            f = vm.function('f', params=(rows,), returns=AgType.int())
            data = vm.alloc('int[2]', 1)
            data[0] = [10, 42]
            self.assertEqual(f(data), 42)
            self.assertEqual(f(vm.array('int[2]', [[1, 2]])), 2)
            with self.assertRaises(AgError): vm.alloc('Unknown')
            with self.assertRaises(AgError): vm.function('f', params=(AgType.parse('int *[2]'),))
