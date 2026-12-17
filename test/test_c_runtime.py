import unittest
from unittest.mock import patch

from aglang import AgError, AgType, HostFunction, HostModule, compile, run
from c_runtime.aglang_c import AgCVM


class CRuntimeDifferentialTests(unittest.TestCase):
    def _runtimes(self, program):
        return (program.create_vm(), AgCVM(program))

    def test_scalar_execution_matches_python_vm(self):
        program = compile("""
            int fold(int n) {
                int total = 0;
                for (int i = 1; i <= n; i++) {
                    if (i % 2 == 0) total += i * 2;
                    else total += i;
                }
                return total;
            }
        """)
        python_vm, c_vm = self._runtimes(program)
        try:
            self.assertEqual(python_vm.function("fold")(20), c_vm.function("fold")(20))
        finally:
            python_vm.close()
            c_vm.close()

    def test_persistent_array_pointer_and_return_match(self):
        program = compile("""
            int *advance(int *items) {
                items[0] += 7;
                items[1] *= 2;
                return &items[1];
            }
        """)
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                items = vm.array("int", [5, 9, 13])
                result = vm.function("advance")(items)
                self.assertEqual(list(items), [12, 18, 13])
                self.assertEqual(result.read(), 18)
                self.assertEqual(len(result), 2)
                vm.free(items)
                self.assertFalse(result.valid)
        finally:
            python_vm.close()
            c_vm.close()

    def test_aggregate_arguments_returns_and_views_match(self):
        program = compile("""
            struct Pair { int left; int values[2]; }
            Pair transform(Pair pair) {
                pair.left += 3;
                pair.values[0] *= 2;
                pair.values[1] += pair.left;
                return pair;
            }
            int *second(Pair *pair) { return &pair->values[1]; }
        """)
        python_vm, c_vm = self._runtimes(program)
        source = {"left": 4, "values": [6, 8]}
        try:
            expected = python_vm.function("transform")(source)
            self.assertEqual(c_vm.function("transform")(source), expected)
            for vm in (python_vm, c_vm):
                pair = vm.alloc("Pair")
                pair.write(source)
                self.assertEqual(len(pair.field("values")), 1)
                self.assertEqual(pair.field("values").read(), [6, 8])
                field = vm.function("second")(pair)
                self.assertEqual(field.read(), 8)
                field.write(19)
                self.assertEqual(pair.read()["values"][1], 19)
                vm.free(pair)
        finally:
            python_vm.close()
            c_vm.close()

    def test_pointer_and_aggregate_host_callback_match(self):
        point = AgType.struct("Point")
        integer = AgType.int()
        pointer = AgType.pointer(integer)

        def update(output, value):
            output[0] += value["x"]
            return {"x": value["x"] + 1, "y": value["y"] * 2}

        host = HostModule({"Point": {"x": integer, "y": integer}}, {
            "update": HostFunction((pointer, point), point, update),
        })
        program = compile("""
            #include <host.h>
            struct Point pass(int *output, struct Point value) {
                return update(output, value);
            }
        """, modules={"host": host})
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                output = vm.alloc("int")
                output.write(10)
                result = vm.function("pass")(output, {"x": 3, "y": 7})
                self.assertEqual(result, {"x": 4, "y": 14})
                self.assertEqual(output.read(), 13)
                vm.free(output)
        finally:
            python_vm.close()
            c_vm.close()

    def test_field_pointer_view_cannot_overrun_into_neighbor(self):
        program = compile("""
            struct Record { int selected; int neighbor; }
            void write_next(int *value) { value[1] = 99; }
        """)
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                record = vm.alloc("Record")
                record.write({"selected": 12, "neighbor": 34})
                with self.assertRaises(AgError):
                    vm.function("write_next")(record.field("selected"))
                self.assertEqual(record.read(), {"selected": 12, "neighbor": 34})
                vm.free(record)
        finally:
            python_vm.close()
            c_vm.close()

    def test_python_owned_free_and_closed_reference_behavior_match(self):
        program = compile("void release(int *value) { free(value); }")
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                ref = vm.alloc("int")
                with self.assertRaises(AgError):
                    vm.function("release")(ref)
                vm.free(ref)
                self.assertFalse(ref.valid)
                with self.assertRaises(AgError):
                    len(ref)
        finally:
            python_vm.close()
            c_vm.close()

    def test_aglang_heap_ownership_and_runtime_error_cleanup_match(self):
        integer = AgType.int()
        pointer = AgType.pointer(integer)
        captured = []

        def capture(ref):
            captured.append(ref)
            return None

        host = HostModule({}, {
            "capture": HostFunction((pointer,), AgType.void(), capture),
        })
        program = compile("""
            #include <host.h>
            int *make_value() { return alloc(int); }
            void drop_value(int *value) { free(value); }
            void fail_after_borrow() {
                int local = 9;
                capture(&local);
                local = 1 / 0;
            }
        """, modules={"host": host})
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                value = vm.function("make_value")()
                with self.assertRaises(AgError): vm.free(value)
                vm.function("drop_value")(value)
                self.assertFalse(value.valid)
                with self.assertRaises(AgError): vm.function("fail_after_borrow")()
                self.assertFalse(captured[-1].valid)
        finally:
            python_vm.close()
            c_vm.close()

    def test_runtime_error_lines_and_nested_call_context_match(self):
        program = compile("""
            int inner() {
                return 1 / 0;
            }
            int middle() { return inner(); }
            int outer() { return middle(); }
        """)
        python_vm, c_vm = self._runtimes(program)
        try:
            messages = []
            for vm in (python_vm, c_vm):
                with self.assertRaises(AgError) as caught:
                    vm.function("outer")()
                messages.append(str(caught.exception))
            for message in messages:
                self.assertIn("line 3:", message)
                self.assertIn("in middle()", message)
                self.assertIn("in outer()", message)
        finally:
            python_vm.close()
            c_vm.close()

    def test_host_callback_failure_has_call_site_line(self):
        host = HostModule({}, {
            "explode": HostFunction((), AgType.int(),
                                    lambda: (_ for _ in ()).throw(ValueError("boom"))),
        })
        program = compile("""
            #include <host.h>
            int invoke() {
                return explode();
            }
        """, modules={"host": host})
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                with self.assertRaises(AgError) as caught:
                    vm.function("invoke")()
                message = str(caught.exception)
                self.assertIn("host function explode failed (ValueError)", message)
                self.assertIn("line 4:", message)
        finally:
            python_vm.close()
            c_vm.close()

    def test_vm_api_errors_do_not_reuse_previous_source_line(self):
        program = compile("""
            int fail() {
                return 1 / 0;
            }
        """)
        python_vm, c_vm = self._runtimes(program)
        try:
            refs = [vm.alloc("int") for vm in (python_vm, c_vm)]
            for vm in (python_vm, c_vm):
                with self.assertRaises(AgError): vm.function("fail")()
            for vm, ref in zip((python_vm, c_vm), refs):
                vm.free(ref)
                with self.assertRaises(AgError) as caught:
                    ref.read()
                self.assertNotIn("line ", str(caught.exception))
        finally:
            python_vm.close()
            c_vm.close()

    def test_maximum_call_depth_diagnostic_is_consistent(self):
        program = compile("int recurse() { return recurse(); }")
        python_vm, c_vm = self._runtimes(program)
        try:
            for vm in (python_vm, c_vm):
                with self.assertRaises(AgError) as caught:
                    vm.function("recurse")()
                self.assertIn("maximum call depth (64)", str(caught.exception))
        finally:
            python_vm.close()
            c_vm.close()

    def test_shared_execution_fuel_boundary_matches(self):
        program = compile("int run_forever() { while (true) {} return 0; }")
        python_vm, c_vm = self._runtimes(program)
        try:
            messages = []
            for vm in (python_vm, c_vm):
                with self.assertRaises(AgError) as caught:
                    vm.function("run_forever")()
                messages.append(str(caught.exception))
            for message in messages:
                self.assertIn("execution limit exceeded", message)
                self.assertIn("line 1:", message)
        finally:
            python_vm.close()
            c_vm.close()

    def test_memory_limit_counts_flat_typed_storage_slots(self):
        program = compile("struct Buffer { int items[3]; } Buffer *make() { return alloc(Buffer); } void release(Buffer *p) { free(p); }")
        python_vm, c_vm = (program.create_vm(memory_limit=3), AgCVM(program, memory_limit=3))
        try:
            for vm in (python_vm, c_vm):
                buffer = vm.function("make")()
                self.assertEqual(buffer.read(), {"items": [0, 0, 0]})
                with self.assertRaises(AgError):
                    vm.alloc("int")
                vm.function("release")(buffer)
                spare = vm.alloc("int")
                self.assertEqual(spare.read(), 0)
            python_vm.close()
        finally:
            python_vm.close()
            c_vm.close()

    def test_allocation_work_budget_matches_python_vm(self):
        success = compile("void work() { for (int i = 0; i < 8; i++) free(alloc(char[1000000])); }")
        failure = compile("void work() { for (int i = 0; i < 9; i++) free(alloc(char[1000000])); }")
        for program, should_fail in ((success, False), (failure, True)):
            python_vm, c_vm = self._runtimes(program)
            try:
                for vm in (python_vm, c_vm):
                    if should_fail:
                        with self.assertRaisesRegex(AgError, "allocation work"):
                            vm.function("work")()
                    else:
                        vm.function("work")()
            finally:
                python_vm.close()
                c_vm.close()

    def test_exact_signature_checks_match_expected_contract(self):
        program = compile("int identity(int value) { return value; }")
        _, c_vm = self._runtimes(program)
        try:
            self.assertEqual(c_vm.function("identity", params=(AgType.int(),),
                                           returns=AgType.int())(17), 17)
            with self.assertRaises(AgError):
                c_vm.function("identity", params=(AgType.bool(),))
        finally:
            c_vm.close()


class RuntimeDispatchExamples(unittest.TestCase):
    def test_high_level_calls_use_c_for_scalar_loop(self):
        with patch("c_runtime.AgCVM", wraps=AgCVM) as backend:
            self.assertEqual(run("""
                int sum(int n) {
                    int total = 0;
                    for (int i = 1; i <= n; ++i) total += i;
                    return total;
                }
                int main() { return sum(10); }
            """), 55)
        backend.assert_called_once()

    def test_program_function_uses_c_for_structure_values(self):
        program = compile("""
            struct Pair { int left; int right; }
            Pair swap(Pair value) {
                return (Pair){.left=value.right, .right=value.left};
            }
        """)
        self.assertEqual(program.function("swap")({"left": 3, "right": 8}),
                         {"left": 8, "right": 3})

    def test_local_array_argument_uses_python_fallback(self):
        source = """
            int first(int values[]) { return values[0]; }
            int main() { int values[] = {19, 23}; return first(values); }
        """
        with patch("c_runtime.AgCVM", side_effect=AssertionError("C path is unsupported here")):
            self.assertEqual(run(source), 19)

    def test_pointer_host_callback_uses_python_fallback(self):
        seen = []
        pointer = AgType.pointer(AgType.int())

        def change(ref):
            seen.append(ref)
            ref.write(ref.read() + 1)
            return ref

        host = HostModule({}, {
            "change": HostFunction((pointer,), pointer, change),
        })
        source = "#include <host.h>\nint main(){ int value=40; (*change(&value))++; return value; }"
        with patch("c_runtime.AgCVM", side_effect=AssertionError("C path is unsupported here")):
            self.assertEqual(run(source, modules={"host": host}), 42)
        self.assertFalse(seen[0].valid)

    def test_c_setup_rejection_falls_back_to_python(self):
        program = compile("int twice(int value) { return value * 2; }")
        with patch("c_runtime.AgCVM", side_effect=AgError("unsupported C feature")) as backend:
            self.assertEqual(program.function("twice")(21), 42)
        backend.assert_called_once_with(program)

    def test_c_runtime_error_does_not_replay_host_side_effect(self):
        calls = []
        host = HostModule({}, {
            "record": HostFunction((), AgType.int(), lambda: calls.append("called") or 1),
        })
        program = compile("""
            #include <host.h>
            int fail() {
                record();
                return 10 / (record() - 1);
            }
        """, modules={"host": host})
        with self.assertRaises(AgError):
            program.function("fail")()
        self.assertEqual(calls, ["called", "called"])



if __name__ == "__main__":
    unittest.main()
