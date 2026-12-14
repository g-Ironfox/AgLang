"""Keep state across frames and share each frame's scores with a callback."""
from pathlib import Path

from aglang import AgRef, HostFunction, HostModule, AgType, compile
from aglang.arena import Arena


def normalize(scores: AgRef, count: int) -> None:
    for i in range(count):
        scores[i] = max(0, scores[i])


def main():
    integer = AgType.int()
    tools = HostModule({}, {
        "normalize": HostFunction((AgType.pointer(integer), integer), AgType.void(), normalize),
    })
    source = Path(__file__).with_name("scores.ag").read_text(encoding="utf-8")
    program = compile(source, modules={"tools": tools})
    with program.create_vm() as vm:
        update = vm.function("update")
        state = vm.alloc("State")
        for values in ([10, -4, 5], [27, -1]):
            with Arena(vm) as frame:
                scores = frame.array("int", values)
                update(state, scores, len(scores))
                print(list(scores), state.read())
            assert not scores.valid
        assert state.field("total").read() == 42


if __name__ == "__main__":
    main()
