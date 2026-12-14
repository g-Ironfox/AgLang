"""The Python host owns the frame loop and applies decisions made by AgLang."""
from pathlib import Path

from aglang import HostFunction, HostModule, Type, compile


def compile_engine(can_move):
    integer = Type("int")
    observation = Type("Observation")
    engine = HostModule(
        structs={"Observation": {"position": integer}},
        functions={"can_move": HostFunction((integer,), Type("bool"), can_move)},
    )
    source = Path(__file__).with_name("engine.ag").read_text(encoding="utf-8")
    return compile(source, modules={"engine": engine})


def main():
    program = compile_engine(lambda position: -2 <= position <= 2)
    with program.create_vm() as vm:
        decide = vm.function(
            "decide",
            params=(Type("Pointer", Type("AgentState")), Type("Pointer", Type("Observation"))),
            returns=Type("Decision"),
        )
        state = vm.alloc("AgentState")
        obs = vm.alloc("Observation")
        position = 2
        for _ in range(3):
            obs.write({"position": position})
            decision = decide(state, obs)
            position += decision["movement"]
            snapshot = state.read()
            print(f"Frame {snapshot['frame_count']}: {snapshot['last_position']} -> {position}, "
                  f"recharge={decision['recharge']}")


if __name__ == "__main__":
    main()
