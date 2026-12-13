"""The Python host owns the frame loop and applies decisions made by AgLang."""
from pathlib import Path

from aglang import HostFunction, HostModule, Type, compile


def bind_decide(can_move):
    integer = Type("int")
    observation = Type("Observation")
    engine = HostModule(
        structs={"Observation": {"position": integer}},
        functions={"can_move": HostFunction((integer,), Type("bool"), can_move)},
    )
    source = Path(__file__).with_name("engine.ag").read_text(encoding="utf-8")
    return compile(source, modules={"engine": engine}).function(
        "decide", params=(observation,), returns=Type("Decision"),
    )


def main():
    decide = bind_decide(lambda position: -2 <= position <= 2)
    position = 2
    for frame in range(3):
        decision = decide({"position": position})
        position += decision["movement"]
        print(f"Frame {frame}: position={position}, recharge={decision['recharge']}")


if __name__ == "__main__":
    main()
