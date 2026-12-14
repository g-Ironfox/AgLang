"""Run a bounded ReAct loop in AgLang with a scripted or live model."""
import argparse
import json
import os
from pathlib import Path

from aglang import AgError, HostFunction, HostModule, Type, run


def scripted_model(messages):
    observations = [m["content"] for m in messages if m["content"].startswith("Observation: ")]
    if not observations:
        step = {"action": "lookup", "argument": "hours"}
    elif len(observations) == 1:
        step = {"action": "lookup", "argument": "price"}
    else:
        facts = " ".join(item.removeprefix("Observation: ") for item in observations)
        step = {"action": "finish", "argument": facts}
    return json.dumps(step)


def create_react_module(model=scripted_model, *, report=print):
    text = Type("Pointer", Type("char", const=True))
    buffer = Type("Pointer", Type("char"))
    history_type = Type("Pointer", Type("ReactTurn", const=True))

    def next_step(question, history, count, action, argument):
        messages = [
            {"role": "system", "content": (
                'Reply with one raw JSON object: {"action":"lookup","argument":"hours"}'
                ' (lookup accepts hours or price), or '
                '{"action":"finish","argument":"your answer"}. '
                'Use tool observations to answer. You have at most three turns.'
            )},
            {"role": "user", "content": question.read_cstr()},
        ]
        if history is None or not 0 <= count <= len(history):
            raise AgError("invalid history count")
        for i in range(count):
            turn = history[i]
            messages.extend([
                {"role": "assistant", "content": json.dumps({
                    "action": "lookup", "argument": turn["argument"].read_cstr(),
                })},
                {"role": "user", "content": "Observation: " + turn["observation"].read_cstr()},
            ])
        reply = model(messages)
        try:
            step = json.loads(reply)
        except (TypeError, ValueError):
            raise AgError("ReAct model did not return a JSON action") from None
        if (not isinstance(step, dict) or step.keys() != {"action", "argument"}
                or not isinstance(step["action"], str) or not step["action"].strip()
                or not isinstance(step["argument"], str) or not step["argument"].strip()):
            raise AgError("ReAct action must have nonempty action and argument strings")
        action.write_cstr(step["action"])
        argument.write_cstr(step["argument"])

    def lookup(key, output):
        result = {
            "hours": "The museum is open Tuesday from 10:00 to 17:00.",
            "price": "Entry costs $8.",
        }.get(key.read_cstr(), "Unknown key. Use hours or price.")
        output.write_cstr(result)

    return HostModule(
        structs={
            "ReactTurn": {"argument": text, "observation": text},
        },
        functions={
            "next_step": HostFunction((text, history_type, Type("int"), buffer, buffer),
                                      Type("void"), next_step),
            "lookup": HostFunction((text, buffer), Type("void"), lookup),
            "report": HostFunction((text, text), Type("void"),
                                   lambda label, value: report(f"{label.read_cstr()}: {value.read_cstr()}")),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use the existing LLM host")
    parser.add_argument("--model", default="deepseek-flash")
    args = parser.parse_args()
    model = scripted_model
    try:
        if args.live:
            key = os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                parser.error("set DEEPSEEK_API_KEY to enable --live")
            from examples.llm.aglang_llm import create_chat_client

            chat = create_chat_client(key)

            def model(messages):
                return chat({"model": args.model, "max_tokens": 512}, messages)

        source = Path(__file__).with_name("react.ag").read_text(encoding="utf-8")
        return run(source, modules={"react": create_react_module(model)})
    except (AgError, ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"ReAct error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
