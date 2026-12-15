"""Print one full sample input/output per technique, using the prompts from the four
starter files unchanged (imports them). Also tries one extra input per technique that
the built-in checks do not cover.  Run from repo root:  python runs/samples.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama import chat  # noqa: E402

import chain_of_thought as cot  # noqa: E402
import k_shot_prompting as ks  # noqa: E402
import rag  # noqa: E402
import tool_calling as tc  # noqa: E402

print("### k-shot")
for msg in ["My card was charged twice for order 4412.", "Do you sell gift cards?"]:
    print(f"IN : {msg}\nOUT: {ks.classify(ks.YOUR_SYSTEM_PROMPT, msg)}")

print("\n### chain-of-thought (full reply)")
for order in ["Bought 45 days ago, unused.", "Bought 3 days ago, used twice, not final sale."]:
    resp = chat(
        model=cot.MODEL,
        messages=[
            {"role": "system", "content": cot.YOUR_SYSTEM_PROMPT + "\n" + cot.POLICY},
            {"role": "user", "content": order},
        ],
        options={"temperature": 0.0},
    )
    print(f"IN : {order}\nOUT:\n{resp.message.content.strip()}\n")

print("### tool calling (full round trip)")
for message in ["Hi, can you check on order 4412 for me?", "Where is order 5555?"]:
    msgs = [
        {"role": "system", "content": tc.YOUR_SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    resp = chat(model=tc.MODEL, messages=msgs, tools=tc.TOOLS, options={"temperature": 0.0})
    calls = resp.message.tool_calls or []
    print(f"IN : {message}")
    for call in calls:
        oid = str(call.function.arguments.get("order_id"))
        result = tc.get_order_status(oid)
        print(f"TOOL CALL: {call.function.name}(order_id={oid!r}) -> {result!r}")
        msgs += [resp.message, {"role": "tool", "content": result, "tool_name": call.function.name}]
    final = chat(model=tc.MODEL, messages=msgs, options={"temperature": 0.0})
    print(f"OUT: {final.message.content.strip()}\n")

print("### RAG")
for q in ["Do you ship internationally?", "Which payment methods do you accept?",
          "What's your CEO's home address?"]:
    ctx = rag.YOUR_RETRIEVER(q, rag.load_chunks())
    print(f"IN : {q}\nRETRIEVED: {ctx}\nOUT: {rag.answer(q)}\n")
