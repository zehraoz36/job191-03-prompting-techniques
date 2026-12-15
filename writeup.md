Coding agent: Claude Code (I reviewed the changes).

# Week 3 Writeup: Prompting Techniques (Support-Desk Assistant)

**Setup:**
- Ollama with `llama3.1:8b`, the model the starter files use. I didn't change the model.
- Python 3.12 venv with `pip install ollama`.
- I only edited the `TODO` parts: each prompt, the tool descriptions, and the retriever
  in `rag.py`.

**Baseline:** first I ran all four files with the empty starter prompts
(`runs/baseline_empty_prompts.txt`), so I could see what each technique changed.

**Stability:** after the prompts were done, I ran every check 3 times
(`runs/stability_3_runs.txt`). All 12 runs passed: k-shot 4/4, CoT 3/3, tool call
PASS, RAG 3/3.

Sample outputs come from `runs/samples.py`, which imports the four files unchanged and
prints full replies (`runs/samples_output.txt`).

---

## 1. K-shot prompting (`k_shot_prompting.py`): 4/4
**Final prompt** (shortened. The full prompt has 8 examples):
```
You are a ticket router for an online store's support desk.
Classify each customer message into exactly one label:
billing, shipping, returns, technical, other.

Label meanings:
- billing: charges, payments, invoices, refunds of money already paid, prices
- shipping: delivery status, tracking, late or lost packages, delivery address
- returns: sending an item back, exchanges, return labels, return eligibility
- technical: the website or app is broken, errors, crashes, login problems
- other: anything else

Reply with the label only: one lowercase word, no punctuation, no explanation.

Examples:
Message: I was billed for a subscription I cancelled last month.
Label: billing
Message: My tracking number hasn't updated in five days.
Label: shipping
... (returns, technical, other, billing, shipping, technical)
```
**Sample:** `My card was charged twice for order 4412.` → `billing`. An input the check
doesn't cover: `Do you sell gift cards?` → `other`.

**What I learned:** with no prompt, the model wrote long helpful paragraphs ("i'm so sorry
to hear that your card was charged twice…"), so it scored 0/4. The examples made it copy
the `Label: <word>` pattern exactly, and it went to 4/4 on the first try.

## 2. Chain-of-thought (`chain_of_thought.py`): 3/3
**Final prompt:**
```
You decide whether a customer's order is eligible for a refund under the
refund policy below. Think step by step, checking every rule in order:

Step 1 - Days since purchase: is it 30 days or fewer? (If the order doesn't say, assume
the rule is met.)
Step 2 - Condition: is the item unused / in original condition? (If not stated, assume
it is.)
Step 3 - Final sale: is it a final-sale item? Final-sale items are NEVER refundable.

Write one short line per step, each ending in PASS or FAIL.
The order is eligible only if all three steps PASS.

The very last line of your reply must be exactly one of these, with nothing after it:
DECISION: YES
DECISION: NO
```
**Sample:** `Bought 45 days ago, unused.` →
```
Step 1 - FAIL
Step 2 - PASS
Step 3 - NOT APPLICABLE (no indication it's a final-sale item)
DECISION: NO
```
**What I learned:**
- With no prompt it scored 0/3 because no reply ended in a `DECISION:` line (`-> ?`).
  Splitting the policy into numbered steps, plus a fixed last line, made the answer
  gradable and correct.
- The reasoning it wrote was very short ("Step 1 - FAIL"), and once it said
  "NOT APPLICABLE" instead of PASS. "One short line per step" gave a correct decision but
  thin reasoning.

## 3. Tool calling (`tool_calling.py`): PASS
**Final tool description and prompt:**
```
description: "Look up the current status of a customer's order in the store database.
  Call this whenever the customer asks about an order, delivery or shipment and gives an
  order number. Returns a short status text, or 'not found'."
order_id: "The order number exactly as written by the customer, digits only, without '#'
  or the word 'order' (e.g. '4412')."

System prompt: You are a support assistant for an online store. You cannot see order
data yourself. When the customer mentions an order number, you MUST first call the
get_order_status tool with that number before answering. Never guess or invent an order
status. After the tool returns, answer in one or two friendly sentences using the
returned status. If the customer gives no order number, ask for it.
```
**Sample** (full round trip in `runs/samples.py`):
- `Hi, can you check on order 4412 for me?` → tool call `get_order_status(order_id='4412')`
  → `'shipped, arriving Friday'` → "I've checked on your order, and it's been shipped and
  is expected to arrive on Friday."
- An unknown order (`5555`) → `'not found'` → "order 5555 is not found in our system."

**What I learned:** this check already passed with an empty prompt, because Ollama sends
the tool schema to llama3.1 and the model calls it by itself. So the prompt's job here
isn't to make the call happen. It is to stop the model from guessing ("Never guess or
invent an order status") and to make the final reply use the tool result.

## 4. RAG (`rag.py`): 3/3
**Retriever:** keyword overlap.
- Lowercase the text, split it into words, and drop stopwords.
- Crudely stem each word (`internationally → international`, `shipping → ship`,
  `ships → ship`).
- Score each help-center line by the number of shared words. Keep the top 2 lines with a
  score above 0.

**Final prompt:**
```
You are a support assistant for an online store. Answer the customer's
question using ONLY the facts in the Context section of their message. Do not use any
other knowledge, and do not guess.
- If the Context contains the answer, reply in one or two sentences and keep the key
  facts (numbers, time limits, names) exactly as written in the Context.
- If the Context is empty or does not contain the answer, reply exactly:
  "I don't know based on our help center." and nothing else.
```
**Samples:**
- `Do you ship internationally?` → retrieved both Shipping lines → "yes, we offer
  international shipping to most countries. delivery takes 7-21 business days."
- `What's your CEO's home address?` → retrieved nothing → "i don't know based on our help
  center."

**The iteration:** the first run scored 2/3. `Do you ship internationally?` returned "I
don't know". Printing the retriever's output showed it had picked the **Billing** line:
- My stemmer stripped `ally`, so "internationally" became "internation", which didn't
  match "international".
- "shipping" became "shipp".
- That left only "ship", which matched "ships" in the Billing line.

I fixed the suffix rules and got 3/3. Commit `4e7cef5` explains this.

**What I learned:**
- The baseline "passed" 2/3 with **no context at all**. It invented "yes, we ship
  internationally". A keyword check can't tell a grounded answer from a made-up one.
- The prompt's "reply exactly … I don't know" rule worked. But when retrieval was wrong,
  the answer was wrong too, even though the prompt was fine.

---

## Closing: what I learned across all four
llama3.1:8b handled all four tasks well once the task had structure: a fixed label set, a
fixed last line, a typed tool schema, or a labelled Context block. Without structure it
did what a chat model does: it wrote long, polite, unparseable answers (0/4 and 0/3 in
the baseline). It needed help in the places where the model can't check itself:
- **Output format:** the CoT check needs an exact last line.
- **Facts it doesn't have:** order status and help-center text. Here the scaffolding is
  a tool or a retriever, not a better prompt.

The RAG bug showed that a model can be fully grounded and still give a wrong answer
because the retrieval step was wrong. The two baselines that "passed" (tool calling, and
RAG 2/3) also showed that a passing check is not proof the prompt is good.
