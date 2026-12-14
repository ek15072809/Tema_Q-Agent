"""Test the thinking-tag stripper comprehensively.

v1.3.0 (retained in v1.3.5): now includes Gemma-4 <|channel>thought blocks, <|think|> flag,
and <turn|>/<channel|> control tokens, in addition to the XML-style tags.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from temaq_agent import thinking

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


print("=== Gemma-4 channel tokens ===")

# Full thinking turn (verbatim shape from Google's docs)
text = (
    "<|channel>thought\n"
    "1. Understand the question.\n"
    "2. Recall H2O.\n"
    "6. **Final Output Generation.**<channel|>"
    "The term \"water formula\" can refer to a few different things."
    "<turn|>"
)
cleaned = thinking.strip_thinking(text)
check("Gemma-4 full thinking turn stripped",
      cleaned == 'The term "water formula" can refer to a few different things.',
      repr(cleaned))

# Empty thought channel (thinking OFF -- template injects empty channel)
text = "<|channel>thought\n<channel|>The answer is 42.<turn|>"
cleaned = thinking.strip_thinking(text)
check("Gemma-4 empty thought channel stripped",
      cleaned == "The answer is 42.", repr(cleaned))

# <|think|> flag token
text = "<|think|>\nJust a plain answer."
cleaned = thinking.strip_thinking(text)
check("Gemma-4 <|think|> flag stripped",
      cleaned == "Just a plain answer.", repr(cleaned))

# Only thinking, no final answer -> empty
text = "<|channel>thought\njust thinking, no answer<channel|><turn|>"
cleaned = thinking.strip_thinking(text)
check("Gemma-4 only-thinking -> empty", cleaned == "", repr(cleaned))

# Multiple channels (hypothetical)
text = "<|channel>thought\nthinking<channel|>answer1<|channel>thought\nmore<channel|>answer2"
cleaned = thinking.strip_thinking(text)
check("Gemma-4 multiple channels stripped",
      "answer1" in cleaned and "answer2" in cleaned and "thinking" not in cleaned and "more" not in cleaned,
      repr(cleaned))


print("\n=== XML-style tags (Qwen3, DeepSeek-R1, generic) ===")

check("<think> stripped",
      thinking.strip_thinking("<think>r</think>answer") == "answer")
check("multiline <think> stripped",
      thinking.strip_thinking("<think>\nline1\nline2\n</think>\nanswer") == "answer")
check("<thought> stripped",
      thinking.strip_thinking("<thought>r</thought>answer") == "answer")
check("<reasoning> stripped",
      thinking.strip_thinking("<reasoning>r</reasoning>answer") == "answer")
check("<reflection> stripped",
      thinking.strip_thinking("<reflection>r</reflection>answer") == "answer")
check("<analysis> stripped",
      thinking.strip_thinking("<analysis>r</analysis>answer") == "answer")

# unclosed leading tag
check("unclosed <think> stripped",
      "answer" in thinking.strip_thinking("<think>something\nanswer"))

# case-insensitive
check("case-insensitive <THINK>",
      thinking.strip_thinking("<THINK>r</THINK>answer") == "answer")

# tag with attributes
check("tag with attrs stripped",
      thinking.strip_thinking('<think type="internal">r</think>answer') == "answer")


print("\n=== Mixed Gemma-4 + XML tags ===")

text = (
    "<|channel>thought\n"
    "internal reasoning\n"
    "<channel|>"
    "<think>more thinking</think>"
    "final answer"
)
cleaned = thinking.strip_thinking(text)
check("mixed Gemma-4 + XML stripped",
      cleaned == "final answer", repr(cleaned))


print("\n=== Edge cases ===")

check("no tags -> unchanged",
      thinking.strip_thinking("just text") == "just text")
check("empty string", thinking.strip_thinking("") == "")
check("only tags -> empty",
      thinking.strip_thinking("<think>r</think>") == "")

# has_thinking_tags
check("has_thinking_tags True for <|channel>",
      thinking.has_thinking_tags("<|channel>thought\nx<channel|>y") is True)
check("has_thinking_tags True for <think>",
      thinking.has_thinking_tags("<think>x</think>y") is True)
check("has_thinking_tags False for plain",
      thinking.has_thinking_tags("plain text") is False)

# whitespace cleanup
text = "<think>r</think>\n\n\n\nanswer"
cleaned = thinking.strip_thinking(text)
check("excessive blank lines collapsed",
      "\n\n\n" not in cleaned, repr(cleaned))


print("\n=== parse_model_output ===")

text = "<|channel>thought\ngemma thinking<channel|>gemma answer"
thinking_text, answer = thinking.parse_model_output(text)
check("parse Gemma-4 thinking extracted",
      thinking_text == "gemma thinking", repr(thinking_text))
check("parse Gemma-4 answer extracted",
      answer == "gemma answer", repr(answer))

text = "<think>xml thinking</think>xml answer"
thinking_text, answer = thinking.parse_model_output(text)
check("parse XML thinking extracted",
      thinking_text == "xml thinking", repr(thinking_text))
check("parse XML answer extracted",
      answer == "xml answer", repr(answer))

text = "no thinking at all"
thinking_text, answer = thinking.parse_model_output(text)
check("parse no-thinking -> None",
      thinking_text is None, repr(thinking_text))
check("parse no-thinking answer",
      answer == "no thinking at all", repr(answer))


print("\n=== visible_for_stream (streaming-safe) ===")

# Mid-stream: channel opened but not closed
buf = "<|channel>thought\nreasoning in progress, not yet done..."
check("stream: unclosed channel -> empty",
      thinking.visible_for_stream(buf) == "")

# Closed channel
buf = "<|channel>thought\ndone<channel|>visible answer"
check("stream: closed channel -> answer",
      thinking.visible_for_stream(buf) == "visible answer")

# v5.7.0: unclosed XML <think> tag -> must NOT leak reasoning
buf = "<think>Actually, let me first check what the actual 26 sites are"
check("stream: unclosed <think> -> empty",
      thinking.visible_for_stream(buf) == "",
      repr(thinking.visible_for_stream(buf)))

# v5.7.0: closed <think> with no answer after -> empty
buf = "<think>reasoning</think>"
check("stream: closed <think> no answer -> empty",
      thinking.visible_for_stream(buf) == "",
      repr(thinking.visible_for_stream(buf)))

# v5.7.0: closed <think> with answer after -> answer only
buf = "<think>reasoning</think>visible answer"
check("stream: closed <think> + answer -> answer",
      thinking.visible_for_stream(buf) == "visible answer",
      repr(thinking.visible_for_stream(buf)))

# v5.7.0: text before unclosed <think> -> empty (text was already streamed
# in a previous delta; while inside <think>, nothing new should appear)
buf = "visible text<think>hidden reasoning"
check("stream: text before unclosed <think> -> empty",
      thinking.visible_for_stream(buf) == "",
      repr(thinking.visible_for_stream(buf)))

# v5.7.0: the exact scenario the user reported
buf = ("<think>Actually, let me first check what the actual 26 sites are "
       "by searching for a definitive list.\n</think>")
check("stream: user-reported scenario -> empty",
      thinking.visible_for_stream(buf) == "",
      repr(thinking.visible_for_stream(buf)))

# v5.7.0: implicit <think> opening (Qwen3 chat template without
# explicit <think> tag -- only </think> is emitted)
buf = "I found several good sources. Let me read the Wikipedia page."
check("stream: implicit think pre-close -> visible (can't know yet)",
      thinking.visible_for_stream(buf) == buf,
      repr(thinking.visible_for_stream(buf)))

buf = "I found several good sources.\n</think>"
check("stream: implicit think post-close -> empty",
      thinking.visible_for_stream(buf) == "",
      repr(thinking.visible_for_stream(buf)))

buf = "I found several good sources.\n</think>Here is the answer."
check("stream: implicit think + answer -> answer only",
      thinking.visible_for_stream(buf) == "Here is the answer.",
      repr(thinking.visible_for_stream(buf)))

# v5.7.0: implicit opening with <thought> tag too
buf = "reasoning here</thought>answer"
check("stream: implicit <thought> -> answer only",
      thinking.visible_for_stream(buf) == "answer",
      repr(thinking.visible_for_stream(buf)))


print(f"\n=== Summary: {PASS} passed, {FAIL} failed ===")
if __name__ == "__main__":
    sys.exit(0 if FAIL == 0 else 1)
