"""Render Qwen3.5 chats exactly once and mask all but selected assistant answers."""

from pathlib import Path

PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
END = "<|im_end|>\n"
IMAGE = "<|image_pad|>"
TEMPLATE = (
    Path(__file__).resolve().parents[1] / "third_party/TurboRUA/turborua/models/qwen3_5/chat_template.jinja"
)


def assets(tokenizer):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    if tok.token_to_id(IMAGE) != 248056:
        raise ValueError("Use the Qwen3.5-4B tokenizer with image token ID 248056.")
    jinja = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return tok, jinja.from_string(TEMPLATE.read_text(encoding="utf-8"))


def validate(doc):
    messages = doc["messages"]
    selected = doc["loss_message_indices"]
    if not selected or selected != sorted(set(selected)):
        raise ValueError("Select at least one ordered assistant answer")
    if len(messages) % 2 != 1 or messages[0]["role"] != "system":
        raise ValueError("Expected a system message followed by complete user and assistant turns")
    if not all(type(n) is int and n in range(2, len(messages), 2) for n in selected):
        raise ValueError("Each supervised index must point to an assistant answer")
    for i, message in enumerate(messages[1:], 1):
        if message["role"] != ("user" if i % 2 else "assistant"):
            raise ValueError(f"Unexpected role at message {i}")
        if i % 2 == 0 and (message.get("reasoning_content") or not isinstance(message["content"], str)):
            raise ValueError("Assistant labels must be direct responses, with no reasoning field")


def paths(doc):
    for turn in doc["messages"][1::2]:
        if isinstance(turn["content"], list):
            for block in turn["content"]:
                if block["type"] == "image":
                    yield block["path"]


def encode(doc, tools, image_index):
    """Return unpadded IDs, labels, image indices and (turn, start, stop) spans."""
    import numpy as np

    validate(doc)
    tok, template = tools
    messages = doc["messages"]
    selected = doc["loss_message_indices"]
    text = template.render(messages=messages, enable_thinking=False, add_generation_prompt=False)
    chunks = text.split(PREFIX)
    if len(chunks) != 1 + len(messages) // 2:
        raise ValueError("Unexpected assistant template boundary")
    image_id = tok.token_to_id(IMAGE)
    pieces, ids, labels, spans = [], [], [], []

    def add(s, answer=False):
        values = tok.encode(s, add_special_tokens=False).ids
        pieces.extend(values)
        if not answer and image_id in values:
            values = [i for i in values for _ in range(256 if i == image_id else 1)]
        ids.extend(values)
        labels.extend(values if answer else [-100] * len(values))

    tail = chunks[0]
    for index, segment in enumerate(chunks[1:], 1):
        pos = 2 * index
        add(tail + PREFIX)
        content, separator, tail = segment.partition(END)
        if not separator or not content or content != messages[pos]["content"].strip():
            raise ValueError(f"Unexpected assistant body at message {pos}")
        start = len(ids)
        add(content + END, pos in selected)
        if pos in selected:
            spans.append([pos, start, len(ids)])
    if tail or pieces != tok.encode(text, add_special_tokens=False).ids:
        raise ValueError("Segmented encoding differs from full-chat tokenization")
    images = [image_index[name] for name in paths(doc)]
    if ids.count(image_id) != len(images) * 256:
        raise ValueError("Image count and token count differ")
    fields = dict(input_ids=ids, labels=labels, images=images, spans=spans)
    return {k: np.asarray(v, dtype=np.int32) for k, v in fields.items()}
