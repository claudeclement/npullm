from npullm.server import _build_prompt_from_messages


def test_build_prompt_from_messages_includes_roles_and_suffix():
    messages = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "tool", "content": "result:ok"},
    ]

    prompt = _build_prompt_from_messages(messages)

    assert "<|system|>\nYou are concise.\n<|/system|>" in prompt
    assert "<|user|>\nHi\n<|/user|>" in prompt
    assert "<|assistant|>\nHello\n<|/assistant|>" in prompt
    assert "<|tool|>\nresult:ok\n<|/tool|>" in prompt
    assert prompt.endswith("<|assistant|>\n")
