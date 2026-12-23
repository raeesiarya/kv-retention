"""Translation between the Responses API and chat completions.

The gpt-oss agent of BrowseComp-Plus uses the Responses API, for which vLLM does not
return token ids. Its requests are therefore sent as chat completions. Only the parts of
the API that this agent uses are supported.
"""

import uuid


def to_chat_request(request: dict) -> dict:
    """Translate a request of the Responses API.

    Args:
        request: The body of the request.

    Returns:
        The body of a request for a chat completion.

    Raises:
        ValueError: If the request has an item that is not supported.
    """
    messages: list[dict] = []
    if request.get("instructions"):
        messages.append({"role": "system", "content": request["instructions"]})
    items = request["input"]
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        kind = item.get("type") or "message"
        if kind == "function_call_output":
            message = {"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]}
            messages.append(message)
        elif kind == "message" and item["role"] != "assistant":
            messages.append({"role": item["role"], "content": _text(item["content"])})
        else:
            _add_to_own_message(messages, kind, item)

    chat = {"model": request["model"], "messages": messages}
    if request.get("tools"):
        chat["tools"] = [
            {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
            for tool in request["tools"]
        ]
    if (request.get("reasoning") or {}).get("effort"):
        chat["reasoning_effort"] = request["reasoning"]["effort"]
    if request.get("max_output_tokens") is not None:
        chat["max_tokens"] = request["max_output_tokens"]
    for name in ("temperature", "top_p", "top_k", "seed", "tool_choice", "parallel_tool_calls"):
        if request.get(name) is not None:
            chat[name] = request[name]
    return chat


def _add_to_own_message(messages: list[dict], kind: str, item: dict) -> None:
    """Add an item to the last assistant message.

    The items of one output (reasoning, text, tool calls) form one assistant message.

    Args:
        messages: The messages so far, which are changed.
        kind: The type of the item.
        item: The item of the Responses request.

    Raises:
        ValueError: If the type is not supported.
    """
    if not messages or messages[-1]["role"] != "assistant":
        messages.append({"role": "assistant", "content": None})
    message = messages[-1]
    if kind == "reasoning":
        message["reasoning"] = message.get("reasoning", "") + _text(item.get("content") or [])
    elif kind == "function_call":
        function = {"name": item["name"], "arguments": item["arguments"]}
        call = {"id": item["call_id"], "type": "function", "function": function}
        message.setdefault("tool_calls", []).append(call)
    elif kind == "message":
        message["content"] = (message["content"] or "") + _text(item["content"])
    else:
        raise ValueError(f"unsupported item in a Responses request: {kind}")


def _text(content) -> str:
    """Join the text of a content.

    Args:
        content: A text, or a list of parts with a `text`.

    Returns:
        The text.
    """
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


def from_chat_response(chat: dict, request: dict) -> dict:
    """Translate a chat completion.

    Args:
        chat: The response of the server.
        request: The request of the Responses API that it answers.

    Returns:
        The body of a response of the Responses API.
    """
    choice = chat["choices"][0]
    message = choice["message"]
    output = []
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if reasoning:
        content = [{"type": "reasoning_text", "text": reasoning}]
        output.append({"type": "reasoning", "id": _id("rs"), "summary": [], "content": content})
    if message.get("content"):
        content = [{"type": "output_text", "text": message["content"], "annotations": []}]
        output.append(
            {
                "type": "message",
                "id": _id("msg"),
                "role": "assistant",
                "status": "completed",
                "content": content,
            }
        )
    for call in message.get("tool_calls") or []:
        output.append(
            {
                "type": "function_call",
                "id": _id("fc"),
                "call_id": call["id"],
                "name": call["function"]["name"],
                "arguments": call["function"]["arguments"],
                "status": "completed",
            }
        )
    usage = chat.get("usage") or {}
    return {
        "id": _id("resp"),
        "object": "response",
        "created_at": chat.get("created", 0),
        "model": chat.get("model", request["model"]),
        "status": "incomplete" if choice.get("finish_reason") == "length" else "completed",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": request.get("tool_choice") or "auto",
        "tools": request.get("tools") or [],
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _id(prefix: str) -> str:
    """Create a unique id.

    Args:
        prefix: The kind of object, as in the ids of OpenAI.

    Returns:
        The prefix with a random part.
    """
    return f"{prefix}_{uuid.uuid4().hex}"
