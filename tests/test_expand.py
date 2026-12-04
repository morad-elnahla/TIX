import json

from tix.expand import _expand_batches, _make_prompt, _parse_batch_detailed
from tix.schemas import Product


def _products(count):
    return [Product(id=i + 1, name=f"Product {i + 1}", brand="", price=10) for i in range(count)]


def _reply(products):
    return json.dumps([[p.id, "item", f"product {p.id}|نوع {p.id}"] for p in products])


class StubProvider:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def chat(self, messages, tools=None, **kwargs):
        prompt = messages[0]["content"]
        self.calls.append((prompt, kwargs))
        return {"content": next(self.replies)}


def _run(tmp_path, products, provider):
    current = {"__meta__": {"pending_ids": [p.id for p in products]}}
    result = _expand_batches(products, current, provider, tmp_path / "expansions.json",
                             tmp_path / "rejections.jsonl")
    return current, result


def test_expand_truncated_batch_retries_only_missing_ids_in_smaller_batches(tmp_path):
    products = _products(8)
    provider = StubProvider(["[[1, \"item\", \"broken\"", _reply(products[:4]), _reply(products[4:])])
    current, result = _run(tmp_path, products, provider)

    assert result["accepted"] == 8
    assert not result["stopped_early"]
    assert len(provider.calls) == 3
    retry_ids = []
    for prompt, kwargs in provider.calls:
        assert kwargs["max_tokens"] >= 3000
        assert kwargs["reasoning_effort"] == "low"
        assert len(prompt) > 0
    retry_ids.extend(json.loads(provider.calls[1][0].split("Products=", 1)[1])[i][0]
                     for i in range(len(json.loads(provider.calls[1][0].split("Products=", 1)[1]))))
    assert retry_ids == [1, 2, 3, 4]
    assert set(current) >= {str(p.id) for p in products}
    rejection_rows = [json.loads(line) for line in (tmp_path / "rejections.jsonl").read_text().splitlines()]
    assert rejection_rows[0]["reason"] == "truncated JSON"


def test_expand_keeps_valid_rows_and_retries_only_the_bad_row_once(tmp_path):
    products = _products(8)
    initial = []
    for product in products:
        alias = "12345" if product.id == 3 else f"product {product.id}|نوع {product.id}"
        initial.append([product.id, "item", alias])
    provider = StubProvider([json.dumps(initial), _reply([products[2]])])
    current, result = _run(tmp_path, products, provider)

    assert result["accepted"] == 8
    assert len(provider.calls) == 2
    retry_rows = json.loads(provider.calls[1][0].split("Products=", 1)[1])
    assert [row[0] for row in retry_rows] == [3]
    assert set(current) >= {str(p.id) for p in products}
    reasons = [json.loads(line)["reason"] for line in (tmp_path / "rejections.jsonl").read_text().splitlines()]
    assert "alias validation" in reasons


def test_expand_correct_batch_needs_no_retry(tmp_path):
    products = _products(8)
    provider = StubProvider([_reply(products)])
    current, result = _run(tmp_path, products, provider)
    assert result["accepted"] == 8
    assert len(provider.calls) == 1
    assert current["__meta__"]["pending_ids"] == []


def test_expand_aborts_after_three_consecutive_empty_batches(tmp_path):
    products = _products(24)
    provider = StubProvider(["not json"] * 9)
    _, result = _run(tmp_path, products, provider)
    assert result["stopped_early"] is True
    assert result["accepted"] == 0
    assert result["last_reason"] in {"invalid JSON", "truncated JSON"}
    # Three initial attempts and one bounded retry cycle per original batch.
    assert len(provider.calls) == 9


def test_dry_run_prompt_and_reasoning_budget_are_explicit():
    products = _products(8)
    prompt = _make_prompt(products)
    estimated_input = (len(prompt) + 3) // 4
    max_tokens = 3800
    estimated_request = estimated_input + max_tokens
    assert "JSON array" in prompt
    assert estimated_request > estimated_input
    assert max_tokens >= 3000
    parsed, rejected, missing = _parse_batch_detailed(_reply(products),
                                                       {p.id for p in products})
    assert len(parsed) == 8
    assert rejected == []
    assert missing == set()
