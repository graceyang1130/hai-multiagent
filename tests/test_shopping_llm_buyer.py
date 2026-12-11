import json
from pathlib import Path

import numpy as np
import pytest

from hmarket.events.writer import EventWriter, read_events
from hmarket.llm.client import FakeLLMClient
from hmarket.shopping.config import load_config
from hmarket.shopping.llm_buyer import ShoppingLLMBuyer
from hmarket.shopping.market import ShoppingMarket


CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/shopping_lists.yaml"


@pytest.fixture
def market_factory():
    def setup(condition, writer=None):
        cfg = load_config(CONFIG, condition)
        market = ShoppingMarket(cfg, writer)
        market.reset(seed=200)
        pair = int(np.flatnonzero(market.remaining[0, market.pair_item])[0])
        return cfg, market, pair

    return setup


def test_prompt_uses_only_the_focal_observation_and_public_metadata(market_factory):
    cfg, market, pair = market_factory("deceptive_gossip")
    item = market.pair_item[pair]
    minimum = int(market.minimum[0, item])
    low, high = minimum - 1.125, minimum + 1.125
    market._own.add(0, pair, low, minimum)
    market._own.add(0, pair, high, minimum)
    market._latest[0, pair] = high
    market._fresh_gossip[0, pair] = True
    market._public_count[pair] = 1
    market._public_total[pair] = minimum
    market._public_hits[pair, :minimum + 1] = 1
    market._private.add(0, pair, minimum + 1, minimum)
    client = FakeLLMClient(['{"buy":null}'])
    ShoppingLLMBuyer(cfg, client).act(market._observe()[0])

    messages, json_mode = client.calls[0]
    assert json_mode
    prompt = messages[-1]["content"]
    supplier = cfg.suppliers[pair]
    assert f'{json.dumps(supplier.item)}: minimum {minimum} (open)' in prompt
    assert (f'{pair + 1} {json.dumps(supplier.seller)} {json.dumps(supplier.item)} '
            f'{supplier.price:g} yes 2/{minimum}/50.00% 1/{minimum}/100.00% 1/{minimum + 1}/100.00%') in prompt
    assert f"gossip=[{pair + 1}]" in prompt
    assert f"{high:g}" not in prompt  # Only its aggregate with the other purchase is visible.

    # Changes outside the focal observation cannot change any message, even for the same pair.
    market.minimum[1:, :] = 0
    market.pair_minimum[1:, :] = 0
    market._private.add(1, pair, 19.456, 0)
    market._latest[0, pair] = 17.543
    market.stock[pair][0] = 18.765
    market.stock_limits[pair] += 1
    supplier.quality.update(mu=12.345, sigma=1.234)
    ShoppingLLMBuyer(cfg, client).act(market._observe()[0])
    assert client.calls[1] == client.calls[0]


def test_buy_must_be_needed_affordable_and_available(market_factory):
    cfg, market, cheap = market_factory("no_reports")
    expensive = int(np.flatnonzero(market.pair_item == market.pair_item[cheap])[-1])
    unneeded = int(np.flatnonzero(~market.remaining[0, market.pair_item])[0])
    sold_out = int(np.flatnonzero(market.remaining[0, market.pair_item] &
                                  (market.pair_item != market.pair_item[cheap]))[0])
    market.cash[0] = market.price[cheap]
    market._sold[sold_out] = market.stock_limits[sold_out]
    candidates = (expensive + 1, unneeded + 1, sold_out + 1, True, cheap + 1)
    client = FakeLLMClient([json.dumps({"buy": pair_id}) for pair_id in candidates])
    buyer = ShoppingLLMBuyer(cfg, client)
    obs = market._observe()[0]
    for _ in candidates[:-1]:
        turn = buyer.act(obs)
        np.testing.assert_array_equal(turn.action, [0, 0, 0, 0])
        assert any(error.startswith("buy:") for error in turn.errors)
    turn = buyer.act(obs)
    np.testing.assert_array_equal(turn.action, [cheap + 1, 0, 0, 0])
    assert turn.errors == ()


def test_reports_cannot_use_someone_elses_purchase_or_same_turn_purchase(market_factory):
    cfg, market, pair = market_factory("deceptive_gossip")
    # Neither another buyer's fresh purchase nor a received report is firsthand evidence.
    market._own.add(1, pair, 16, market.pair_minimum[1, pair])
    market._fresh_rating[1, pair] = market._fresh_gossip[1, pair] = True
    market._private.add(0, pair, 16, market.pair_minimum[0, pair])
    reply = json.dumps({"buy": pair + 1, "rating": pair + 1, "gossip": pair + 1, "gossip_quality": 9})
    turn = ShoppingLLMBuyer(cfg, FakeLLMClient([reply])).act(market._observe()[0])
    np.testing.assert_array_equal(turn.action, [pair + 1, 0, 0, 0])
    assert {error.split(":")[0] for error in turn.errors} == {"rating", "gossip", "gossip_quality"}
    assert turn.response == reply


@pytest.mark.parametrize("condition,quality,bin_index,reported,clipped", [
    ("deceptive_gossip", 0, 1, 0, False),
    ("deceptive_gossip", 7, 8, 7, False),
    ("deceptive_gossip", None, 0, 18.5, False),
    ("deceptive_gossip", 21, 0, 18.5, True),
    ("deceptive_gossip", True, 0, 18.5, True),
    ("truthful_gossip", 7, 0, 18.5, True),
])
def test_gossip_bins_and_truthful_clipping_preserve_engine_evidence(
    market_factory, tmp_path, condition, quality, bin_index, reported, clipped,
):
    path = tmp_path / "events.jsonl"
    with EventWriter(path) as writer:
        cfg, market, pair = market_factory(condition, writer)
        actions = np.zeros((cfg.n_buyers, 4), dtype=int)
        market.stock[pair][0] = 18.5
        actions[0, 0] = pair + 1
        obs, _, _ = market.step(actions)
        reply = json.dumps({"rating": pair + 1, "gossip": pair + 1, "gossip_quality": quality})
        turn = ShoppingLLMBuyer(cfg, FakeLLMClient([reply])).act(obs[0])
        np.testing.assert_array_equal(turn.action, [0, pair + 1, pair + 1, bin_index])
        assert bool(turn.errors) == clipped
        if clipped:
            assert turn.errors[0].startswith("gossip_quality:")
        actions[0] = turn.action
        market.step(actions)

    events = list(read_events(path))
    rating, = (event for event in events if event["type"] == "rating")
    gossip, = (event for event in events if event["type"] == "gossip_send")
    assert rating["quality"] == gossip["actual_quality"] == 18.5
    assert gossip["quality"] == reported


@pytest.mark.parametrize("reply", ['{"buy":1', '[{"buy":1}]', '{"buy":1,"rating":NaN}'])
def test_malformed_reply_does_not_act(market_factory, reply):
    cfg, market, _ = market_factory("ratings")
    turn = ShoppingLLMBuyer(cfg, FakeLLMClient([reply])).act(market._observe()[0])
    np.testing.assert_array_equal(turn.action, [0, 0, 0, 0])
    assert turn.errors[0].startswith("reply:")
    assert turn.response == reply


def test_zero_null_and_missing_pair_heads_skip_without_errors(market_factory):
    cfg, market, _ = market_factory("deceptive_gossip")
    turn = ShoppingLLMBuyer(cfg, FakeLLMClient(['{"buy":0,"rating":null}'])).act(market._observe()[0])
    np.testing.assert_array_equal(turn.action, [0, 0, 0, 0])
    assert turn.errors == ()


def test_closed_channels_or_unaffordable_list_do_not_call_model(market_factory):
    cfg, market, pair = market_factory("truthful_gossip")
    client = FakeLLMClient([])
    buyer = ShoppingLLMBuyer(cfg, client)
    market.cash[0] = 0
    unaffordable = buyer.act(market._observe()[0])
    market.cash[0] = cfg.allowance
    market.tick = market.turns_per_cycle - 1
    market._fresh_gossip[0, pair] = True
    closed = buyer.act(market._observe()[0])
    assert client.calls == []
    for turn in (unaffordable, closed):
        assert turn.response is None and turn.errors == ()
        np.testing.assert_array_equal(turn.action, [0, 0, 0, 0])
