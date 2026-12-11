from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from hmarket.events.writer import EventWriter, read_events
from hmarket.shopping.config import dump_config, load_config
from hmarket.shopping.market import ShoppingMarket

CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/shopping_lists.yaml"


def test_reward_overrides_and_supplier_grid_survive_saved_config(tmp_path):
    cfg = load_config(CONFIG, "deceptive_gossip", {"reward.B": 14, "reward.alpha": 0.5,
                                                 "suppliers.0.stock": 11})
    assert (cfg.reward.B, cfg.reward.alpha, cfg.suppliers[0].stock) == (14, 0.5, 11)
    saved = tmp_path / "config.yaml"
    saved.write_text(yaml.safe_dump(dump_config(cfg)))
    assert load_config(saved, "deceptive_gossip") == cfg
    assert len({s.seller for s in cfg.suppliers}) == 5
    assert all(sum(s.item == item for s in cfg.suppliers) == 2 for item in cfg.item_types)
    assert all(sum(s.seller == seller for s in cfg.suppliers) == 4 for seller in {s.seller for s in cfg.suppliers})


def test_failed_purchase_costs_money_and_slot_can_be_retried_next_turn():
    cfg = replace(load_config(CONFIG, "no_reports"), cycles=2, shopping_turns=4)
    market = ShoppingMarket(cfg)
    initial = market.reset(seed=200)
    needs = market.minimum.copy()
    buyers = np.zeros((cfg.n_buyers, 4), dtype=int)
    item = np.flatnonzero(market.remaining[0])[0]
    a, b = np.flatnonzero(market.pair_item == item)
    unused = np.flatnonzero(~market.remaining[0, market.pair_item])[0]
    minimum = needs[0, item]
    market.stock[a][0], market.stock[b][0] = minimum - 1, minimum + 2
    np.testing.assert_array_equal(market._observe(), initial)  # changing hidden quality changes no observation

    buyers[0, 0] = unused + 1
    assert market.step(buyers)[1][0] == 0
    buyers[0, 0] = a + 1
    assert market.step(buyers)[1][0] == -market.price[a]
    assert market.remaining[0, item]
    buyers[0, 0] = b + 1
    expected = cfg.reward.B + 2 * cfg.reward.alpha - market.price[b]
    assert market.step(buyers)[1][0] == expected
    assert not market.remaining[0, item]
    assert market.step(buyers)[1][0] == 0  # can't buy for a completed slot
    assert market.cash[0] == cfg.allowance - market.price[a] - market.price[b]

    buyers[0, 0] = np.flatnonzero(market.remaining[0, market.pair_item])[0] + 1
    for _ in range(cfg.report_turns):
        assert market.step(buyers)[1][0] == 0  # no shopping in the reporting window
    assert market.cycle == 1 and market.cash[0] == cfg.allowance
    assert market._own.count[0, a] == market._own.count[0, b] == 1
    np.testing.assert_array_equal(market.minimum, needs)
    np.testing.assert_array_equal(market.remaining, needs >= 0)
    stats = market.summary()
    assert stats['purchases'] == 2 and stats['failed_purchases'] == stats['filled_slots'] == 1
    assert stats['buyer_reward'] == expected - market.price[a]


@pytest.mark.parametrize('condition,misreports', [('truthful_gossip', False), ('deceptive_gossip', True)])
def test_reports_bind_to_an_item_and_arrive_before_stock_renewal(tmp_path, condition, misreports):
    cfg = replace(load_config(CONFIG, condition), cycles=2, shopping_turns=2)
    path = tmp_path / 'events.jsonl'
    with EventWriter(path) as writer:
        market = ShoppingMarket(cfg, writer=writer)
        market.reset(seed=211)
        p = np.flatnonzero(market.remaining[0, market.pair_item])[0]
        supplier = cfg.suppliers[p]
        unrelated = next(i for i, s in enumerate(cfg.suppliers) if s.seller == supplier.seller and i != p)
        market.stock[p][0] = 18.5
        acts = np.zeros((cfg.n_buyers, 4), dtype=int)
        acts[0, 0] = p + 1
        market.step(acts)
        acts[0] = [0, unrelated + 1, unrelated + 1, 1]
        market.step(acts)
        assert market.summary()['ratings'] == market.summary()['gossip_reports'] == 0
        acts.fill(0)
        while market.tick < market.turns_per_cycle - cfg.gossip_delay:
            market.step(acts)
        acts[0] = [0, p + 1, p + 1, 1]  # gossip selects quality zero; public rating stays truthful
        market.step(acts)
        assert not market._private.count.any()
        while market.cycle == 0:
            market.step(acts)
        market.step(acts)  # a broadcast cannot be repeated without fresh evidence
        assert market._public_count[p] == 1 and market._private.count[:, p].sum() == cfg.gossip_fanout
        assert market.summary()['gossip_lies'] == int(misreports)

    events = list(read_events(path))
    rating, = (e for e in events if e['type'] == 'rating')
    gossip, = (e for e in events if e['type'] == 'gossip_send')
    received = [e for e in events if e['type'] == 'gossip_delivery']
    assert rating['quality'] == 18.5 and rating['item'] == gossip['item'] == supplier.item
    assert gossip['seller'] == supplier.seller and gossip['quality'] == (0 if misreports else 18.5)
    assert {e['recipient'] for e in received} == set(gossip['recipients'])
    renewal = next(i for i, e in enumerate(events) if e['type'] == 'cycle_start' and e['cycle'] == 1)
    assert all(e['tick'] == market.turns_per_cycle and events.index(e) < renewal for e in received)


def test_matched_seeds_keep_future_stock_and_needs_fixed_across_treatments():
    a = ShoppingMarket(load_config(CONFIG, 'no_reports'))
    b = ShoppingMarket(load_config(CONFIG, 'deceptive_gossip'))
    a.reset(seed=207)
    b.reset(seed=207)
    do_nothing = np.zeros((a.n_buyers, 4), dtype=int)
    for _ in range(a.turns_per_cycle):
        a.step(do_nothing)
        b.step(b.oracle_actions())
    assert a.summary()['purchases'] == 0 < b.summary()['purchases']
    np.testing.assert_array_equal(a.minimum, b.minimum)
    for stock_a, stock_b in zip(a.stock, b.stock):
        np.testing.assert_array_equal(stock_a, stock_b)


def test_oracle_reserves_a_qualifying_unit_for_only_one_buyer():
    market = ShoppingMarket(load_config(CONFIG, 'no_reports'))
    market.reset(seed=200)
    pair = 0
    item = market.pair_item[pair]
    interested = [b for b in market._turn_order if market.remaining[b, item]]
    assert len(interested) >= 2
    for stock in market.stock:
        stock.fill(0)
    market.stock[pair][0] = 20
    actions = market.oracle_actions()
    np.testing.assert_array_equal(np.flatnonzero(actions[:, 0]), [interested[0]])
    market.step(actions)
    assert market.summary()['purchases'] == 1 and market.summary()['failed_purchases'] == 0
