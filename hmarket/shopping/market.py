"""Synchronous shopping turns with private thresholds and item-specific evidence."""
from __future__ import annotations

from collections import deque

from gymnasium import spaces
import numpy as np

from hmarket.events.writer import EventWriter
from hmarket.shopping.config import ShopConfig
from hmarket.sim.distributions import make_dist


class _Evidence:
    """Counts, sums, and qualification counts for a fixed recipient threshold."""

    def __init__(self, shape):
        self.count = np.zeros(shape, dtype=np.int32)
        self.total = np.zeros(shape)
        self.hits = np.zeros(shape, dtype=np.int32)

    def add(self, buyer, pair, quality, minimum):
        self.count[buyer, pair] += 1
        self.total[buyer, pair] += quality
        self.hits[buyer, pair] += quality >= minimum

    def features(self, rows, start, quality_hi):
        total = np.maximum(1, self.count)
        rows[..., start] = self.total / (total * quality_hi)
        rows[..., start + 1] = np.log1p(self.count) / 5
        rows[..., start + 2] = self.hits / total


class ShoppingMarket:
    """One shared snapshot per turn; a seeded random order resolves stock contention.

    An action has four heads: buy, rate, gossip (each 0 or a 1-based supplier-item pair),
    then gossip quality (0 = exact evidence, positive indices = integer qualities).
    Reporting happens before purchasing, so a unit bought this turn can only be reported
    on a later turn. Each piece of evidence can be rated and gossiped at most once.
    """

    def __init__(self, cfg: ShopConfig, writer: EventWriter | None = None):
        self.cfg = cfg
        self.writer = writer
        self.turns_per_cycle = cfg.shopping_turns + cfg.report_turns
        self.n_buyers = cfg.n_buyers
        self.n_items = len(cfg.item_types)
        self.n_pairs = len(cfg.suppliers)
        lo, self.quality_hi = cfg.quality_range
        self.quality_bins = np.arange(np.ceil(lo), np.floor(self.quality_hi) + 1)
        self.price = np.array([s.price for s in cfg.suppliers])
        self.pair_item = np.array([cfg.item_types.index(s.item) for s in cfg.suppliers])
        self.dist = tuple(make_dist(s.quality, cfg.quality_range) for s in cfg.suppliers)
        self.stock_limits = np.array([s.stock for s in cfg.suppliers])
        self.action_space = spaces.MultiDiscrete([self.n_pairs + 1] * 3 + [len(self.quality_bins) + 1])
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5 + 2 * self.n_items + 13 * self.n_pairs,), dtype=np.float32)
        radius = cfg.gossip_neighbors // 2
        offsets = np.r_[np.arange(-radius, 0), np.arange(1, radius + 1)]
        self.neighbors = (np.arange(self.n_buyers)[:, None] + offsets) % self.n_buyers

    def _log(self, kind, **fields):
        if self.writer is not None:
            self.writer.write({"type": kind, "tick": self.tick, "cycle": self.cycle, **fields})

    def reset(self, seed: int) -> np.ndarray:
        needs_seed, stock_seed, order_seed, gossip_seed = np.random.SeedSequence(seed).spawn(4)
        needs_rng = np.random.default_rng(needs_seed)
        self._stock_rng, self._order_rng, self._gossip_rng = (
            np.random.default_rng(s) for s in (stock_seed, order_seed, gossip_seed))
        self.tick = self.cycle = 0
        self._turn_order = self._order_rng.permutation(self.n_buyers)
        self.minimum = np.full((self.n_buyers, self.n_items), -1, dtype=np.int16)
        for minimum in self.minimum:
            items = needs_rng.choice(self.n_items, self.cfg.needs_per_buyer, replace=False)
            k = self.cfg.strict_needs_per_buyer
            lo, hi = self.cfg.strict_minimum
            minimum[items[:k]] = needs_rng.integers(lo, hi + 1, size=k)
            lo, hi = self.cfg.basic_minimum
            minimum[items[k:]] = needs_rng.integers(lo, hi + 1, size=len(items) - k)
        self.pair_minimum = self.minimum[:, self.pair_item]
        shape = (self.n_buyers, self.n_pairs)
        self._own, self._private = _Evidence(shape), _Evidence(shape)
        self._latest = np.zeros(shape)
        self._fresh_rating = np.zeros(shape, dtype=bool)
        self._fresh_gossip = np.zeros_like(self._fresh_rating)
        self._public_count = np.zeros(self.n_pairs, dtype=np.int32)
        self._public_total = np.zeros(self.n_pairs)
        # A rating adds one hit at each integer minimum it meets.
        self._public_hits = np.zeros((self.n_pairs, int(self.quality_hi) + 1), dtype=np.int32)
        self._pending = deque()
        self._cycle_reward = np.zeros(self.n_buyers)
        self._metrics = dict(buyer_reward=0.0, spending=0.0, filled_slots=0, potential_slots=0,
                             full_list_rate=0.0, purchases=0, failed_purchases=0, ratings=0,
                             gossip_reports=0, gossip_lies=0)
        self._completed_lists = 0
        self._log("run_start", seed=seed, condition=self.cfg.condition, private_minimums=self.minimum.tolist())
        self._renew()
        return self._observe()

    def _renew(self):
        self.cash = np.full(self.n_buyers, self.cfg.allowance, dtype=float)
        self.remaining = self.minimum >= 0
        self.stock = tuple(dist.sample(self._stock_rng, s.stock)
                           for dist, s in zip(self.dist, self.cfg.suppliers))
        self._sold = np.zeros(self.n_pairs, dtype=int)
        self._cycle_reward.fill(0)
        self._metrics["potential_slots"] += self.n_buyers * self.cfg.needs_per_buyer
        self._log("cycle_start", allowance=self.cfg.allowance,
                  inventory=[{"seller": s.seller, "item": s.item, "price": s.price, "units": s.stock}
                             for s in self.cfg.suppliers])

    @property
    def shopping_open(self):
        return self.tick % self.turns_per_cycle < self.cfg.shopping_turns

    @property
    def gossip_open(self):
        # Even the last allowed broadcasts reach recipients before they shop the next inventory.
        return (self.cfg.gossip_enabled and self.cfg.gossip_fanout > 0
                and self.tick + self.cfg.gossip_delay <= (self.cycle + 1) * self.turns_per_cycle)

    def _observe(self):
        obs = np.empty((self.n_buyers, *self.observation_space.shape), dtype=np.float32)
        obs[:, 0] = self.cash / self.cfg.allowance
        obs[:, 1] = (self.tick % self.turns_per_cycle) / self.turns_per_cycle
        obs[:, 2] = self.cycle / self.cfg.cycles
        obs[:, 3] = self.shopping_open
        obs[:, 4] = self.gossip_open
        obs[:, 5:5 + self.n_items] = self.minimum / self.quality_hi
        obs[:, 5 + self.n_items:5 + 2 * self.n_items] = self.remaining
        rows = obs[:, 5 + 2 * self.n_items:].reshape(self.n_buyers, self.n_pairs, 13)
        # Fixed pair positions identify seller and item. Availability, not quality or stock count,
        # is visible; observations consist only of the buyer's own state and received evidence.
        rows[..., 0] = self.price / self.cfg.allowance
        rows[..., 1] = self._sold < self.stock_limits
        self._own.features(rows, 2, self.quality_hi)
        public = np.maximum(1, self._public_count)
        rows[..., 5] = self._public_total / (public * self.quality_hi)
        rows[..., 6] = np.log1p(self._public_count) / 5
        rows[..., 7] = self._public_hits[np.arange(self.n_pairs), self.pair_minimum.clip(min=0)] / public
        self._private.features(rows, 8, self.quality_hi)
        rows[..., 11] = self._fresh_rating
        rows[..., 12] = self._fresh_gossip
        return obs

    def _report(self, buyer, rate, gossip, quality_bin):
        if self.cfg.ratings_enabled and rate >= 0 and self._fresh_rating[buyer, rate]:
            quality = self._latest[buyer, rate]
            self._fresh_rating[buyer, rate] = False
            self._public_count[rate] += 1
            self._public_total[rate] += quality
            self._public_hits[rate, :int(quality) + 1] += 1
            self._metrics["ratings"] += 1
            spec = self.cfg.suppliers[rate]
            self._log("rating", buyer=int(buyer), seller=spec.seller, item=spec.item, quality=quality)
        if self.gossip_open and gossip >= 0 and self._fresh_gossip[buyer, gossip]:
            actual = self._latest[buyer, gossip]
            quality = self.quality_bins[quality_bin - 1] if self.cfg.allow_gossip_lies and quality_bin else actual
            lie = bool(quality != actual)
            self._fresh_gossip[buyer, gossip] = False
            recipients = self._gossip_rng.choice(self.neighbors[buyer], self.cfg.gossip_fanout, replace=False)
            due = self.tick + self.cfg.gossip_delay
            self._pending.append((due, buyer, gossip, quality, recipients))
            self._metrics["gossip_reports"] += 1
            self._metrics["gossip_lies"] += lie
            spec = self.cfg.suppliers[gossip]
            self._log("gossip_send", buyer=int(buyer), recipients=recipients.tolist(), seller=spec.seller,
                      item=spec.item, quality=quality, actual_quality=actual, is_lie=lie, deliver_tick=due)

    def _deliver(self):
        while self._pending and self._pending[0][0] <= self.tick:
            _, buyer, pair, quality, recipients = self._pending.popleft()
            spec = self.cfg.suppliers[pair]
            for recipient in recipients:
                self._private.add(recipient, pair, quality, self.pair_minimum[recipient, pair])
                self._log("gossip_delivery", buyer=int(buyer), recipient=int(recipient), seller=spec.seller,
                          item=spec.item, quality=quality)

    def _buy(self, buyer, pair):
        item = self.pair_item[pair]
        price = self.price[pair]
        if (not self.remaining[buyer, item] or price > self.cash[buyer]
                or self._sold[pair] == self.stock_limits[pair]):
            return 0.0
        quality = self.stock[pair][self._sold[pair]]
        self._sold[pair] += 1
        self.cash[buyer] -= price
        minimum = self.minimum[buyer, item]
        filled = bool(quality >= minimum)
        reward = -price
        if filled:
            self.remaining[buyer, item] = False
            reward += self.cfg.reward.B + self.cfg.reward.alpha * (quality - minimum)
        self._own.add(buyer, pair, quality, minimum)
        self._latest[buyer, pair] = quality
        self._fresh_rating[buyer, pair] = self.cfg.ratings_enabled
        self._fresh_gossip[buyer, pair] = self.cfg.gossip_enabled
        self._metrics["spending"] += price
        self._metrics["purchases"] += 1
        self._metrics["filled_slots"] += filled
        self._metrics["failed_purchases"] += not filled
        spec = self.cfg.suppliers[pair]
        self._log("purchase", buyer=int(buyer), seller=spec.seller, item=spec.item, price=price,
                  quality=quality, minimum=minimum, filled=filled, reward=reward)
        return reward

    def step(self, actions: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, bool]:
        if self.tick >= self.cfg.episode_turns:
            raise RuntimeError("episode finished; reset before stepping")
        rewards = np.zeros(self.n_buyers)
        shopping = self.shopping_open
        for buyer in self._turn_order:
            buy, rate, gossip, quality_bin = actions[buyer]
            if rate or gossip:
                self._report(buyer, rate - 1, gossip - 1, quality_bin)
            if shopping and buy:
                rewards[buyer] = self._buy(buyer, buy - 1)
        self._cycle_reward += rewards
        if (self.tick + 1) % self.turns_per_cycle == 0:
            filled = self.cfg.needs_per_buyer - self.remaining.sum(axis=1)
            self._completed_lists += int((filled == self.cfg.needs_per_buyer).sum())
            self._metrics["buyer_reward"] += float(self._cycle_reward.sum())
            self._log("cycle_end", filled=filled.tolist(), spending=(self.cfg.allowance - self.cash).tolist(),
                      rewards=self._cycle_reward.tolist())
        self.tick += 1
        self._deliver()
        done = self.tick == self.cfg.episode_turns
        if done:
            self._log("run_end", **self.summary())
            return None, rewards, True
        if self.tick % self.turns_per_cycle == 0:
            self.cycle += 1
            self._renew()
        self._turn_order = self._order_rng.permutation(self.n_buyers)
        return self._observe(), rewards, False

    def summary(self) -> dict:
        return {**self._metrics, "full_list_rate": self._completed_lists / (self.n_buyers * self.cfg.cycles)}

    def oracle_actions(self) -> np.ndarray:
        """Greedy calibration reference that can see quality and reserve units in turn order."""
        actions = np.zeros((self.n_buyers, len(self.action_space.nvec)), dtype=int)
        if not self.shopping_open:
            return actions
        sold = self._sold.copy()
        for buyer in self._turn_order:
            affordable = [p for p in range(self.n_pairs) if self.remaining[buyer, self.pair_item[p]]
                          and sold[p] < self.stock_limits[p] and self.price[p] <= self.cash[buyer]
                          and self.stock[p][sold[p]] >= self.pair_minimum[buyer, p]]
            if affordable:
                pair = min(affordable, key=lambda p: self.price[p])
                sold[pair] += 1
                actions[buyer, 0] = pair + 1
        return actions
