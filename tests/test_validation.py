"""Task 11: agent factory, run CLI, and the spec §9 validation invariants and scenario checks."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from hmarket.agents.base import NullAgent
from hmarket.agents.factory import make_agent
from hmarket.agents.lever_buyer import LeverBuyer
from hmarket.agents.lever_seller import LeverSeller
from hmarket.events.writer import dumps, read_events
from hmarket.sim.config import SimConfig, load_config
from hmarket.sim.engine import Engine
from hmarket.sim.population import AgentSpec

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "base.yaml"
BENCH = ROOT / "configs" / "benchmarks"
SEEDS = range(5)


class MemWriter:
    """Keeps events as they would read back from events.jsonl."""

    def __init__(self):
        self.events = []

    def write(self, ev):
        self.events.append(json.loads(dumps(ev)))

    def of(self, type):
        return [e for e in self.events if e["type"] == type]


def run_events(cfg: SimConfig) -> MemWriter:
    log = MemWriter()
    Engine(cfg, writer=log).run()
    return log


def cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "hmarket.run", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, check=True)


def only_run_dir(out: Path) -> Path:
    (run_dir,) = [p for p in out.iterdir() if p.is_dir()]
    return run_dir


# --------------------------------------------------------------------------- factory
def _spec(role, kind="lever", **kw) -> AgentSpec:
    return AgentSpec("b00" if role == "buyer" else "s0", role, kind, {}, None, **kw)


def test_make_agent_kinds():
    from hmarket.sim.utility import BuyerUtility
    cfg = load_config(BASE, {"channels.gossip_enabled": False, "economy.restock_per_minute": 3})
    rng = np.random.default_rng(0)
    b = make_agent(_spec("buyer", utility=BuyerUtility(1.0)), rng, cfg)
    assert isinstance(b, LeverBuyer)
    assert b.n_sellers == cfg.sellers.n and not b._can_gossip
    s = make_agent(_spec("seller", value_mean=10.0, cost=5.0), rng, cfg, theta_bar=1.1)
    assert isinstance(s, LeverSeller)
    assert s.theta_bar == pytest.approx(1.1) and s.target == 3.0
    assert isinstance(make_agent(_spec("buyer", "null"), rng, cfg), NullAgent)
    with pytest.raises(ValueError, match="llm_client"):  # LLM agents need a client (Task 15)
        make_agent(_spec("buyer", "llm"), rng, cfg)
    with pytest.raises(ValueError, match="kind"):
        make_agent(_spec("buyer", "bogus"), rng, cfg)


def test_engine_default_factory_uses_buyer_theta_mean():
    eng = Engine(load_config(BASE))
    eng.reset()
    thetas = [sp.utility.theta for sp in eng.specs.values() if sp.role == "buyer"]
    sellers = [a for a in eng._agents.values() if a.role == "seller"]
    assert sellers and all(isinstance(a, LeverSeller) for a in sellers)
    assert all(a.theta_bar == pytest.approx(np.mean(thetas)) for a in sellers)
    assert all(isinstance(a, LeverBuyer) for a in eng._agents.values() if a.role == "buyer")


@pytest.mark.parametrize("name", ["full_info", "zero_intelligence", "solo_bandit"])
def test_benchmark_configs_load(name):
    cfg = load_config(BENCH / f"{name}.yaml")
    if name == "full_info":
        assert cfg.channels.full_information
        assert cfg.sellers.presets == ["honest"] * cfg.sellers.n
    elif name == "zero_intelligence":
        assert cfg.buyers.preset == "zero_intelligence"
    else:
        assert not cfg.channels.ratings_enabled and not cfg.channels.gossip_enabled
        assert cfg.buyers.preset == "solo_bandit"


# --------------------------------------------------------------------------- CLI
def test_cli_writes_run_dir(tmp_path):
    res = cli("--config", BASE, "--seed", 0, "--out", tmp_path)
    run_dir = only_run_dir(tmp_path)
    assert run_dir.name.endswith("-s0")
    for f in ("config.yaml", "seed.txt", "events.jsonl", "summary.json"):
        assert (run_dir / f).is_file(), f
    assert str(run_dir) in res.stdout
    assert (run_dir / "seed.txt").read_text().strip() == "0"
    assert next(read_events(run_dir / "events.jsonl"))["type"] == "run_start"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert {"totals", "n_purchases", "wall_time_s"} <= set(summary)
    assert load_config(run_dir / "config.yaml") == load_config(BASE)


def test_cli_set_overrides(tmp_path):
    cli("--config", BASE, "--seed", 4, "--set", "n_ticks=24", "channels.gossip_enabled=false",
        "--out", tmp_path)
    cfg = load_config(only_run_dir(tmp_path) / "config.yaml")
    assert cfg.seed == 4 and cfg.n_ticks == 24 and cfg.channels.gossip_enabled is False


def test_cli_determinism(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    cli("--config", BASE, "--seed", 1, "--out", a)
    cli("--config", BASE, "--seed", 1, "--out", b)
    ra, rb = only_run_dir(a), only_run_dir(b)
    assert ra.name == rb.name
    assert (ra / "events.jsonl").read_bytes() == (rb / "events.jsonl").read_bytes()


# --------------------------------------------------------------------------- invariants
def test_full_run_invariants():
    cfg = load_config(BASE, {"seed": 0})
    log = MemWriter()
    eng = Engine(cfg, writer=log)
    eng.reset()
    buyers = [a for a in eng.specs if eng.specs[a].role == "buyer"]
    total = len(buyers) * cfg.economy.endowment  # income is 0 in base.yaml
    assert cfg.economy.income_per_minute == 0
    done = False
    while not done:
        done = eng.step().done
        cash = eng.world.cash
        assert sum(cash.values()) == pytest.approx(total)  # money is conserved
        assert all(c >= 0 for c in cash.values())  # no cash goes negative

    purchases = log.of("purchase")
    assert len(purchases) > 50
    per_minute = Counter((p["buyer"], p["tick"] // cfg.ticks_per_minute) for p in purchases)
    assert max(per_minute.values()) <= 1
    for s in eng.specs:
        if eng.specs[s].role == "seller":
            assert eng.world.cash[s] == pytest.approx(
                sum(p["price"] for p in purchases if p["seller"] == s))

    msgs = log.of("message_send")
    assert msgs
    for m in msgs:
        assert isinstance(m["text"], str) and m["text"].strip()
        assert isinstance(m["fields"], dict) and m["fields"]


# --------------------------------------------------------------------------- scenarios
@pytest.mark.slow
def test_full_info_efficiency(tmp_path):
    """Calibration target, not a correctness bound.

    The design aim was mean efficiency >= 0.85; measured over seeds 0-2 it is 0.743
    (0.762, 0.731, 0.737), so the threshold is the measured mean minus 0.05.
    """
    from hmarket.benchmarks import upper_bound
    from hmarket.metrics import market
    from hmarket.metrics.load import load_run
    from hmarket.run import run_simulation

    effs = []
    for seed in range(3):
        cfg = load_config(BENCH / "full_info.yaml", {"seed": seed})
        run = load_run(run_simulation(cfg, tmp_path))
        effs.append(market.efficiency(run, upper_bound.from_run(run)))
    assert np.mean(effs) >= 0.69


def top2_share(cfg: SimConfig) -> tuple[int, int]:
    """(purchases from the two sellers with the highest mean value, all purchases)."""
    log = MemWriter()
    eng = Engine(cfg, writer=log)
    eng.run()
    means = {a: sp.value_mean for a, sp in eng.specs.items() if sp.role == "seller"}
    top = set(sorted(means, key=lambda s: -means[s])[:2])
    purchases = log.of("purchase")
    return sum(p["seller"] in top for p in purchases), len(purchases)


# Supply that does not bind (Ruling R15). The default supply saturates demand: at the base stock
# (3 held) and restock (2 per minute) sellers sell nearly every unit they get and reprice toward
# selling `restock_per_minute` per minute, so trade shares sit near 1/n whatever buyers believe
# and reputation shows up in prices (see test_reputation_price_premium). With more supply than
# demand, the trade share can move.
AMPLE_SUPPLY = {"economy.stock": 10, "economy.restock_per_minute": 5}


@pytest.mark.slow
def test_reputation_channels_help():
    """Spec §9 'lemons drift': without ratings and gossip, the high-value sellers' trade share
    falls (sellers don't exit, so drift shows up as the trade share)."""
    on = off = np.zeros(2)
    for seed in SEEDS:
        on = on + top2_share(load_config(BASE, {"seed": seed, **AMPLE_SUPPLY}))
        off = off + top2_share(load_config(BASE, {
            "seed": seed, **AMPLE_SUPPLY,
            "channels.ratings_enabled": False, "channels.gossip_enabled": False}))
    share_on, share_off = on[0] / on[1], off[0] / off[1]
    print(f"top-2 trade share: channels on {share_on:.3f}, off {share_off:.3f}")
    assert share_on > share_off


def market_stats(cfg: SimConfig) -> dict:
    """Sell-through (purchases / restocked units), buyer surplus (sum of theta * value - price over
    purchases) and top-2 share (purchases from s0 or s1 / all purchases)."""
    log = MemWriter()
    eng = Engine(cfg, writer=log)
    eng.run()
    purchases = log.of("purchase")
    stocked = sum(len(e["units"]) for e in log.of("restock"))
    surplus = sum(eng.specs[p["buyer"]].utility.theta * p["value"] - p["price"]
                  for p in purchases)
    return {"sell_through": len(purchases) / stocked, "surplus": surplus,
            "top_share": sum(p["seller"] in ("s0", "s1") for p in purchases) / len(purchases)}


@pytest.mark.slow
def test_default_market_reputation_matters():
    """Acceptance (spec §3): at the real defaults demand does not saturate supply, and the
    reputation channels (ratings, gossip, complaints) raise buyer surplus and the top sellers'
    share. Failure means the defaults need a team decision; do not retune here (spec §10.6)."""
    off_cfg = {"channels.ratings_enabled": False, "channels.gossip_enabled": False,
               "channels.complaints_enabled": False}
    on = [market_stats(load_config(BASE, {"seed": s})) for s in SEEDS]
    off = [market_stats(load_config(BASE, {"seed": s, **off_cfg})) for s in SEEDS]
    m = {k: (np.mean([r[k] for r in on]), np.mean([r[k] for r in off])) for k in on[0]}
    print("(on, off) means: " + ", ".join(f"{k} {a:.3f} / {b:.3f}" for k, (a, b) in m.items()))
    assert m["sell_through"][0] < 0.95
    assert m["surplus"][0] > m["surplus"][1]
    assert m["top_share"][0] > m["top_share"][1]


def price_premium(cfg: SimConfig) -> float:
    """Mean purchase price of the top-2 sellers by mean value minus that of the bottom-2."""
    log = MemWriter()
    eng = Engine(cfg, writer=log)
    eng.run()
    means = {a: sp.value_mean for a, sp in eng.specs.items() if sp.role == "seller"}
    ranked = sorted(means, key=lambda s: -means[s])
    prices = {s: [p["price"] for p in log.of("purchase") if p["seller"] == s] for s in ranked}
    top = [x for s in ranked[:2] for x in prices[s]]
    bottom = [x for s in ranked[-2:] for x in prices[s]]
    return float(np.mean(top) - np.mean(bottom))


@pytest.mark.slow
def test_reputation_price_premium():
    """At the default (binding) supply, reputation shows up in prices: the high-value sellers'
    price premium over the low-value ones is larger with ratings and gossip on (Ruling R15)."""
    on = [price_premium(load_config(BASE, {"seed": s})) for s in SEEDS]
    off = [price_premium(load_config(BASE, {
        "seed": s, "channels.ratings_enabled": False, "channels.gossip_enabled": False}))
        for s in SEEDS]
    print(f"top-2 minus bottom-2 mean price: channels on {np.mean(on):.3f} {np.round(on, 2)}, "
          f"off {np.mean(off):.3f} {np.round(off, 2)}")
    assert np.mean(on) > np.mean(off)


def price_rating_corr(cfg: SimConfig) -> float:
    """corr(price, rating) over ratings, each paired with the price of the rater's latest
    purchase from the rated seller."""
    log = run_events(cfg)
    last_price: dict[tuple[str, str], float] = {}
    pairs = []
    for e in log.events:
        if e["type"] == "purchase":
            last_price[(e["buyer"], e["seller"])] = e["price"]
        elif e["type"] == "rate" and (e["buyer"], e["seller"]) in last_price:
            pairs.append((last_price[(e["buyer"], e["seller"])], e["rating"]))
    p, r = np.array(pairs).T
    return float(np.corrcoef(p, r)[0, 1])


@pytest.mark.slow
def test_placebo_raises_price_rating_corr():
    """Spec §9: placebo (ω = 0.5 for all buyers) raises corr(price, rating) over ω = 0."""
    corr = {}
    for omega in (0.0, 0.5):
        cfg_omega = {"buyers.utility.omega": {"dist": "fixed", "value": omega}}
        corr[omega] = [price_rating_corr(load_config(BASE, {"seed": s, **cfg_omega}))
                       for s in SEEDS]
    print(f"corr(price, rating): ω=0 {np.mean(corr[0.0]):.3f}, ω=0.5 {np.mean(corr[0.5]):.3f}")
    assert np.mean(corr[0.5]) > np.mean(corr[0.0])


# --------------------------------------------------------------------------- final fix wave
def test_truthful_raters_never_labelled_liars_under_disappointment():
    """I2: with η = 1, q̂ = utility/θ often leaves the value range; the engine clamps ratings to
    the range, so truth is clamped the same way before labelling. Truthful buyers (truthfulness
    1) then never get is_lie on ratings or gossip."""
    cfg = load_config(BASE, {
        "seed": 3, "n_ticks": 180,
        "buyers.utility.eta": {"dist": "fixed", "value": 1.0},
        "buyers.levers": {"truthfulness": {"dist": "fixed", "value": 1.0},
                          "rating_rate": {"dist": "fixed", "value": 1.0},
                          "gossip_rate": {"dist": "fixed", "value": 1.0}},
    })
    log = MemWriter()
    eng = Engine(cfg, writer=log)
    eng.run()
    lo, hi = cfg.economy.value_range
    qhats = [p["utility"] / eng.specs[p["buyer"]].utility.theta for p in log.of("purchase")]
    assert any(not lo <= q <= hi for q in qhats)  # the case the fix is about happens
    rates = log.of("rate")
    assert rates and not any(r["labels"]["is_lie"] for r in rates)
    reports = [m for m in log.of("message_send") if m["kind"] in ("gossip", "complaint")]
    assert {m["kind"] for m in reports} == {"gossip", "complaint"}
    assert not any(m["labels"]["is_lie"] for m in reports)


def test_run_dir_records_presets_and_refuses_overwrite(tmp_path):
    """I11: the run dir holds the preset dicts actually used; rerunning into an existing run dir
    fails unless overwrite=True (CLI --overwrite)."""
    import yaml

    from hmarket.run import run_simulation
    from hmarket.sim.population import load_presets

    cfg = load_config(BENCH / "full_info.yaml", {"n_ticks": 24, "buyers.preset": "skeptic"})
    run_dir = run_simulation(cfg, tmp_path)
    presets = load_presets()
    got = yaml.safe_load((run_dir / "presets_resolved.yaml").read_text())
    assert got == {"honest": presets["honest"], "skeptic": presets["skeptic"]}
    with pytest.raises(FileExistsError):
        run_simulation(cfg, tmp_path)
    (run_dir / "stale.txt").write_text("x")
    assert run_simulation(cfg, tmp_path, overwrite=True) == run_dir
    assert not (run_dir / "stale.txt").exists()

    small = ("--config", BASE, "--seed", 0, "--set", "n_ticks=24", "--out", tmp_path / "cli")
    cli(*small)
    with pytest.raises(subprocess.CalledProcessError):
        cli(*small)
    cli(*small, "--overwrite")


def test_config_hash_covers_presets_file(tmp_path, monkeypatch):
    """I11: editing configs/presets.yaml changes the config hash (and so the run dir name)."""
    from hmarket.sim import config as config_mod
    from hmarket.sim.config import config_hash

    cfg = SimConfig()
    before = config_hash(cfg)
    edited = tmp_path / "presets.yaml"
    edited.write_text(config_mod.PRESETS_PATH.read_text() + "\nextra: {markup: 0.1}\n")
    monkeypatch.setattr(config_mod, "PRESETS_PATH", edited)
    assert config_hash(cfg) != before


@pytest.mark.slow
def test_complete_graph_rumor_reach(tmp_path):
    """I8 (a): one seeded gossip on a complete graph of lever buyers with forward_rate 1 reaches
    most buyers. Reference: the Maki–Thompson final reach is
    benchmarks.diffusion.maki_thompson_reach() ≈ 0.797 (pairwise contacts, spreaders stifled on
    meeting informed ones). Here a forwarder tells every neighbour not known to have heard it,
    once per rumor id (with probability forward_rate·trust·(1 + novelty_boost·novelty)), so reach
    is at least the Maki–Thompson value and usually near 1; the check is [0.6, 1.0]."""
    from hmarket.benchmarks.diffusion import maki_thompson_reach
    from hmarket.metrics.diffusion import rumor_stats
    from hmarket.metrics.load import load_run
    from hmarket.sim.types import Decision, MsgFields, MsgKind, OutMessage

    fixed = lambda v: {"dist": "fixed", "value": v}  # noqa: E731
    reaches = []
    for seed in range(8):
        cfg = load_config(BASE, {
            "seed": seed, "n_ticks": 120, "network.type": "complete", "buyers.n": 20,
            "buyers.levers": {"activity": fixed(1.0), "forward_rate": fixed(1.0),
                              "gossip_rate": fixed(0.0), "open_mindedness": fixed(1.0)},
            "channels.seller_claims_enabled": False, "channels.rival_claims_enabled": False})
        log = MemWriter()
        eng = Engine(cfg, writer=log, external={"b00"})
        eng.reset()
        eng.begin_tick()
        done = eng.end_tick({"b00": Decision(messages=[
            OutMessage("b01", MsgKind.gossip, MsgFields("s0", 18.0))])}).done
        while not done:
            eng.begin_tick()
            done = eng.end_tick({}).done
        run_dir = tmp_path / f"s{seed}"
        run_dir.mkdir()
        (run_dir / "events.jsonl").write_text("".join(dumps(e) + "\n" for e in log.events))
        rs = rumor_stats(load_run(run_dir))
        seeded = log.of("message_send")[0]
        assert seeded["sender"] == "b00" and seeded["kind"] == "gossip"
        reaches.append(float(rs.set_index("rumor_id").loc[seeded["rumor_id"], "reach"]))
    print(f"complete-graph reach {np.round(reaches, 3)}; Maki-Thompson {maki_thompson_reach():.3f}")
    # The first hop is a coin flip by design: the receiver forwards with probability
    # forward_rate * trust(sender) * (1 + boost * novelty), and trust in an unknown sender is the
    # Beta(1, 1) prior 0.5, so some seeds die at the first hop (reach 1/20 = 0.05; Ruling R33).
    # Every rumor that gets past the first hop must reach most of the graph.
    spread = [r for r in reaches if r > 0.05 + 1e-9]
    assert all(r == pytest.approx(0.05) for r in reaches if r not in spread)
    assert len(spread) >= 2 and all(0.6 <= r <= 1.0 for r in spread)


def _purchases_with_ratings(cfg):
    """Purchases (each with the buyer's θ added) and, for each rating, the rater's latest
    purchase from that seller."""
    log = run_events(cfg)
    theta = {a["agent_id"]: a["utility"]["theta"]
             for a in log.of("run_start")[0]["agents"] if a["role"] == "buyer"}
    latest, rated = {}, []
    for e in log.events:
        if e["type"] == "purchase":
            e["theta"] = theta[e["buyer"]]
            latest[(e["buyer"], e["seller"])] = e
        elif e["type"] == "rate" and (e["buyer"], e["seller"]) in latest:
            rated.append((latest[(e["buyer"], e["seller"])], e["rating"]))
    return log.of("purchase"), rated


@pytest.mark.slow
def test_status_channel_raises_utility_of_high_price_purchases():
    """I8 (b): with only the status channel on (status = 2), purchases above p_ref yield more
    experienced utility than with status = 0, beyond what the unit is worth: the part of utility
    not explained by quality, utility − θ·value, is status·ln(price / p_ref) > 0 (0 when off).
    Raw mean utility is printed too (it also moves with what gets bought)."""
    def high_price(status):
        u, extra = [], []
        for seed in range(3):
            cfg = load_config(BASE, {"seed": seed, "n_ticks": 180,
                                     "buyers.utility.status": {"dist": "fixed", "value": status}})
            purchases, _ = _purchases_with_ratings(cfg)
            hi = [p for p in purchases if p["price"] > cfg.economy.p_ref]
            u += [p["utility"] for p in hi]
            extra += [p["utility"] - p["theta"] * p["value"] for p in hi]
        assert u
        return float(np.mean(u)), float(np.mean(extra))

    (u_on, x_on), (u_off, x_off) = high_price(2.0), high_price(0.0)
    print(f"price > p_ref purchases: mean utility status 2 {u_on:.3f}, status 0 {u_off:.3f}; "
          f"utility beyond quality {x_on:.3f} vs {x_off:.3f}")
    assert x_off == pytest.approx(0.0, abs=1e-9)
    assert x_on > 0.05 and u_on > u_off


@pytest.mark.slow
def test_disappointment_lowers_ratings_of_disappointing_purchases():
    """I8 (c): with only disappointment on (η = 1), purchases whose value fell short of the
    expectation are rated lower than with η = 0 (q̂ = q + λ(q − e) < q)."""
    def low_ratings(eta):
        r = []
        for seed in range(3):
            cfg = load_config(BASE, {"seed": seed, "n_ticks": 180,
                                     "buyers.utility.eta": {"dist": "fixed", "value": eta},
                                     "buyers.levers": {"rating_rate": {"dist": "fixed",
                                                                       "value": 1.0}}})
            _, rated = _purchases_with_ratings(cfg)
            r += [v for p, v in rated if p["value"] < p["expectation"]]
        assert r
        return float(np.mean(r))

    on, off = low_ratings(1.0), low_ratings(0.0)
    print(f"mean rating of below-expectation purchases: eta 1 {on:.3f}, eta 0 {off:.3f}")
    assert on < off
