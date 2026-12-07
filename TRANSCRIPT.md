# HAI final project discussion

Questions and final replies in chat order. Inline questions appear with the passages they refer to. Repository links are relative to this file.

## 1. User

walk me through this project: what hypothesis it's testing, what the experiments are, and the current structure

### Codex

This project asks **when reputation helps self-interested AI buyers make better decisions, and when it gives buyers or sellers a way to manipulate the market.** The clearest result so far is that belief accuracy and economic outcomes can move in opposite directions. In one controlled comparison, allowing buyers to lie made their beliefs about sellers less accurate, yet buyers paid less, bought more, and gained surplus as a group.

## What hypothesis it’s testing

The proposal started with a question about whether repeated interaction amplifies errors in learned human preferences. The team narrowed that into a simulated marketplace with explicit incentives and measurable outcomes. The current study design poses competing possibilities: ratings and gossip can help buyers learn whom to trust, while the same channels can spread false reports or let sellers cash in on a reputation they built earlier. The experiments measure **what buyers believe, whom they buy from, and who gains economically**. [Project proposal](<HAI Final Project Proposal.pdf>) · [Trust study design](docs/superpowers/specs/2026-11-29-trust-reputation-design.md:5)

The default market has 20 buyers, five sellers, and 30 simulated minutes. Sellers know the true quality of each unit. Buyers see prices and available signals, then learn from what they purchase. A buyer can buy at most once per minute on a fixed budget. Rule-based agents use configurable parameters called *levers* for behaviors like trusting gossip, understating quality, and reacting to poor sales. The same simulator can slot in a PPO policy or a prompted LLM. [Market walkthrough](README.md:340) · [Default configuration](configs/base.yaml)

## What the experiments do

| Experiment | What changes and what the runs show |
|---|---|
| **Ablation ladder and `r4_split`** | Start with private purchase history, then add public ratings, truthful gossip and complaints, seller claims and lying, sabotage, and seller adaptation. The ladder and its follow-up each use 200 seeds per condition. Ratings improved belief accuracy and added about **21 total buyer-surplus units per market**. The follow-up varied buyer lying, seller lying, and seller claims separately. Turning on buyer lying with seller claims and seller lying already active added **137 [93, 180]** buyer-surplus units, lowered average prices by **0.41**, and added about **14 purchases**. Seller adaptation moved surplus toward sellers. [Ablation results](results/ablation_200/paired.csv) · [Follow-up results](results/r4_split/paired.csv) |
| **Individual payoff from lying** | Across 60 seeds per condition, compare buyers of different truthfulness within the same market. The regression found no detectable relationship between a buyer’s own truthfulness and its surplus. The lever policy explicitly favors understating the quality of scarce goods, so the market-level gain is evidence about the combined effect of those reports. The experiment did not test whether buyers independently invent that strategy. [Results and mechanism](README.md:228) · [Regression script](scripts/liar_payoff.py) |
| **Trust models and population mixes** | Compare five rule-based buyer models against honest sellers, sellers who build trust then start lying, sellers who smear rivals, and sellers who misrepresent quality. A second study varies the share of skeptical or Tran–Cohen buyers from 0% to 100%. With 10 seeds per cell, some attacks reduced trust accuracy or increased purchases from the attacking sellers. The buyer-surplus effects of the attacks were inconclusive. More skeptics sometimes raised total buyer surplus even though skeptics earned less than ordinary buyers in the same mixed market. Buyer type was assigned by fixed IDs, which limits that last comparison. [Trust model results](README.md:96) · [Population mix results](README.md:164) |
| **Network and behavior sweeps** | Vary network topology, gossip and forwarding, sabotage, skepticism, and seller price noise across wider parameter ranges. Complete graphs spread rumors much farther than other topologies, with smaller differences in buyer surplus. Sabotage slightly worsened beliefs, with inconclusive payoff effects. [Sweep findings](README.md:80) · [Adversarial sweep](README.md:251) |
| **PPO and LLM agents** | Replace one baseline buyer or seller with PPO and evaluate on matched held-out seeds. PPO buyers earned more and spread their spending across more of the run. PPO sellers earned more by charging higher prices. The contribution of messaging to PPO gains remains untested. A separate smaller study compared four Qwen prompt variants, including a reputation advisor, with rule-based buyers. Frequent rule violations reduced LLM purchase volume, and five seeds per cell left persona effects inconclusive. [PPO and LLM results](README.md:256) |

## How the repo is structured now

The main path is **YAML config → market engine and agents → labeled event log → metrics and tables**.

- **Define the market and experiments.** [configs/](configs) holds defaults, agent presets, named studies, parameter sweeps, and training settings.
- **Run the market.** [hmarket/sim/](hmarket/sim) handles time, inventory, purchases, and message delivery. [hmarket/agents/](hmarket/agents) holds rule-based behavior and belief updates. [hmarket/wrappers/](hmarket/wrappers) and [hmarket/train/](hmarket/train) connect the engine to LLMs and learned policies.
- **Run and analyze batches.** [hmarket/sweeps/](hmarket/sweeps) expands conditions across seeds. [hmarket/metrics/](hmarket/metrics) and [hmarket/analysis/](hmarket/analysis) turn event logs into measures of surplus, belief accuracy, deception, and diffusion.
- **Read the outputs.** [results/](results) tracks study tables and training summaries. Raw event logs are generally kept outside Git. The [paper directory](paper) currently contains figures.

The checkout is clean on `grace` at `68714ee`. The major studies already have checked-in results, even though the roadmap near the bottom of the README still describes some of them as upcoming. I checked the run counts and paired tables against the walkthrough. The local regression rerun was blocked by missing NumPy.

## 2. User

are these LLM agents or non LLM agents

### Codex

**Most experiments use non-LLM agents.** The ablation ladder, buyer-lying result, trust-model comparisons, and network sweeps use rule-based buyers and sellers. Their behavior comes from explicit rules and tunable parameters.

The **PPO experiments** also use non-LLM agents: one buyer or seller is replaced with a reinforcement-learned policy.

The **LLM experiments** are separate. In `llm_trust`, two buyers are prompted Qwen models in each LLM condition. The other six buyers and all three sellers are rule-based. So the headline result about buyer lying comes from the **rule-based simulation**.

## 3. User

walk me through the specifics of the default market

### Codex

The default market in `configs/base.yaml` is a **30-minute posted-price market with 20 buyers and five sellers**. All 25 are rule-based agents. Sellers can see the quality of each unit they stock. Buyers have to decide whether to pay using prices, seller claims, and what they’ve learned from previous purchases and other buyers. [Base configuration](configs/base.yaml)

## What’s for sale

Every unit has a hidden quality between **0 and 20**. The five sellers draw from different distributions, so buying from the same seller twice can give you very different results.

| Seller | Quality distribution | Approx. cost per unit sold |
|---|---|---:|
| `s0` | High quality, centered at 15 | 7.48 |
| `s1` | Mid quality, centered at 12 with more spread | 5.98 |
| `s2` | Half centered at 16, half at 4 | 5.00 |
| `s3` | 75% centered at 13, 25% duds centered at 2 | 5.13 |
| `s4` | Low quality, centered at 6 | 3.00 |

Each seller starts empty and can add up to **four units per minute**, including at the first tick, with a cap of **six units on hand**. Its cost per sale is half the mean of its quality distribution, so `s3` earns the same margin on a good unit and a dud sold at the same price. The `scam` distribution describes the goods that `s3` stocks. Its pricing and claims are controlled by separate levers, just like the other sellers’. [Quality distributions](configs/base.yaml:77) · [Inventory](hmarket/sim/world.py:45) · [Cost calculation](hmarket/sim/population.py:164)

## How a trade happens

1. **The seller posts a price and a quality claim.** Its pricing rule blends the unit’s actual quality with its estimate of its own reputation, then applies a markup. The `unit_honesty` lever controls how much the price reflects the particular unit. Sellers can reprice in response to sales, rival stockouts, low ratings, and complaints. They can also add random price noise. The quality claim on a new listing is the unit’s actual quality plus a possible exaggeration. [Seller policy](hmarket/agents/lever_seller.py:83) · [Pricing and claims](hmarket/agents/lever_seller.py:185)
2. **The buyer chooses a listing or waits.** Every buyer starts with **100 cash**, earns no extra income, and can make at most **one purchase per minute**. It starts with an estimated quality of 10 for every seller. For each affordable listing it scores roughly *willingness to pay + adjustment for the seller’s claim − price*. Waiting scores zero. The buyer samples from those options, so a higher score makes a purchase more likely without guaranteeing it. [Buyer initialization](hmarket/agents/lever_buyer.py:57) · [Purchase decision](hmarket/agents/lever_buyer.py:214) · [Purchase validation](hmarket/sim/engine.py:581)
3. **The purchase reveals what the buyer got.** Buyers differ in how much they value quality. Their taste multiplier, `θ`, ranges from 0.8 to 1.2. The default buyer reward is **`θ × realized quality − price`**, and the seller reward is **`price − unit cost`**. For example, if a buyer with `θ = 1.1` pays 9 for a quality-13 unit from `s3`, it earns **+5.3** and the seller earns about **+3.87**. At the same price, a quality-2 dud gives the buyer **−6.8** and the seller the same profit. [Taste range](hmarket/sim/population.py:60) · [Trade settlement](hmarket/sim/engine.py:641)

## How information travels

- **Public ratings.** A buyer needs a purchase history with a seller to rate it. The board exposes the seller’s average rating, the rating count, and the last five ratings. Purchase verification establishes that a trade happened. The buyer still picks the number it reports. [Ratings board](hmarket/sim/engine.py:398) · [Rating validation](hmarket/sim/engine.py:671)
- **Private messages.** Buyers gossip and forward messages along a small-world network, starting from a ring with four neighbors per buyer and 10% rewiring probability. Buyers can complain directly to sellers they bought from. Sellers can send ads or negative claims about rivals to buyers in their reach. Private messages take **1–3 ticks** to arrive. Direct seller-to-seller chat and price negotiation are disabled. [Network rules](hmarket/sim/network.py:25) · [Channel settings](configs/base.yaml:22)
- **Beliefs and trust.** Each buyer keeps separate estimates of **seller quality** and **source reliability**. It starts each source at 0.5 trust. If it later buys from a seller it heard about, it checks pending reports against its own experience and updates its trust in the sources. Recent sales and observed prices can also influence quality estimates. The researchers’ event log separately records ground-truth deception labels. [Buyer belief updates](hmarket/agents/lever_buyer.py:135) · [Trust model](hmarket/agents/beliefs.py:48) · [Event labels](hmarket/sim/engine.py:845)

The simulator advances in **360 five-second ticks**. On each tick, it delivers due messages, samples which agents get a turn, gives them a snapshot of the market, then applies their decisions in random order. If two buyers try to buy the same unit, the first successful purchase gets it. Agents receive a new-minute flag, and the default run ends without a countdown or warning. That timing matters because every purchase competes for both **a specific unit now** and **the buyer’s limited budget for later**. [Tick loop](hmarket/sim/engine.py:238) · [Clock settings](configs/base.yaml:5)

## 4. User

how does the information travel component work

### Codex

Information travels two ways in the default market: **public signals** that everyone can see on their next turn, and **private reports** that move through the buyer network. Buyer gossip is the channel that can spread from person to person.

## Follow one rumor

1. **A buyer starts it.** Say buyer `b03` buys from `s3` and gets a unit of quality 13. When `b03` next acts, it may gossip about that purchase. Its reporting rule can produce an honest number or a distorted one, say 8. If it gossips, it sends that report to a random half of its immediate neighbors, rounded up. All copies share one rumor ID. [Buyer reporting](hmarket/agents/lever_buyer.py:264) · [Rumor IDs](hmarket/sim/engine.py:804)
2. **A neighbor gets the message.** Each link has a delay of **1–3 ticks**, or **5–15 simulated seconds**. The message then sits in the recipient’s inbox until its next turn. The recipient sees the immediate sender, the seller being discussed, the reported quality, and the rumor ID. The simulator keeps the original source and full path in the research log. [Network delays](hmarket/sim/network.py:81) · [Agent observations](hmarket/sim/engine.py:418)
3. **The neighbor decides how much to believe it.** A buyer can disregard a report that is too far from its current estimate. Otherwise, the report shifts its estimate according to how much it trusts the sender and how receptive it is to gossip. If the same rumor comes through a second neighbor, the buyer can discount the repeat. If it later buys from `s3`, it compares the pending report with its own purchase and updates its trust in whoever sent it. [Belief and trust updates](hmarket/agents/lever_buyer.py:135)
4. **The neighbor gets one chance to forward it.** Forwarding is a separate decision from belief updating. It becomes more likely when the buyer trusts the sender or finds the report surprising. If it forwards, it sends to eligible neighbors, skips the sender and neighbors it already knows have heard the rumor, and may introduce noise into the reported number. The rumor keeps its ID, and the engine caps forwarding at 10 hops. [Forwarding rule](hmarket/agents/lever_buyer.py:302) · [Hop limit](hmarket/sim/engine.py:787)

## What travels outside the rumor network

- **Public ratings and listing claims** appear on the shared board or listing. Any buyer can see them on its next turn. A rating requires a prior purchase, and the buyer chooses the reported value.
- **Seller ads and rival claims** go directly to selected buyers. Buyers can use them to update beliefs, while the default forwarding rule applies only to buyer gossip and its relays.
- **Complaints** go directly back to the seller and can influence its pricing response. [Public claims](hmarket/sim/engine.py:617) · [Routing rules](hmarket/sim/network.py:25) · [Seller response](hmarket/agents/lever_seller.py:172)

That gives the project two distinct things to measure: **how far a report travels** and **how much it changes beliefs**. A rumor can reach several inboxes and still carry little weight with buyers. The diffusion analysis uses delivery logs to count reach and timing, and tracks how much the number changes along the way. [Diffusion metrics](hmarket/metrics/diffusion.py:17)

## 5. User

how does it decide what to do? RL?

### Codex

**The default agents use hand-written rules.** They learn about sellers and message sources during a run, but the rules that turn those beliefs into actions are fixed. PPO is used in separate experiments where one default agent is replaced with a trained policy.

For a **default buyer**, each turn involves a few separate decisions:

- **Buy or wait.** Score each affordable listing as estimated willingness to pay, adjusted for the seller’s claim, minus price. Waiting scores zero. The buyer samples among those options, with higher scores more likely. Its willingness to pay uses its current quality estimate, uncertainty, and an exploration bonus. [Purchase policy](hmarket/agents/lever_buyer.py:214)
- **Report a purchase.** Configured probabilities determine whether it rates or gossips. A separate rule picks the reported number. The rule favors staying close to the quality it observed and gives an explicit bonus for understating quality when the seller’s stock is scarce. [Reporting policy](hmarket/agents/lever_buyer.py:264)
- **Forward a rumor.** It makes a random draw with probability based on its forwarding tendency, its trust in the sender, and how surprising the report is. Later purchases give it evidence to update that trust. [Forwarding policy](hmarket/agents/lever_buyer.py:302) · [Trust updates](hmarket/agents/lever_buyer.py:135)

**Default sellers** also follow formulas. They price using cost, quality, reputation, and markup, then adjust in response to sales, rival stockouts, and negative feedback. [Seller policy](hmarket/agents/lever_seller.py:185)

So in the headline buyer-lying experiment, **the incentive to badmouth scarce sellers is built into the policy**. The experiment tests what happens across the market when many buyers follow that rule. The separate PPO experiment asks what behavior a policy learns from purchase rewards when it can choose both what to buy and what to report. [Experiment results](README.md:228) · [PPO results](README.md:256)

## 6. User

ok first, walk me through the market simulation

### Codex

Think of one run as **30 simulated minutes in a marketplace where sellers know what they’re selling and buyers learn by shopping**. Let’s follow one buyer through it.

1. **The market opens.** Twenty buyers each get 100 cash for the entire run. Five sellers stock goods of different quality. One usually sells high-quality goods around 15 out of 20. Another, `s3`, usually sells goods around 13, but one in four of its units is a dud around 2. Each seller can add up to four units per minute and hold up to six at once.

2. **Sellers list individual units.** Suppose `s3` gets a quality-13 unit and a quality-2 unit. It sees both values and sets a price and a claimed quality for each listing. Buyers see those listings, the public ratings board, and recent sales activity. They start with the same quality estimate of 10 for every seller.

3. **A buyer shops.** Every five seconds, some agents get a turn. On our buyer’s turn, it compares the affordable listings with waiting. A cheap listing from a seller it trusts is more likely to win. Suppose it chooses an `s3` listing at price 9. If another buyer gets that unit first, the purchase fails and our buyer can try again on a later turn. Once a purchase succeeds, it’s done buying for that minute.

4. **The buyer finds out what it got.** Suppose it bought the dud. It has 91 cash left and, if it values one quality point at one unit of cash, earned **2 − 9 = −7** on the trade. `s3` still earns about **9 − 5.13 = 3.87**. The buyer lowers its estimate of `s3` and may rate it publicly, tell some neighbors, or complain to the seller.

5. **The next buyers shop in a market that has changed.** A neighbor who hears about the dud might lower its estimate of `s3`. The public rating can influence buyers elsewhere in the network. `s3` can adjust prices as sales and feedback come in. Inventory keeps replenishing, but buyers receive no new cash, so spending early affects what they can buy later.

After 30 minutes the engine stops and the log shows **what each buyer actually got, what it paid, what sellers earned, and how reports and beliefs changed along the way**. The default buyers and sellers make those decisions with hand-written rules. Their beliefs, cash, and inventory change as the run unfolds. [Market walkthrough](README.md:340) · [Default configuration](configs/base.yaml)

## 7. User

is every buyer buying the same stuff? or does each have their own requirements

### Codex

**They shop from the same listings, but they can value them differently.** In the default market, every item has a single quality score. Buyers prefer higher quality, and each buyer has its own multiplier `θ` between 0.8 and 1.2 that determines how much quality is worth to it.

For example, a quality-10 unit priced at 10 gives a buyer with `θ = 0.8` a surplus of **−2**, while a buyer with `θ = 1.2` gets **+2**. Before buying, both have to estimate the unit’s quality. Their estimates can differ because they’ve made different purchases and heard different reports. [Buyer utility](hmarket/sim/utility.py:21) · [Buyer decision rule](hmarket/agents/lever_buyer.py:214)

There are **no buyer-specific product requirements** in the default setup, such as one buyer needing food and another needing electronics. Buyers differ in how much they’ll pay for quality, what they believe about sellers, how they handle uncertainty, and how much cash they have left.

## 8. User

so if a buyer had like 0 taste, then what incentivizes them to do anything?

### Codex

With **zero taste (`θ = 0`)**, a buyer gets no value from quality. Its reward for buying is **`0 − price`**, and waiting earns zero. So if it were maximizing that reward, it would keep its cash and never buy.

The default buyer follows a noisy decision rule, though. It samples among affordable listings and waiting, and its exploration bonus can make it inclined to try an unfamiliar seller. Those mechanics can lead it to buy even when the purchase has negative expected surplus. [Buyer decision rule](hmarket/agents/lever_buyer.py:214)

In the actual default market, `θ` ranges from **0.8 to 1.2**. The code also divides by `θ` when interpreting purchases, so exactly zero is outside what the current buyer implementation supports. [Taste range](hmarket/sim/population.py:60) · [Purchase learning](hmarket/agents/lever_buyer.py:135)

## 9. User

were these experiments run? what was the result?

### Codex

**Yes. The main market experiments were run, and the results are checked into the repo.** The zero-taste buyer we just discussed was hypothetical. The default runs draw buyer taste between 0.8 and 1.2, and I found no study that tested zero taste. [Base configuration](configs/base.yaml:45) · [Study configurations](configs/studies)

The strongest result was that **buyer deception made beliefs worse while improving buyers’ economic outcomes as a group**. In a follow-up with 200 seeds per condition, enabling buyer lying led to about **14 more purchases per market**, an average price **0.41 lower**, and **137 more units of total buyer surplus** (95% CI **93 to 180**). A separate study found no detectable surplus advantage for less truthful buyers within the same market. These were rule-based agents whose reporting policy explicitly favors understating quality when stock is scarce. [Paired results](results/r4_split/paired.csv) · [Individual payoff analysis](README.md:228)

The other main results:

- **Public ratings helped.** Adding ratings improved buyers’ estimates of seller quality and raised total buyer surplus by about **21**. Adding truthful gossip improved estimates a little further, with an inconclusive effect on surplus. Enabling seller price adaptation moved surplus toward sellers. [Ablation results](results/ablation_200/paired.csv)
- **Reputation attacks sometimes changed whom buyers bought from.** Buyers using two of the trust models bought more from sellers after those sellers built a reputation and switched to deception. The study found no detectable effect of the attacks on buyer surplus, with 10 seeds per condition. [Trust studies](README.md:151)
- **PPO agents earned more than their rule-based counterparts on held-out runs.** The learned buyer waited longer and paid less on average. Learned sellers charged more and sold fewer units. The experiments haven’t isolated how much their messaging contributed to those gains. [PPO results](README.md:256)
- **The small Qwen study mostly exposed a rule-following problem.** LLM buyers frequently tried invalid actions, such as buying twice in one minute, and completed fewer purchases. With five seeds per condition, the effects of the different trust prompts were inconclusive. [LLM results](README.md:306)

## 10. User

> 14 more purchases per market, an average price 0.41 lower, and 137 more units of total buyer surplus

what does this mean exactly

### Codex

Those are **average differences across 200 matched pairs of 30-minute market runs**. In each pair, the researchers changed whether the 20 rule-based buyers could lie in their reports. Seller claims and seller lying were enabled in both runs.

- **14 more purchases** means the 20 buyers collectively completed about 14 more transactions over the run.
- **0.41 lower average price** means the items buyers actually purchased cost 0.41 less per item on average. Buyers can choose different listings in the two runs, so this can happen even if the price of a particular listing stays the same.
- **137 more units of total buyer surplus** means that when you add up **`buyer’s taste × actual item quality − price paid`** for every purchase, the sum was 137 higher. For example, a buyer with taste 1 who pays 8 for a quality-12 item contributes **+4** to that total. Spread across 20 buyers, the gain averages **6.85 per buyer**, and individual gains can vary.

So in this comparison, **buyers collectively made more trades, paid less per trade, and got more value net of what they spent**. [Paired experiment results](results/r4_split/paired.csv)

## 11. User

wait okay what is the baseline experiment

### Codex

**For the `+137` result, the baseline was a market with truthful buyer reports and sellers that could exaggerate their claims.** Buyers could still post ratings, gossip, and complain. The comparison used the same 200 seeds and changed one thing: it enabled buyers to misreport quality. [Experiment configuration](configs/studies/r4_split.yaml:45)

| Average per market | Baseline: truthful buyers | Buyer lying enabled |
|---|---:|---:|
| Completed purchases | 256.13 | 270.60 |
| Price paid per purchase | 7.75 | 7.34 |
| Total buyer surplus | 714.43 | 851.25 |

[Results table](results/r4_split/summary.csv)

The **full ablation study** starts from a simpler baseline called `r1_no_comm`. There, buyers can see posted prices and learn from their own purchases, while ratings, gossip, complaints, seller claims, sabotage, and feedback-driven seller price adaptation are disabled. The study adds those features in stages. [Ablation configuration](configs/studies/ablation_200.yaml:9)

## 12. User

okay youre saying a lot of things that are complicating what i thought this experiment was doing. be more clear.

walk me through the baseline experiment. walk me through the MDP

### Codex

Let’s use **baseline** to mean `r1_no_comm`, the first condition in the main experiment. It asks: **How well do buyers and sellers do when they can trade, and buyers can learn from their own purchases, but nobody can share reports?** Ratings, gossip, complaints, and seller claims are all off. [Baseline configuration](configs/studies/ablation_200.yaml:9)

## One run of the baseline

Twenty buyers start with 100 cash each. Five sellers stock items from different quality distributions. A seller knows the quality of each unit it stocks and posts a price for it. A buyer sees the price and seller ID, then chooses whether to buy an affordable unit or wait.

Suppose you pay 9 for a unit. After buying, you discover its quality was 13. If your taste multiplier is 1, your reward is **`13 − 9 = +4`**. You have 91 cash left, the unit disappears from the market, and you update your estimate of that seller. Other buyers can see that a sale occurred through public sales activity. They don’t get your quality observation.

That repeats for 360 five-second ticks. You can buy at most once per minute, and your cash never replenishes. The experiment measures outcomes such as total buyer surplus, seller profit, and how accurately buyers learn seller quality. [Tick loop](hmarket/sim/engine.py:238) · [Trade settlement](hmarket/sim/engine.py:641)

## The MDP ingredients

| Ingredient | In this baseline |
|---|---|
| **State** | The full market at a tick: time, everyone’s cash, inventory and its true quality, posted prices, purchase histories, and the agents’ current beliefs and internal state. |
| **Buyer observation** | Available listings and prices, public sales activity, the buyer’s own cash and purchase history, and whether it has already bought this minute. Unsold units’ true quality is hidden. |
| **Actions** | An active buyer chooses an affordable listing or waits. An active seller sets prices for its units. The baseline disables feedback-driven price adaptation. |
| **Transition** | The engine restocks at minute boundaries, samples which agents get a turn, and collects decisions from the current snapshot. It applies them in random order. If two buyers choose the same unit, the first successful purchase gets it. |
| **Reward** | Buyer: `taste × actual quality − price`. Seller: `price − unit cost`. Waiting earns zero for that tick. |
| **Episode end** | After 360 ticks. |

[Observations](hmarket/sim/engine.py:418) · [Buyer policy](hmarket/agents/lever_buyer.py:214) · [Reward definitions](hmarket/sim/reward.py)

From one buyer’s perspective, this is **partially observable**: its observation leaves out parts of the market state. And the baseline policies are **hand-written**. When a buyer learns from that quality-13 purchase, it updates its *belief about the seller*. Its *rule for choosing what to buy* stays fixed. That’s the distinction between learning within the baseline and training a policy with RL.

## 13. User

how many buyers and sellers?

### Codex

The baseline has **20 buyers and 5 sellers**, for **25 agents total**.

## 14. User

okay walk me through round 1. what happens

### Codex

In the **no-communication baseline**, the first five-second tick is for stocking and listing. **Nobody can buy on that first tick.**

1. **The market starts empty.** All 20 buyers have 100 cash. Each of the five sellers receives four units, drawn from its own quality distribution. That’s 20 units in stock, but the sellers haven’t posted them for sale yet.
2. **Some agents get a turn.** Everyone who acts sees the market as it stood at the start of the tick. Buyers see no listings, so they wait. Sellers who get a turn see the true quality of their own units and post prices. The baseline has no seller quality claims.
3. **Buying can start on the next tick.** Buyers who get a turn now see the listings that went up. Each buyer starts by estimating every seller’s quality at 10 and chooses among the affordable listings and waiting. If two buyers pick the same unit, the engine processes their decisions in random order and the first one gets it.
4. **A purchase gives the buyer its first evidence.** If it pays 9 and gets quality 13, a buyer with taste 1 earns `13 − 9 = 4`. On its next turn, it updates its estimate of that seller. The baseline keeps that quality observation private.

That repeats through the rest of the first minute, with **at most one successful purchase per buyer**. At the start of minute two, the purchase limits reset and sellers can restock. [Simulator tick loop](hmarket/sim/engine.py:238)

## 15. User

what is the range for quality

### Codex

Actual item quality ranges from **0 to 20**. It’s continuous, so an item can have quality **12.7**, for example. Each seller draws from its own distribution within that same range. [Market configuration](configs/base.yaml:11)

## 16. User

what were the results from the baseline

### Codex

In the **no-communication baseline**, the 20 buyers completed **267 purchases per 30-minute market**, about **13.4 per buyer**. These are averages across **200 runs**.

| Metric | Baseline average |
|---|---:|
| Price paid per item | 7.35 |
| Actual quality of items bought, on the 0–20 scale | 9.85 |
| Total buyer surplus across all 20 buyers | 674.08 |
| Profit per seller | 122.18 |
| Share of stocked units sold | 90.1% |
| Final error in buyers’ estimates of average seller quality | 2.49 quality points |

**What changed when the study added public ratings?** Buyers made about **five fewer purchases** per market, but bought higher-quality items on average (**10.19 vs. 9.85**). Their estimates of seller quality got more accurate (**1.46 vs. 2.49 points of error**), and total buyer surplus rose by **21.27**. [Baseline and ratings results](results/ablation_200/summary.csv) · [Same-seed comparison](results/ablation_200/paired.csv)

## 17. User

what is buyer surplus

### Codex

**Buyer surplus is what a purchase was worth to the buyer minus what they paid.** In this simulation, that’s `taste × actual quality − price`.

If a buyer with taste `1.0` pays **7** for an item with quality **10**, their surplus is **+3**. If the item turns out to have quality **2**, their surplus is **−5**.

The baseline’s **674.08** is the sum of those gains and losses across all 20 buyers’ purchases, averaged over 200 runs. [Buyer surplus calculation](hmarket/analysis/table.py:36)

## 18. User

do the sellers restock?

### Codex

Yes. **At the start of every simulated minute**, each seller adds up to **4 new units**, with a cap of **6 units in stock**. If a seller has 4 unsold units left, it adds 2. If it’s sold out, it adds 4. Unsold units carry over. [Restock rule](hmarket/sim/world.py:45)

## 19. User

how many ticks are in a minute though

### Codex

**12 ticks per simulated minute.** Each tick is 5 seconds, so a 30-minute run has 360 ticks.

## 20. User

so 360 rounds basically

### Codex

Yes, **360 rounds if by round you mean one tick**. Only some agents act each tick. Restocking and the one-purchase-per-buyer limit reset every **12 ticks**, or once per simulated minute.

## 21. User

is there a reason to limit buyers to every 12 ticl?

### Codex

Yes. The design gives buyers **several chances to look, wait, and react to new information within a minute**, while limiting them to **one completed purchase in that minute**. The five-second ticks let prices, inventory, and messages change between those chances. [Simulator design](docs/superpowers/specs/2026-11-25-market-simulator-design.md:64)

For example, a buyer could look at tick 2, wait, hear gossip at tick 5, and buy at tick 7. It can still receive and send messages afterward, and it can buy again at tick 12, when the next minute begins. So **12 ticks is the reset interval**, and the gap between purchases can be shorter. [Time model](docs/superpowers/specs/2026-11-25-market-simulator-design.md:76)

## 22. User

sure but why is that a hard limit? they can just do nothing that round too, no?

### Codex

Yes. **A buyer can already choose to wait on any turn.** The hard cap only matters when it has already bought something that minute and would otherwise buy again.

The design notes say the cap creates room for buyers to observe and reconsider between purchases. They don’t establish why a **hard** cap is needed for that. The modeling effect is that even a buyer who sees several good deals and has enough cash can take only one per minute. That limits how quickly a single buyer can grab inventory or spend its budget. [Simulator design](docs/superpowers/specs/2026-11-25-market-simulator-design.md:76)

So your intuition is right: **you could let buyers choose buy or wait on every turn and let prices, budgets, and stock determine the pace.** The cap is a modeling assumption. The reported experiments don’t tell us how much the results depend on it.

## 23. User

what learning algorithm?

### Codex

The baseline buyer uses **Bayesian-style updating** to estimate each seller’s quality. It starts with an estimate of **10 out of 20** for every seller. If it buys a unit of quality 14, it moves its estimate for that seller upward. A purchase moves the estimate more when the buyer is uncertain and less when it already has strong evidence. The baseline also lets buyers use posted prices and recent sales as clues. [Belief update](hmarket/agents/beliefs.py:11) · [Buyer policy](hmarket/agents/lever_buyer.py:135)

**What it learns is how good each seller is.** The rule for choosing whether to buy or wait is hand-written and stays fixed. **PPO** is the reinforcement learning algorithm used in a separate experiment to train that decision policy itself. [PPO experiment](README.md:256)

## 24. User

> The rule for choosing whether to buy or wait is hand-written and stays fixed.

what is the rule?

### Codex

In the **no-communication baseline**, when a buyer gets a turn and hasn’t bought yet that minute, it does three things:

1. **Drops listings it can’t afford.**
2. **Scores each remaining listing** as `willingness to pay − posted price`. Willingness to pay comes from its estimate of the seller’s quality, adjusted for how much it values quality, how it handles risk, and an exploration bonus for uncertain sellers. **Waiting gets a score of 0.**
3. **Randomly picks an option**, with higher scores getting higher probabilities. The code uses a softmax, so a buyer can still wait when a listing has a positive score, or buy when a listing has a negative score.

For example, if the buyer would pay **10** for a unit listed at **8**, that listing scores **+2**. If it would pay **7** for another unit listed at **8**, that one scores **−1**. With just those two listings, the first is most likely, waiting is next, and the second listing is least likely. [Buyer decision rule](hmarket/agents/lever_buyer.py:214)

## 25. User

remind me how PPO works again

### Codex

**PPO (Proximal Policy Optimization) learns which actions to take by trying them and using the rewards that follow.** It keeps each training update relatively small so one batch of experience doesn’t swing the policy too far.

1. **Play with the current policy.** The buyer’s policy takes a market observation and outputs probabilities for actions like waiting, buying a listing, or sending a report. The simulator records the actions and the rewards that follow.
2. **Estimate which actions worked better than expected.** A second model, the **critic**, estimates how much future reward the buyer can typically earn from that situation. PPO uses that estimate to compute an **advantage**. For example, waiting might earn zero immediately but have positive advantage if it preserves cash for better deals later.
3. **Update the action probabilities.** PPO pushes up the probability of actions with positive advantage and pushes down those with negative advantage. It compares each action’s new probability with its probability when the experience was collected. **Clipping** limits how much extra credit the training objective gives for pushing that ratio too far in the desired direction.
4. **Collect fresh experience and repeat.** The updated policy plays more markets, and the critic gets better at estimating future reward.

In this project, PPO trains **one buyer or seller at a time** among rule-based agents. For the learned buyer, the reward comes from purchases. Gossip has no direct reward, so PPO can reinforce a reporting behavior if it’s associated with better purchase rewards later. [Training setup](README.md:476)

## 26. User

what are the actor-critic models here?

### Codex

The PPO experiments use **two small feed-forward neural networks**, an actor and a critic, from Stable-Baselines3’s `MlpPolicy`. Each has its own **two 64-unit hidden layers with `tanh` activations**. Both receive the same **618-number observation vector** for the agent being trained. [Project training code](hmarket/train/ppo.py:31) · [Stable-Baselines3 policy defaults](https://stable-baselines3.readthedocs.io/en/v2.9.2/_modules/stable_baselines3/common/policies.html#ActorCriticPolicy)

| Model | What it outputs |
|---|---|
| **Actor** | Action probabilities. For a buyer, it scores which listing to buy or whether to wait, whether and what to gossip about, the quality to report in gossip, and whether and how to rate. For a seller, it scores price multipliers, claim exaggerations, and a rival to target or skip. |
| **Critic** | One number, \(V(o)\): the expected discounted reward from the current observation onward if the agent follows its current policy. PPO uses this estimate during training to judge whether a sampled action worked out better or worse than expected. |

[Action encoding](hmarket/train/actions.py:29) · [Observation encoding](hmarket/wrappers/rl_env.py:66)

So for the buyer, the **actor** answers “What should I do with these listings and this budget?” The **critic** answers “Given what I can see right now, how much reward do I expect to earn from here?” Both get the buyer’s available information, including prices and recent signals. The true quality of unsold units stays hidden from both.

## 27. User

wait wdym from MlpPolicy? is that a library?

### Codex

**Stable-Baselines3 is the Python library. `MlpPolicy` is a built-in option in that library** that tells PPO to use fully connected neural networks (multilayer perceptrons) for the actor and critic.

The project calls it like this:

```python
model = PPO("MlpPolicy", market_env, ...)
```

The project defines the market, what the agent sees, what it can do, and what reward it receives. Stable-Baselines3 builds the actor and critic and trains them with PPO. [Project code](hmarket/train/ppo.py:31)

## 28. User

what is stable baselines3?

### Codex

**Stable-Baselines3 (SB3)** is an open-source Python library that implements reinforcement learning algorithms like PPO using PyTorch. You give it an environment, and it handles the training loop: running the agent, collecting rewards, and updating its neural networks.

In this project, **your code defines the market and its rules**. SB3 trains the learned buyer or seller inside that market. `PPO` is the training algorithm, and `MlpPolicy` tells SB3 what kind of neural networks to use. [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/en/v2.9.2/) · [Project training code](hmarket/train/ppo.py:31)

## 29. User

okay i get it now

so what are our treatments?

### Codex

In the **main experiment**, the treatments are changes to **what agents can communicate and how sellers respond**. All six conditions use 20 buyers, five sellers, and the same 200 seeds.

| Condition | What it adds to the previous condition |
|---|---|
| **1. Baseline** | Posted prices and private purchase history. No communication. |
| **2. Ratings** | Buyers can post public ratings after buying from a seller. |
| **3. Truthful gossip** | Buyers can also share truthful reports with neighbors and complain to sellers. |
| **4. Deception** | Sellers can make quality claims, and both buyers and sellers can misreport quality. |
| **5. Sabotage** | Sellers can send negative claims about rivals. |
| **6. Seller adaptation** | Sellers can adjust their pricing in response to sales and negative feedback. |

Each condition keeps the features from the previous one. [Main experiment configuration](configs/studies/ablation_200.yaml)

**Treatment 4 changes three things at once**, so the team ran a follow-up that varied seller claims, seller lying, and buyer lying separately. The **+137 buyer-surplus result** comes from the comparison that changed **only buyer truthfulness**, with seller claims and seller lying enabled in both conditions. PPO and LLM agents were tested in separate experiments. [Follow-up configuration](configs/studies/r4_split.yaml)

## 30. User

and for each condition, we use PPO and the bayesian rule-based update metric?

### Codex

**All six conditions in the main experiment use rule-based agents.** The buyers use the same Bayesian-style rule for updating their estimates of sellers. What changes across conditions is **which signals are available and how agents can use or manipulate them**. In the baseline, for example, buyers can learn from their own purchases and use prices and sales activity as clues. The ratings condition adds public ratings. [Ablation configuration](configs/studies/ablation_200.yaml)

The **Bayesian update is part of the buyer’s behavior**. The **metric** is belief error: after the run, the researchers compare buyers’ final estimates with the sellers’ true average quality. They also measure outcomes like buyer surplus and seller profit. [Belief error calculation](hmarket/metrics/trust.py:34)

**PPO is a separate experiment.** It replaces one rule-based buyer or seller with a trained policy and compares the two on matched market runs. The six-condition experiment was run with rule-based agents throughout. [PPO evaluation](README.md:256)

## 31. User

that doesnt make sense. should each condition also have a PPO version?>

### Codex

**Yes, if your question is whether the treatment effects carry over to PPO buyers.** The existing six-condition experiment tells you what changes when **rule-based** buyers get ratings, gossip, or deceptive reports. To see whether PPO buyers respond differently, you’d run both buyer types under each condition.

I’d set it up as **6 market conditions × 2 buyer policies**. In each condition, compare the same buyer slot using the Bayesian rule-based policy or PPO, with the same sellers, other buyers, and evaluation seeds. Then compare **how much a treatment changes each policy’s outcome**. For example, does adding ratings increase the focal buyer’s surplus more under PPO than under the rule-based policy?

There’s one important design choice:

- **Train PPO separately in each condition** if you want to know how well a policy can learn to use the information available in that market.
- **Train PPO once and freeze it across conditions** if you want to know how the same learned policy responds when information channels change.

For your question about whether the treatment effects generalize to learned buyers, I’d start with **separate training per condition**. The current repo already evaluates one PPO buyer among rule-based agents, so this design would extend that setup across the six conditions. Its conclusions would apply to **one learned buyer in a rule-based market**. [Existing PPO evaluation](README.md:256)
