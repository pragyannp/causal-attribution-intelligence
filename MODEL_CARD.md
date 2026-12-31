# Model card

**What it does.** It arranges the features of a table in a causal graph and says for every arrow how much the cause explains, with a standard error. For one treatment and one outcome it then says how large the effect is once the circumstances are taken into account, and how far each circumstance has moved it on the way. In this repository the features are eighteen things about a woman's life, the treatment is violence by a husband, and the outcomes are eight things about her health.

**What it is.** There are two models, and the Shapley value stands at the centre of both.

- *The causal graph.* Every feature is explained by all the others in all 262,144 coalitions. The Shapley value tells whether two features are connected, with a critical value in closed form. A line is drawn if the pair stays related in each of the 65,536 coalitions of the others, tested with errors by village and once more with boosted trees. The order of a life gives the arrows.
- *The causal ledger.* 256 Double Machine Learning estimates, one for every combination of eight circumstances, and the Shapley value over them. The learner is a ridge regression on 261 columns, fitted on five folds of whole villages. Its penalty of 0.3 was chosen on villages it hadn't seen.

All settings are in `src/causal_ledger/settings.py` and `life_graph.py`.

**What it learnt from.**

- The National Family Health Survey of India, 2019 to 2021 (NFHS-5), with 63,851 women who are or were married and who were asked about violence in private, in 9,097 villages and town blocks. For infections 60,705 of them can be dated, and 54,820 live with their husband and answered everything that the graph needs.
- To test the method, 1,200 invented worlds whose graph is known, 7,466 cells with eleven proteins, invented people, a job training experiment of the 1970s, and 9,915 American households with and without a savings plan.

**What it may never do**

- say anything about a single woman. It has no such output, the web service doesn't contain the survey, and no answer of any woman is in this repository.
- decide who is asked and who isn't. Six of ten women with a complaint of this kind haven't been hurt, and many who were hurt have no complaint.
- be used to doubt a woman. "The circumstances" is a sentence about averages of thousands.

**How well it does**

| The graph | The Shapley graph | The PC algorithm at 5% |
|---|---|---|
| Graphs with a false line, 5% allowed | **0 to 3.5%** | 20.5 to 74.5% |
| True lines found, straight relations | 83 to 93% | 90 to 96% |
| True lines found, curved relations | **89 to 99.8%** | 73 to 78% |
| Proteins, twenty known connections | 9 of its 10 lines are known | 8 of its 9 |

| The ledger | Result | To compare |
|---|---|---|
| Intervals on invented people | hold the truth in **95%** of 2,000 runs | 95% promised |
| Job training, without its control group | **+1,571 dollars** (±1,234) | the experiment says +1,794, the raw comparison −8,488 |
| Effect of the violence on her height, which can't exist | **−0.02 cm** (±0.22) | −0.78 cm before the ledger |
| Infections, first against second wave of states | **6.0 and 5.7 points** | |
| Infections with boosted trees in place of the ridge regression | **5.8 points** | 6.0 |

**What is an effect and what is an association.** Nobody was given violence by lot, so everything rests on two things, namely that the violence came first (the survey asks when it began), and that the eight circumstances contain what drives both. The first is checked for each woman. The second can't be proven. A hidden cause would have to be seven times as strong as her childhood home to explain the effect on infections.

**What doesn't pass.** Asthma was meant as a placebo, and hurt women report it more often, by +1.2 points (±0.6). It may be stress, as an older Indian study supposes, or some women may tell more of everything. Therefore the answer for infections is a range, 4 to 6 points, whose lower end compares only women who spoke to the same interviewer.

**What is assumed, since the data doesn't say it.** That an earlier part of life leads to a later one and never the other way round. That his drinking was there before the violence, since nobody asked when it began. That a woman who can't say in which year the violence began resembles the others (744 are left out). That an effect below one point doesn't carry a programme of its own.

**Where it's weak.** The survey can't tell the direction of a line inside the marriage. Where the order is known, its colliders are right for 23 of 49 arrows, which is no better than a coin, and so these lines stay open. The line from her age at marriage to the violence returns in only 20 of 100 random halves. A weak line can be missing although it is true. For outcomes of the last pregnancy only 3,766 of 19,896 women had been hurt before the conception, and the intervals are wide. "Not wanted at that time" stays open for this reason. In small states nothing can be said at all.

**Don't use it for**

- other countries or years without running all tests again.
- violence that isn't physical or sexual. It's neither counted nor controlled for here.
- a claim that violence has no effect on check-ups. The interval goes up to nearly 6 points, and three of four other ways of asking find between 3 and 5 that can be told from zero.
- reading an open line of the graph as a cause.
- a ledger whose controls may be consequences of the treatment. The method can't see this by itself, and my own first version fell into it.

**When to stop trusting it.** There are three alarms. The controls explain more than half of the treatment, a single column gives it away, or the placebo outcome moves by more than 2.6 standard errors. My first version's controls set off the first two, and hardly any controls set off the third.

**The data** may not be passed on. The survey is by IIPS and ICF, and it is provided by The DHS Program.
