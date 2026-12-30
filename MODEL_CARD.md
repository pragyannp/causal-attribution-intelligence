# Model card

**What it does.** For an outcome, a treatment and a few groups of circumstances, the causal ledger says how large the effect is once the circumstances are taken into account, and how far each circumstance has moved it on the way. Each number comes with its error. In this repository the treatment is violence by a husband, and the outcomes are eight things about a woman's health.

**What it is.** 256 Double Machine Learning estimates, one for every combination of eight circumstances, and the Shapley value over them. The learner is a ridge regression on 261 columns, fitted on five folds of whole villages. Penalty 0.3, chosen on villages it hadn't seen. All settings are in `src/causal_ledger/settings.py`.

**What it learnt from.**

- The National Family Health Survey of India, 2019 to 2021 (NFHS-5): 63,851 women who are or were married and who were asked about violence in private, in 9,097 villages and town blocks. For infections 60,705 of them can be dated.
- To test the method: invented people, a job training experiment of the 1970s, and 9,915 American households with and without a savings plan.

**What it may never do**

- say anything about a single woman. It has no such output, the web service doesn't contain the survey, and no answer of any woman is in this repository.
- decide who is asked and who isn't. Six of ten women with a complaint of this kind haven't been hurt, and many who were hurt have no complaint.
- be used to doubt a woman. "The circumstances" is a sentence about averages of thousands.

**How well it does**

| | The ledger | To compare |
|---|---|---|
| Intervals on invented people | hold the truth in **95%** of 2,000 runs | 95% promised |
| Job training, without its control group | **+1,571 dollars** (±1,234) | the experiment says +1,794, the raw comparison −8,488 |
| Effect of the violence on her height, which can't exist | **−0.02 cm** (±0.22) | −0.78 cm before the ledger |
| Infections, first against second wave of states | **6.0 and 5.7 points** | |
| Infections with boosted trees in place of the ridge regression | **5.8 points** | 6.0 |

**What is an effect and what is an association.** Nobody was given violence by lot, so everything rests on two things: that the violence came first (the survey asks when it began), and that the eight circumstances contain what drives both. The first is checked for each woman. The second can't be proven. A hidden cause would have to be seven times as strong as her childhood home to explain the effect on infections.

**What doesn't pass.** Asthma was meant as a placebo, and hurt women report it more often: +1.2 points (±0.6). It may be stress, as an older Indian study supposes, or some women may tell more of everything. Therefore the answer for infections is a range, 4 to 6 points, whose lower end compares only women who spoke to the same interviewer.

**What is assumed, since the data doesn't say it.** That his drinking was there before the violence, since nobody asked when it began. That a woman who can't say in which year the violence began resembles the others (744 are left out). That an effect below one point doesn't carry a programme of its own.

**Where it's weak.** For outcomes of the last pregnancy only 3,766 of 19,896 women had been hurt before the conception, and the intervals are wide. "Not wanted at that time" stays open for this reason. In small states nothing can be said at all.

**Don't use it for**

- other countries or years without running all tests again.
- violence that isn't physical or sexual. It's neither counted nor controlled for here.
- a claim that violence has no effect on check-ups. The interval goes up to nearly 6 points, and three of four other ways of asking find between 3 and 5 that can be told from zero.
- a ledger whose controls may be consequences of the treatment. The method can't see this by itself, and my own first version fell into it.

**When to stop trusting it.** When one of three alarms rings: the controls know the treatment too well (more than half of it), a single column gives it away, or the placebo outcome moves by more than 2.6 standard errors. With my first version's controls the first two ring, with hardly any controls the third.

**The data** may not be passed on. Survey: IIPS and ICF, provided by The DHS Program.
