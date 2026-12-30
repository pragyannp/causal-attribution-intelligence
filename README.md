# Causal attribution intelligence

**How much of the harm is the violence itself?**

*This project is about violence against women. If you or somebody you know needs help in India: the women's helpline is 181, the National Commission for Women answers day and night on 14490, and the emergency number is 112.*

Three in ten women in India who are or were married have been hurt by their husband. The same women have more infections, more pregnancies they didn't want at that time, and fewer check-ups during a pregnancy. Is this the violence? Or is it the poverty, the distance to a clinic and the early marriage that so often come with it? For a woman the difference may not matter. For everybody who has to help her with a limited budget it does, since the two answers ask for different help.

My answer is a **causal ledger**: every circumstance of a life gets its own row and says how far it moves the estimated effect, up or down, and how surely. It's made of **Double Machine Learning** for the effect and the **Shapley value** for the rows, and I have written down the proofs that hold it together. Then I ask 60,705 women's answers.

![The causal ledger for check-ups, infections and height](reports/figures/centre.png)

*There are two ways through this page. The method alone, with its theorems and tests, is in [part one](#part-one-the-method). What it says about women's health, and what a health service could do with it, is in [part two](#part-two-the-women).*

## What the centre adds

An ordinary analysis shows two numbers, before and after controlling. The ledger shows the way between them. Here are three outcomes with the same eight circumstances:

| | Before | After | What moved it |
|---|---|---|---|
| Fewer than 4 check-ups in the last pregnancy | +13.0 points | **+2.4** (±3.3) | the place 4.6, wealth 2.4, her schooling 1.5, age and marriage 1.2, the husband's work 1.2 |
| Infection, sore or discharge in the last year | +6.9 points | **+6.0** (±1.2) | hardly anything: her childhood home 0.7, his drinking 0.3 |
| Her height, which no husband can change | −0.78 cm | **−0.02** (±0.22) | wealth 0.21, the place 0.17, the husband's work 0.10, and all the others a little |

- **The same eight circumstances, two opposite answers.** The gap in check-ups belongs to where and how she lives. The gap in infections doesn't.
- **The third row is the control of the whole.** Women who were hurt are smaller, and of course the violence didn't do that. A method that still finds an effect on height has overlooked something. This one finds none.
- **And my first version was wrong.** It found no effect on infections. One of its "controls" was a question that is only put to women who have been hurt, so the violence was compared with itself. [More on this below](#what-may-not-be-a-control). The old result is withdrawn.

## The model in equations

For every group $S$ of circumstances, take away from the outcome $Y$ and from the violence $D$ what these circumstances predict (with machine learning, always on villages the model hasn't seen), and compare the rests:

```math
\tau_S=\frac{\mathbb E\big[(Y-\mathbb E[Y\mid X_S])\,(D-\mathbb E[D\mid X_S])\big]}{\mathbb E\big[(D-\mathbb E[D\mid X_S])^2\big]}
```

With eight circumstances there are 256 such numbers. Nobody can say in which order the circumstances should come in, so each gets the average of what it changes over all orders. This is the value that Lloyd Shapley proposed in 1953 for sharing out a common gain:

```math
\varphi_i=\sum_{S\not\ni i}\frac{|S|!\,(p-|S|-1)!}{p!}\,\big(\tau_{S\cup i}-\tau_S\big),\qquad\qquad \tau_N-\tau_\varnothing=\sum_i\varphi_i
```

The second equation is why it deserves to be called a ledger. It adds up to the last digit.

## Part one: the method

### What is proven

The full proofs are in [the paper](paper/causal_ledger.pdf) (4 pages, a working paper that nobody has reviewed yet).

1. **All 256 estimates belong together.** They come from the same women, so their errors are related, and the error of a row has to be taken from the joint influence functions $\psi_S$:

```math
\mathrm{Var}(\hat\varphi_i)=\frac1n\,\mathbb E\Big[\Big(\sum_S a_{iS}\,\psi_S\Big)^2\Big]
```

2. **What a row of zero means, and what it doesn't.** If a circumstance never moves the estimate, its row is zero. The converse is false: its pushes may cancel. So next to each row stands a second test, over all 128 steps of this circumstance at once (a combinatorial placebo test), and the *agreement*, which is one when all steps point in the same direction.
3. **When the row alone is enough.** In every sample, and without any assumption about its size,

```math
\max_S|Z_{i,S}|\ \ge\ \frac{|Z_{\varphi_i}|}{\kappa_i},\qquad \kappa_i=\frac{\sum_S w_S\,\hat\sigma_{i,S}}{\hat\sigma_{\varphi_i}}\ge1,
```

so a large Shapley value certifies that the placebo test rejects somewhere.

4. **What a ledger can't show.** That nothing moves the estimate any more doesn't mean that enough was controlled for. For this one needs an outcome which the treatment can't change, and the order of events.

### What is new here

Others have shared out the effect of controls before me: Gelbach (2016) with the omitted-variable formula, Yang and Su (2022) with Shapley values, and Brockschmidt and others (May 2026, two months after my first draft) with Shapley values of the confounding bias from a foundation model. As far as I know, three things are new: the inference for Shapley values of Double ML estimates from their joint influence functions, the link between the Shapley value and a placebo test over all coalitions (points 2 and 3), and running the same ledger on an outcome that can't be affected, which shows *which* circumstances close a gap that can't be causal.

### What was wrong in my first draft

I'd rather say it myself. The draft of March 2026 took the 256 estimates for independent. They aren't, and for a useless circumstance this makes the error twenty times too large. It claimed that the Shapley test and the placebo test are equivalent, by an identity that doesn't exist. And it took "nothing moves the estimate any more" for a proof that the controls were adequate. The idea has survived, and three of its steps have been replaced.

### Does it find a truth that is known?

![Simulations](reports/figures/simulation.png)

- **On invented people** the 95% intervals hold the truth in 95 of 100 cases, for the effect and for every row (2,000 runs).
- **A control whose pushes cancel** has a Shapley value of zero. The test over all steps notices it in 400 of 400 runs, the Shapley value alone in 6 of 100. It happens with real women too: for height, the row of age and marriage says 0.01 cm, which is nothing, and still one of its steps is 7 standard errors long.
- **On real people** there is one famous experiment. A job training programme of the 1970s chose its people by lot, and it raised their earnings by 1,794 dollars. Compared with ordinary earners instead, the trainees seem to *lose* 8,488. The ledger gets the ordinary earners only, and arrives at **+1,571** (±1,234).

![Benchmarks](reports/figures/benchmarks.png)

## Part two: the women

The National Family Health Survey asked 72,320 women in private about violence, in all states and territories of India (NFHS-5, 2019 to 2021). 63,851 of them are or were married. 29.1% of these have been hurt by their husband, physically or sexually. The official report says 29.3% for those from 18 on.

### Cause before effect

Each woman is looked at on one day before the outcome could happen: a year before the interview for infections, the conception for everything about the last pregnancy. Who had been hurt by then counts as exposed. If the violence began in that very year, nobody can tell what came first, and she is left out.

### The answers

![Before and after, for eight outcomes](reports/figures/outcomes.png)

| Outcome | Before | After | Verdict |
|---|---|---|---|
| Infection, sore or discharge in the last year | +6.9 | **+6.0** (±1.2) | **the violence itself** |
| Last pregnancy not wanted at that time | +5.9 | +3.4 (±3.7) | open |
| Fewer than 4 check-ups in the last pregnancy | +13.0 | +2.4 (±3.3) | the circumstances |
| Last birth outside a health facility | +6.4 | −0.0 (±2.1) | the circumstances |
| Unmet need for contraception | −1.9 | −0.9 (±0.9) | open |
| Miscarriage or stillbirth in five years | −0.8 | −0.4 (±0.4) | open |
| Last child small at birth | +1.3 | −0.3 (±2.3) | no clear gap |
| Moderate or severe anaemia | +1.0 | −0.1 (±1.7) | no clear gap |

*Percentage points, with the 95% interval. "The violence itself" needs an interval that lies beyond one point as a whole, also after counting that eight questions were asked.*

**Infections: between 4 and 6 points.** Of 100 women who weren't hurt, 9 report an infection, a sore or a discharge in the last year. Of 100 who were, 16 do. Nearly all of the difference stays when the circumstances are in the books. It is there in both waves of the survey (6.0 and 5.7), in towns and villages, with and without schooling. When only women are compared who spoke to the *same interviewer*, it's 4.2 (±1.2). So I give a range.

**Three stay open.** For an unwanted moment of the pregnancy the interval is simply too wide. Lost pregnancies and an unmet need for contraception are reported a little *less* by hurt women, half of this small gap stays, and it can't be told from nothing. I read nothing into it.

**Check-ups and birth outside a facility: her circumstances.** This isn't good news about violence. It's a warning to whoever would promise full clinics in return for a programme against it. Such a programme deserves its budget for its own sake. And I don't say none. Other ways of asking leave between 1.4 and 4.8 points of the gap in check-ups, and three of them can tell this rest from zero: without the survey's weights (3.3), with women hurt at any time (3.4), and with a doubly robust estimate (4.8). In each of these ways more than 60% of the gap goes back to the circumstances. In the states of the second wave it's only a little more than half: 4.5 of 9.6 points stay (±3.4). So "for the most part" is as far as I go.

### What may not be a control

![The first version](reports/figures/first_version.png)

How controlling he is, whether she's afraid, whether she sought help: my first version controlled for all of it. These are parts and consequences of the violence. With each of them there's less left to compare, and after the last one, a question that only hurt women were asked, 22% of the violence is left and the effect has changed its sign.

### What it means for a health service

A woman who comes with such a complaint is a woman who has been hurt in 39 of 100 cases, against 25 of 100 among the others. If the effect is real, 60 of 1,000 hurt women have this complaint because of it (48 to 72). The World Health Organization recommends to ask when a complaint may come from violence, in private, by somebody trained, and only where help exists. These numbers say that infections belong on that list in India, too.

![Where to ask](reports/figures/asking.png)

**Six of ten women with such a complaint have not been hurt.** So a complaint is a reason for a kind question and never for a mark in a file. This project gives no number to any woman, and it mustn't be made into one that does.

The full recommendation, with a test of the question itself, is in [the memo](reports/memo.md).

### Where else such a ledger helps

"How much of this difference is the thing itself, and how much is who got it?" isn't only asked in health. Households whose employer offers a savings plan own 19,577 dollars more than others. The ledger leaves **8,846** (±2,582) to the plan and gives 7,137 of the rest to income alone. A bank can ask the same about a credit limit, an insurer about a prevention course, a shop about a loyalty card. And whoever has to defend a model before an auditor gets each line that led to the number, with its error.

## The modelling process

| Step | What I decided | Where |
|---|---|---|
| Problem, metric and baseline | Is it the violence or the circumstances? The metric is a difference in percentage points, the baseline is "no effect" | 1 |
| Data cleaning | Eleven decisions in [`reports/cleaning_log.csv`](reports/cleaning_log.csv). Codes such as 98 for "don't know" are no numbers, and a gap isn't a category | 2a |
| Exploratory data analysis | Violence in her own childhood home and his drinking go with the violence far more than poverty does | 2a |
| Splitting the data | Five folds of whole villages, and two waves of states | 2b |
| Feature engineering | Eight circumstances, all settled before the violence, 261 columns. Each taken out once | 2b |
| Pipeline | `python -m causal_ledger all`, from the survey file to the evals | 2b |
| Identifying the effect | Time order, a causal graph, placebo outcomes, invented people and a real experiment | 3 |
| Model selection | Ridge regression, boosted trees and a random forest on nine outcomes | 4a |
| Cross-validation and hyperparameter tuning | Seven penalties, chosen on villages that weren't seen | 4a |
| Model calibration | Promised and seen shares of violence in ten groups, and shuffled circumstances that must do nothing | 4a |
| Threshold calibration | From which effect on is it "the violence itself"? One point. Up to four and a half the verdict stays the same | 4a |
| Evaluation on unseen data | The second wave went to other states. Everything was estimated there again | 4a |
| Explaining the model | The ledger itself, agreement, groups of women, and what a hidden cause would have to be | 4b |
| Deployment and monitoring | A web service for your own table, 14 evals, three alarms and the plan of a trial | 5 |

## How far one can trust it

| | What I looked at | What came out |
|---|---|---|
| Known truth | 95% intervals on invented people | hold in 95% |
| A real experiment | Job training, 1,794 dollars | 1,571, a third of a standard error away |
| Placebo | Effect on her height | −0.02 cm (±0.22), passes |
| Placebo | Effect on a thyroid disorder that she reports | +0.2 points (±0.7), passes |
| **Placebo** | **Effect on asthma that she reports** | **+1.2 points (±0.6), doesn't pass** |
| Other states | First against second wave | 6.0 and 5.7 points |
| Another learner | Boosted trees | 5.8 points |
| A hidden cause | How strong it would have to be | seven times as strong as her childhood home |

**The asthma row matters.** I had chosen it as something that violence doesn't cause, and hurt women report it more often. An older study of Indian women found the same (Subramanian and others, 2007) and thinks of stress. It may also be that some women tell more of everything. If it's the telling, a part of the effect on infections is telling, too. Inside the same interviewer it's smaller, and that's the reason why my answer is a range that begins at 4.

All limits of the [evals](reports/evals.csv) were written down after I knew the first results. They guard against a change that breaks something, and they're no proof that the first version was good.

## Ideas from the literature

- **Double Machine Learning** (Chernozhukov and others, 2018), built on Robinson (1988) and on the theorem of Frisch, Waugh and Lovell from 1933: two forecasts, and what they leave over.
- **Shapley values with an error** (Williamson and Feng, 2020), there for the importance of a forecast, here for the change of an effect.
- **Negative controls** (Lipsitch, Tchetgen Tchetgen and Cohen, 2010): an outcome that can't be affected tells on the method.
- **Bad controls and hidden causes** (Cinelli and Hazlett, 2020; Chernozhukov and others, 2022): what may be controlled for, and how strong the thing nobody asked about would have to be.
- **The PC algorithm** (Spirtes, Glymour and Scheines, 2000) for the arrows, with the order of a life as background knowledge.

## The notebooks

| Notebook | What happens |
|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | Two answers, two budgets, and what a mistake costs |
| [2a Explore the data](notebooks/2a_explore_the_data.ipynb) | Cleaning, and who is hurt |
| [2b Write the structure](notebooks/2b_write_the_structure.ipynb) | Folds, eight circumstances, and the model in equations |
| [3 Identify the effect](notebooks/3_identify_the_effect.ipynb) | Time, the graph, placebos, and truths that are known |
| [4a Train, tune and examine](notebooks/4a_train_tune_and_examine.ipynb) | Learners, calibration, the threshold, and other states |
| [4b Explain the model](notebooks/4b_explain_the_model.ipynb) | The ledger row by row, and a hidden cause |
| [5 Decide and watch](notebooks/5_decide_and_watch.ipynb) | Verdicts, a trial, alarms and evals |

## How it is built

![How it is built](reports/figures/0_how_it_is_built.png)

The centre is one file, [`src/causal_ledger/ledger.py`](src/causal_ledger/ledger.py). All 256 regressions come from one table of cross products for each fold, so the whole ledger of an outcome takes about nine seconds for 60,000 women. That's what makes thousands of shuffled ones possible.

## Run it

```bash
pip install -r requirements.txt && pip install -e . --no-deps
pytest                                 # 30 tests on invented women
python -m causal_ledger simulations    # the method on invented people, needs no data
python -m causal_ledger all            # everything, with the files named in data/README.md
python -m causal_ledger serve          # a web service: your own table in, its ledger out
```

Your own question, in Python:

```python
from causal_ledger import ledger

circumstances = {"income": income, "age": age, "habits": habits}      # tables with one row for each person
book = ledger.build(circumstances, treatment, {"savings": savings})["savings"]
book.effect, book.shapley(), book.placebo_test(0)                     # each with its error, and every step of income
```

## What is still concealed

- **What the survey didn't ask.** An unfaithful husband can bring both the infection and the violence. The survey hardly asks about it. To explain the whole effect it would have to be seven times as strong as her childhood home, which I can't rule out.
- **What women didn't tell.** Many never told anybody before, and some won't have told the interviewer either. If hurt women count as not hurt, the true effect is rather larger than mine.
- **The words "infection, sore or discharge".** It's what she reports and no diagnosis. A part of it isn't an infection.
- **Violence that isn't physical or sexual.** Humiliation and control hurt as well. Here they are neither counted nor controlled for.
- **Women who weren't asked.** The questions were put to one woman in a household, and only when she was alone. Those who never are alone are missing.
- **Whether asking helps.** Nobody can read this from a survey. It needs a trial, with safety first.
- **His side.** Almost everything here is what happens to her. The cause sits next to her, and he has a row in this ledger for his drinking and his work only.

## Credits

This began as a course project of five students at the Indian Institute of Technology Roorkee in spring 2026. The idea of the ledger, the propositions and proofs, and this version with its code are my own.

The women of the National Family Health Survey answered questions that nobody should have to answer. The survey was carried out by the International Institute for Population Sciences (IIPS), Mumbai, for the Ministry of Health and Family Welfare, with ICF, and the data comes from The DHS Program. It may not be passed on, so there is only a description here. The experiment and the savings data are public ([`data/README.md`](data/README.md)).

**References**

- M. Brockschmidt, S. Thies, M. Schröder, D. Frauen, V. Melnychuk, M. Muschalik, E. Hüllermeier, S. Feuerriegel (2026). ConfoundingSHAP: Quantifying confounding strength in causal inference. arXiv:2605.10533.
- V. Chernozhukov, D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey, J. Robins (2018). Double/debiased machine learning for treatment and structural parameters. Econometrics Journal.
- V. Chernozhukov, C. Cinelli, W. Newey, A. Sharma, V. Syrgkanis (2022). Long story short: Omitted variable bias in causal machine learning. NBER 30302.
- C. Cinelli, C. Hazlett (2020). Making sense of sensitivity. Journal of the Royal Statistical Society B.
- J. Gelbach (2016). When do covariates matter? And which ones, and how much? Journal of Labor Economics.
- R. LaLonde (1986). Evaluating the econometric evaluations of training programs with experimental data. American Economic Review.
- M. Lipsitch, E. Tchetgen Tchetgen, T. Cohen (2010). Negative controls. Epidemiology.
- P. Robinson (1988). Root-N-consistent semiparametric regression. Econometrica.
- L. Shapley (1953). A value for n-person games. Contributions to the Theory of Games II.
- P. Spirtes, C. Glymour, R. Scheines (2000). Causation, Prediction, and Search. MIT Press.
- S. V. Subramanian and others (2007). Domestic violence is associated with adult and childhood asthma prevalence in India. International Journal of Epidemiology.
- B. Williamson, J. Feng (2020). Efficient nonparametric statistical inference on population feature importance using Shapley values. ICML.
- World Health Organization (2013). Responding to intimate partner violence and sexual violence against women: clinical and policy guidelines.
- J. Yang, W. Su (2022). Confounder analysis in measuring representation in product funnels. arXiv:2206.02962.

Edits assisted by AI.
