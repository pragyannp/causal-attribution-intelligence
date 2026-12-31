# Causal attribution intelligence

**A causal graph from Shapley values, and what it says about domestic violence and women's health in India**

*This project is about violence against women. If you or somebody you know needs help in India, the women's helpline is 181, the National Commission for Women answers day and night on 14490, and the emergency number is 112.*

Three in ten women in India who are or were married have been hurt by their husband. The same women have more infections and fewer check-ups during a pregnancy. Violence, however, does not stand alone in a life. It comes together with what a woman saw as a child, with the age at which she was married, with his drinking and with the means of the household, and each of these is connected with all the others. The interesting question becomes how these features arrange themselves, namely which of them lead to the violence, and what the violence itself leads to.

My answer is a **causal graph that is found with Shapley values and tested line by line**. Every feature takes its turn as the one that has to be explained, and all the others share out the explanation. The Shapley value then becomes a statistical test with a critical value of its own, and a line is drawn only if it survives in every coalition of the other features. The propositions and proofs are in [the paper](paper/causal_graph.pdf). The graph finally names what has to be held fixed for an effect, and a **causal ledger** shows what each of these circumstances does to it.

![The causal graph of a woman's life](reports/figures/causal_graph.png)

## The Causal Graph

Eighteen features describe the lives of 54,820 women who live with their husband, from her childhood home to her health today. For a feature $j$, let the worth of a coalition $S$ of the other features be the share of the variance of $X_j$ that they explain, and let every feature $i$ receive its average gain over all orders in which the others can enter,

```math
v_j(S)=1-\frac{\mathbb E\big[(X_j-\mathbb E[X_j\mid X_S])^2\big]}{\mathrm{Var}(X_j)},\qquad \varphi(i\to j)=\sum_{S\not\ni i,j}\frac{|S|!\,(p-2-|S|)!}{(p-1)!}\,\big(v_j(S\cup i)-v_j(S)\big)
```

All 262,144 coalitions are worked out exactly. Two questions are then put to the gains of each pair, namely how large their average is and how large the smallest of them is.

| | What it tells | In this survey |
|---|---|---|
| The average gain, which is the Shapley value | whether two features are connected at all, by a path of any kind | 121 of 153 pairs |
| The smallest gain over all coalitions | whether two features are neighbours in the graph | 65 lines |

Taken together, the two say more than either of them. Her schooling, for example, explains 0.40% of the variance of the violence, where 0.01% would already be more than chance. It is therefore connected with the violence. There is a coalition of the other features, however, in which nothing of this is left, so that no line leads from her schooling to the violence itself.

**What leads to the violence.** Four features of the time before point to it, namely the violence in her childhood home, his drinking, her age and her age at marriage.

| Direct cause | Shapley share of the variance | Effect on the share of women who are hurt | Returns in random halves of the villages |
|---|---|---|---|
| The violence in her childhood home | 5.5% (±0.5) | +25.5 (±1.2) points if there was any | 100 of 100 |
| His drinking | 4.7% (±0.4) | +9.1 (±0.4) points for each step from never to often drunk | 100 of 100 |
| Her age | 0.9% (±0.1) | +0.42 (±0.05) points for each year | 100 of 100 |
| Her age at marriage | 0.6% (±0.1) | −0.80 (±0.09) points for each year later | 20 of 100 |

**What the violence leads to.** One arrow leads from the violence into her health, and it ends at infections, a sore or a discharge. It has a strength of 9.2 standard errors in the weakest of all coalitions.

**What stays open.** The violence is also joined with his controlling behaviour, her view that beating is justified and her say in decisions. The survey asked about all of these on the same day, and I leave these lines without a direction.

## The Shapley Value as a Statistical Test

How large must a Shapley value be before it means something? A gain in explained variance is never negative, so that the value of a useless feature is a little above zero in every sample. The usual ratio of an estimate and its standard error breaks down at exactly this point. The paper derives the law of such a value. If feature $i$ is shuffled among the people,

```math
n\,\hat\varphi(i\to j)\ \xrightarrow{\ d\ }\ \sum_k\lambda_k\,\chi^2_k,\qquad \lambda_k\ \text{the eigenvalues of}\ W^{1/2}KW^{1/2},\quad K_{ST}=\frac{\mathbb E[r_S\,r_T]}{\mathrm{Var}(X_j)}
```

where $r_S$ is what the coalition $S$ leaves over of $X_j$ and $W$ holds the Shapley weights. The 95% point of this sum is the critical value, and no shuffling is needed to find it.

![The Shapley value and its critical value](reports/figures/shapley_test.png)

In 2,000 samples with a useless feature the test rejects in 5 of 100, as it should. The usual rule rejects in at most 1 of 2,000, which means that it is blind close to zero.

Behind this stands an equivalence, which is the first theorem of the paper. **The Shapley value of a feature is zero if and only if the feature adds nothing in any coalition.** One number therefore stands for a test of 65,536 statements at once.

## The Combinatorial Placebo Test

A relevant Shapley value is no evidence for a line. The rain is connected with the income of a farmer, although it reaches the income only through the harvest. For a line the pair has to stay related in **every** coalition $S$ of the others, and the weakest coalition decides,

```math
p_{ij}=\max_{S}\,p_{ij}(S)
```

where $p_{ij}(S)$ tests whether a gain is left in $S$, with errors that respect the villages. If a line is drawn whenever $p_{ij}$ passes Holm's correction over all pairs, then the chance of one or more false lines in the whole graph is at most 5 in 100. This needs neither a correction for the number of coalitions nor the usual assumption that the data is faithful to the graph. Each line that survives is examined once more with boosted trees on villages they have not seen, and the less certain of the two answers counts.

![Every coalition has to agree](reports/figures/every_coalition.png)

## The Direction of the Arrows

An earlier part of life can lead to a later one, and never the other way round. This order gives 54 of the 65 lines their direction. For the remaining 11 I tried to let the survey decide, with the colliders and the rules that Verma, Pearl and Meek have given us. Yet these can be examined on the pairs whose order is known, and there they point the right way in only 23 of 49 cases. A coin does as well. Lines between two features of the same marriage therefore keep no arrow, and the graph does not claim, for example, that a woman's view of beating brings the violence about.

## Evaluation on Known Graphs

![Known graphs](reports/figures/known_graphs.png)

| In 1,200 invented worlds with eight features | The Shapley graph | The PC algorithm at 5% |
|---|---|---|
| Graphs with a false line, where 5% are allowed | **0 to 3.5%** | 20.5 to 74.5% |
| True lines found, straight relations | 83 to 93% | 90 to 96% |
| True lines found, curved relations | **89 to 99.8%** | 73 to 78% |

The PC algorithm is used with its usual test for straight lines, which is a disadvantage in curved worlds. On a real network, the eleven proteins of Sachs and others (2005), the two hardly differ. The Shapley graph is right in 9 of its 10 lines and the PC algorithm in 8 of its 9, while twenty connections are known. For the women, 42 of the 65 lines come back in at least 90 of 100 random halves of the villages, and 10 in fewer than half. The first wave of the survey alone gives 57 lines, 54 of them the same, and the second 59, of which 58 are the same.

## From the Graph to the Effect

A graph also says what has to be held fixed. If the direct causes of the violence are held fixed and nothing that follows from it, all back doors are closed. The effect of the violence on infections is then

| Held fixed | More infections in 100 women |
|---|---|
| The place and the background only | 7.7 |
| The direct causes that the graph names | **6.2** |
| Everything that came earlier | 6.3 |
| His controlling behaviour as well, which belongs to the same marriage | 4.5 |

The effect itself is estimated for 60,705 women with **Double Machine Learning**, which takes away from the outcome $Y$ and from the violence $D$ what the circumstances $S$ predict, always for villages the model has not seen, and compares what is left,

```math
\tau_S=\frac{\mathbb E\big[(Y-\mathbb E[Y\mid X_S])\,(D-\mathbb E[D\mid X_S])\big]}{\mathbb E\big[(D-\mathbb E[D\mid X_S])^2\big]}
```

### The Causal Ledger

Between the raw difference and the effect lie eight groups of circumstances, and nobody can say in which order they should enter. A second Shapley value over all 256 estimates $\tau_S$ gives each of them one row, and the rows add up to the last digit.

![The causal ledger for check-ups, infections and height](reports/figures/ledger.png)

| | Before | After | What moved it |
|---|---|---|---|
| Fewer than 4 check-ups in the last pregnancy | +13.0 points | **+2.4** (±3.3) | the place 4.6, wealth 2.4, her schooling 1.5, age and marriage 1.2, the husband's work 1.2 |
| Infection, sore or discharge in the last year | +6.9 points | **+6.0** (±1.2) | hardly anything, namely her childhood home 0.7, his drinking 0.3 |
| Her height, which cannot be an effect of the violence | −0.78 cm | **−0.02** (±0.22) | wealth 0.21, the place 0.17, the husband's work 0.10, and all the others a little |

The same circumstances give two opposite answers. The gap in check-ups belongs to where and how she lives, and the gap in infections does not. The third row is the control of the whole. A method that still finds an effect on her height has overlooked something, and this one finds none.

The pushes of an effect have signs and can cancel, so that the equivalence of the graph does not hold here. A row of zero can hide a circumstance that is badly needed. Next to each row therefore stands a test over all 128 steps of this circumstance, and in every sample

```math
\max_S|Z_{i,S}|\ \ge\ \frac{|Z_{\varphi_i}|}{\kappa_i},\qquad \kappa_i=\frac{\sum_S w_S\,\hat\sigma_{i,S}}{\hat\sigma_{\varphi_i}}\ge1
```

so that a large Shapley value certifies that this test rejects somewhere. Among the women, the row of age and marriage says 0.01 cm for her height, which is nothing, and still one of its steps is 7 standard errors long.

### A known truth for the ledger

![Benchmarks](reports/figures/benchmarks.png)

- **On invented people** the 95% intervals hold the truth in 95 of 100 cases, for the effect and for every row (2,000 runs). A control whose pushes cancel is noticed by the test over all steps in 400 of 400 runs, the Shapley value alone in 6 of 100.
- **On real people** there is one well-known experiment. A job training programme of the 1970s chose its people by lot, and it raised their earnings by 1,794 dollars. Compared with ordinary earners instead, the trainees seem to lose 8,488. The ledger only sees the ordinary earners, and arrives at **+1,571** (±1,234).

## Results for Women's Health

The National Family Health Survey asked 72,320 women in private about violence, in all states and territories of India (NFHS-5, 2019 to 2021). 63,851 of them are or were married, and 29.1% of these have been hurt by their husband, physically or sexually. The official report says 29.3% for those from 18 on. Each woman is looked at on one day before the outcome could happen, so that the violence comes first.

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

**Infections, between 4 and 6 points.** Of 100 women who weren't hurt, 9 report an infection, a sore or a discharge in the last year. Of 100 who were, 16 do. Nearly all of the difference stays when the circumstances are the same. It is there in both waves of the survey (6.0 and 5.7), in towns and villages, with and without schooling. When only women are compared who spoke to the *same interviewer*, it's 4.2 (±1.2), and so I give a range.

**Check-ups and births outside a facility.** Most of these gaps go back to the circumstances. This does not make the violence harmless. It is a warning to whoever would promise full clinics in return for a programme against it, since such a programme deserves its budget for its own sake. Other ways of asking leave between 1.4 and 4.8 points of the gap in check-ups, and three of them can tell this rest from zero, namely without the survey's weights (3.3), with women hurt at any time (3.4), and with a doubly robust estimate (4.8). In each of these ways more than 60% of the gap goes back to the circumstances. In the states of the second wave it's only a little more than half, since 4.5 of 9.6 points stay (±3.4).

**Three outcomes stay open.** For an unwanted moment of the pregnancy the interval is simply too wide. Lost pregnancies and an unmet need for contraception are reported a little *less* by hurt women, half of this small gap stays, and it can't be told from nothing.

### Admissible and inadmissible controls

![The first version](reports/figures/first_version.png)

My first version controlled for how controlling he is, whether she is afraid, and whether she sought help. In the causal graph these stand in the same part of life as the violence or follow from it, and none of them may be held fixed. With each of them there is less left to compare. After the last one, a question that only hurt women were asked, 22% of the violence is left and the effect has changed its sign. That version found no effect on infections, and I withdraw it.

## Implications for Health Services

A woman who comes with such a complaint is a woman who has been hurt in 39 of 100 cases, against 25 of 100 among the others. If the effect is real, 60 of 1,000 hurt women have this complaint because of it (48 to 72). The World Health Organization recommends to ask when a complaint may come from violence, in private, by somebody trained, and only where help exists. These numbers say that infections belong on that list in India, too.

![Where to ask](reports/figures/asking.png)

**Six of ten women with such a complaint have not been hurt.** A complaint is therefore a reason for a kind question, and never for a mark in a file. This project gives no number to any woman, and it mustn't be made into one that does. The full recommendation, with a trial of the question itself, is in [the memorandum](reports/memo.md).

### Use in other fields

The method knows nothing about violence. Whoever holds a table with one row for each person or company can ask which features lead to which, and what has to be held fixed before one of them is called a cause. A bank may ask it about a credit limit, an insurer about a prevention course, a shop about a loyalty card. In an example with 9,915 American households, those whose employer offers a savings plan own 19,577 dollars more than others. The ledger leaves **8,846** (±2,582) to the plan and gives 7,137 of the rest to income alone. Whoever has to defend a model before an auditor receives each line that led to the number, with its error.

## The Modelling Process

| Step | What I decided | Where |
|---|---|---|
| Problem, metric and baseline | Which features lead to the violence, and what does it lead to? The metrics are false lines and percentage points, the baselines the PC algorithm and "no effect" | 1 |
| Data cleaning | Eleven decisions in [`reports/cleaning_log.csv`](reports/cleaning_log.csv). Codes such as 98 for "don't know" are no numbers, and a gap isn't a category | 2a |
| Exploratory data analysis | Violence in her own childhood home and his drinking go with the violence far more than poverty does | 2a |
| Splitting the data | Five folds of whole villages, 40 random halves, and two waves of states | 2b |
| Feature engineering | 18 features with columns that let them bend, and eight groups of circumstances with 261 columns for the ledger | 2b |
| Pipeline | `python -m causal_ledger all`, from the survey file to the evals | 2b |
| Finding the graph | The Shapley test, the test in every coalition, the order of a life | 3a |
| Identifying the effect | Controls from the graph, dated events, placebo outcomes, invented people and a real experiment | 3b |
| Model selection | Ridge regression, boosted trees and a random forest on nine outcomes | 4a |
| Cross-validation and hyperparameter tuning | Seven penalties, chosen on villages that weren't seen | 4a |
| Model calibration | The critical value of a useless feature, promised and seen shares of violence, and shuffled circumstances that must do nothing | 3a, 4a |
| Threshold calibration | From which effect on is it "the violence itself"? One point. Up to four and a half the verdict stays the same | 4a |
| Evaluation on unseen data | The second wave went to other states. Everything was estimated there again | 4a |
| Explaining the model | The Shapley shares on the arrows, the ledger, groups of women, and what a hidden cause would have to be | 3a, 4b |
| Deployment and monitoring | A web service for your own table, 23 evals, three alarms and the plan of a trial | 5 |

## Reliability

| | What I looked at | What came out |
|---|---|---|
| The graph | False lines on known graphs, 5% allowed | 0 to 3.5% |
| The Shapley test | Useless features called relevant, 5% intended | 4 to 6% |
| Known truth | 95% intervals on invented people | hold in 95% |
| A real experiment | Job training, 1,794 dollars | 1,571, a third of a standard error away |
| Placebo | Effect on her height | −0.02 cm (±0.22), passes |
| Placebo | Effect on a thyroid disorder that she reports | +0.2 points (±0.7), passes |
| **Placebo** | **Effect on asthma that she reports** | **+1.2 points (±0.6), doesn't pass** |
| Other states | First against second wave | 6.0 and 5.7 points |
| Another learner | Boosted trees | 5.8 points |
| A hidden cause | How strong it would have to be | seven times as strong as her childhood home |

**The asthma row matters.** I had chosen it as something that violence doesn't cause, and hurt women report it more often. An older study of Indian women found the same (Subramanian and others, 2007) and thinks of stress. It may also be that some women tell more of everything. In this case a part of the effect on infections is telling, too. Among women who spoke to the same interviewer the effect is smaller, and this is the reason why my answer is a range that begins at 4.

All limits of the [evals](reports/evals.csv) were written down after I knew the first results. They guard against a change that breaks something, and they're no proof that the first version was good.

## Novelty

As far as I know, the following is new.

1. **The law of a useless feature's Shapley value and its critical value in closed form**, where the usual inference degenerates.
2. **Relevance and adjacency as the average and the minimum of one lattice of gains**, worked out in all coalitions, with a bound on false lines that needs no faithfulness.
3. **Arrows that carry a Shapley share with a standard error**, so that a graph also says how much each cause explains.
4. **Joint inference for a ledger of Double Machine Learning estimates**, its link to a placebo test over all coalitions, and the same ledger on an outcome that cannot be affected.

Others have worked on parts of this before me. Ma and Tourani (2020) relate the gains to conditional independence, without a test. Russo and Toni (2025) use Shapley values of p values to find colliders. Renero, Maestre and Ochoa (2026) read causes from the Shapley values of a fitted model. Strobl and others (2019) and Bortolato and Roma (2026) take the weakest result over conditioning sets. Gelbach (2016), Yang and Su (2022) and Brockschmidt and others (2026) share out the effect of controls.

### Corrections to my first draft

The draft of spring 2026 had the idea of the graph, the shuffled placebo and the ledger. Its steps did not all hold. It set the critical value with a normal law, which breaks down at zero. It read every relevant Shapley value as a line. It claimed for a causal effect the equivalence that is only true for explained variance. And it took the 256 estimates for independent, which makes the error of a useless circumstance twenty times too large. The idea has survived, and these four steps have been replaced.

## Ideas from the literature

- **The Shapley value** (Shapley, 1953), first for sharing out a common gain, and for the importance of a predictor with an error by Williamson and Feng (2020).
- **Causal graphs** (Spirtes, Glymour and Scheines, 2000, Pearl, 2009), with the rules of Meek (1995) for the direction.
- **Intersection-union tests** (Berger, 1982), in which the weakest result decides and no correction is due.
- **Double Machine Learning** (Chernozhukov and others, 2018), built on Robinson (1988) and on the theorem of Frisch, Waugh and Lovell from 1933.
- **Negative controls** (Lipsitch, Tchetgen Tchetgen and Cohen, 2010), where an outcome that can't be affected examines the method.
- **Bad controls and hidden causes** (Cinelli and Hazlett, 2020, Chernozhukov and others, 2022), on what may be controlled for, and how strong the thing nobody asked about would have to be.

## The Notebooks

| Notebook | What happens |
|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | Two answers, two budgets, and what a mistake costs |
| [2a Explore the data](notebooks/2a_explore_the_data.ipynb) | Cleaning, and who is hurt |
| [2b Write the structure](notebooks/2b_write_the_structure.ipynb) | Folds, features, and the model in equations |
| [3a Find the causal graph](notebooks/3a_find_the_causal_graph.ipynb) | The Shapley value as a test, every coalition, known graphs, and the graph of a woman's life |
| [3b Identify the effect](notebooks/3b_identify_the_effect.ipynb) | Controls from the graph, placebos, and truths that are known |
| [4a Train, tune and examine](notebooks/4a_train_tune_and_examine.ipynb) | Learners, calibration, the threshold, and other states |
| [4b Explain the model](notebooks/4b_explain_the_model.ipynb) | The ledger row by row, and a hidden cause |
| [5 Decide and monitor](notebooks/5_decide_and_watch.ipynb) | Verdicts, a trial, alarms and evals |

## How it is built

![How it is built](reports/figures/0_how_it_is_built.png)

The centre is one file, [`src/causal_ledger/shapley_graph.py`](src/causal_ledger/shapley_graph.py). It halves the covariance of the features one by one, so that all 262,144 coalitions of 18 features take a few seconds. The ledger is in [`src/causal_ledger/ledger.py`](src/causal_ledger/ledger.py), where all 256 regressions come from one table of cross products for each fold.

## Run it

```bash
pip install -r requirements.txt && pip install -e . --no-deps
pytest                                 # 45 tests on invented people
python -m causal_ledger known_graphs   # the graph on invented worlds, needs no data
python -m causal_ledger all            # everything, with the files named in data/README.md
python -m causal_ledger serve          # a web service, your own table in, its causal graph or its ledger out
```

Your own causal graph, in Python.

```python
from causal_ledger import shapley_graph as sg

f = sg.prepare(table)                          # a table with one row for each person and one column for each feature
g = sg.lattice(f)                              # every coalition
sg.shapley(g)                                  # how much each feature explains of each other one
found = sg.discover(f, g, tier=[0, 0, 1, 2])   # the lines and arrows, with the order of the features if you know it
found.lines, found.arrows
```

## What is Still Concealed

- **What the survey didn't ask.** The graph assumes that no hidden feature moves two of the others. An unfaithful husband can bring both the infection and the violence, and the survey hardly asks about it. To explain the whole effect it would have to be seven times as strong as her childhood home, which I can't rule out.
- **The direction inside a marriage.** Violence, control, her say in decisions and her view of beating belong together, and one survey on one day cannot say which came first.
- **Lines that one coalition hides.** The weakest coalition decides, so that a true line can be lost. A missing line is no proof that nothing is there.
- **What women didn't tell.** Many never told anybody before, and some won't have told the interviewer either. If hurt women count as not hurt, the true effect is rather larger than mine.
- **The words "infection, sore or discharge".** It's what she reports and no diagnosis. A part of it isn't an infection.
- **Violence that isn't physical or sexual.** Humiliation and control hurt as well. In the ledger they are neither counted nor controlled for.
- **Women who weren't asked.** The questions were put to one woman in a household, and only when she was alone. Those who never are alone are missing.
- **Whether asking helps.** Nobody can read this from a survey. It needs a trial, with safety first.

## Credits

This began as a course project of five students at the Indian Institute of Technology Roorkee in spring 2026. The idea of the graph and the ledger, the propositions and proofs, and this version with its code are my own.

The women of the National Family Health Survey answered questions that nobody should have to answer. The survey was carried out by the International Institute for Population Sciences (IIPS), Mumbai, for the Ministry of Health and Family Welfare, with ICF, and the data comes from The DHS Program. It may not be passed on, so there is only a description here. The proteins, the experiment and the savings data are public ([`data/README.md`](data/README.md)).

**References**

- R. Berger (1982). Multiparameter hypothesis testing and acceptance sampling. Technometrics.
- E. Bortolato, E. Roma (2026). Copula e-values for conditional independence, with error control on the causal skeleton. arXiv 2612.10837.
- M. Brockschmidt, S. Thies, M. Schröder, D. Frauen, V. Melnychuk, M. Muschalik, E. Hüllermeier, S. Feuerriegel (2026). ConfoundingSHAP: Quantifying confounding strength in causal inference. arXiv 2605.10533.
- V. Chernozhukov, D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey, J. Robins (2018). Double/debiased machine learning for treatment and structural parameters. Econometrics Journal.
- V. Chernozhukov, C. Cinelli, W. Newey, A. Sharma, V. Syrgkanis (2022). Long story short: Omitted variable bias in causal machine learning. NBER 30302.
- C. Cinelli, C. Hazlett (2020). Making sense of sensitivity. Journal of the Royal Statistical Society B.
- J. Gelbach (2016). When do covariates matter? And which ones, and how much? Journal of Labor Economics.
- A. Gnasso (2026). Semiparametric inference for conditional Shapley feature importance. arXiv 2609.10313.
- R. LaLonde (1986). Evaluating the econometric evaluations of training programs with experimental data. American Economic Review.
- M. Lipsitch, E. Tchetgen Tchetgen, T. Cohen (2010). Negative controls. Epidemiology.
- S. Ma, R. Tourani (2020). Predictive and causal implications of using Shapley value for model interpretation. arXiv 2008.05052.
- C. Meek (1995). Causal inference and causal explanation with background knowledge. UAI.
- J. Pearl (2009). Causality. Cambridge University Press.
- J. Renero, R. Maestre, I. Ochoa (2026). ReX: Causal discovery based on machine learning and explainability techniques. Pattern Recognition. arXiv 2501.12706.
- P. Robinson (1988). Root-N-consistent semiparametric regression. Econometrica.
- F. Russo, F. Toni (2025). Shapley-PC: Constraint-based causal structure learning with a Shapley inspired framework. CLeaR, PMLR 275.
- K. Sachs, O. Perez, D. Pe'er, D. Lauffenburger, G. Nolan (2005). Causal protein-signaling networks derived from multiparameter single-cell data. Science.
- L. Shapley (1953). A value for n-person games. Contributions to the Theory of Games II.
- P. Spirtes, C. Glymour, R. Scheines (2000). Causation, Prediction, and Search. MIT Press.
- E. Strobl, P. Spirtes, S. Visweswaran (2019). Estimating and controlling the false discovery rate of the PC algorithm using edge-specific p-values. ACM Transactions on Intelligent Systems and Technology.
- S. V. Subramanian and others (2007). Domestic violence is associated with adult and childhood asthma prevalence in India. International Journal of Epidemiology.
- B. Williamson, J. Feng (2020). Efficient nonparametric statistical inference on population feature importance using Shapley values. ICML.
- World Health Organization (2013). Responding to intimate partner violence and sexual violence against women, clinical and policy guidelines.
- J. Yang, W. Su (2022). Confounder analysis in measuring representation in product funnels. arXiv 2206.02962.

Edits assisted by AI.
