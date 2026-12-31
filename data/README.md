# Where the data comes from

No answer of any woman is in this repository, only totals and results. To run everything again, get the files and put them into `data/raw/`, or leave them where they are and name the folder in `LEDGER_DATA` (the public files) and the survey file in `LEDGER_SURVEY`.

| What | Where | File | Licence |
|---|---|---|---|
| **NFHS-5**, the National Family Health Survey of India, 2019 to 2021, with 724,115 women, of whom 72,320 answered the questions about violence in private | [The DHS Program](https://dhsprogram.com/data/), dataset *India, Standard DHS, 2019-21*, individual recode in Stata's format | `IAIR7EFL.DTA` | Free for registered research. The records may not be passed on, so please ask there |
| **Proteins in cells of the immune system**, 7,466 cells and eleven proteins, with the graph that biologists agree on | [Example causal datasets](https://github.com/cmu-phil/example-causal-datasets) of the CMU philosophy department, folder `real/sachs` | `sachs.2005.logxplus10.jittered.eperimental.continuous.txt` (the spelling is theirs) and `sachs.2005.ground.truth.graph.txt` | Public, CC0 |
| **National Supported Work**, a job training experiment of the 1970s, and people of the Current Population Survey to compare with | [Rajeev Dehejia's page at NBER](https://users.nber.org/~rdehejia/nswdata.html), three text files | `nswre74_treated.txt`, `nswre74_control.txt`, `cps_controls.txt` | Public, with citation |
| **SIPP 1991**, 9,915 households, their savings, and whether the employer offers a 401(k) plan | [Data of the Double ML paper](https://github.com/VC2015/DMLonGitHub) | `sipp1991.dta` | Public, with citation |

- International Institute for Population Sciences (IIPS) and ICF (2021). *National Family Health Survey (NFHS-5), 2019-21: India.* Mumbai, IIPS.
- K. Sachs, O. Perez, D. Pe'er, D. Lauffenburger, G. Nolan (2005). *Causal protein-signaling networks derived from multiparameter single-cell data.* Science.
- R. LaLonde (1986). *Evaluating the econometric evaluations of training programs with experimental data.* American Economic Review.
- R. Dehejia and S. Wahba (1999). *Causal effects in nonexperimental studies.* Journal of the American Statistical Association.
- V. Chernozhukov and C. Hansen (2004). *The effects of 401(k) participation on the wealth distribution.* Review of Economics and Statistics.

**How the women were asked.** One woman in a household was chosen by lot and asked alone, and the questions weren't put when she couldn't be alone. She was free not to answer. Whoever works with these answers owes them the same care, so that

- answers of single women stay in `artifacts/`, which git ignores,
- the smallest group that is shown anywhere has more than 700 women,
- nothing in this project gives a number to a single woman, and the web service doesn't know the survey.

**Not in the data, and decided by me** (all of it can be changed in `src/causal_ledger/settings.py`, `survey.py` and `life_graph.py`)

- *The order of a life.* Childhood and age come first, then schooling, the wedding, the household, the marriage, and her health at the end. An arrow of the graph can only follow this order.
- *Which circumstances count as settled before the violence.* There are eight groups of them. His drinking is the most debatable one, since nobody asked when it began.
- *The day on which each woman is looked at*, so that the violence comes before the outcome.
- *One percentage point* as the smallest effect that carries a programme of its own.
