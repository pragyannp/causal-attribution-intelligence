"""python -m causal_ledger <step>, or all of them one after the other with: python -m causal_ledger all"""

from __future__ import annotations

import sys
import time

from . import jobs, plots, survey

STEPS = {
    "simulations": jobs.run_simulations,  # invented people, needs no data
    "benchmarks": jobs.run_benchmarks,  # job training and savings, public data
    "survey": survey.build,  # reads and cleans NFHS-5
    "explore": jobs.run_explore,
    "graph": jobs.run_graph,
    "tries": jobs.run_tries,
    "ledger": jobs.run_ledger,  # the centre, for all outcomes and placebos
    "placebo": jobs.run_placebo,
    "first_version": jobs.run_first_version,
    "for_whom": jobs.run_for_whom,
    "waves": jobs.run_waves,
    "decide": jobs.run_decide,
    "figures": plots.draw_all,
    "evals": jobs.run_evals,
}
ALONE = {"trees": jobs.run_trees}  # the whole ledger with boosted trees, about an hour


def main() -> None:
    wanted = sys.argv[1:]
    if wanted[:1] == ["serve"]:
        import uvicorn

        uvicorn.run("causal_ledger.api:app", host=wanted[wanted.index("--host") + 1] if "--host" in wanted else "127.0.0.1", port=8000)
        return
    if wanted == ["all"]:
        wanted = list(STEPS)
    unknown = [w for w in wanted if w not in STEPS | ALONE]
    if unknown or not wanted:
        raise SystemExit(f"Say which steps: all, serve, {', '.join(STEPS | ALONE)}")
    for name in wanted:
        begin = time.time()
        (STEPS | ALONE)[name]()
        print(f"{name}: done in {time.time() - begin:.0f} seconds", flush=True)


if __name__ == "__main__":
    main()
