# Battery dispatch under peak-charge risk

How much would a building pay to limit expensive days? Giving equal weight to the mean bill and its worst decile raised the average by €0.30 per day and cut the mean of the highest 10% of bills by €0.92 on 3,000 unseen simulated days.

![Stored energy under two schedules and the cost–risk trade-off as morning demand shocks become more frequent.](results/figure.svg)

*Stored energy under two schedules and the cost–risk trade-off as morning demand shocks become more frequent.*

## Scenario optimization  ·  100 training days

A single schedule commits an 8 kWh battery for 24 hours before the load is known. The model limits charge and discharge to 3 kW, applies 94% efficiency each way and starts and ends empty. Bills combine time-varying energy prices with a daily charge of €2 per kW of peak import.

| Policy | Mean bill | CVaR 90% | Shifted CVaR |
|:---|---:|---:|---:|
| Idle battery | €44.72 | €52.89 | €53.52 |
| Mean only | €39.38 | €47.25 | €48.51 |
| Equal weights | €39.68 | €46.33 | €47.59 |
| Risk weight 4 | €39.85 | €46.21 | €47.43 |

## When morning peaks become more frequent

Raising shock frequency from 12% to 30% raises tail cost under every fixed schedule. Under the original distribution, 500 paired bootstrap samples give a 95% interval of €0.87–0.96 for the reduction in tail cost. This interval conditions on the fitted schedules and excludes training uncertainty.

The linear program minimizes mean cost plus a multiple of conditional value at risk (CVaR). Each scenario has an import peak and a nonnegative excess above a shared threshold. Minimizing the threshold plus ten times the average excess gives the upper-decile mean. The state balance tracks efficiency losses. The solver checks for simultaneous charging and discharging and recomputes the objective from physical flows.

The [policy comparison](results/policies.csv) uses weights 0, 0.25, 1 and 4 plus an idle reference. Each distribution uses 3,000 days with matched random draws across policies. See the [paired intervals](results/paired_intervals.csv) and [equal-weight schedule](results/equal.csv). The illustrative tariff excludes degradation, export and mid-day replanning.

## Reproduce the results

Run from the repository root in a fresh Python 3.12 environment. The bundled inputs and fixed random seeds allow offline execution after installation.

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
```

The scripts overwrite the generated files in [results](results/). Set `PRINT_FIGURES` to an existing directory to export additional PDF and PNG copies.
