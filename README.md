# PlanningAlgorithms

PlanningAlgorithms is a .NET 8 command-line benchmark and C# library for production scheduling with discrete event systems (DES) at LACSED/UFMG. The planners choose an order for factory events. [PlanningDES](https://github.com/lacsed/PlanningDES) supplies the models, supervisors, timed replay, validation, energy accounting and Gantt charts.

[Build and test](#build-and-test) · [CLI](#cli) · [Algorithms and papers](#algorithms-and-papers) · [C# examples](#c-examples) · [Resumo em português](#resumo-em-português)

## Build and test

Install the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8). NuGet restores UltraDES 3.1.2. Clone **both repositories into the same parent directory** so the project reference resolves to `../PlanningDES/PlanningDES/PlanningDES.csproj` from this repository's root:

```sh
git clone https://github.com/lacsed/PlanningDES.git
git clone https://github.com/lacsed/PlanningAlgorithms.git
cd PlanningAlgorithms
dotnet restore
dotnet build -c Release --no-restore
dotnet test -c Release --no-build --verbosity normal
dotnet run --project PlanningAlgorithms -c Release --no-build
```

The last command runs all 13 planners on two SmallFactory parts. Each part needs 10 seconds on M1 and 5 on M2. The `idle` planner now overlaps the second part's first stage with the first part's second stage by default, finishing in 25 seconds. With `--no-overlap` it waits for both machines to become idle between parts and takes 30 seconds.

## CLI

Run these examples from the repository root. Arguments after `--` go to the benchmark.

```sh
dotnet run --project PlanningAlgorithms -c Release -- --help
dotnet run --project PlanningAlgorithms -c Release -- --problem fms --batch 1 --algorithms hmm,pmt,pml --modular --validate
dotnet run --project PlanningAlgorithms -c Release -- --algorithms idle,hmm --no-overlap
dotnet run --project PlanningAlgorithms -c Release -- --problem transferline --batch 3 --algorithms hmm,idle,scovns --gantt gantt-output
dotnet run --project PlanningAlgorithms -c Release -- --algorithms hmmconcat,scovns --vns-iterations 100
dotnet run --project PlanningAlgorithms -c Release -- --problem fjsp3x3 --batch 1 --algorithms qlearning,sarsa,expectedsarsa --episodes 500 --gamma 0.95 --seed 7
dotnet run --project PlanningAlgorithms -c Release -- --algorithms abstraction,pareto,stochastic --pareto-labels 256 --no-validate
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--problem <name>` | `smallfactory` | `smallfactory`, `fms`, `transferline`, `clustertool`, `ezpeleta`, `fjsp` (Small2x2) or `fjsp3x3` (Blocking3x3) |
| `--batch <N>` | `2` | Positive number of standard batches. One FMS batch makes one A and one B; one job-shop batch runs each job once. |
| `--algorithms <list>` | `all` | All planners or comma-separated IDs from the table below. |
| `--validate` / `--no-validate` | on | Check supervisor, timing, final state and batch counts, or show `-` in the Valid column and skip comparison checks. |
| `--gantt <outputDir>` | off | Export the fastest valid table entry. Even with `--no-validate`, export checks candidates in makespan order until it finds a valid one. |
| `--episodes <N>` | `300` | Training episodes for each selected MDP planner. Zero skips training. |
| `--seed <N>` | `42` | Integer seed for exploration, randomized search and sampled durations. |
| `--overlap` / `--no-overlap` | on | Let `idle` try overlapping adjacent factors, or require strict idle boundaries. |
| `--gamma <value>` | `1.0` | Discount factor for all three MDP planners. Use a decimal point and a value in `[0, 1]`; `1` is undiscounted. |
| `--vns-iterations <N>` | `50` for `hmmconcat`, `60` for `scovns` | Override both variable neighborhood search budgets. Zero keeps the initial concatenation; it does not disable SCO chunk optimization. |
| `--pareto-labels <N>` | `512` | Positive limit on labels per supervisor state at each depth. `2147483647` disables trimming. |
| `--modular` | off | Use synchronized local supervisors for HMM, PMT, PML, the three MDP planners and the three metaheuristics on models that support them. |
| `--help`, `-h` | | Show usage and exit. |

`SequenceComparator` replays each schedule on the same nominal clocks. It uses `SequenceValidator` for checks and `ScheduleMetricsCalculator` for measurements. Rows are sorted by makespan. **Gap%** is relative to the fastest valid result in this run, not a proven optimum. With checks off, the fastest returned result sets the baseline. **Energy** uses the model's cost and power rates. **AvgPar** is the mean number of active tasks after each event. **Time(ms)** measures one call to `Solve`, excluding comparison and export; startup and JIT compilation can affect short runs.

The lines below the table depend on which planners ran:

- `Abstraction: 6 -> 2 states (-66.67%), observer=True` shows the original and projected state counts, reduction and observer check on SmallFactory.
- `MDP greedy policies: Q-Learning=25 (best ep=25, valid=True)` compares each learned policy's independent greedy rollout with its best completed training episode. `Infinity` means no qualifying rollout or episode, for example `best ep=Infinity` with `--episodes 0`. The table ranks the returned schedule, which may come from training or a fallback search. `valid` checks the greedy rollout even with `--no-validate`.
- `pareto` contributes its knee point to the table and reports frontier size, minimum makespan, minimum energy, knee coordinates (time, energy) and hypervolume.
- `stochastic` contributes the winning policy's nominal schedule and reports expected makespan, P95, worst observed time and standard deviation over 150 sampled executions per candidate.

`GanttExporter.ExportAll` writes `schedule.csv`, `schedule.json`, `schedule.mmd` (Mermaid), `schedule.svg` and `schedule.html` into the printed directory. Use a different directory to keep earlier exports. Exit codes: `0` success or help, `1` planning, validation or export failure, `2` invalid arguments.

## Algorithms and papers

| CLI ID | Implementation | How it chooses a schedule |
| --- | --- | --- |
| `hmm` | `HmmAlgorithm` | Heuristic makespan minimization: retain the fastest prefix for each supervisor state and clock configuration. |
| `pmt` | `PmtAlgorithm` | Maximize accumulated parallelism subject to event clocks. |
| `pml` | `PmlAlgorithm` | Maximize logical parallelism, then replay the controllable order with timed completions. |
| `idle` | `IdleStateFactorizationAlgorithm` | Repeat an idle-to-idle factor, solve the remainder and try overlapping adjacent factors. |
| `abstraction` | `AbstractedSupervisorPlanner` | Search a makespan-preserving supervisor abstraction and lift the result to the original model. |
| `qlearning` | `QLearningAlgorithm` | Learn from the highest-valued enabled next action. |
| `sarsa` | `SarsaAlgorithm` | Learn from the next action sampled by the exploration policy. |
| `expectedsarsa` | `ExpectedSarsaAlgorithm` | Average the next-action values under that policy. |
| `hmmconcat` | `HmmConcatAlgorithm` | Seed smaller batches with HMM and improve the interleaving of their starts with VNS. |
| `sco` | `ScoAlgorithm` | Use Supervisory Control Optimization to explore randomized start priorities and local improvements. |
| `scovns` | `ScoConcatVnsAlgorithm` | Improve concatenated SCO plans by swapping, moving or reversing starts in variable neighborhoods. |
| `pareto` | `MultiObjectiveParetoPlanner` | Retain non-dominated makespan/energy outcomes and select the point nearest the normalized ideal. |
| `stochastic` | `StochasticRobustPlanner` | Rank dispatch orders by Monte Carlo risk, minimizing P95 by default. |

### Search and replay

PlanningDES's optimized `Scheduler` shares the event layout and timing rules across snapshots, stores clocks in arrays and caches the next uncontrollable deadline. `IsEnabled` checks one event without building a set. When HMM prefixes meet at the same state and depth, `GetClockHash()` indexes their clock configurations and `ClocksEqual()` checks exact equality. Elapsed time is excluded from the key so the faster prefix can replace a slower one. A hash collision alone never merges schedules.

On an `IModularSchedulingProblem`, `PlanningOptions.UseModularSupervisors` lets HMM, PMT, PML and the metaheuristics synchronize local supervisors on demand. This includes both HMM chunk search and evaluation of the concatenated schedule. For RL the CLI sets `MdpConfig.PreferModularSupervisors` from the same switch. Library callers can also use `SolveModular` directly. These planners can search and replay locally; the CLI still compares the returned schedules on the common model.

### Planning methods

- **Idle-state factorization (Bravo et al., IFAC 2018).** Split the order into repeated factors and a remainder. The strict schedule passes through marked idle states. With `AllowOverlap`, the planner tries starting the next factor before all previous operations finish and keeps an improvement only after timed validation. `OverlapUsed` in the result metadata distinguishes a successful overlap from permission to try one.
- **Observer-preserving abstraction and rework (TAC 2021 / SBAI 2019).** The projection hides completions where possible and keeps distinguishing uncontrollable outcomes visible to preserve the observer property. Search retains concrete states and clocks so the projected plan can be lifted to a timed sequence. `AbstractedSupervisorPlanner(reworkEvents, maxReworkDepth)` bounds designated rework firings across the entire path (default limit 3); controllable starts still consume the order.
- **HMM-Concat, SCO and SCO-Concat-VNS (CBIC 2025).** The legal sequence generator and evaluator (LSGE) checks priorities against remaining occurrences, supervisor transitions and clocks, and can repair infeasible orders. SCO searches randomized start priorities. Both concatenation planners seed lots, then use alternating `pattern`/`ipattern` masks to interleave one lot's suffix with the next lot's prefix. Each bit selects a source lot, preserving its internal order. VNS explores swaps, insertions and 2-opt reversals of masks or start orders.
- **Makespan and energy (DEDS 2023).** Exact-key Pareto dominance compares prefixes at the same state and depth only when clocks, remaining counts and open operations match. The label cap can still discard trade-offs. Use `maxLabelsPerState: int.MaxValue` and `epsilon: 0` to avoid trimming and approximate merging. Replayed outcomes are compared exactly.
- **Undiscounted reinforcement learning (IFAC 2024 / DEDS 2026).** Q-Learning, SARSA and Expected SARSA default to `DiscountFactor = 1.0`. Each step charges elapsed time, so a completed episode's undiscounted reward is negative makespan with the default cost settings. `MdpConfig` also supports energy costs, terminal rewards and exploration settings. `LastTrainedPolicy` exposes the learned decisions separately from the schedule selected by `Solve`.
- **Uncertain durations and new orders (SBAI 2019).** `StochasticRobustPlanner` runs Monte Carlo replicas in parallel, using matching per-replica seeds across candidate dispatch orders. Custom duration models must support concurrent sampling. For changing demand, `DynamicDemandReplanner.Replan(problem, currentPlan, scenario, options)` keeps the executed prefix and replans only the unfinished work at each release in a `StochasticDemandScenario`. It uses nominal durations; read `EventTimes` alongside `CombinedSequence` to retain waits for arrivals.

### Related research

Links search for the publications. The CLI uses the bundled models and defaults; it does not reproduce a paper's experimental setup automatically.

- **Parallelism and makespan:** [Alves et al., Control Engineering Practice (CEP), 2021](https://scholar.google.com/scholar?q=Alves+Pena+parallelism+makespan+Control+Engineering+Practice+2021).
- **Idle-state factorization:** [Bravo, Pena, Alves and Takahashi, IFAC 2018](https://scholar.google.com/scholar?q=Bravo+Pena+Alves+Takahashi+idle+states+2018).
- **Uncertain durations and rework:** [SBAI 2019](https://scholar.google.com/scholar?q=SBAI+2019+Pena+sequenciamento+eventos+discretos+retrabalho).
- **Makespan-preserving abstraction:** [Pena, Vilela, Alves and Rafael, IEEE Transactions on Automatic Control (TAC), 2021](https://scholar.google.com/scholar?q=Pena+Vilela+Alves+Rafael+makespan+abstraction+2021).
- **Makespan and energy:** [Discrete Event Dynamic Systems (DEDS), 2023](https://scholar.google.com/scholar?q=Pena+makespan+energy+Discrete+Event+Dynamic+Systems+2023).
- **Supervisory control and learning:** [Sarsur et al., JCAES 2023](https://scholar.google.com/scholar?q=Sarsur+Pena+supervisory+control+reinforcement+learning+2023).
- **Scheduling and optimization:** [IFAC 2024](https://scholar.google.com/scholar?q=Pena+supervisory+control+task+sequencing+IFAC+2024), [DEDS 2026](https://scholar.google.com/scholar?q=Pena+task+sequencing+Discrete+Event+Dynamic+Systems+2026) and [Gonçalves et al., CBIC 2025](https://scholar.google.com/scholar?q=Goncalves+Pena+CBIC+2025+sequenciamento).

## C# examples

The executable assembly also exposes a library API. From the repository root, create a sibling console project and reference it:

```sh
dotnet new console -f net8.0 -o ../PlanningDemo
dotnet add ../PlanningDemo/PlanningDemo.csproj reference PlanningAlgorithms/PlanningAlgorithms.csproj
```

Replace the demo's `Program.cs` with this example and run `dotnet run --project ../PlanningDemo -c Release`:

```csharp
using PlanningAlgorithms;
using PlanningAlgorithms.Core;
using PlanningDES.Problems;
using PlanningDES.Simulation;

var factory = new SmallFactory();
var options = new PlanningOptions { Products = 2, ValidateResult = true, Seed = 42 };
IPlanningAlgorithm planner = new HmmAlgorithm();
PlanningResult result = planner.Solve(factory, options);

if (result.Validation?.IsValid == true && result.Trace is { } trace)
{
    Console.WriteLine($"{result.AlgorithmName}: {result.Makespan} s, energy {result.TotalEnergy:F2}");
    GanttExporter.ExportAll(trace, "gantt-output");
}
```

For the full Pareto frontier and sampled risk report, use the specialized methods instead of `Solve`:

```csharp
using PlanningAlgorithms.Core;
using PlanningAlgorithms.MultiObjective;
using PlanningAlgorithms.Stochastic;
using PlanningDES;
using PlanningDES.Problems;

var factory = new SmallFactory();
var options = new PlanningOptions { Products = 2, Seed = 42 };
var front = new MultiObjectiveParetoPlanner().SolvePareto(factory, options);
foreach (var point in front.ParetoFrontier)
    Console.WriteLine($"Time: {point.Makespan}, energy: {point.TotalEnergy:F2}");

var report = new StochasticRobustPlanner().SolveStochastic(
    factory, new TruncatedNormalDurationModel(0.15f), options);
Console.WriteLine($"P95: {report.BestCandidate.MonteCarlo.P95Makespan:F2}");
```

For online decisions with a trained policy, use the same supervisor representation, order and timing model for training and execution. `SelectAction` chooses an enabled event; `Step` fires it:

```csharp
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES.Problems;

var factory = new SmallFactory();
var options = new PlanningOptions { Products = 2, Seed = 42 };
var config = new MdpConfig(Episodes: 300, DiscountFactor: 1.0);
var learner = new QLearningAlgorithm(config);
learner.SolveModular(factory, options);
TrainedSctPolicy policy = learner.LastTrainedPolicy!;

var env = SctMdpEnvironment.ForModular(factory, options, config);
for (int i = 0; i < env.Depth && !env.IsTerminal; i++)
    env.Step(policy.SelectAction(env));
Console.WriteLine(env.ReachedGoal ? $"Greedy makespan: {env.ElapsedTime}" : "Order unfinished");
```

For sequence-only calls, use `Algorithms.HMM(factory, 2)`, `Algorithms.PMT(factory, 2)` or `Algorithms.PML(factory, 2)`. The last returns a logical order; use `PmlAlgorithm.Solve` for a timed schedule. To exercise the CLI in tests, pass two `StringWriter` instances to `BenchmarkRunner.Run(args, output, error)`.

## Resumo em português

O **PlanningAlgorithms** reúne 13 algoritmos do LACSED/UFMG para sequenciamento da produção em sistemas a eventos discretos. A biblioteca **PlanningDES** fornece os modelos, os supervisores e a simulação temporizada. É possível comparar HMM, PMT e PML com fatoração por estados ociosos, abstração, aprendizado por reforço, meta-heurísticas, otimização multiobjetivo e planejamento sob incerteza.

Instale o SDK do .NET 8 e clone os dois repositórios lado a lado, conforme as [instruções de compilação e teste](#build-and-test). Na raiz de `PlanningAlgorithms`, execute:

```sh
dotnet run --project PlanningAlgorithms -c Release
dotnet run --project PlanningAlgorithms -c Release -- --problem smallfactory --batch 2 --algorithms hmm,idle,pareto,stochastic --validate --gantt gantt-output
```

Sem argumentos, o programa compara todos os algoritmos na SmallFactory com duas peças. A tabela mostra a validade da sequência, o tempo total de produção (*makespan*), a diferença percentual em relação ao melhor resultado válido, a energia, o paralelismo médio e o tempo de execução do algoritmo. A validação é ativada por padrão. `--gantt` exporta o melhor sequenciamento válido em cinco formatos; abra `gantt-output/schedule.html` no navegador. Use `--help` para consultar as opções.


## Model Predictive Supervisory Control & Decentralized Consensus (Loures 2026)

Based on M. P. Loures, *"Hierarchical UTM via Model Predictive Supervisory Control"* (MSc Dissertation, PPGEE/UFMG, 2026):

- **`MpscPlanningAlgorithm` (`--algorithms mpsc`):** Receding-horizon Model Predictive Supervisory Control (MPSC) over monolithic or local-modular DES supervisors (`PredictionHorizon` $N_p$, `ControlHorizon` $N_c$, `BeamWidth`), supporting multi-objective and time-varying cost models (`ITimeVaryingCostModel`, `DefaultMpscCostModel`, `TimeVaryingPriorityCostModel`), dynamic prohibited events $P$, early-event incentives $I$, and nominal-string deviation minimization.
- **`DecentralizedConsensusMdpAlgorithm` (`--algorithms dmpsc` / `consensus`):** Decentralized adaptive coordination combining supervisor localization (modular local supervisors), local MDPs, and synchronous stochastic consensus (`ConsensusMixingParameter` $\zeta$, `LocalBlendParameter` $\eta$, `MaxConsensusIterations`) under formal supervisory admissibility.
- **UTM Benchmark (`--problem utm`):** Uses `PlanningDES.Problems.AirspaceCorridorUtm` (heterogeneous UAVs sharing an urban airspace corridor and charging station under mutual exclusion).
- **CLI flags:** `--horizon <N>`, `--control-horizon <N>`, `--consensus-rounds <N>`.

## Exact MDP bisimulation reduction (SCT-MDP of Daniel Sarsur's thesis)

- **`SctMdpModel`**: Daniel's mapping of a supervisor into an MDP. Controllable events are deterministic actions, the enabled uncontrollable events form one aggregated uniform distribution, and the reward is the number of active tasks.
- **`ModifiedValueIterationSolver`**: Modified Value Iteration (MVI) with an infinity-norm residual, returning `V*` and every `Q*(x, a)`.
- **`MdpBisimulationReducer`**: exact MDP bisimulation by partition refinement (Givan, Dean and Greig, 2003). The default mode keeps controllable labels, so `Q*(x, a)` is preserved for every action. `BisimulationMode.LabelAbstracting` forgets labels and preserves only `V*`.
- **`CompositionalMdpBisimulation`**: reduces each local supervisor by reward-preserving strong bisimulation, composes the results incrementally (reducing again after each step), and applies MDP bisimulation at the end, without building the monolithic supervisor. Shared components are counted once in the reward.
- **`TimedSequenceGeneration`**: TSG with dynamic truncation. **`LocalModularAdditivePolicy`** reproduces the additive TSG-LM heuristic for comparison.
- **`FourMachineTwoBufferSystem`**: the 4-machine / 2-buffer counterexample in which TSG-LM disagrees with the monolithic policy.
- **CLI**: `--algorithms bmdp` (or `bisim-mdp`); add `--modular` for the compositional reduction. `--bisim-benchmark [--batch N] [--gamma g]` prints the verification table.

## Adaptive Autoregressive MDP (Online Uncontrollable Weight Learning)

- **Weighted solvers & warm-start**: `ModifiedValueIterationSolver.Solve`, `LagrangianMdpSolver.Solve`, and `ModularMdpDecomposition.RankGreedyActions` accept optional positive uncontrollable event weights `P(e | x) = w_e / sum_{e' in Γ(x) ∩ Σ_u} w_{e'}` and warm-start initial values/multipliers.
- **`AutoregressiveEventWeightEstimator`**: learns uncontrollable weights online from competing-risks races (online Bradley–Terry / Plackett–Luce log-weight updates), observed processing-time EWMA (`1 / d_hat`), or a hybrid blend (`WeightUpdateMode.CompetingRisksRace`, `DurationEwma`, `Hybrid`), with forgetting factor for non-stationary plants.
- **`AdaptiveTimedSequenceGeneration` & `AdaptiveMdpPlanningAlgorithm`**: executes TSG with incremental warm-start replanning (monolithic MVI or modular Lagrangian) and supports rolling multi-batch adaptation, stochastic `IDurationModel`, and mid-run duration overrides.
- **CLI**: `--algorithms amdp` (or `adaptive-mdp`; add `--modular` for warm-started Lagrangian). `--adaptive-mdp-benchmark [--batch N] [--gamma g]` prints standard, heterogeneous, regime-shift, and Monte Carlo stochastic comparison tables.

## Continuous-Time Semi-MDP (SMDP) — Static & Online Adaptive

- **Continuous-time formulation (Puterman 1994, Ch. 11.5)**: `SemiMdpValueIterationSolver` models active tasks as continuous reward rate `r(x)` and uncontrollable completions as competing exponential hazard rates `lambda_e = 1 / d_e` with total exit rate `Lambda(x) = sum_{e in Gamma_u(x)} lambda_e` and expected sojourn `tau(x) = 1 / Lambda(x)`:
  - Waiting action: `Q_wait(x) = (r(x) + sum_{e in Gamma_u(x)} lambda_e V(delta(x, e))) / (beta + Lambda(x))`
  - Instantaneous controllable action: `Q(x, a) = gamma_c * V(delta(x, a))` (`gamma_c = 0.9999`, ensuring strict contraction even with zero-time controllable cycles).
  - Scale-free discount calibration: `beta = (1 - gamma) / (gamma * d_bar)`, where `d_bar` is the mean nominal uncontrollable duration, so `Lambda(x) / (beta + Lambda(x)) == gamma` identically when durations are uniform and `|Gamma_u(x)| = 1`.
- **Online adaptation & warm-start**: `SemiMdpTimedSequenceGeneration` and `SemiMdpPlanningAlgorithm` pair `SemiMdpValueIterationSolver` (and `LagrangianSemiMdpSolver` for modular systems) with `AutoregressiveEventWeightEstimator.GetEstimatedRates(...)` for online rate learning and warm-start replanning.
- **CLI**: `--algorithms smdp` (or `semi-mdp`) for static nominal-rate SMDP and `--algorithms asmdp` (or `adaptive-smdp`) for online adaptive SMDP; add `--modular` for modular Lagrangian SMDP. `--smdp-benchmark [--batch N] [--gamma g]` compares Static MVI, AMDP, Static SMDP, Adaptive SMDP, and Modular Lagrangian SMDP across standard, heterogeneous, regime-shift, and Monte Carlo stochastic scenarios.
