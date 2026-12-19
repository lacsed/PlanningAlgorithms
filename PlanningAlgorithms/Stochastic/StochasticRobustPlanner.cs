using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Stochastic;

/// <summary>Statistic minimized over repeated executions of a dispatch order.</summary>
public enum RobustnessCriterion
{
    /// <summary>Sample mean of completion times.</summary>
    ExpectedMakespan,
    /// <summary>Interpolated 95th percentile of completion times.</summary>
    Percentile95,
    /// <summary>Largest observed completion time.</summary>
    WorstCase,
    /// <summary>Sample mean plus a configurable multiple of the population standard deviation.</summary>
    MeanPlusStdDev
}

/// <summary>A nominally feasible schedule and the sampled performance of its controllable order.</summary>
public sealed record StochasticCandidateEvaluation(string CandidateName, AbstractEvent[] Sequence,
    float DeterministicMakespan, MonteCarloReport MonteCarlo, double RobustnessScore);

/// <summary>Best schedule and all evaluated candidates in ascending risk order.</summary>
public sealed record StochasticPlanningReport(StochasticCandidateEvaluation BestCandidate,
    IReadOnlyList<StochasticCandidateEvaluation> AllCandidates, RobustnessCriterion Criterion,
    int MonteCarloIterations, double ElapsedMilliseconds);

/// <summary>Robust scheduling under uncertain operation durations for a specified order (LACSED, SBAI 2019).</summary>
/// <remarks>Each candidate fixes the controllable order. Uncontrollable events follow the sampled
/// clocks at execution time. All policies share the same indexed replica seeds. Duration models
/// must support concurrent sampling and draw randomness only from the supplied stream.</remarks>
public sealed class StochasticRobustPlanner : IPlanningAlgorithm
{
    /// <summary>Configures the risk measure, sample count, pool capacity and deviation penalty.</summary>
    public StochasticRobustPlanner(RobustnessCriterion criterion = RobustnessCriterion.Percentile95,
        int monteCarloIterations = 150, int candidatePoolSize = 12, double riskAversionLambda = 1.0)
    {
        Criterion = criterion;
        MonteCarloIterations = monteCarloIterations;
        CandidatePoolSize = candidatePoolSize;
        RiskAversionLambda = riskAversionLambda;
    }

    /// <summary>Risk statistic to minimize, by default the 95th percentile.</summary>
    public RobustnessCriterion Criterion { get; init; }

    /// <summary>Number of sampled executions per candidate. Defaults to 150.</summary>
    public int MonteCarloIterations { get; init; }

    /// <summary>Maximum number of candidates including the three deterministic baselines. Defaults to 12.</summary>
    public int CandidatePoolSize { get; init; }

    /// <summary>Nonnegative standard-deviation multiplier for <see cref="RobustnessCriterion.MeanPlusStdDev"/>.</summary>
    public double RiskAversionLambda { get; init; }

    /// <inheritdoc/>
    public string Name => nameof(StochasticRobustPlanner);

    /// <inheritdoc/>
    public string Description => "Ranks supervisor-admissible dispatch orders by simulated makespan risk.";

    /// <summary>Replays the winning policy with the requested options and attaches its risk statistics.</summary>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        options ??= new();
        var model = options.DurationModel ?? new TruncatedNormalDurationModel(0.15f);
        var report = Run(problem, model, options, out long nodes);
        var best = report.BestCandidate;
        var samples = best.MonteCarlo;
        var metadata = new Dictionary<string, object>
        {
            ["ExpectedMakespan"] = samples.MeanMakespan,
            ["P95Makespan"] = samples.P95Makespan,
            ["WorstCaseMakespan"] = samples.MaxMakespan,
            ["StdDevMakespan"] = samples.StdDevMakespan,
            ["RobustnessScore"] = best.RobustnessScore
        };
        return PlanningHelper.BuildResult(Name, problem, best.Sequence, report.ElapsedMilliseconds,
            nodes, options, metadata, autoCompleteUncontrollables: true);
    }

    /// <summary>Generates nominally feasible policies and estimates their risk under the given duration model.</summary>
    /// <exception cref="InvalidOperationException">No policy completed the order in every simulation.</exception>
    public StochasticPlanningReport SolveStochastic(ISchedulingProblem problem, IDurationModel durationModel,
        PlanningOptions? options = null) => Run(problem, durationModel, options ?? new(), out _);

    private StochasticPlanningReport Run(ISchedulingProblem problem, IDurationModel durationModel,
        PlanningOptions options, out long nodes)
    {
        ArgumentNullException.ThrowIfNull(durationModel);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MonteCarloIterations);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(CandidatePoolSize);
        if (!Enum.IsDefined(Criterion)) throw new ArgumentOutOfRangeException(nameof(Criterion));
        if (!double.IsFinite(RiskAversionLambda) || RiskAversionLambda < 0)
            throw new ArgumentOutOfRangeException(nameof(RiskAversionLambda));

        var (order, depth) = PlanningHelper.ResolveBatch(problem, options);
        var timer = Stopwatch.StartNew();
        nodes = 0;
        int? RemainingBudget()
        {
            if (options.MaxTimeMs is not int limit || depth == 0) return null;
            if (timer.ElapsedMilliseconds >= limit)
                throw new TimeoutException($"{Name} exceeded its search budget of {limit} ms.");
            return limit - (int)timer.ElapsedMilliseconds;
        }

        var pool = new List<(string Name, AbstractEvent[] Starts, AbstractEvent[] Sequence, float Time)>();
        void AddCandidate(string name, AbstractEvent[] sequence, bool baseline)
        {
            var starts = PlanningHelper.ExtractControllable(sequence);
            // Keep named baselines for comparison, but spend rollout slots only on new policies.
            if (!baseline && pool.Any(c => starts.SequenceEqual(c.Starts))) return;
            var counts = new Restriction(starts);
            if (order.Counts.Any(p => p.Key.IsControllable && counts[p.Key] != p.Value)) return;

            SimulationTrace trace;
            try
            {
                trace = TimedSequenceSimulator.Simulate(problem, starts, options.EnergyProfile,
                    autoCompleteUncontrollables: true);
            }
            catch (InvalidOperationException)
            {
                // A logical or sampled firing order need not be dispatchable on nominal clocks.
                return;
            }
            if (!trace.ReachedTargetState || trace.Steps.Count != depth) return;
            pool.Add((name, starts, trace.Steps.Select(s => s.Event).ToArray(), trace.Makespan));
        }

        foreach (var method in new[] { ClassicMethod.HMM, ClassicMethod.PMT, ClassicMethod.PML })
        {
            if (pool.Count >= CandidatePoolSize) break;
            var nominal = new PlanningOptions
            {
                ControllableFirst = options.ControllableFirst,
                ParallelThreshold = options.ParallelThreshold,
                MaxTimeMs = RemainingBudget()
            };
            try
            {
                var candidate = ClassicSearch.Run(method, problem, order, depth, nominal);
                nodes += candidate.Nodes;
                AddCandidate(method.ToString(), candidate.Sequence, baseline: true);
            }
            catch (InvalidOperationException)
            {
                // A particular heuristic can prune every complete path for this order.
            }
        }

        var random = new Random(options.Seed);
        var rules = problem.InitialScheduler.TimeTable;
        for (int trial = 0; depth > 0 && pool.Count < CandidatePoolSize && trial < 8L * CandidatePoolSize; trial++)
        {
            RemainingBudget();
            var sequence = Rollout(problem, order, depth, options.ControllableFirst, durationModel,
                rules, random, trial, ref nodes);
            if (sequence is not null) AddCandidate($"SAA-{trial + 1}", sequence, baseline: false);
        }

        var evaluations = new List<StochasticCandidateEvaluation>();
        foreach (var candidate in pool)
        {
            RemainingBudget();
            var simulation = Evaluate(problem, candidate.Starts, durationModel, options);
            evaluations.Add(new(candidate.Name, candidate.Sequence, candidate.Time, simulation, Score(simulation)));
        }
        var ranked = evaluations.OrderBy(c => c.RobustnessScore).ThenBy(c => c.DeterministicMakespan).ToArray();
        if (ranked.Length == 0 || !double.IsFinite(ranked[0].RobustnessScore))
            throw new InvalidOperationException("No candidate completed the order in every simulation.");
        return new(ranked[0], ranked, Criterion, MonteCarloIterations, timer.Elapsed.TotalMilliseconds);
    }

    private MonteCarloReport Evaluate(ISchedulingProblem problem, AbstractEvent[] starts,
        IDurationModel durationModel, PlanningOptions options)
    {
        // A single-run report uses the simulator's low-allocation dispatch path and distinguishes
        // inadmissible policies from exceptions raised by the supplied duration model.
        var replicas = new (bool Completed, float Time, double Energy)[MonteCarloIterations];
        Parallel.For(0, replicas.Length, i =>
        {
            var sample = TimedSequenceSimulator.SimulateMonteCarlo(problem, starts, durationModel,
                iterations: 1, seed: unchecked(options.Seed + i), energyProfile: options.EnergyProfile);
            replicas[i] = (sample.SuccessfulRuns == 1, sample.MeanMakespan, sample.MeanEnergy);
        });

        // Reduce in replica order, not task-completion order, including floating-point sums.
        var times = new List<float>(replicas.Length);
        double energy = 0, sumSquares = 0;
        foreach (var run in replicas)
        {
            if (!run.Completed) continue;
            times.Add(run.Time);
            double delta = run.Energy - energy;
            energy += delta / times.Count;
            sumSquares += delta * (run.Energy - energy);
        }

        var sorted = times.Order().ToArray();
        float Percentile(double fraction)
        {
            if (sorted.Length == 0) return float.NaN;
            double position = fraction * (sorted.Length - 1);
            int lo = (int)position, hi = (int)Math.Ceiling(position);
            return (float)(sorted[lo] + (position - lo) * (sorted[hi] - sorted[lo]));
        }

        double mean = times.Count == 0 ? double.NaN : times.Average(t => (double)t);
        double deviation = times.Count == 0 ? double.NaN : Math.Sqrt(times.Average(t => (t - mean) * (t - mean)));
        return new(replicas.Length, times.Count, (float)mean, (float)deviation, Percentile(0), Percentile(1),
            Percentile(.5), Percentile(.9), Percentile(.95), Percentile(.99),
            times.Count == 0 ? double.NaN : energy, Math.Sqrt(sumSquares / times.Count), times.AsReadOnly());
    }

    private double Score(MonteCarloReport samples)
    {
        // Statistics omit failed runs. Never reward a policy for failing on its slowest draws.
        if (samples.SuccessfulRuns != samples.Iterations) return double.PositiveInfinity;
        return Criterion switch
        {
            RobustnessCriterion.ExpectedMakespan => samples.MeanMakespan,
            RobustnessCriterion.Percentile95 => samples.P95Makespan,
            RobustnessCriterion.WorstCase => samples.MaxMakespan,
            RobustnessCriterion.MeanPlusStdDev => samples.MeanMakespan + RiskAversionLambda * samples.StdDevMakespan,
            _ => throw new ArgumentOutOfRangeException(nameof(Criterion))
        };
    }

    private static AbstractEvent[]? Rollout(ISchedulingProblem problem, Restriction remaining, int depth,
        bool controllableFirst, IDurationModel model,
        IReadOnlyDictionary<AbstractEvent, (AbstractEvent end, float dt)[]> rules,
        Random random, int trial, ref long nodes)
    {
        var state = problem.InitialState;
        var clocks = problem.InitialScheduler;
        var transitions = problem.Transitions;
        var path = new AbstractEvent[depth];
        for (int step = 0; step < depth; step++)
        {
            nodes++;
            if (!transitions.TryGetValue(state, out var outgoing)) return null;
            var choices = clocks.Enabled.Where(e => outgoing.ContainsKey(e) &&
                (!e.IsControllable || remaining.CanFire(e))).ToList();
            if (choices.Count == 0) return null;
            if (controllableFirst && choices.Any(e => e.IsControllable))
                choices.RemoveAll(e => !e.IsControllable);

            // Alternate short- and long-operation priorities with uniform exploration.
            // Fresh draws for the actual clocks keep ranking estimates separate from execution.
            var selected = choices.Count == 1 || trial % 3 == 2
                ? choices[random.Next(choices.Count)]
                : choices.MinBy(e => (Priority(e), random.NextDouble()))!;
            path[step] = selected;
            if (selected.IsControllable) remaining = remaining.Update(selected);
            clocks = clocks.Update(selected, model, random);
            state = outgoing[selected];
        }
        return state.Equals(problem.TargetState) && remaining.IsEmpty ? path : null;

        double Priority(AbstractEvent e)
        {
            if (!rules.TryGetValue(e, out var triggers) || triggers.Length == 0) return clocks[e];
            const int samples = 4;
            double sum = 0;
            foreach (var (end, duration) in triggers)
                for (int i = 0; i < samples; i++)
                    sum += Math.Max(0, model.Sample(e, end, duration, random));
            double mean = sum / (samples * triggers.Length);
            return clocks[e] + (trial % 3 == 0 ? mean : -mean);
        }
    }
}
