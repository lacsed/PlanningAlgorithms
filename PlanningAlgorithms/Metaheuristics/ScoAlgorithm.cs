using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

/// <summary>Supervisory Control Optimization (SCO) by multi-start search over start priorities.</summary>
/// <remarks>Each occurrence has its own priority. A blocked start keeps its priority while other
/// admissible starts and timed completions advance the supervisor.</remarks>
public sealed class ScoAlgorithm : IPlanningAlgorithm
{
    /// <summary>Sets the number of randomized restarts and local moves after the initial rollout.</summary>
    public ScoAlgorithm(int iterations = 80)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(iterations);
        Iterations = iterations;
    }

    /// <summary>Number of priority trials after initialization.</summary>
    public int Iterations { get; }

    /// <inheritdoc/>
    public string Name => "SCO";

    /// <inheritdoc/>
    public string Description => "Minimizes makespan by decoding randomized and locally improved start priorities.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var run = new SupervisorSearch(problem, options ?? new());
        var best = Optimize(run, run.Order, run.Depth);
        return run.Result(Name, best.Sequence, new() { [nameof(Iterations)] = Iterations },
            preserveWaits: best.Backtracked);
    }

    internal Schedule Optimize(SupervisorSearch run, Restriction order, int depth)
    {
        var priorities = order.Counts.Where(p => p.Key.IsControllable)
            .OrderBy(p => p.Key.ToString(), StringComparer.Ordinal)
            .SelectMany(p => Enumerable.Repeat(p.Key, checked((int)p.Value))).ToArray();
        var random = new Random(run.Options.Seed);
        var best = run.Decode(priorities, depth);
        var local = best;
        int restartInterval = Math.Max(3, (int)Math.Sqrt(Iterations));
        for (int i = 0; i < Iterations && priorities.Length > 1; i++)
        {
            var trial = (AbstractEvent[])priorities.Clone();
            bool restart = local is null || i % restartInterval == 0;
            if (restart) random.Shuffle(trial);
            else PriorityMoves.Apply(trial, random, i % 2 == 0 ? Move.Swap : Move.Relocate);

            var candidate = run.Decode(trial, depth);
            if (candidate is null) continue;
            if (restart || local is null || candidate.Makespan < local.Makespan)
            {
                priorities = trial;
                local = candidate;
            }
            if (best is null || candidate.Makespan < best.Makespan) best = candidate;
        }

        // Supervisor liveness alone does not imply that a greedy prefix can meet this order.
        return best ?? run.Decode(priorities, depth, backtrack: true)
            ?? throw new InvalidOperationException("No timed supervisor path fulfills the requested order.");
    }
}

internal sealed record Schedule(AbstractEvent[] Sequence, float Makespan, bool Backtracked = false);

internal enum Move { Swap, Relocate, Reverse }

/// <summary>In-place moves on a private copy of a priority permutation.</summary>
internal static class PriorityMoves
{
    internal static void Apply(AbstractEvent[] events, Random random, Move move)
    {
        if (move == Move.Reverse)
        {
            int length = random.Next(Math.Min(3, events.Length), Math.Min(8, events.Length) + 1);
            Array.Reverse(events, random.Next(events.Length - length + 1), length);
            return;
        }

        int i = random.Next(events.Length);
        int j = random.Next(events.Length - 1);
        if (j >= i) j++;
        if (move == Move.Swap)
        {
            (events[i], events[j]) = (events[j], events[i]);
            return;
        }

        var item = events[i];
        if (i < j) Array.Copy(events, i + 1, events, i, j - i);
        else Array.Copy(events, j, events, j + 1, i - j);
        events[j] = item;
    }
}

/// <summary>Shares one search budget and one timed supervisor decoder across subproblems and moves.</summary>
internal sealed class SupervisorSearch
{
    internal ISchedulingProblem Problem { get; }
    internal PlanningOptions Options { get; }
    internal Restriction Order { get; }
    internal int Depth { get; }
    internal Stopwatch Timer { get; } = Stopwatch.StartNew();
    internal long Nodes { get; set; }

    internal SupervisorSearch(ISchedulingProblem problem, PlanningOptions options)
    {
        (Order, Depth) = PlanningHelper.ResolveBatch(problem, options);
        Problem = problem;
        Options = options;
    }

    internal void CheckBudget()
    {
        if (Options.MaxTimeMs is int limit && Timer.ElapsedMilliseconds >= limit)
            throw new TimeoutException($"The search exceeded its budget of {limit} ms.");
    }

    // A queue holds the unconsumed positions of each start. Its length is the remaining
    // restriction, so testing a transition never requires scanning a long production word.
    internal Schedule? Decode(AbstractEvent[] priorities, int depth, bool backtrack = false)
    {
        var transitions = Problem.Transitions;
        var sequence = new AbstractEvent[depth];
        var alternatives = backtrack ? new Stack<(int Step, AbstractEvent Event)>() : null;
        int fixedPrefix = 0;
        do
        {
            var ranks = new Dictionary<AbstractEvent, Queue<int>>();
            for (int i = 0; i < priorities.Length; i++)
            {
                var e = priorities[i];
                if (!ranks.TryGetValue(e, out var queue)) ranks[e] = queue = new();
                queue.Enqueue(i);
            }

            var state = Problem.InitialState;
            var clocks = Problem.InitialScheduler;
            var rng = new Random(Options.Seed);
            int starts = 0, step = 0;
            for (; step < depth; step++)
            {
                CheckBudget();
                Nodes++;
                if (!transitions.TryGetValue(state, out var row)) break;
                AbstractEvent? selected = null;
                if (step < fixedPrefix) selected = sequence[step];
                else
                {
                    int bestRank = int.MaxValue;
                    // Scheduler.Enabled includes only completions tied at the earliest deadline.
                    foreach (var e in clocks.Enabled)
                    {
                        if (!row.ContainsKey(e)) continue;
                        int rank = int.MaxValue;
                        if (e.IsControllable && (!ranks.TryGetValue(e, out var queue) || !queue.TryPeek(out rank)))
                            continue;
                        if (selected is null || rank < bestRank)
                        {
                            if (selected is not null) alternatives?.Push((step, selected));
                            selected = e;
                            bestRank = rank;
                        }
                        else alternatives?.Push((step, e));
                    }
                }
                if (selected is null) break;
                if (selected.IsControllable)
                {
                    ranks[selected].Dequeue();
                    starts++;
                }
                sequence[step] = selected;
                state = row[selected];
                clocks = Options.DurationModel is { } model ? clocks.Update(selected, model, rng) : clocks.Update(selected);
            }
            if (step == depth && starts == priorities.Length && state.Equals(Problem.TargetState) &&
                state.IsMarked && float.IsFinite(clocks.ElapsedTime))
                return new Schedule(sequence, clocks.ElapsedTime, backtrack);

            // Only the feasibility fallback branches. Replaying the shared prefix also restores
            // the seeded duration stream without copying mutable random-generator state.
            if (alternatives is null || !alternatives.TryPop(out var branch)) return null;
            sequence[branch.Step] = branch.Event;
            fixedPrefix = branch.Step + 1;
        } while (true);
    }

    internal PlanningResult Result(string name, AbstractEvent[] sequence, Dictionary<string, object> metadata,
        bool pipeline = false, bool preserveWaits = false)
    {
        if (preserveWaits && Options.DurationModel is not (null or DeterministicDurationModel))
        {
            var path = new FixedPath(Problem, sequence);
            double elapsed = Timer.Elapsed.TotalMilliseconds;
            var trace = TimedSequenceSimulator.Simulate(path, sequence,
                energyProfile: Options.EnergyProfile ?? (Problem as IEnergyAwareProblem)?.EnergyProfile,
                resourceMap: (Problem as IResourceMappedProblem)?.ResourceMap,
                durationModel: Options.DurationModel, rng: new Random(Options.Seed));
            return SampledResult(name, metadata, elapsed, trace with { ProblemName = Problem.GetType().Name });
        }

        var result = PlanningHelper.BuildResult(name, Problem, sequence, Timer.Elapsed.TotalMilliseconds,
            Nodes, Options, metadata, Order, autoCompleteUncontrollables: pipeline);
        if (result.Sequence.Length != Depth || result.Trace is not { ReachedTargetState: true, ReachedMarkedState: true }
            || result.Validation is { IsValid: false } || !float.IsFinite(result.Makespan))
            throw new InvalidOperationException($"{name} did not complete the requested order at the target state.");
        return result;
    }

    private PlanningResult SampledResult(string name, Dictionary<string, object> metadata, double elapsed,
        SimulationTrace trace)
    {
        var sequence = trace.Steps.Select(step => step.Event).ToArray();
        var validation = Options.ValidateResult
            ? SequenceValidator.Validate(Problem, sequence, batchRestriction: Order) : null;
        if (sequence.Length != Depth || !trace.ReachedTargetState || !trace.ReachedMarkedState ||
            validation is { IsValid: false } || !float.IsFinite(trace.Makespan))
            throw new InvalidOperationException($"{name} failed sampled replay.");
        var metrics = ScheduleMetricsCalculator.Compute(name, trace, validation, elapsed);
        return new PlanningResult(name, sequence, trace.Makespan, trace.TotalEnergy, elapsed, Nodes,
            metrics, validation, trace, metadata);
    }

    // Sampled replay normally redispatches every start as soon as possible. A backtracked path
    // can deliberately wait instead. Unroll just its verified edges so replay honors these waits,
    // even at repeated visits to the same supervisor state. Validate against the original graph.
    private sealed class FixedPath : ISchedulingProblem
    {
        private sealed class Visit(int index, AbstractState state)
            : ExpandedState(index.ToString(), state.ActiveTasks(), state.Marking)
        {
            public override string ToString() => state.ToString()!;
        }

        private readonly ISchedulingProblem _problem;
        public Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> Transitions { get; } = new();
        public AbstractState InitialState { get; }
        public AbstractState TargetState { get; }
        public Scheduler InitialScheduler => _problem.InitialScheduler;
        public DeterministicFiniteAutomaton Supervisor => _problem.Supervisor;
        public IEnumerable<AbstractEvent> Events => _problem.Events;
        public int Depth => _problem.Depth;
        public Restriction InitialRestrition(int products) => _problem.InitialRestrition(products);

        internal FixedPath(ISchedulingProblem problem, AbstractEvent[] sequence)
        {
            _problem = problem;
            var transitions = problem.Transitions;
            var state = problem.InitialState;
            var visit = InitialState = new Visit(0, state);
            for (int i = 0; i < sequence.Length; i++)
            {
                var e = sequence[i];
                if (!transitions.TryGetValue(state, out var row) || !row.TryGetValue(e, out state))
                    throw new InvalidOperationException($"The supervisor rejects event {e} at step {i}.");
                var next = new Visit(i + 1, state);
                Transitions[visit] = new() { [e] = next };
                visit = next;
            }
            if (!state.Equals(problem.TargetState)) throw new InvalidOperationException("Path misses target.");
            TargetState = visit;
        }
    }
}
