using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>How the exact quotient is obtained.</summary>
public enum BisimulationReductionKind
{
    /// <summary>Use compositional modular reduction when the problem exposes local supervisors.</summary>
    Automatic,
    /// <summary>Build the monolithic supervisor MDP and reduce it.</summary>
    Monolithic,
    /// <summary>Reduce local supervisors and compose them without building the monolithic supervisor.</summary>
    Compositional
}

/// <summary>Parameters of the bisimulation MDP planner.</summary>
public sealed class BisimulationMdpConfig
{
    /// <summary>Discount factor in [0, 1). Daniel's examples use 0.7.</summary>
    public double Gamma { get; init; } = ModifiedValueIterationSolver.DefaultGamma;

    /// <summary>Bellman residual tolerance of Modified Value Iteration.</summary>
    public double Tolerance { get; init; } = 1e-12;

    /// <summary>Reduction strategy.</summary>
    public BisimulationReductionKind Reduction { get; init; } = BisimulationReductionKind.Automatic;
}

/// <summary>Solves the SCT-MDP of Daniel's mapping on the exact bisimulation quotient, then runs TSG.</summary>
/// <remarks>
/// The quotient preserves <c>V*</c> and every labelled action value <c>Q*(x, a)</c>, so the ranked policies and the
/// timed sequence are identical to those of Modified Value Iteration on the monolithic MDP.
/// </remarks>
public sealed class BisimulationMdpPlanningAlgorithm : IPlanningAlgorithm
{
    private readonly BisimulationMdpConfig _config;

    /// <summary>Creates the planner.</summary>
    public BisimulationMdpPlanningAlgorithm(BisimulationMdpConfig? config = null) => _config = config ?? new();

    /// <inheritdoc/>
    public string Name => "BisimulationMDP";

    /// <inheritdoc/>
    public string Description =>
        "Exact MDP bisimulation quotient (monolithic or compositional modular), Modified Value Iteration and TSG.";

    /// <summary>Result of the last solve, for inspection.</summary>
    public BisimulationSolveInfo? LastSolve { get; private set; }

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        options ??= new();
        var timer = Stopwatch.StartNew();

        if (_config.Reduction == BisimulationReductionKind.Compositional && problem is not IModularSchedulingProblem)
            throw new ArgumentException("Compositional reduction requires local modular supervisors.", nameof(problem));
        bool compositional = problem is IModularSchedulingProblem &&
            (_config.Reduction == BisimulationReductionKind.Compositional ||
             (_config.Reduction == BisimulationReductionKind.Automatic && options.UseModularSupervisors));

        TimedSequence sequence;
        BisimulationSolveInfo info;
        int products = options.Products;
        if (compositional && problem is IModularSchedulingProblem modular)
        {
            var reduction = CompositionalMdpBisimulation.Reduce(modular);
            var solution = ModifiedValueIterationSolver.Solve(reduction.Quotient.Quotient, _config.Gamma, _config.Tolerance);
            sequence = TimedSequenceGeneration.GenerateModular(modular, products,
                state => QuotientPolicy.Rank(solution, reduction.BlockOf(state), modular.GetEnabledEvents(state)));
            info = new BisimulationSolveInfo("compositional", reduction.Report.LocalStates.Length == 0 ? 0 : reduction.Composed.StateCount,
                reduction.Quotient.QuotientStates, reduction.Report.PeakStates, reduction.Report.Milliseconds,
                solution.Iterations);
        }
        else
        {
            var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
            var quotient = MdpBisimulationReducer.Reduce(model);
            var solution = ModifiedValueIterationSolver.Solve(quotient.Quotient, _config.Gamma, _config.Tolerance);
            var table = problem.Transitions;
            sequence = TimedSequenceGeneration.Generate(problem, products, state =>
            {
                if (!model.TryGetIndex(state, out int x)) return [];
                return QuotientPolicy.Rank(solution, quotient.StateToBlock[x],
                    table.TryGetValue(state, out var row) ? row.Keys : []);
            });
            info = new BisimulationSolveInfo("monolithic", model.StateCount, quotient.QuotientStates, model.StateCount,
                quotient.ReductionMilliseconds, solution.Iterations);
        }

        if (!sequence.Completed)
            throw new InvalidOperationException("TSG could not complete the requested batch.");
        timer.Stop();
        LastSolve = info;
        var metadata = new Dictionary<string, object>
        {
            ["Reduction"] = info.Reduction,
            ["OriginalStates"] = info.OriginalStates,
            ["QuotientStates"] = info.QuotientStates,
            ["PeakStates"] = info.PeakStates,
            ["StateReductionPercent"] = info.OriginalStates == 0 ? 0 : 100.0 * (info.OriginalStates - info.QuotientStates) / info.OriginalStates,
            ["ReductionMilliseconds"] = info.ReductionMilliseconds,
            ["ValueIterations"] = info.Iterations,
            ["Gamma"] = _config.Gamma
        };
        return PlanningHelper.BuildResult(Name, problem, sequence.Sequence, timer.Elapsed.TotalMilliseconds,
            info.QuotientStates, options, metadata);
    }

}

/// <summary>Diagnostics of a bisimulation MDP solve.</summary>
public sealed record BisimulationSolveInfo(string Reduction, int OriginalStates, int QuotientStates, int PeakStates,
    double ReductionMilliseconds, int Iterations);
