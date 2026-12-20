using System;
using System.Collections.Generic;
using System.Diagnostics;
using PlanningAlgorithms.Core;
using PlanningDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Planning algorithm driven by Factored Approximate Linear Programming (Guestrin et al., 2003) + TSG.</summary>
public sealed class FactoredLpMdpAlgorithm : IPlanningAlgorithm
{
    private readonly FactoredLpConfig _config;

    /// <summary>Creates a Factored LP MDP planner.</summary>
    public FactoredLpMdpAlgorithm(FactoredLpConfig? config = null) =>
        _config = config ?? new FactoredLpConfig();

    /// <inheritdoc/>
    public string Name => "Factored LP MDP";

    /// <inheritdoc/>
    public string Description =>
        "Factored Approximate Linear Programming (Guestrin et al., 2003) over local modular supervisors with formal upper bound and TSG.";

    /// <summary>Solution from the most recent <see cref="Solve"/> call.</summary>
    public FactoredLpSolution? LastSolution { get; private set; }

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        int products = options?.Products ?? 1;
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(options), "Products must be positive.");
        if (problem is not IModularSchedulingProblem modular || modular.LocalSupervisors.Count == 0)
            throw new NotSupportedException("Factored LP MDP requires an IModularSchedulingProblem with local supervisors.");

        var timer = Stopwatch.StartNew();
        var solution = FactoredLpSolver.Solve(modular, _config);
        var sequence = TimedSequenceGeneration.GenerateModular(modular, products, solution.RankActions);
        if (!sequence.Completed)
            throw new InvalidOperationException("TSG with Factored LP policy could not complete the requested batch.");
        timer.Stop();

        LastSolution = solution;
        var metadata = new Dictionary<string, object>
        {
            ["TotalVariables"] = solution.TotalVariables,
            ["FreeVariables"] = solution.FreeVariables,
            ["InitialUpperBound"] = solution.InitialUpperBound,
            ["MaxViolation"] = solution.MaxViolation,
            ["CuttingPlaneRounds"] = solution.CuttingPlaneRounds,
            ["AddedConstraints"] = solution.AddedConstraints,
            ["SimplexPivots"] = solution.TotalSimplexPivots,
            ["SolveMilliseconds"] = solution.SolveMilliseconds,
            ["Gamma"] = solution.Gamma
        };
        return PlanningHelper.BuildResult(Name, problem, sequence.Sequence, timer.Elapsed.TotalMilliseconds,
            solution.TotalVariables, options, metadata);
    }
}
